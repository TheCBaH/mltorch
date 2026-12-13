(** A contraction descriptor as one RVV (Zve32f) function under the ILP32F
    calling convention: [a0], [a1], [a2] hold the addresses of A's, B's and C's
    first elements, the function returns [0] in [a0], and it writes C alone.
    Every extent and stride is the descriptor's, so the code is specialized to
    it.

    Columns of C are computed 32 at a time (an e32 m8 register group; fewer for
    the last tile), rows two or three at a time, each output's sum in k order
    from positive zero: [vfmacc.vf] per step under [Fused_sequential] (three
    rows, accumulators v8, v16, v24), [vfmul.vf] then [vfadd.vv] under [Ordered]
    (two rows, the product in v24). Each k step loads the rows' A values with
    [flw] before B's row ([vle32.v] when B's columns are contiguous, else
    [vlse32.v]). It saves and restores [s0]-[s3] and leaves the vector
    configuration undefined.

    A last row alone in its group (a one-row product, or one row past whole
    groups) runs two whole column tiles at a time when there are two, so that
    consecutive multiply-adds go to two accumulators: v8 and v16, B's rows in v0
    and v24 (bfloat16 staged in v4 and v28), the row's A value shared; ordered,
    each product goes into its own B row, dead after it. An odd whole tile then
    runs alone and the tail at its own VL, after the rows above it have run over
    every tile. Every output's sum keeps its order. An integer product and a
    streamed A run one tile at a time.

    A bias epilogue's base arrives in [a3]. It is kept in the frame, since every
    saved register has a role here, with the column tile's (by column) or the
    row group's (by row) base beside it, each advanced in memory; before a
    group's stores each accumulator gets the tile's bias ([vle32.v] into v0, or
    [vlse32.v] at a stride other than one) or its row's ([flw] into ft0), one
    [vfadd] each, so the sum is rounded once more, as {!Contraction.eval} does.
    A bias by row is refused under a streamed A, whose blocks restart the row
    index.

    A bfloat16 C ({!Contraction.C_format.Bf16}) is addressed in two-byte
    elements. Its seed loads at EEW 16 into the upper half of the accumulator's
    group and widens into it ([vzext.vf2], [vsll.vi] by 16). Before each store,
    after the epilogue, the accumulator narrows by integer operations: its NaN
    lanes marked in v0, the high halves rounded to nearest even ([vnsrl.wi],
    [vand.vi], [vadd.vx] 0x7FFF, [vwaddu.wv], [vnsrl.wi] into v4), 0x7FC0 merged
    into the NaN lanes, then stored with [vse16.v] or [vsse16.v].

    With [plan] (default both in place; for the subsystem, operands in SRAM, a
    plan checked for the same descriptor) the function first copies the copied
    operands into its own DTCM panels (a [.bss] of their spans) by one DMA chain
    it builds from its arguments, starts and waits for, then computes from the
    panels; an operand not 16-byte aligned or a chain ending in error leaves it
    reading the operands in place. A streamed A goes through two DTCM halves a
    block of rows each: the chain carrying block j + 1 starts once block j has
    arrived, before block j's product, into the half block j - 1 used, so the
    copy runs beside the product; the loop order is then blocks, column tiles,
    row groups. A ring source not 16-byte aligned or a chain ending in error
    executes [unimp]: the function's arguments are buffer bases, which every
    Coral layout aligns. It saves [s5]-[s11] too when it streams. *)

(** Fault injection for the evidence suite: each is one deliberate kernel defect
    a run must detect. No consumer passes one. *)
module Mutation : sig
  type t =
    | A_row_stride  (** A's rows one element further apart than they are *)
    | Aliased_ring  (** each next block fetched into the half being read *)
    | Bias_pointer_clobbered
        (** the bias read from [a3], which the column tile loop has made B's
            pointer, rather than from the frame *)
    | Bias_skipped  (** the epilogue's bias not added *)
    | C_current_half
        (** each block's chain carries C out of the half being computed, not the
            one the block before filled *)
    | No_ring_wait  (** a block computed without waiting for its chain *)
    | No_share  (** a shared B's core part not copied *)
    | No_wait  (** the staging chain started and not waited for *)
    | Pair_skew
        (** the second tile of a pair reading B one column further on *)
    | Pair_tail
        (** the tail run as one more whole tile, paired where it can be, at the
            whole tile's VL *)
    | Seed_zeroed  (** a seeded product started from zero, not from C *)
    | Tail_vl  (** the last column tile one lane short *)
    | Temporary_shared
        (** a callee-saved register moved to a temporary the body already uses
        *)
    | Unboxed_scalar
        (** under Zvfbfwma, A's bfloat16 scalars not NaN-boxed: the multiply-add
            reads each as the canonical NaN *)
end

(** The bfloat16 multiply-add: B's row widened to binary32 by integer operations
    and [vfmacc.vf] (any core with Zve32f), or Zvfbfwma's [vfwmaccbf16.vf] on
    B's row as it is loaded, A's scalar NaN-boxed by integer operations or
    loaded by Zfbfmin's [flh], which boxes it. *)
module Mac : sig
  type t = Widened | Wmacc_vf | Wmacc_vf_flh

  val name : t -> string
end

val mac :
  wmacc:bool ->
  flh:bool ->
  ?plan:Coral_transfer.Transfer_plan.Witness.t ->
  Contraction.t ->
  Mac.t
(** [Wmacc_vf] where [wmacc] (the executor is approved for [vfwmaccbf16.vf]) and
    the product takes it: bfloat16 operands, [Fused_sequential], A not streamed;
    [Wmacc_vf_flh] when [flh] (approved for [flh]) too. Otherwise [Widened]. All
    three store the same sums bit for bit: a bfloat16 product is exact in
    binary32, and each is added once, rounded. *)

val symbol : Contraction.t -> string
(** {!Contraction.symbol}. *)

val module_ :
  ?mutation:Mutation.t ->
  ?plan:Coral_transfer.Transfer_plan.Witness.t ->
  ?narrow_v:bool ->
  ?mac:Mac.t ->
  Contraction.t ->
  ( Rivet_riscv32_encode.Instruction.t Rivet_asm_core.Normalized_ast.module_,
    Kernel_refusal.t )
  result
(** The function under {!symbol}, or why it cannot be made (a seed the kernel
    does not take, an offset past 32 bits). A bfloat16 C is narrowed by
    [vfncvtbf16.f.f.w] where [narrow_v] (the executor is approved for it;
    default [false]), else by integer operations any Zve32f core runs: the same
    bits, NaNs included. *)
