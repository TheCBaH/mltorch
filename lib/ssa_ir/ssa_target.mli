(** What a backend can do with a vector, as data: legality and cost kept apart.

    A target says, per operation and element shape, whether it can express the
    operation natively, only by expanding it into scalar lane operations, or not
    at all (a refusal, never a silent degradation), and gives a relative cost.
    The vectorizer asks {e whether} an operation is legal from this description
    and only then {e whether it pays}; an expanded or costly operation is still
    legal, and the cost model alone decides to keep a loop scalar.

    Costs are in units of one scalar binary64 arithmetic operation. They are
    estimates for planning, recorded with the measurements that checked them,
    never part of what a program means. *)

(** The operations a vector body is made of. Closed and alphabetical. *)
module Op : sig
  type t =
    | Add
    | Bool_store
    | Broadcast_load
    | Const
    | Contiguous_load
    | Contiguous_store
    | Convert_i32_load
    | Div
    | Float_max
    | Fma
    | Index_value
    | Logic  (** [Not], [Or] on masks *)
    | Neg_abs
    | Ordered_reduce
        (** a vector's lanes added into a scalar in lane order, each addition
            rounded: the strict reduction ([vfredosum]) *)
    | Round_f32
    | Select
    | Splat
    | Sqrt_trunc
    | Strided_load
    | Strided_store
    | Sub
    | Mul
    | Transcendental  (** [exp], [log], [sin], [cos], [erf] *)
    | Transcendental_sequence
        (** a binary32 [exp], [log], [sin], [cos] or [erf] as the target's own
            vector sequence: what a backend with a vector instance of
            {!F32_math} emits *)
    | Value_compare  (** [Value_eq], [Value_lt], [Pool_better] *)

  val all : t list
  val name : t -> string
end

type support =
  | Native  (** one or a few vector instructions *)
  | Expanded
      (** lane by lane through scalar operations: legal, usually a loss *)

type t = {
  name : string;
  vector_bits : Ssa_type.Bits.t;  (** the physical register width *)
  precision : Ssa_numerics.Precision.t;
      (** the working precision of the lanes this description prices *)
  lanes : Ssa_type.Lanes.t;
      (** the logical lane count the vectorizer plans for: how many lanes of
          [precision] one vector iteration covers (a multiple of the lanes of
          one register) *)
  inner_loops : bool;
      (** whether a vector loop may hold inner loops (reductions run per lane in
          lockstep): measured to pay on Wasm and to lose on native C *)
  point_uniform : bool;
      (** whether an index value the program's ranges pin to one value counts as
          uniform across the lanes even when it is computed from the induction
          value (a window bound clamped by the padding, which a 1x1 kernel makes
          constant): the pixel axis of a convolution with fewer output channels
          than lanes then vectorizes. Off where unmeasured *)
  fma : bool;
      (** whether the target has a guaranteed fused multiply-add the plan may
          use under a policy that permits contraction: native NEON does (through
          [fmaf]), standard Wasm SIMD does not *)
  relaxed_madd : bool;
      (** whether vector code may use a multiply-add the engine fuses or not at
          its choice ([f32x4.relaxed_madd]): a plan built for it states that its
          results are either one, never that they are bitwise reproducible *)
  row_block : Ssa_blocking.Rows.t;
      (** how many consecutive iterations of a scalar loop around a vector loop
          one blocked iteration covers (see {!Ssa_opt_block}); 1 is no blocking.
          Registers, not lanes, bound it: each row holds its own accumulators *)
  fuse_reductions : bool;
      (** whether a scheduled sum under a contracting policy is the fused
          schedule ({!Ssa_vector_sum}): each product term accumulated by one
          fused multiply-add. Measured on Coral's RTL core, where it saves the
          separate multiply; on NEON Loop's same schedule measured slower, so
          only the Zve32f targets set it *)
  ordered_lane_combine : bool;
      (** whether a scheduled binary32 sum adds its lanes in lane order onto the
          tail's sum, one ordered reduction where [Ordered_reduce] is [Native],
          instead of the adjacent-pair tree ({!Ssa_vector_sum}). Measured on
          Coral's RTL core, where [vfredosum] at thirty-two lanes costs about
          two thirds of the tree's slides and adds; only the Zve32f targets set
          it *)
  overlap_tail : int64 option;
      (** the least remainder a vector loop runs as one more vector ending at
          the loop's bound, recomputing cells the last full vector wrote, rather
          than as the scalar loop ([None]: never). Taken only when there is a
          full vector, the loop reads no buffer it writes (every recomputed cell
          sees the inputs it saw and is stored with the same bits) and holds no
          inner loop (a recomputed cell costs one lane, not a whole sum). A
          measured parameter: on Coral's RTL core a smaller remainder is cheaper
          scalar, a heavier body raising the break-even *)
  partial_tail : Ssa_type.Lanes.t -> bool;
      (** whether a vector loop's remainder of that many lanes runs as one
          vector of just the lanes left (the body built at that many lanes, run
          at that vector length), taken before [overlap_tail] for a loop with no
          inner loop: nothing is recomputed, so a loop that reads what it writes
          takes it too. Only {!zve32f128_m8} takes it, whose backend runs a
          short vector in a whole LMUL 8 group, and not for four, eight or
          sixteen lanes, which name its other vectors, nor for one, which
          measured cheaper as the scalar iteration on Coral's RTL core *)
  row_tail : bool;
      (** whether a row loop whose vector loop is followed by a scalar tail is
          blocked too, the tail repeated per row (code grows by the row factor:
          paid by a host target, not by an embedded one) *)
  sum_parts : Ssa_blocking.Parts.t;
      (** the most accumulator vectors a scheduled sum uses ({!Ssa_vector_sum}:
          half its full vectors, at most this). Four by default; one for
          {!zve32f128_m8}, whose three register groups two accumulators and a
          loaded vector exhaust: the zero that seeds them was spilled and
          reloaded per row, and the combine is one more add *)
  unroll : Ssa_blocking.Unroll.t;
      (** how many consecutive trips of a vector loop one unrolled trip covers,
          its copies interleaved ({!Ssa_opt_unroll}); 1 is no unrolling. A
          parameter chosen by measurement per target and register shape *)
  support : Op.t -> support;
  cost : Op.t -> float;
      (** relative cost of one vector operation across [lanes], against [lanes]
          scalar operations at [1.0] each *)
  at : Ssa_numerics.Precision.t -> t;
      (** the same machine at another working precision: lane count and prices
          change (a binary32 load converts nothing, [Round_f32] is free), the
          legality does not *)
}

val wasm128 : t
(** Portable WebAssembly SIMD: 128-bit registers, two binary64 lanes each, four
    logical lanes (two registers) by default. *)

val wasm128_relaxed : t
(** {!wasm128} with relaxed SIMD's [f32x4.relaxed_madd] for binary32 vector
    multiply-adds. A module planned for it needs the [relaxed-simd] feature: a
    host that cannot validate that probe plans for {!wasm128} instead. *)

val neon128 : t
(** AArch64 NEON, the installed native target: 128-bit registers, two binary64
    lanes each, four logical lanes. *)

val zve32f128 : t
(** RISC-V Zve32f at VLEN 128 (Coral NPU's vector core): binary32 lanes only,
    sixteen logical lanes, strided accesses native, no binary64 vectors. Its
    costs are unmeasured. Vector loops unroll twice: on Coral's RVV core a
    residual add at LMUL 4 measured 568, 448 and 478 cycles at one, two and four
    copies (LMUL 1: 909, 869, 879). *)

val neon128_x32 : t
(** {!neon128} planning thirty-two binary32 lanes (eight registers) a vector
    iteration. *)

val zve32f128_x32 : t
(** {!zve32f128} planning thirty-two binary32 lanes: eight registers, or one
    group of eight (LMUL 8) where a route allocates them; not unrolled. *)

val zve32f128_m8 : t
(** {!zve32f128_x32} for a route holding the thirty-two lanes in one group of
    eight (LMUL 8): a remainder runs as one partial vector at its own length
    ([partial_tail]), which only a whole group can hold. *)

val scalar : t
(** A target with no vector unit: every operation [Expanded] at the scalar cost,
    so nothing is ever profitable. The control for the cost model. *)

val forced : t -> t
(** The same legality with every cost zero, so the vectorizer takes every legal
    loop: for tests of the paths the cost model would decline (strided accesses,
    expanded transcendentals, bool stores). *)

val with_inner_loops : bool -> t -> t
(** The same target with vector loops that hold inner loops allowed or not, at
    every precision. *)

val with_point_uniform : bool -> t -> t
(** The same target with {!t.point_uniform} set, at every precision. *)

val with_row_block : Ssa_blocking.Rows.t -> t -> t
(** The same target with another row-block factor, at every precision. *)

val with_unroll : Ssa_blocking.Unroll.t -> t -> t
(** The same target unrolling its vector loops [n] times (the [unroll] field),
    at every precision. *)

val lanewise_sequences : t -> t
(** The same target for a backend that applies a binary32 transcendental
    sequence lane by lane (the C emitter): the sequence is {!Expanded}, priced
    at two moves a lane over the scalar sequence, at every precision. *)

val f32 : t -> t
(** [f32 t] is [t.at F32]: the target a binary32 kernel is planned against. *)

val all : t list

val profitable : t -> (Op.t * int64) list -> bool
(** [profitable target body] is true when the vector cost of the multiset of
    operations [body] (each with how many times it occurs per iteration) is
    below [target.lanes] scalar iterations of them. *)
