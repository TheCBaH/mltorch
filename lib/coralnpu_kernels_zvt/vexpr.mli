(** Binary32 expressions over vector registers: {!F32_math.Make} instantiated to
    build a graph of operations, then emitted as kernel items with registers
    allocated by last use. One graph is one instance of [exp] (or any other
    sequence of {!F32_math.OPS}) over a vector of [vl] lanes, so the vector unit
    computes the very operations the oracle's {!F32_math.Value} does, each
    rounded to binary32 and none fused. *)

type t
(** A node of the graph. A value used twice is one node, evaluated once. *)

module Input : Core.Tagged_int.S
(** The position of an input among an emission's [inputs]. *)

val input : Input.t -> t
(** The input at that position of an emission: a register the caller loaded. *)

module Ops : F32_math.OPS with type t = t

module Fast : F32_math.FAST with type t = t
(** [exp]'s exact pieces as conversions and a shift, as Machine IR emits them:
    [2^n] by adding [1.5 * 2^23 + 127] and moving the bits up 23
    ({!F32_math.pow2_int32}), truncation toward zero by converting to int32 and
    back. [F32_math.Make_fast (Ops) (Fast)] has the reference sequences' bits
    for every input. *)

(** What an emission produced. *)
module Plan : sig
  type t = {
    setup : Machine_rivet_riscv32_module.Rv32_kernel_item.t list;
        (** the constants placed in [scalars], for once before [items]: no
            vector instruction, so it may be hoisted out of a loop while those
            registers are left alone; empty without [scalars] *)
    items : Machine_rivet_riscv32_module.Rv32_kernel_item.t list;
    result : Machine_rivet_riscv32_module.Rv32_kernel_reg.Vreg.t;
        (** the register holding the value, no longer on the free list *)
    peak : int;  (** the most register groups live at once *)
  }
end

val emit :
  lmul:Machine_rivet_riscv32_module.Rv32_kernel_vtype.Lmul.t ->
  scratch:Machine_rivet_riscv32_module.Rv32_kernel_reg.Gpr.t ->
  ?scalars:Machine_rivet_riscv32_module.Rv32_kernel_reg.Fpr.t list ->
  free:Machine_rivet_riscv32_module.Rv32_kernel_reg.Vreg.t list ->
  inputs:
    (Machine_rivet_riscv32_module.Rv32_kernel_reg.Vreg.t
    * [ `Consumed | `Kept ])
    array ->
  t ->
  (Plan.t, string) result
(** Items computing the graph under the vector configuration in force ([lmul] is
    its register grouping). [inputs.(k)] holds {!input} [k]; a [`Consumed]
    input's register joins the free list after its last use, a [`Kept] one is
    never written. [free] are the registers (each a multiple of [lmul], never
    [v0], which the compares write) the emission may use. [scratch] holds a
    constant's bits. A constant is built at each use, in a register of its own,
    unless [scalars] (default none) holds it: the distinct constants, in the
    order built, take those binary32 registers ({!Plan.setup}), and each is then
    the scalar operand of a [.vf] form ([vfadd], [vfsub], [vfrsub], [vfmul],
    [vfdiv], [vfrdiv], [vmfeq], [vmflt], [vmfgt], [vfmerge.vfm]), or broadcast
    from its register where no form takes it. The same operation on the same
    values, so the same bits. An error says what ran out. *)
