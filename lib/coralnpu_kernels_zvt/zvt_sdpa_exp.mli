(** The online softmax's [exp] in {!Zvt_sdpa}: [exp (a - b)] over two vector
    registers at LMUL 4, both {!F32_math.Value.exp} bit for bit. *)

(** [Fast] (the function's default) takes {!Vexpr.Fast}'s conversions and shift,
    its constants [.vf] scalars in the caller-saved binary32 registers
    (ft0-ft11, fa0-fa7), which the function must leave alone between the plan's
    {!Vexpr.Plan.setup} and its calls; [Reference] takes the sequences of
    {!F32_math.Make}, which [Fast] falls back to when its emission refuses, as
    it falls back to broadcast constants first. *)
type t = Fast | Reference

val plan :
  t ->
  free:Machine_rivet_riscv32_module.Rv32_kernel_reg.Vreg.t list ->
  a:Machine_rivet_riscv32_module.Rv32_kernel_reg.Vreg.t ->
  b:Machine_rivet_riscv32_module.Rv32_kernel_reg.Vreg.t ->
  (Vexpr.Plan.t, string) result
(** The emission over [a] and [b] (both consumed) with the registers of [free],
    scratch [t0]; an error says what ran out. *)
