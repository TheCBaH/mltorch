(** The numerical policy of a generated kernel, kept apart from storage formats
    ({!Ssa_format}) and from the physical target ({!Ssa_target}). Working
    precision is chosen by role: general compute stays binary64, a kernel the
    vector planner takes runs in binary32, and under [Fp32_ordered] every kernel
    does. The policy names the permissions; a resolved plan records each
    kernel's {!Precision}.

    These are the same presets, names and identities the Loop planner uses,
    restated here because this library sees no Loop type: the bridge suite
    checks the two agree. *)

module Precision : sig
  type t = F32 | F64

  val name : t -> string

  val scalar : t -> Ssa_type.scalar
  (** The scalar type a value of this working precision has. *)
end

type t =
  | Fp32_contracted
      (** every kernel binary32, as [Fp32_ordered], except that an ordered sum
          whose term is one product accumulates it with a fused multiply-add, in
          source order from the seed: [acc <- fma (x, y, acc)], each step
          rounded once. Nothing else is fused and no sum is reordered. Only the
          Machine IR route runs it. *)
  | Fp32_ordered
      (** every kernel binary32, each output's operation order unchanged,
          contraction disabled; vectorization only where that order is kept:
          bitwise against the binary32 oracle *)
  | Fp32_relaxed
      (** every kernel binary32, as [Fp32_ordered], with contraction permitted
          everywhere (a multiply feeding an add becomes one fused operation
          where the target guarantees one) and sums reassociated into the
          deterministic relaxed schedule ({!Ssa_vector_sum}); the approximate
          and coarse activations are admitted; a NaN's sign and payload are
          unspecified ({!canonical_nan_permitted}). Bitwise against its own plan
          but for NaN bits, not against the binary32 oracle. Only the Machine IR
          route runs it. *)
  | Reference_f64
      (** every kernel binary64, no contraction, no reassociation: the default
          everywhere, the oracle and the debugging path *)
  | Simd_fp32_ordered
      (** vectorized kernels binary32, each output's operation order unchanged,
          contraction disabled: bitwise against the binary32 oracle *)
  | Simd_fp32_relaxed
      (** vectorized kernels binary32, reordered sums and contraction permitted
          where the plan records them *)

val all : t list
val name : t -> string
val of_name : string -> t option

(** Which multiply-adds a policy may fuse. *)
module Contraction : sig
  type t =
    | Dots
        (** only an ordered sum's single-product term into its accumulator, in
            source order *)
    | Everywhere  (** any multiply feeding an add, where the plan records it *)
    | Forbidden

  val name : t -> string
  (** As the policy's identity spells it: [dots], [permitted], [none]. *)
end

val contraction : t -> Contraction.t

val contraction_permitted : t -> bool
(** [contraction p = Everywhere]: a multiply feeding any add may fuse. *)

val reassociation_permitted : t -> bool

val canonical_nan_permitted : t -> bool
(** Whether a NaN may lose its sign and payload, becoming the executor's
    canonical NaN where an operation would otherwise carry its bits (a bfloat16
    widening, a copy): [Fp32_relaxed] alone. Arithmetic on a NaN gives an
    executor's own NaN under every policy. *)

(** Which tanh tanh GELU computes, restated from the Loop planner's axis (the
    bridge suite checks the two agree). The approximation is already in a
    program when it reaches this library; the axis is what a policy admits and
    what an identity names. *)
module Activation : sig
  (* @alphabetical *)
  type t = Approximate | Coarse | Reference

  val all : t list
  val name : t -> string
  val of_name : string -> t option
end

type activation_refused = [ `Unsupported_activation of t * Activation.t ]

val pp_activation_refused : Format.formatter -> [< activation_refused ] -> unit

val check_activation :
  t -> Activation.t -> (Activation.t, [> activation_refused ]) Err.t
(** [Reference] under every policy; [Approximate] and [Coarse] under
    [Fp32_contracted], [Fp32_ordered] and [Fp32_relaxed] only, under which every
    kernel is binary32. *)

val identity : ?activation:Activation.t -> t -> string
(** A stable text for artifact identity: policy name, the permissions it grants
    and the working precision of the kernels it vectorizes, then [act=approx]
    under the approximate activation. Different policies never share one. *)

(** The executors that can be asked to run a policy. *)
module Backend : sig
  type t = C | Interpreter | Javascript | Machine | Wasm

  val name : t -> string
end

type unsupported = [ `Unsupported_policy of Backend.t * t ]

val pp_unsupported : Format.formatter -> [< unsupported ] -> unit

val check : backend:Backend.t -> t -> (t, [> unsupported ]) Err.t
(** [Reference_f64] everywhere; an fp32 policy for C, Wasm and the Machine IR
    route, not for the interpreter or JavaScript; [Fp32_contracted] and
    [Fp32_relaxed] for the Machine IR route alone, the one that fuses their
    sums. *)

(** Why a kernel stays binary64 under an fp32 policy (an error under
    [Fp32_ordered], which has no binary64 kernels). *)
module Refusal : sig
  type t =
    | Wide_load of Ssa_id.Buffer.t * Ssa_format.Family.t
        (** a float read of a payload with no binary32 decode: a dequantizing
            read of an [i8] or [i16] buffer *)

  val pp : Format.formatter -> t -> unit
end

val admit : Ssa_program.t -> (unit, Refusal.t) result
(** Whether the whole program can run in binary32: every float read has a decode
    to a value binary32 holds or rounds once ([f32], [f16], [bf16], [bool],
    [f64], [i32], [i64]). The first refusal in program order. *)

val wide_values : Ssa_program.t -> (Ssa_value.t * Ssa_op.t) list
(** Every binary64 value an instruction of the program defines, a scalar [f64]
    or a vector of [f64], with the operation that defines it, in program order:
    the IR-level census. A binary32 vector plan holds no binary64 vector. *)

val pp_wide : Format.formatter -> (Ssa_value.t * Ssa_op.t) list -> unit

val coverage :
  numerics:t ->
  f32_kernels:int ->
  kernels:int ->
  f32_invocations:int ->
  invocations:int ->
  refusals:(Refusal.t * int) list ->
  string
(** One line for a host to print: the policy, how many distinct kernels and
    invocations ran in binary32, and every invocation left binary64 because
    admission refused it, by reason. *)

val erf32 : float -> float
(** {!F32_math.Value.erf}: [Expr.Value]'s erf polynomial with a rounding after
    every operation, over {!F32_math}'s own binary32 [exp]. The sequence every
    binary32 engine runs. *)

val fma32 : float -> float -> float -> float
(** [fma32 a b c] is binary32 [fmaf a b c] for binary32 operands held in
    binary64: [a * b + c] rounded once, never through a binary64 rounding of the
    sum first (which differs from [round32 (Float.fma a b c)] when that sum
    falls on a binary32 midpoint after its own rounding). *)
