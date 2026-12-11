(** Binary32 [exp], [log], [sin], [cos], [erf] and an approximate [tanh] as
    sequences of binary32 operations: add, subtract, multiply, divide, and a
    select on a comparison. Each is specified operation by operation, so an
    instance that rounds every operation to binary32 (and contracts none)
    computes the same bits whatever carries it: the Loop and SSA interpreters,
    generated C, Wasm, Machine IR.

    The algorithms are the Cephes single-precision ones, with the exponent split
    (for [exp]) and the exponent extraction (for [log]) done by staged
    comparisons against powers of two, which are exact binary32 operations, so
    no bit reinterpretation exists anywhere in them. Accuracy is measured in the
    tests against the correctly rounded binary64 libm result and frozen there.
    [sin] and [cos] reduce by the three-part Cody-Waite constants and are
    accurate for [|x|] up to a few thousand; beyond, they stay defined and
    deterministic but lose accuracy. *)

(** A binary32 arithmetic. [const] receives a constant as written and gives the
    binary32 value nearest to it. *)
module type OPS = sig
  type t

  val const : float -> t
  val add : t -> t -> t
  val sub : t -> t -> t
  val mul : t -> t -> t
  val div : t -> t -> t

  val select_lt : t -> t -> t -> t -> t
  (** [select_lt a b c d] is [c] when [a < b], else [d]: false for a NaN. *)

  val select_eq : t -> t -> t -> t -> t
  (** [select_eq a b c d] is [c] when [a = b], else [d]: false for a NaN. *)

  val share : t -> t
  (** The value of an operation used more than once: an instance that builds
      text or statements binds it to a name here, one that computes values
      returns it. Called on every intermediate the sequences reuse. *)
end

(** Two exact pieces an instance may compute faster than the sequences do, each
    defined only on the inputs its call sites prove. Outside its contract a
    piece may return any value, but must not fail. *)
module type FAST = sig
  type t

  val pow2_int : t -> t
  (** [2^n] for an integer-valued [n] with [|n| <= 126], so a normal binary32
      value. *)

  val trunc_small : t -> t
  (** [x] truncated toward zero for [|x| < 2^23], except that a zero result may
      be [-0] where truncation gives [+0]. *)
end

module type FNS = sig
  type t

  val cos : t -> t
  val erf : t -> t
  val exp : t -> t
  val log : t -> t
  val sin : t -> t

  val tanh_approx : t -> t
  (** An approximation of [tanh], not a correctly rounded one: an odd [5/4]
      rational in [y^2] after a clamp of [y] to [+-tanh_approx_clamp], fixed
      binary32 coefficients, no fused operation. The approximate-activation
      policy's tanh, never the reference's. Exhaustively over binary32: within
      [7.5e-5] of [tanh] (absolute and relative; [7.409e-5], about [2^-13.7],
      absolute), [tanh_approx (-y)] is [-(tanh_approx y)] bit for bit ([-0] for
      [-0]), [|tanh_approx y| <= 1] with exactly [+-1] from the clamp on, and
      [1] for a NaN: the clamp is minimumNumber then maximumNumber (a NaN takes
      the upper bound), so RISC-V's [vfmin.vf]/[vfmax.vf] are it exactly. Tanh
      GELU is unchanged by that choice: its NaN comes from its outer factor. It
      is not monotone: between consecutive binary32 inputs it may decrease by up
      to [4.2e-7] (seven units in the last place below 1), the rounding of its
      numerator and denominator. *)

  val tanh_coarse : t -> t
  (** A coarse approximation of [tanh]: the [3/2] Padé form
      [y (27 + y^2) / (27 + 9 y^2)] after [tanh_approx]'s clamp at [+-3],
      operation for operation as Coral's released Gemma GELU kernel computes it,
      no fused operation. The coarse-activation policy's tanh: a different
      function, not a faster equivalent. Exhaustively over binary32: within
      [0.0236] of [tanh] (absolute; [0.02352] near [1.566]), odd bit for bit,
      [|tanh_coarse y| <= 1 + 2^-23] (the quotient rounds one unit above 1 just
      below the clamp) with exactly [+-1] from the clamp on, and [1] for a NaN.
      It is not monotone: between consecutive binary32 inputs it may decrease by
      up to [2.4e-7]. *)
end

val tanh_approx_clamp : float
(** [tanh_approx]'s clamp: the least binary32 [y] for which the rational returns
    exactly 1 in binary32. *)

val tanh_coarse_clamp : float
(** [tanh_coarse]'s clamp, [3]: the Padé form is exactly 1 there, since
    [f y - 1 = (y - 3)^3 / (27 + 9 y^2)]. *)

(** The reference sequences. *)
module Make (O : OPS) : FNS with type t := O.t

(** The same functions with [exp] (so [erf]) taking its integer part and its
    power of two from [F]: [exp] then clamps once more, with a NaN sent to a
    bound, to keep both pieces inside their contracts, and its result has the
    reference's bits for every input (the proof is at [exp]). [log], [sin] and
    [cos] are the reference sequences: their truncations take arguments no clamp
    bounds. *)
module Make_fast (O : OPS) (_ : FAST with type t = O.t) : FNS with type t := O.t

val round32 : float -> float
(** The binary32 value nearest [x], as a binary64. *)

val fma32 : float -> float -> float -> float
(** [fmaf a b c] for binary32 [a], [b], [c]: [a * b + c] rounded once to the
    nearest binary32 (ties to even), as a binary64. *)

val add_odd32 : float -> float -> float
(** [add_odd32 a b] is [a + b] rounded to odd in binary32, as a binary64: the
    exact sum when binary32 holds it, else the neighbour toward zero or away
    from it whose last bit is odd. The matrix engine's bfloat16 pair: [a], [b]
    are products of two bfloat16 values each, exact in binary64. *)

module Value : FNS with type t := float
(** The instance over binary64 numbers that each operation rounds to binary32:
    the oracle's meaning of the five functions. Arguments need not be binary32
    values; they are rounded first. *)

val pow2_int32 : float -> float
(** [2^n] from its bits, for an integer-valued binary32 [n] with [|n| <= 126]:
    [n + 1.5 * 2^23 + 127] holds [n + 127] in its low nine bits, shifted into
    the exponent field. The construction an instance's [pow2_int] follows. *)

module Value_fast : FNS with type t := float
(** {!Value} with the fast pieces: [pow2_int32] and [Float.trunc] (which returns
    [-0] for an argument in (-1, 0)). Equal to {!Value} bit for bit. *)
