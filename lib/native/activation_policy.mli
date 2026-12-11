(** Which tanh tanh-approximated GELU computes: the numerical policy's
    activation axis, kept apart from the working precision.

    [Reference] is [2 * sigmoid (2y) - 1] in the graph's own operations, the
    meaning every evaluator has always given it. [Approximate] is
    {!F32_math.FNS.tanh_approx}, a clamped rational within [7.5e-5] of [tanh],
    built from the same operations so that every engine computes it alike. It is
    meaningful only where every kernel runs in binary32; the numerical policy
    that admits it says where. [Coarse] is {!F32_math.FNS.tanh_coarse}, the
    [3/2] Padé form Coral's released Gemma kernel computes, within [0.0236] of
    [tanh], and around it that kernel's own form of tanh GELU
    ([h + h * tanh (x (CA + CB x^2))], [h = x / 2], its binary32 constants): a
    looser contract than [Approximate], computing what that kernel does,
    admitted where [Approximate] is. Standalone [Tanh] is never affected. *)

(* @alphabetical *)
type t = Approximate | Coarse | Reference

val all : t list

val name : t -> string
(** [approx], [coarse], [reference]: the spelling of flags, keys and identities.
*)

val of_name : string -> t option
