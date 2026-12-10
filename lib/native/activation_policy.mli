(** Which tanh tanh-approximated GELU computes: the numerical policy's
    activation axis, kept apart from the working precision.

    [Reference] is [2 * sigmoid (2y) - 1] in the graph's own operations, the
    meaning every evaluator has always given it. [Approximate] is
    {!F32_math.FNS.tanh_approx}, a clamped rational within [1.6e-6] of [tanh],
    built from the same operations so that every engine computes it alike. It is
    meaningful only where every kernel runs in binary32; the numerical policy
    that admits it says where. Standalone [Tanh] is never affected. *)

(* @alphabetical *)
type t = Approximate | Reference

val all : t list

val name : t -> string
(** [approx], [reference]: the spelling of flags, keys and identities. *)

val of_name : string -> t option
