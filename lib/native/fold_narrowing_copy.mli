(** A bfloat16 narrowing copy folded into the node that produces its operand:
    the producer's output is declared bfloat16 and the copy disappears, bitwise
    by the storage-only contract. *)

open Graph_ir

module Fold : sig
  type t = {
    copy : Node_id.t;  (** the [To_copy] removed *)
    producer : Node_id.t;  (** the node that now stores bfloat16 *)
    x : Tensor_id.t;  (** the producer's binary32 output, removed *)
    y : Tensor_id.t;  (** the copy's output, now the producer's *)
  }
end

val folds : graph -> Fold.t list
(** Every copy that folds, in graph order: a [To_copy] to bfloat16 whose operand
    has it as its one consumer, is not a graph output, is declared binary32
    without quantization, and is the one output of an [Add], [Bmm], [Gelu],
    [Linear], [Mul] or [Rms_norm]. *)

val apply : graph -> graph
(** The graph with every {!folds} applied. The producer keeps its node id and
    the copy's output keeps its tensor id. *)
