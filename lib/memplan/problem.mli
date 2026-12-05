(** What a client asks the planner: a graph of nodes and buffers, two memories
    and a cost model.

    A node runs for one step of an order. A buffer is written by one node (its
    producer) and read by others (its consumers); it lives from its producer's
    step to its last consumer's, to the last step when it is a graph output
    ([live_out]), and for its producer's step alone when it has no consumer.

    - An optional buffer may live in either memory; keeping it in fast memory
      lowers the cost of the nodes that list it as an operand.
    - A mandatory buffer must be in fast memory. One with no consumers that is
      not a graph output is a {e temporary} of its producer: it lives only while
      that node runs, and is laid out inside the node's reservation at the top
      of fast memory, beside the node's scratch budget.

    The cost model is a black box: it may be non-additive, stepwise and depend
    on which operands are resident. It is asked about budgets from the node's
    candidates only, and its answers are cached per node and residency, so it
    must be a function of its arguments. *)

module Buffer : sig
  type t = {
    size : Units.Size.t;
    producer : Units.Node_id.t;
    consumers : Units.Node_id.t list;
    live_out : bool;
    mandatory : bool;
  }
end

module Node : sig
  type t = {
    operands : Units.Buffer_id.t list;
        (** The buffers whose memory changes this node's cost; at most
            {!max_operands}, none repeated. *)
    budgets : Units.Size.t list;
        (** Candidate scratch sizes, strictly ascending, at least one; the first
            is the least the node can run with. *)
  }
end

val max_operands : int
(** 30: a residency is a bit mask over a node's operands, kept below 2^30 so a
    32-bit [int] holds it. *)

type cost =
  Units.Node_id.t ->
  budget:Units.Size.t ->
  resident:(Units.Buffer_id.t -> bool) ->
  float
(** Finite, or [infinity] where the node cannot run. [resident] answers for the
    node's operands (a mandatory operand is always resident) and is [false] for
    any other buffer. *)

module Spec : sig
  type t = {
    nodes : Node.t list;  (** {!Units.Node_id} [i] is the [i]th. *)
    buffers : Buffer.t list;  (** {!Units.Buffer_id} [i] is the [i]th. *)
    fast_capacity : Units.Size.t;  (** A multiple of [alignment]. *)
    slow_capacity : Units.Size.t option;  (** [None]: unbounded. *)
    alignment : Units.Alignment.t;
        (** Of every offset in either memory. Sizes are not rounded: a buffer
            may end inside an alignment unit. *)
    slow_weight : float;
        (** The cost of one byte of slow footprint; finite, not negative. *)
    cost : cost;
  }
end

module Bad_cost : sig
  type t = { node : Units.Node_id.t; budget : Units.Size.t; cost : float }
end

module Operand : sig
  type t = { node : Units.Node_id.t; buffer : Units.Buffer_id.t }
end

module Error : sig
  (* @alphabetical *)
  type t =
    | Budgets_not_ascending of Units.Node_id.t
    | Byte_total_overflow
        (** The sizes, budgets and capacities together come near
            [Int64.max_int]. *)
    | Capacity_misaligned of Units.Size.t
    | Consumer_is_producer of Units.Buffer_id.t
    | Cycle of Units.Node_id.t  (** A node no order can schedule. *)
    | Invalid_cost of Bad_cost.t  (** NaN or [neg_infinity]. *)
    | Invalid_slow_weight of float
    | No_budgets of Units.Node_id.t
    | No_finite_cost of Units.Node_id.t
        (** Infinite at every budget for some residency of its operands. *)
    | Repeated_operand of Operand.t
    | Reservation_over_capacity of Units.Node_id.t
        (** Its least budget and its temporaries do not fit fast memory. *)
    | Too_many_operands of Units.Node_id.t
    | Unknown_buffer of Units.Buffer_id.t
    | Unknown_node of Units.Node_id.t

  val pp : Format.formatter -> t -> unit
end

type t
(** Validated, with the derived tables and the cost cache. *)

val validate : Spec.t -> (t, Error.t) Err.t

val node_count : t -> int
(** A tally. *)

val buffer_count : t -> int
(** A tally. *)

val nodes : t -> Units.Node_id.t list
val buffers : t -> Units.Buffer_id.t list
val node : t -> Units.Node_id.t -> Node.t
val buffer : t -> Units.Buffer_id.t -> Buffer.t
val fast_capacity : t -> Units.Size.t
val slow_capacity : t -> Units.Size.t option
val alignment : t -> Units.Alignment.t
val slow_weight : t -> float
val is_temporary : t -> Units.Buffer_id.t -> bool

val temporaries : t -> Units.Node_id.t -> Units.Buffer_id.t list
(** In buffer order, which is their order inside the reservation. *)

val temporary_bytes : t -> Units.Node_id.t -> Units.Size.t
(** Their sizes, each rounded up to the alignment. *)

val users : t -> Units.Buffer_id.t -> Units.Node_id.t list
(** The nodes that list the buffer as an operand. *)

val min_budget : t -> Units.Node_id.t -> Units.Size.t

val kahn_order : t -> Units.Node_id.t list
(** A topological order that always runs the smallest ready node next. *)

val curve :
  t ->
  Units.Node_id.t ->
  resident:(Units.Buffer_id.t -> bool) ->
  (Curve.t, Error.t) Err.t
(** The node's cost curve with its operands resident where [resident] says (a
    mandatory operand always is). Computed on first use for each residency, then
    cached for the life of [t]. *)
