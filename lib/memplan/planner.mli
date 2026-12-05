(** Plans for one order: a Lagrangian relaxation of the fast capacity.

    Each step gets a price, the value of one byte of fast memory for that step.
    With prices fixed, the budget and residency choices separate: a node takes
    the budget minimising [cost + price * budget], and an optional buffer is
    wanted when what its users would lose with it in slow memory (its
    {e penalty}) exceeds its rent, [size * (sum of prices over its life)].
    {e Realizing} turns that intent into a valid layout: mandatory buffers first
    (retrying at least budgets), then wanted buffers by value density, then any
    other buffer that still helps, then each node's budget grown into the room
    left at its step. Prices then move by a subgradient step on each step's
    overload, and the best plan seen is kept; it is never worse than the naive
    plan (least budgets, nothing optional resident), which is the first
    incumbent.

    The result is checked by {!Plan.check} before it is returned. *)

module Params : sig
  type t = { iterations : int  (** Pricing iterations; a budget. *) }

  val default : t
  (** 30 iterations. *)
end

module Infeasible : sig
  (* @alphabetical *)
  type t =
    | Infinite_cost of Units.Node_id.t
        (** No budget that fits leaves the node a finite cost. *)
    | Mandatory_does_not_fit of Units.Buffer_id.t
        (** Even with every node at its least budget. *)
    | Slow_over_capacity of Plan.Over_capacity.t

  val pp : Format.formatter -> t -> unit
end

module Error : sig
  (* @alphabetical *)
  type t =
    | Infeasible of Infeasible.t
    | Invalid_plan of Plan.Error.t  (** A defect: the planner broke a rule. *)
    | Problem of Problem.Error.t  (** The cost model failed a curve. *)

  val pp : Format.formatter -> t -> unit
end

val naive : ?order:Order.t -> Problem.t -> (Plan.Witness.t, Error.t) Err.t
(** Every node at its least budget, no optional buffer resident. [order]
    defaults to {!Order.kahn}. *)

val plan :
  ?params:Params.t ->
  ?order:Order.t ->
  Problem.t ->
  (Plan.Witness.t, Error.t) Err.t
(** The best priced plan for [order] (default {!Order.kahn}). Deterministic: no
    clock, no randomness; more iterations never return a worse plan. *)
