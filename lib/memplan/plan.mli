(** A plan and its independent check.

    While node [v] runs, the top of fast memory holds its reservation: its
    scratch budget (rounded up to the alignment) at [scratch], then its
    temporaries in buffer order, each at an aligned offset. Resident buffers sit
    below the reservation at every step of their lifetime. *)

module Step_plan : sig
  type t = {
    node : Units.Node_id.t;
    budget : Units.Size.t;  (** One of the node's candidates. *)
    scratch : Units.Offset.t;  (** The bottom of the reservation. *)
    temporaries : (Units.Buffer_id.t * Units.Offset.t) list;
    cost : float;  (** Under the residency the plan achieves. *)
  }
end

type t = {
  order : Units.Node_id.t list;
  steps : Step_plan.t list;  (** One per step, in order. *)
  fast : Pack.Rect.t list;
  slow : Pack.Rect.t list;
  node_cost : float;  (** The steps' costs summed in step order. *)
  slow_footprint : Units.Size.t;
  total : float;  (** [node_cost +. slow_weight *. slow_footprint]. *)
}

val reservation :
  Problem.t ->
  Units.Node_id.t ->
  budget:Units.Size.t ->
  (Units.Offset.t * (Units.Buffer_id.t * Units.Offset.t) list) option
(** The scratch bottom and the temporaries' offsets for that budget; [None] when
    they do not fit fast memory. *)

val resident : Problem.t -> t -> Units.Buffer_id.t -> bool
(** Mandatory, or placed in fast memory. *)

module Memory : sig
  (* @alphabetical *)
  type t = Fast | Slow

  val pp : Format.formatter -> t -> unit
end

module Above : sig
  type t = { buffer : Units.Buffer_id.t; step : Units.Step.t }
end

module Overlap : sig
  type t = {
    memory : Memory.t;
    first : Units.Buffer_id.t;
    second : Units.Buffer_id.t;
  }
end

module Over_capacity : sig
  type t = { footprint : Units.Size.t; capacity : Units.Size.t }
end

module Error : sig
  (* @alphabetical *)
  type t =
    | Above_reservation of Above.t
    | Budget_not_candidate of Units.Node_id.t
    | Cost_mismatch of Units.Node_id.t
    | Duplicate_placement of Units.Buffer_id.t
    | Footprint_mismatch
    | Infinite_cost of Units.Node_id.t
    | Mandatory_in_slow of Units.Buffer_id.t
    | Misaligned of Units.Buffer_id.t
    | Node_cost_mismatch
    | Order of Order.Error.t
    | Overlap of Overlap.t
    | Problem of Problem.Error.t
    | Reservation_mismatch of Units.Node_id.t
    | Shape_mismatch of Units.Buffer_id.t
    | Slow_over_capacity of Over_capacity.t
    | Step_mismatch of Units.Step.t
    | Temporary_placed of Units.Buffer_id.t
    | Total_mismatch
    | Unplaced of Units.Buffer_id.t

  val pp : Format.formatter -> t -> unit
end

(** A plan {!check} accepted. Abstract: only [check] makes one. *)
module Witness : sig
  type plan := t
  type t

  val plan : t -> plan
end

val check : Problem.t -> t -> (Witness.t, Error.t) Err.t
(** Re-derives every invariant from the problem and the plan alone: a
    topological order; one step per node with a candidate budget and the
    reservation that budget defines; every non-temporary buffer placed exactly
    once, no temporary placed, no mandatory buffer in slow memory; each
    rectangle with its buffer's lifetime and size at an aligned offset; every
    fast rectangle below the reservation at each of its steps; no conflict in
    either memory; the slow capacity respected; and every reported number equal
    to its recomputation, finite. The first violation found is reported. *)
