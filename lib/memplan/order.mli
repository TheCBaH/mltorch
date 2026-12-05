(** A topological order of a problem's nodes: one node per step, every producer
    before each of its consumers. Lifetimes are ranges of its steps. *)

type t

module Edge : sig
  type t = { producer : Units.Node_id.t; consumer : Units.Node_id.t }
end

module Error : sig
  (* @alphabetical *)
  type t =
    | Dependency_violated of Edge.t
    | Duplicate_node of Units.Node_id.t
    | Missing_node of Units.Node_id.t
    | Unknown_node of Units.Node_id.t

  val pp : Format.formatter -> t -> unit
end

val of_list : Problem.t -> Units.Node_id.t list -> (t, Error.t) Err.t
val kahn : Problem.t -> t
val nodes : t -> Units.Node_id.t list

val length : t -> int
(** A tally: the number of steps. *)

val steps : t -> Units.Step.t list
val step : t -> Units.Node_id.t -> Units.Step.t
val node_at : t -> Units.Step.t -> Units.Node_id.t

(** An inclusive range of steps. *)
module Life : sig
  type t = { first : Units.Step.t; last : Units.Step.t }

  val equal : t -> t -> bool
  val overlaps : t -> t -> bool
  val mem : Units.Step.t -> t -> bool
  val steps : t -> Units.Step.t list
  val pp : Format.formatter -> t -> unit
end

val life : Problem.t -> t -> Units.Buffer_id.t -> Life.t
(** From the producer's step to the last consumer's; to the last step for a
    graph output; the producer's step alone with no consumer. *)
