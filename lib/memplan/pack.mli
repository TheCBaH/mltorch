(** Best-fit placement of buffers in one memory. A placed buffer is a rectangle
    in the (step x address) plane; two whose lifetimes share a step must not
    share an address. *)

module Rect : sig
  type t = {
    buffer : Units.Buffer_id.t;
    life : Order.Life.t;
    offset : Units.Offset.t;
    size : Units.Size.t;
  }

  val end_ : t -> Units.Offset.t

  val conflict : t -> t -> bool
  (** Live at a common step and sharing an address. A zero-size rectangle
      conflicts with nothing. *)
end

module Item : sig
  type t = {
    buffer : Units.Buffer_id.t;
    life : Order.Life.t;
    size : Units.Size.t;
    limit : Units.Offset.t option;
        (** The address the buffer must end at or below; [None]: unbounded. *)
  }
end

val find_offset :
  alignment:Units.Alignment.t -> Rect.t list -> Item.t -> Units.Offset.t option
(** The bottom of the smallest gap the item fits in among the placed rectangles
    live with it, the lowest on a tie; the open space above them counts as the
    largest gap. Each gap's start is aligned up first. *)

val pack :
  alignment:Units.Alignment.t ->
  Rect.t list ->
  Item.t list ->
  Rect.t list * Units.Buffer_id.t list
(** {!find_offset} folded over the items in the order given (the caller's
    heuristic), returning the extended placement and the items that did not fit,
    in order. *)

val footprint : Rect.t list -> Units.Size.t
(** The highest end. *)

val pack_slow : alignment:Units.Alignment.t -> Item.t list -> Rect.t list
(** Unbounded dynamic storage allocation: {!pack} in three orders (largest size,
    longest life, largest size x life first; buffer id on ties), keeping the
    smallest footprint, the earlier order on a tie. Limits are ignored. *)
