(** The quantities a plan is made of: byte sizes, byte offsets, an alignment,
    and the integers that name nodes, buffers and steps.

    Sizes and offsets are [int64]-backed: js_of_ocaml's [int] is 32 bits.
    {!Problem.validate} bounds the sum of every size a problem holds well below
    [Int64.max_int], so the unchecked arithmetic here cannot wrap on a validated
    problem. *)

(** A non-zero power of two, in bytes. *)
module Alignment : sig
  type t = private int64

  val of_int64 : int64 -> t option
  (** [None] unless a positive power of two. *)

  val pp : Format.formatter -> t -> unit
end

(** A number of bytes, never negative. *)
module Size : sig
  type t = private int64

  val zero : t

  val of_int64 : int64 -> t
  (** Raises [Invalid_argument] on a negative count. *)

  val to_int64 : t -> int64
  val to_float : t -> float
  val add : t -> t -> t

  val sub : t -> t -> t
  (** Raises [Invalid_argument] when the result would be negative. *)

  val align_up : alignment:Alignment.t -> t -> t
  val is_aligned : alignment:Alignment.t -> t -> bool
  val equal : t -> t -> bool
  val compare : t -> t -> int
  val max : t -> t -> t
  val pp : Format.formatter -> t -> unit
end

(** A byte address, relative to the base of its memory. *)
module Offset : sig
  type t = private int64

  val zero : t

  val of_int64 : int64 -> t
  (** Raises [Invalid_argument] on a negative address. *)

  val to_int64 : t -> int64

  val of_size : Size.t -> t
  (** The address just past a region of that size starting at zero. *)

  val to_size : t -> Size.t
  (** The bytes below the address. *)

  val add : t -> Size.t -> t

  val sub : t -> Size.t -> t
  (** Raises [Invalid_argument] when the result would be negative. *)

  val align_up : alignment:Alignment.t -> t -> t
  val is_aligned : alignment:Alignment.t -> t -> bool
  val equal : t -> t -> bool
  val compare : t -> t -> int
  val min : t -> t -> t
  val max : t -> t -> t
  val pp : Format.formatter -> t -> unit
end

(** Ids are positions in the problem's lists (nodes, buffers) or in an order
    (steps). One module type, three fresh types, so a step cannot be passed for
    a node. *)
module type ID = sig
  type t = private int

  val of_int : int -> t
  (** The domain's own constructor. Raises [Invalid_argument] below zero. *)

  val to_int : t -> int
  val equal : t -> t -> bool
  val compare : t -> t -> int

  val pp : Format.formatter -> t -> unit
  (** A one-letter prefix and the number: [n3], [b3], [s3]. *)
end

module Buffer_id : ID
module Node_id : ID
module Step : ID
