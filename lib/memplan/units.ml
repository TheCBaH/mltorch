module Alignment = struct
  type t = int64

  let of_int64 a =
    if Int64.compare a 0L > 0 && Int64.equal (Int64.logand a (Int64.pred a)) 0L
    then Some a
    else None

  let pp ppf a = Fmt.pf ppf "%Ld" a
end

(* Shared by [Size] and [Offset]: both are non-negative byte counts. *)
let align_up ~alignment n =
  let mask = Int64.pred alignment in
  Int64.logand (Int64.add n mask) (Int64.lognot mask)

let is_aligned ~alignment n =
  Int64.equal (Int64.logand n (Int64.pred alignment)) 0L

let non_negative what n =
  if Int64.compare n 0L < 0 then invalid_arg (what ^ ": negative") else n

module Size = struct
  type t = int64

  let zero = 0L
  let of_int64 = non_negative "Size.of_int64"
  let to_int64 n = n
  let to_float = Int64.to_float
  let add = Int64.add
  let sub a b = non_negative "Size.sub" (Int64.sub a b)
  let align_up = align_up
  let is_aligned = is_aligned
  let equal = Int64.equal
  let compare = Int64.compare
  let max a b = if Int64.compare a b >= 0 then a else b
  let pp ppf n = Fmt.pf ppf "%Ld" n
end

module Offset = struct
  type t = int64

  let zero = 0L
  let of_int64 = non_negative "Offset.of_int64"
  let to_int64 n = n
  let of_size n = n
  let to_size n = n
  let add = Int64.add
  let sub a b = non_negative "Offset.sub" (Int64.sub a b)
  let align_up = align_up
  let is_aligned = is_aligned
  let equal = Int64.equal
  let compare = Int64.compare
  let min a b = if Int64.compare a b <= 0 then a else b
  let max a b = if Int64.compare a b >= 0 then a else b
  let pp ppf n = Fmt.pf ppf "%Ld" n
end

module type ID = sig
  type t = private int

  val of_int : int -> t
  val to_int : t -> int
  val equal : t -> t -> bool
  val compare : t -> t -> int
  val pp : Format.formatter -> t -> unit
end

module Make_id (P : sig
  val prefix : string
end) : ID = struct
  type t = int

  let of_int i = if i < 0 then invalid_arg (P.prefix ^ ": negative id") else i
  let to_int i = i
  let equal = Int.equal
  let compare = Int.compare
  let pp ppf i = Fmt.pf ppf "%s%d" P.prefix i
end

module Buffer_id = Make_id (struct
  let prefix = "b"
end)

module Node_id = Make_id (struct
  let prefix = "n"
end)

module Step = Make_id (struct
  let prefix = "s"
end)
