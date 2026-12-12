(* The bfloat16 instruction forms a lowering may emit natively: a route passes
   the set its executor is approved for, and every form outside it keeps the
   expanded integer sequence. Machine IR's own vocabulary, so it names no
   simulator; a route maps its executor's approvals onto it. *)

module Form = Mir_bf16_form

(* The two conversions' semantics, on bits (a binary32 lane's low 32, a
   cell's low 16), which every interpreter shares.

   A bfloat16 cell's binary32 lane: its sixteen bits the high half, so a NaN
   keeps its bits. *)
let f32_of_bf16 cell = Int64.shift_left (Int64.logand cell 0xFFFFL) 16

(* The same, a NaN cell the canonical binary32 NaN [0x7FC00000], as RVV's
   [vfwcvtbf16] gives it. *)
let f32_of_bf16_canonical cell =
  let c = Int64.logand cell 0xFFFFL in
  if Int64.logand c 0x7F80L = 0x7F80L && Int64.logand c 0x007FL <> 0L then
    0x7FC0_0000L
  else f32_of_bf16 c

(* A binary32 lane's bfloat16 cell: to nearest, ties to even, on the high half
   of its bits; a NaN the canonical [0x7FC0]. No finite or infinite lane
   carries out of 32 bits, since every lane at or past [0xFF800001] is a NaN. *)
let bf16_of_f32 bits =
  let bits = Int64.logand bits 0xFFFF_FFFFL in
  if
    Int64.equal (Int64.logand bits 0x7F80_0000L) 0x7F80_0000L
    && not (Int64.equal (Int64.logand bits 0x7F_FFFFL) 0L)
  then 0x7FC0L
  else
    let lsb = Int64.logand (Int64.shift_right_logical bits 16) 1L in
    Int64.logand
      (Int64.shift_right_logical (Int64.add bits (Int64.add 0x7FFFL lsb)) 16)
      0xFFFFL

(* A set of forms, kept sorted and without repeats. *)
module Forms = struct
  type t = Form.t list

  let empty = []
  let of_list l = List.sort_uniq Stdlib.compare l
  let mem f t = List.mem f t
  let union a b = of_list (a @ b)
  let pp = Fmt.(brackets (list ~sep:comma Form.pp))

  (* The narrowing a store may use natively, if any: the plain form when it
     is approved, else the one needing the NaN fixup. *)
  let narrowing t =
    if mem Form.Narrow_v t then Some Form.Narrow_v
    else if mem Form.Narrow_v_nan_fixup t then Some Form.Narrow_v_nan_fixup
    else None

  (* The widening a load may use natively, if any: the plain form when it is
     approved, else the one that makes a NaN the canonical NaN. *)
  let widening t =
    if mem Form.Widen_v t then Some Form.Widen_v
    else if mem Form.Widen_v_nan_canonical t then
      Some Form.Widen_v_nan_canonical
    else None

  (* The forms a program's policy permits: without [canonical_nan], none
     that loses a NaN's bits. *)
  let permitted ~canonical_nan t =
    if canonical_nan then t
    else List.filter (fun f -> f <> Form.Widen_v_nan_canonical) t
end
