(* The bfloat16 instruction forms a lowering may emit natively: a route passes
   the set its executor is approved for, and every form outside it keeps the
   expanded integer sequence. Machine IR's own vocabulary, so it names no
   simulator; a route maps its executor's approvals onto it. *)

module Form = Mir_bf16_form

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
end
