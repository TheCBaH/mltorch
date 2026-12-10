(* The bfloat16 memory operations' typing: 16-bit cells, binary32 lanes of the
   access's count, and the printed form. *)

open Machine_ir

let value k ty = { Mir_value.id = Mir_id.Value.of_int k; ty }
let ptr = value 0 Mir_type.Ptr
let lanes n = Mir_type.Lanes.of_int n

let acc ?(elem = Mir_type.Elem.Int Mir_width.W16) n =
  { Mir_op.Vaccess.elem; lanes = lanes n; addr = ptr; stride = 2L; align = 2L }

let show label op =
  Fmt.pr "%s: %s@." label
    (match
       Mir_typing.check ~signature:(fun _ -> None) ~view:(fun _ -> true) op
     with
    | Ok tys -> Fmt.str "%a" Fmt.(list ~sep:comma Mir_type.pp) tys
    | Error e -> Fmt.str "%a" Mir_typing.Error.pp e)

let%expect_test "bfloat16 loads and stores type as binary32 lanes" =
  let f32x16 = value 1 (Mir_type.Vec (Mir_type.Elem.F32, lanes 16)) in
  show "load" (Mir_op.Load_bf16 (acc 16));
  show "store" (Mir_op.Store_bf16 (acc 16, f32x16));
  show "store, other lane count" (Mir_op.Store_bf16 (acc 8, f32x16));
  show "store, int32 lanes"
    (Mir_op.Store_bf16
       ( acc 16,
         value 2 (Mir_type.Vec (Mir_type.Elem.Int Mir_width.W32, lanes 16)) ));
  show "load, 32-bit cells"
    (Mir_op.Load_bf16
       { (acc ~elem:Mir_type.Elem.F32 16) with stride = 4L; align = 4L });
  show "store, 8-bit cells"
    (Mir_op.Store_bf16
       ( { (acc ~elem:(Mir_type.Elem.Int Mir_width.W8) 16) with align = 1L },
         f32x16 ));
  [%expect
    {|
    load: vec<x16,f32>
    store:
    store, other lane count: operand 1 has type vec<x16,f32>
    store, int32 lanes: operand 1 has type vec<x16,i32>
    load, 32-bit cells: bad immediate: bf16_cell
    store, 8-bit cells: bad immediate: bf16_cell |}]
