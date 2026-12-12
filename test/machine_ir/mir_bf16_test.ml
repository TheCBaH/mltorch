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
  show "load" (Mir_op.Load_bf16 (Mir_op.Widen_nan.Kept, acc 16));
  show "load, canonical NaN"
    (Mir_op.Load_bf16 (Mir_op.Widen_nan.Canonical, acc 16));
  show "store" (Mir_op.Store_bf16 (acc 16, f32x16));
  show "store, other lane count" (Mir_op.Store_bf16 (acc 8, f32x16));
  show "store, int32 lanes"
    (Mir_op.Store_bf16
       ( acc 16,
         value 2 (Mir_type.Vec (Mir_type.Elem.Int Mir_width.W32, lanes 16)) ));
  show "load, 32-bit cells"
    (Mir_op.Load_bf16
       ( Mir_op.Widen_nan.Kept,
         { (acc ~elem:Mir_type.Elem.F32 16) with stride = 4L; align = 4L } ));
  show "store, 8-bit cells"
    (Mir_op.Store_bf16
       ( { (acc ~elem:(Mir_type.Elem.Int Mir_width.W8) 16) with align = 1L },
         f32x16 ));
  [%expect
    {|
    load: vec<x16,f32>
    load, canonical NaN: vec<x16,f32>
    store:
    store, other lane count: operand 1 has type vec<x16,f32>
    store, int32 lanes: operand 1 has type vec<x16,i32>
    load, 32-bit cells: bad immediate: bf16_cell
    store, 8-bit cells: bad immediate: bf16_cell |}]

(* The two widenings agree on every cell but a NaN, which the canonical one
   makes [0x7FC00000] whatever its sign, kind or payload. *)
let%expect_test "a canonical widening changes NaN cells only" =
  List.iter
    (fun cell ->
      Fmt.pr "%04Lx: kept %08Lx, canonical %08Lx@." cell
        (Mir_bf16.f32_of_bf16 cell)
        (Mir_bf16.f32_of_bf16_canonical cell))
    [
      0x0000L;
      0x8000L;
      0x0001L;
      0x3F80L;
      0x7F7FL;
      0x7F80L;
      0xFF80L;
      0x7F81L;
      0x7FC0L;
      0x7FC1L;
      0xFFC0L;
      0xFFFFL;
    ];
  [%expect
    {|
    0000: kept 00000000, canonical 00000000
    8000: kept 80000000, canonical 80000000
    0001: kept 00010000, canonical 00010000
    3f80: kept 3f800000, canonical 3f800000
    7f7f: kept 7f7f0000, canonical 7f7f0000
    7f80: kept 7f800000, canonical 7f800000
    ff80: kept ff800000, canonical ff800000
    7f81: kept 7f810000, canonical 7fc00000
    7fc0: kept 7fc00000, canonical 7fc00000
    7fc1: kept 7fc10000, canonical 7fc00000
    ffc0: kept ffc00000, canonical 7fc00000
    ffff: kept ffff0000, canonical 7fc00000 |}]
