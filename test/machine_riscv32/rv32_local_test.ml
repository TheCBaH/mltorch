(* A scratch object's consecutive cells as vectors on Zve32f: a binary32 cell
   is the low four bytes of an eight-byte slot, so the planned program's
   vector local accesses lower to accesses whose lanes are eight bytes apart
   (selected as vlse32.v/vsse32.v), every stage against the structured run. *)

open Ssa_ir
module B = Ssa_builder
module Fx = Ssa_ir_test.Ssa_fixtures
module H = Rv32_harness
module Src = Machine_source_test.Mir_source

let width = 37

(* e[w] = x[w] * x[w] - 0.5, then y[w] = e[w] / 3 + e[w] *)
let program () =
  let n = Int64.of_int width in
  Fx.build
    ~buffers:
      [
        Fx.buffer 0 ~h:1L ~w:n Ssa_format.F32 Ssa_buffer.Input;
        Fx.buffer 1 ~h:1L ~w:n Ssa_format.F32 Ssa_buffer.Output;
      ]
    (fun bld ->
      let zero = B.index bld 0L in
      let l = B.local_alloc bld ~slots:n in
      let loop body =
        let B.Nil =
          B.for_ bld ~lo:zero ~hi:(B.index bld n) ~init:B.Nil
            (fun bld w B.Nil ->
              body bld w;
              B.Nil)
        in
        ()
      in
      loop (fun bld w ->
          let x =
            B.load_f64 bld (Fx.buf 0) ~decode:Ssa_op.Decode.F32_to_f64
              (Fx.at bld ~h:zero ~w)
          in
          B.local_write bld l w
            (B.f64_binary bld Expr.Value.Sub
               (B.f64_binary bld Expr.Value.Mul x x)
               (B.f64 bld 0.5)));
      loop (fun bld w ->
          let e = B.local_read bld l w in
          B.store_f64 bld (Fx.buf 1) ~encode:Ssa_op.Encode.F32_round
            (Fx.at bld ~h:zero ~w)
            (B.f64_binary bld Expr.Value.Add
               (B.f64_binary bld Expr.Value.Div e (B.f64 bld 3.))
               e)))

let input =
  Array.init width (fun i -> (float_of_int (i * 7 mod 11) -. 5.) /. 4.)

let%expect_test "vector scratch cells, every stage" =
  let target = Ssa_target.zve32f128 in
  let resolved =
    Ssa_plan.resolve ~target ~alias:Ssa_effects.Distinct_buffers
      ~numerics:Ssa_numerics.Fp32_ordered (program ())
  in
  let planning = Machine_lower.Mir_lower.summary ~target resolved in
  let p = resolved.Ssa_plan.program in
  let inputs = [ (0, Fx.floats (Array.copy input)) ] in
  (match Src.case_of_program p ~inputs ~planning () with
  | Error e -> print_endline e
  | Ok c ->
      (* the vector accesses of the scratch object, eight bytes a lane *)
      let text =
        Fmt.str "%a"
          (Machine_ir.Mir_pp.generic ?origins:None)
          (Machine_ir.Mir_verify.Generic.program
             c.Src.Case.lowered.Machine_lower.Mir_lower.program)
      in
      List.iter
        (fun line ->
          let line = String.trim line in
          let has s =
            let n = String.length s in
            let rec go i =
              i + n <= String.length line
              && (String.sub line i n = s || go (i + 1))
            in
            go 0
          in
          if has "stride 8 " then
            print_endline
              (String.sub line
                 (String.index line '=' + 2)
                 (String.length line - String.index line '=' - 2)))
        (String.split_on_char '\n' text));
  List.iter
    (fun stage -> Fmt.pr "%s@." (H.program ~stage ~planning p ~inputs))
    [ H.Selected; H.Allocated; H.Realized ];
  [%expect
    {|
    vstore.f32 x16 [%23], %19 stride 8 align 4, !17
    vstore.f32 x16 [%47], %43 stride 8 align 4, !41
    vload.f32 x16 [%63] stride 8 align 4, !59
    vload.f32 x16 [%86] stride 8 align 4, !82
    ok
    ok
    ok |}]
