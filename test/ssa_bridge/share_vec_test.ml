(* Sharing vector loads: a repeat with the same lanes, steps and coordinate is
   the earlier load's value; a different width or stride reads other cells,
   and a store that may write the buffer separates two loads of it. *)

open Ssa_ir
open Ssa_ir_test.Ssa_fixtures
module B = Ssa_builder

let alias = Ssa_effects.Distinct_buffers
let row_buffer id n format role = buffer id ~h:1L ~w:n format role

let coord bld (w : Ssa_type.index B.value) =
  let z = (B.index bld 0L :> Ssa_value.t) in
  Expr.Coord.make ~n:z ~t:z ~d:z ~h:z ~w:(w :> Ssa_value.t) ~c:z

let steps w = Expr.Coord.make ~n:0L ~t:0L ~d:0L ~h:0L ~w ~c:0L

let vec_loads (p : Ssa_program.t) =
  List.length
    (List.filter
       (function
         | Ssa_stmt.Instr { Ssa_instr.op = Ssa_op.Vec_load _; _ } -> true
         | _ -> false)
       p.Ssa_program.entry.Ssa_region.body)

let program f =
  build
    ~buffers:
      [
        row_buffer 0 64L Ssa_format.F32 Ssa_buffer.Input;
        row_buffer 1 64L Ssa_format.F32 Ssa_buffer.Output;
      ]
    f

let load bld id ~lanes ~stride at =
  B.vec_load bld (buf id) ~decode:Ssa_op.Decode.F32_exact
    ~lanes:(Ssa_type.Lanes.of_int lanes)
    ~steps:(steps stride) (coord bld at)

let store bld at v =
  B.vec_store bld (buf 1) ~encode:Ssa_op.Encode.F32_exact
    ~lanes:(Ssa_type.Lanes.of_int 16) ~steps:(steps 1L) (coord bld at) v

let add bld a b = B.lanewise bld (Ssa_op.Float_binary (Expr.Value.Add, a, b))

let shared name p =
  (* as in the pipeline: equal index constants merged first, so equal
     coordinates are the same values *)
  let q, _ =
    Ssa_opt.run ~alias ~passes:[ Ssa_opt.simplify; Ssa_opt.share ~alias ] p
  in
  (* the output buffer after the run: the interpreter writes into it *)
  let run p =
    let out = Array.make 64 0. in
    let memory =
      memory [ (0, floats (Array.init 64 float_of_int)); (1, floats out) ]
    in
    Ssa_ir_test.Ssa_fixtures.run p ~memory;
    out
  in
  Fmt.pr "%s: vector loads %d -> %d; same result: %b@." name (vec_loads p)
    (vec_loads q)
    (run p = run q)

let%expect_test
    "a repeated vector load is shared, another width or stride is not" =
  shared "repeat"
    (program (fun bld ->
         let at = B.index bld 0L in
         let a = load bld 0 ~lanes:16 ~stride:1L at in
         let b = load bld 0 ~lanes:16 ~stride:1L at in
         store bld at (add bld a b)));
  shared "other stride"
    (program (fun bld ->
         let at = B.index bld 0L in
         let a = load bld 0 ~lanes:16 ~stride:1L at in
         let b = load bld 0 ~lanes:16 ~stride:2L at in
         store bld at (add bld a b)));
  shared "other width"
    (program (fun bld ->
         let at = B.index bld 0L in
         let a = load bld 0 ~lanes:16 ~stride:1L at in
         let b = load bld 0 ~lanes:8 ~stride:1L at in
         store bld at a;
         B.vec_store bld (buf 1) ~encode:Ssa_op.Encode.F32_exact
           ~lanes:(Ssa_type.Lanes.of_int 8) ~steps:(steps 1L)
           (coord bld (B.index bld 16L))
           b));
  shared "store between"
    (program (fun bld ->
         let at = B.index bld 0L in
         let a = load bld 1 ~lanes:16 ~stride:1L at in
         store bld at (add bld a a);
         let b = load bld 1 ~lanes:16 ~stride:1L at in
         store bld (B.index bld 16L) b));
  [%expect
    {|
    repeat: vector loads 2 -> 1; same result: true
    other stride: vector loads 2 -> 2; same result: true
    other width: vector loads 2 -> 2; same result: true
    store between: vector loads 2 -> 2; same result: true |}]
