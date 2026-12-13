(* Sharing scratch cells: a read of a cell an earlier write or read named is
   the value written or read, until any scratch write; an object left with no
   reads loses its writes (each to a constant cell inside it) and its
   allocation. Each case runs the original and the shared program on the same
   input and compares outputs or failure. *)

open Ssa_ir
open Ssa_ir_test.Ssa_fixtures
module B = Ssa_builder

let alias = Ssa_effects.Distinct_buffers
let idx bld n = B.index bld (Int64.of_int n)

let load_at bld id i =
  B.load_f64 bld (buf id) ~decode:Ssa_op.Decode.F32_to_f64
    (at bld ~h:(idx bld 0) ~w:i)

let store_at bld id i x =
  B.store_f64 bld (buf id) ~encode:Ssa_op.Encode.F32_round
    (at bld ~h:(idx bld 0) ~w:i)
    x

let program f =
  build
    ~buffers:
      [
        buffer 0 ~h:1L ~w:4L Ssa_format.F32 Ssa_buffer.Input;
        buffer 1 ~h:1L ~w:4L Ssa_format.F32 Ssa_buffer.Output;
      ]
    f

let rec count pred (r : Ssa_region.t) =
  List.fold_left
    (fun n s ->
      match s with
      | Ssa_stmt.Instr i -> if pred i.Ssa_instr.op then n + 1 else n
      | Ssa_stmt.For { body; _ } | Ssa_stmt.Ordered_sum { body; _ } ->
          n + count pred body
      | Ssa_stmt.If { then_; else_; _ } ->
          n + count pred then_ + count pred else_)
    0 r.Ssa_region.body

let reads = function Ssa_op.Local_read _ -> true | _ -> false
let writes = function Ssa_op.Local_write _ -> true | _ -> false
let allocs = function Ssa_op.Local_alloc _ -> true | _ -> false

let case name p =
  let q, _ =
    Ssa_opt.run ~alias ~passes:[ Ssa_opt.share ~alias; Ssa_opt.simplify ] p
  in
  let run p =
    let out = Array.make 4 0. in
    let memory = memory [ (0, floats [| 5.; 2.; 3.; 4. |]); (1, floats out) ] in
    let r =
      match Err.payload (Ssa_interp.run p ~memory) with
      | Ok _ -> "ok"
      | Error e -> Fmt.str "%a" Ssa_interp.pp_error e
      | exception Invalid_argument defect -> defect
    in
    (r, Array.to_list out)
  in
  let r, out = run q in
  let n pred p = count pred p.Ssa_program.entry in
  Fmt.pr
    "%s: reads %d -> %d, writes %d -> %d, objects %d -> %d; %s [%s]; same: %b@."
    name (n reads p) (n reads q) (n writes p) (n writes q) (n allocs p)
    (n allocs q) r
    (String.concat "; " (List.map (Fmt.str "%g") out))
    (run p = run q)

let loop2 bld f =
  let B.Nil =
    B.for_ bld ~lo:(idx bld 0) ~hi:(idx bld 2) ~init:B.Nil (fun bld i B.Nil ->
        f bld i;
        B.Nil)
  in
  ()

let%expect_test "a scratch cell read after a write is the value written" =
  case "write, read"
    (program (fun bld ->
         let l = B.local_alloc bld ~slots:2L in
         B.local_write bld l (idx bld 0) (load_at bld 0 (idx bld 0));
         store_at bld 1 (idx bld 0) (B.local_read bld l (idx bld 0))));
  case "write, read twice"
    (program (fun bld ->
         let l = B.local_alloc bld ~slots:2L in
         B.local_write bld l (idx bld 1) (load_at bld 0 (idx bld 1));
         let a = B.local_read bld l (idx bld 1) in
         let b = B.local_read bld l (idx bld 1) in
         store_at bld 1 (idx bld 0) (B.f64_binary bld Expr.Value.Add a b)));
  case "the later of two writes"
    (program (fun bld ->
         let l = B.local_alloc bld ~slots:2L in
         B.local_write bld l (idx bld 0) (load_at bld 0 (idx bld 0));
         B.local_write bld l (idx bld 0) (load_at bld 0 (idx bld 1));
         store_at bld 1 (idx bld 0) (B.local_read bld l (idx bld 0))));
  (* any scratch write separates: another index value may name the same cell
     (here the first input, 5); the object is read, so its writes stay *)
  case "a write through another index value between"
    (program (fun bld ->
         let l = B.local_alloc bld ~slots:8L in
         let k =
           B.index_of_i64 bld (B.float_to_i64 bld (load_at bld 0 (idx bld 0)))
         in
         B.local_write bld l (idx bld 5) (load_at bld 0 (idx bld 1));
         B.local_write bld l k (load_at bld 0 (idx bld 2));
         store_at bld 1 (idx bld 0) (B.local_read bld l (idx bld 5))));
  case "a loop writing the object between"
    (program (fun bld ->
         let l = B.local_alloc bld ~slots:2L in
         B.local_write bld l (idx bld 0) (load_at bld 0 (idx bld 0));
         loop2 bld (fun bld i ->
             B.local_write bld l (idx bld 0) (load_at bld 0 i));
         store_at bld 1 (idx bld 0) (B.local_read bld l (idx bld 0))));
  (* a read nothing covers stays, and so does its defect *)
  case "a read of an unset cell"
    (program (fun bld ->
         let l = B.local_alloc bld ~slots:2L in
         store_at bld 1 (idx bld 0) (B.local_read bld l (idx bld 0))));
  (* unread objects whose writes are not proved inside them stay *)
  case "an unread object written at a varying index"
    (program (fun bld ->
         let l = B.local_alloc bld ~slots:2L in
         loop2 bld (fun bld i -> B.local_write bld l i (load_at bld 0 i))));
  case "an unread object written outside"
    (program (fun bld ->
         let l = B.local_alloc bld ~slots:1L in
         B.local_write bld l (idx bld 1) (load_at bld 0 (idx bld 0))));
  [%expect
    {|
    write, read: reads 1 -> 0, writes 1 -> 0, objects 1 -> 0; ok [5; 0; 0; 0]; same: true
    write, read twice: reads 2 -> 0, writes 1 -> 0, objects 1 -> 0; ok [4; 0; 0; 0]; same: true
    the later of two writes: reads 1 -> 0, writes 2 -> 0, objects 1 -> 0; ok [2; 0; 0; 0]; same: true
    a write through another index value between: reads 1 -> 1, writes 2 -> 2, objects 1 -> 1; ok [3; 0; 0; 0]; same: true
    a loop writing the object between: reads 1 -> 1, writes 2 -> 2, objects 1 -> 1; ok [2; 0; 0; 0]; same: true
    a read of an unset cell: reads 1 -> 1, writes 0 -> 0, objects 1 -> 1; Ssa_interp: a read of a local cell that was never written [0; 0; 0; 0]; same: true
    an unread object written at a varying index: reads 0 -> 0, writes 1 -> 1, objects 1 -> 1; ok [0; 0; 0; 0]; same: true
    an unread object written outside: reads 0 -> 0, writes 1 -> 1, objects 1 -> 1; Ssa_interp: a local write outside its object [0; 0; 0; 0]; same: true |}]
