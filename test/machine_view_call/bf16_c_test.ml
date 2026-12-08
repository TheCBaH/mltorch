(* View calls whose C is bfloat16, lowered to helper calls and run on the
   generic Machine IR interpreter, against the SSA interpreter: one C base per
   row with sentinel halfwords between the rows, and one base, not zero, with
   C's rows padded (three columns, a row stride of eight). Every sentinel
   survives on both. *)

open Ssa_ir
open Machine_ir
open Machine_interp
module Src = Machine_source_test.Mir_source
module F = Ssa_ir_test.Ssa_fixtures
module B = Ssa_builder
module C = Contraction
module Mir_layout_map = Machine_lower.Mir_layout_map

let i64 = Int64.of_int
let sentinel = 0xDEAD

let desc ~m ~k ~n ~c_row =
  Result.get_ok
    (Err.payload
       (Result.bind
          (C.make ~epilogue:C.Epilogue.Identity ~batch:1L ~m:(i64 m) ~n:(i64 n)
             ~k:(i64 k)
             ~a:{ C.Operand.batch = 0L; outer = i64 k; k = 1L }
             ~b:{ C.Operand.batch = 0L; outer = 1L; k = i64 n }
             ~c:{ C.Output.batch = 0L; row = i64 c_row; col = 1L }
             ~format:C.Element.F32 ~seed:C.Seed.Zero
             ~numerics:C.Numerics.Ordered)
          (C.rebuild ~c_format:C.C_format.Bf16)))

let value e =
  F32_math.round32 (float_of_int ((((e * 37) + 11) mod 23) - 11) /. 7.)

(* C's bytes after the SSA interpreter and after the lowered program *)
let run ~cells ~a ~b calls =
  let buffers =
    [
      F.buffer 0 ~h:1L ~w:(i64 (Array.length a)) Ssa_format.F32 Ssa_buffer.Input;
      F.buffer 1 ~h:1L ~w:(i64 (Array.length b)) Ssa_format.F32 Ssa_buffer.Input;
      F.buffer 2 ~h:1L ~w:(i64 cells) Ssa_format.Bf16 Ssa_buffer.Output;
    ]
  in
  let p = F.build ~buffers calls in
  let c = Array.make cells sentinel in
  F.run p
    ~memory:
      (F.memory [ (0, F.floats a); (1, F.floats b); (2, Ssa_memory.Ints c) ]);
  let planning =
    Mir_planning.make
      ~subject:(Machine_lower.Mir_lower.subject p)
      ~policy:"reference_f64" ~schedule:"scalar"
      ~precision:Mir_planning.Precision.F32 ~lanes:(Mir_type.Lanes.of_int 1)
      ~fma:Mir_planning.Fma.Forbidden ~capabilities:[]
  in
  let lowered =
    match
      Err.payload (Machine_lower.Mir_lower.program ~planning:(Some planning) p)
    with
    | Ok l -> l
    | Error e -> Fmt.failwith "%a" Machine_lower.Mir_lower.Refusal.pp e
  in
  let program = lowered.Machine_lower.Mir_lower.program in
  let entry id =
    List.find
      (fun (e : Mir_layout_map.Entry.t) ->
        Ssa_id.Buffer.to_int e.Mir_layout_map.Entry.buffer.Ssa_buffer.id = id)
      lowered.Machine_lower.Mir_lower.layout
  in
  let bound region =
    List.find_map
      (fun (id, cells) ->
        let e = entry id in
        if Mir_id.Region.equal e.Mir_layout_map.Entry.region region then
          Some (Src.pack_cells e.Mir_layout_map.Entry.buffer cells)
        else None)
      [
        (0, F.floats a);
        (1, F.floats b);
        (2, Ssa_memory.Ints (Array.make cells sentinel));
      ]
  in
  let memory = Mir_memory.create () in
  let binding =
    Result.get_ok
      (Mir_interp.instantiate
         (Mir_verify.Generic.program program)
         memory ~bound)
  in
  let models =
    Mir_contract_model.models
      (Mir_verify.Generic.program program).Mir_program.helpers
  in
  let r = Mir_interp.run ~models program memory binding ~args:[] in
  (match r.Mir_interp.outcome with
  | Mir_interp.Outcome.Success _ -> ()
  | o -> Fmt.failwith "%a" Mir_interp.Outcome.pp o);
  let key =
    Option.get
      (Mir_interp.Binding.instance binding (entry 2).Mir_layout_map.Entry.region)
  in
  let bytes =
    Mir_memory.read_bytes memory key ~offset:0L
      ~n:
        (Err.or_raise ~pp_error:Core.Storage_units.pp_error
           (Core.Storage_units.Byte_size.of_int64 (i64 (2 * cells))))
  in
  let byte j = Option.value bytes.(j) ~default:0 in
  ( Array.to_list c,
    List.init cells (fun e -> byte (2 * e) lor (byte ((2 * e) + 1) lsl 8)) )

let show name (ssa, mir) =
  Fmt.pr "%s: %s@.  %s@." name
    (if ssa = mir then "lowered equals the interpreter" else "DIFFERS")
    (String.concat " " (List.map (Printf.sprintf "%04x") ssa));
  if ssa <> mir then
    Fmt.pr "  lowered %s@."
      (String.concat " " (List.map (Printf.sprintf "%04x") mir))

let%expect_test "bfloat16 C view calls, lowered" =
  let a = Array.init 8 value and b = Array.init 6 value in
  (* two calls of two rows, C's rows at cells 1, 6, 10 and 15 *)
  show "per-row C bases"
    (run ~cells:18 ~a ~b (fun bld ->
         List.iter
           (fun (at, rows) ->
             B.view_call bld
               (desc ~m:2 ~k:2 ~n:2 ~c_row:2)
               ~a:(F.buf 0, B.Base (B.index bld at))
               ~b:(F.buf 1, B.Base (B.index bld 0L))
               ~c:(F.buf 2, B.Rows (List.map (B.index bld) rows)))
           [ (0L, [ 1L; 6L ]); (4L, [ 10L; 15L ]) ]));
  (* three rows of three columns, eight apart, from cell 5 *)
  show "one C base at 5, rows padded to 8"
    (run ~cells:26 ~a ~b (fun bld ->
         B.view_call bld
           (desc ~m:3 ~k:2 ~n:3 ~c_row:8)
           ~a:(F.buf 0, B.Base (B.index bld 1L))
           ~b:(F.buf 1, B.Base (B.index bld 0L))
           ~c:(F.buf 2, B.Base (B.index bld 5L))));
  [%expect
    {|
    per-row C bases: lowered equals the interpreter
      dead bf6b 3f3c dead dead dead bed1 bf18 dead dead 3dd1 bff6 dead dead dead 3f1d 3f7b dead
    one C base at 5, rows padded to 8: lowered equals the interpreter
      dead dead dead dead dead bed1 402b bf51 dead dead dead dead dead bf51 4032 be51 dead dead dead dead dead 3f27 bfe8 bd7b dead dead |}]
