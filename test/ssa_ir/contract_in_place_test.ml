(* A product whose nest only stores it, perhaps plus a bias, becomes one
   [Contract] writing C in place; every other nest keeps the scratch buffer
   and its copy, and says why. Either way the interpreter's results are the
   loops' own, bit for bit, C's untouched cells included. *)

open Ssa_ir
module F = Ssa_fixtures
module B = Ssa_builder

let m = 3
and k = 5
and n = 4

let i64 = Int64.of_int

type variant = {
  bias : [ `Col of int | `None | `Row ];
      (** by column at a stride, or by row *)
  guard : bool;  (** store only the rows before the last *)
  reread : bool;  (** read the cell back after storing it, into D *)
  transposed : bool;  (** C is [n, m], stored at [j, i] *)
  counter : bool;  (** count the stores, and store the count after the nest *)
}

let plain =
  {
    bias = `None;
    guard = false;
    reread = false;
    transposed = false;
    counter = false;
  }

(* A, B, C, the bias, D (the reread cells) and E (the count) *)
let buffers v =
  [
    F.buffer 0 ~h:(i64 m) ~w:(i64 k) Ssa_format.F32 Ssa_buffer.Input;
    F.buffer 1 ~h:(i64 k) ~w:(i64 n) Ssa_format.F32 Ssa_buffer.Input;
    (if v.transposed then F.buffer 2 ~h:(i64 n) ~w:(i64 m)
     else F.buffer 2 ~h:(i64 m) ~w:(i64 n))
      Ssa_format.F32 Ssa_buffer.Output;
    (* a bias by column at stride [s] is the first column of [n, s] *)
    (match v.bias with
    | `Col s -> F.buffer 3 ~h:(i64 n) ~w:(i64 s)
    | `None | `Row -> F.buffer 3 ~h:1L ~w:(i64 m))
      Ssa_format.F32 Ssa_buffer.Input;
    F.buffer 4 ~h:(i64 m) ~w:(i64 n) Ssa_format.F32 Ssa_buffer.Output;
    F.buffer 5 ~h:1L ~w:1L Ssa_format.F32 Ssa_buffer.Output;
  ]

let program v =
  F.build ~buffers:(buffers v) (fun bld ->
      let zero = B.index bld 0L in
      let rows = B.index bld (i64 m)
      and cols = B.index bld (i64 n)
      and depth = B.index bld (i64 k)
      and last = B.index bld (i64 (m - 1)) in
      let load bld id at =
        B.load_f64 bld id ~decode:Ssa_op.Decode.F32_to_f64 at
      in
      let store bld id at x =
        B.store_f64 bld id ~encode:Ssa_op.Encode.F32_round at x
      in
      let (B.Cons (count, B.Nil)) =
        B.for_ bld ~lo:zero ~hi:rows
          ~init:(B.Cons (B.i64 bld 0L, B.Nil))
          (fun bld i (B.Cons (count, B.Nil)) ->
            B.for_ bld ~lo:zero ~hi:cols
              ~init:(B.Cons (count, B.Nil))
              (fun bld j (B.Cons (count, B.Nil)) ->
                let sum =
                  B.ordered_sum bld ~lo:zero ~hi:depth ~seed:(B.f64 bld 0.)
                    (fun bld p ->
                      B.mark bld Ssa_mark.Reduction;
                      B.f64_binary bld Expr.Value.Mul
                        (load bld (F.buf 0) (F.at bld ~h:i ~w:p))
                        (load bld (F.buf 1) (F.at bld ~h:p ~w:j)))
                in
                let value =
                  match v.bias with
                  | `None -> sum
                  | `Col _ ->
                      B.f64_binary bld Expr.Value.Add sum
                        (load bld (F.buf 3) (F.at bld ~h:j ~w:zero))
                  | `Row ->
                      B.f64_binary bld Expr.Value.Add sum
                        (load bld (F.buf 3) (F.at bld ~h:zero ~w:i))
                in
                let at =
                  if v.transposed then F.at bld ~h:j ~w:i
                  else F.at bld ~h:i ~w:j
                in
                let B.Nil =
                  if v.guard then
                    B.if_ bld
                      (B.index_compare bld Ssa_op.Compare.Lt i last)
                      ~then_:(fun bld ->
                        store bld (F.buf 2) at value;
                        B.Nil)
                      ~else_:(fun _ -> B.Nil)
                  else (
                    store bld (F.buf 2) at value;
                    B.Nil)
                in
                if v.reread then store bld (F.buf 4) at (load bld (F.buf 2) at);
                B.Cons
                  ( (if v.counter then
                       B.i64_arith bld Ssa_op.I64_op.Add count (B.i64 bld 1L)
                     else count),
                    B.Nil )))
      in
      if v.counter then
        store bld (F.buf 5) (F.at bld ~h:zero ~w:zero) (B.i64_to_f64 bld count))

let value i = F32_math.round32 (float_of_int ((i * 37 mod 23) - 11) /. 7.)

(* Every output after a run, from cells of known values (C's a sentinel). *)
let run p =
  let cells id = Array.init (6 * 8) (fun i -> value (i + (id * 101))) in
  let memory =
    F.memory
      [
        (0, F.floats (cells 0));
        (1, F.floats (cells 1));
        (2, F.floats (Array.make (m * n) 1e30));
        (3, F.floats (cells 3));
        (4, F.floats (Array.make (m * n) 0.));
        (5, F.floats [| 0. |]);
      ]
  in
  (* a scratch buffer the rewrite adds starts zeroed *)
  let memory =
    List.fold_left
      (fun mem (b : Ssa_buffer.t) ->
        match b.Ssa_buffer.role with
        | Ssa_buffer.Scratch ->
            Ssa_id.Buffer.Map.add b.Ssa_buffer.id (Ssa_memory.zeroed b) mem
        | Ssa_buffer.Input | Ssa_buffer.Output -> mem)
      memory p.Ssa_program.buffers
  in
  F.run p ~memory;
  List.map
    (fun id ->
      match Ssa_id.Buffer.Map.find (F.buf id) memory with
      | Ssa_memory.Floats cs -> Array.map Int32.bits_of_float cs
      | _ -> [||])
    [ 2; 4; 5 ]

let contracts (p : Ssa_program.t) =
  let rec region (r : Ssa_region.t) =
    List.concat_map
      (function
        | Ssa_stmt.Instr { Ssa_instr.op = Ssa_op.Contract { desc; _ }; _ } ->
            [ Fmt.str "%a" Contraction.pp desc ]
        | Ssa_stmt.Instr _ -> []
        | Ssa_stmt.For { body; _ } | Ssa_stmt.Ordered_sum { body; _ } ->
            region body
        | Ssa_stmt.If { then_; else_; _ } -> region then_ @ region else_)
      r.Ssa_region.body
  in
  region p.Ssa_program.entry

let case ?(epilogue = true) ?(may_stream_a = false) ?(asked = true) name v =
  let p = Ssa_plan.binary32_scalar (program v) in
  let capability =
    if asked then
      Some { Ssa_contract.Capability.bf16_c = true; epilogue; may_stream_a }
    else None
  in
  let q, found =
    Ssa_contract.program ~numerics:Contraction.Numerics.Ordered ?capability p
  in
  let verified =
    match Err.payload (Ssa_verify.check q) with
    | Ok () -> ""
    | Error e -> Fmt.str " (DOES NOT VERIFY: %a)" Ssa_verify.pp_error e
  in
  Fmt.pr "%s: %s, %s%s@." name
    (String.concat ", "
       (List.map
          (fun (f : Ssa_contract.Found.t) ->
            Ssa_contract.Placement.name f.Ssa_contract.Found.placement)
          found))
    (if run p = run q then "bitwise" else "DIFFERS")
    verified;
  List.iter (Fmt.pr "  %s@.") (contracts q)

let%expect_test "a product writes C in place where its nest only stores it" =
  case "plain" plain;
  case "bias by column" { plain with bias = `Col 1 };
  case "bias by column, stride 2" { plain with bias = `Col 2 };
  case "bias by row" { plain with bias = `Row };
  [%expect
    {|
    plain: in_place, bitwise
      contract f32 batch=1 m=3 n=4 k=5 a=(0,5,1) b=(0,1,4) c=(12,4,1) seed=zero ordered
    bias by column: in_place, bitwise
      contract f32 batch=1 m=3 n=4 k=5 a=(0,5,1) b=(0,1,4) c=(12,4,1) seed=zero ordered bias_col=(0,1)
    bias by column, stride 2: in_place, bitwise
      contract f32 batch=1 m=3 n=4 k=5 a=(0,5,1) b=(0,1,4) c=(12,4,1) seed=zero ordered bias_col=(0,2)
    bias by row: in_place, bitwise
      contract f32 batch=1 m=3 n=4 k=5 a=(0,5,1) b=(0,1,4) c=(12,4,1) seed=zero ordered bias_row=(0,1) |}]

let%expect_test "every other nest keeps its scratch buffer, and says why" =
  case "not asked" ~asked:false plain;
  case "no epilogue on the route" ~epilogue:false { plain with bias = `Col 1 };
  case "bias by row, A may stream" ~may_stream_a:true { plain with bias = `Row };
  case "bias by column, A may stream" ~may_stream_a:true
    { plain with bias = `Col 1 };
  case "guarded store" { plain with guard = true };
  case "C read back" { plain with reread = true };
  case "C transposed" { plain with transposed = true };
  case "a count carried out" { plain with counter = true };
  [%expect
    {|
    not asked: scratch not_asked, bitwise
      contract f32 batch=1 m=3 n=4 k=5 a=(0,5,1) b=(0,1,4) c=(12,4,1) seed=zero ordered
    no epilogue on the route: scratch epilogue_unsupported, bitwise
      contract f32 batch=1 m=3 n=4 k=5 a=(0,5,1) b=(0,1,4) c=(12,4,1) seed=zero ordered
    bias by row, A may stream: scratch epilogue_row_streamable, bitwise
      contract f32 batch=1 m=3 n=4 k=5 a=(0,5,1) b=(0,1,4) c=(12,4,1) seed=zero ordered
    bias by column, A may stream: in_place, bitwise
      contract f32 batch=1 m=3 n=4 k=5 a=(0,5,1) b=(0,1,4) c=(12,4,1) seed=zero ordered bias_col=(0,1)
    guarded store: scratch guarded_store, bitwise
      contract f32 batch=1 m=3 n=4 k=5 a=(0,5,1) b=(0,1,4) c=(12,4,1) seed=zero ordered
    C read back: scratch retained_access, bitwise
      contract f32 batch=1 m=3 n=4 k=5 a=(0,5,1) b=(0,1,4) c=(12,4,1) seed=zero ordered
    C transposed: scratch output_map, bitwise
      contract f32 batch=1 m=3 n=4 k=5 a=(0,5,1) b=(0,1,4) c=(12,4,1) seed=zero ordered
    a count carried out: scratch live_result, bitwise
      contract f32 batch=1 m=3 n=4 k=5 a=(0,5,1) b=(0,1,4) c=(12,4,1) seed=zero ordered |}]
