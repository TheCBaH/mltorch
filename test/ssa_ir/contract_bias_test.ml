(* A contraction's bias operand: read by the effect summary, checked by the
   verifier against the epilogue that reads it (present exactly then, binary32,
   disjoint from C, every cell it names inside its buffer), and never on a view
   call, which has no bias operand. *)

open Ssa_ir
module F = Ssa_fixtures
module B = Ssa_builder

let desc ?(epilogue = Contraction.Epilogue.Identity) () =
  Result.get_ok
    (Err.payload
       (Contraction.make ~epilogue ~batch:1L ~m:2L ~n:3L ~k:4L
          ~a:{ Contraction.Operand.batch = 0L; outer = 4L; k = 1L }
          ~b:{ Contraction.Operand.batch = 0L; outer = 1L; k = 3L }
          ~c:{ Contraction.Output.batch = 0L; row = 3L; col = 1L }
          ~format:Contraction.Element.F32 ~seed:Contraction.Seed.Zero
          ~numerics:Contraction.Numerics.Ordered))

let col stride =
  Contraction.Epilogue.Bias_col { Contraction.Bias.batch = 0L; stride }

(* A, B, C, and a bias of [bias_cells] cells (by default [bias_format]) *)
let buffers ?(bias_format = Ssa_format.F32) ?(bias_cells = 3L) () =
  [
    F.buffer 0 ~h:2L ~w:4L Ssa_format.F32 Ssa_buffer.Input;
    F.buffer 1 ~h:4L ~w:3L Ssa_format.F32 Ssa_buffer.Input;
    F.buffer 2 ~h:2L ~w:3L Ssa_format.F32 Ssa_buffer.Output;
    F.buffer 3 ~h:1L ~w:bias_cells bias_format Ssa_buffer.Input;
  ]

let verdict r =
  match Err.payload r with
  | Ok _ -> "verifies"
  | Error e -> Fmt.str "%a" Ssa_verify.pp_error e

let%expect_test "the bias is read" =
  let reads op =
    Ssa_id.Buffer.Set.elements (Ssa_effects.of_op op).Ssa_effects.reads
    |> List.map (fun b -> Fmt.str "%a" Ssa_id.Buffer.pp b)
    |> String.concat " "
  in
  let op ?bias d =
    Ssa_op.Contract
      { desc = d; engine = None; a = F.buf 0; b = F.buf 1; c = F.buf 2; bias }
  in
  Fmt.pr "no epilogue: %s@." (reads (op (desc ())));
  Fmt.pr "bias: %s@." (reads (op ~bias:(F.buf 3) (desc ~epilogue:(col 1L) ())));
  [%expect {|
    no epilogue: b0 b1
    bias: b0 b1 b3 |}]

let%expect_test "the verifier checks the bias against its epilogue" =
  let program ?bias_format ?bias_cells ?bias d =
    B.program ~buffers:(buffers ?bias_format ?bias_cells ()) (fun bld ->
        B.contract ?bias bld d ~a:(F.buf 0) ~b:(F.buf 1) ~c:(F.buf 2))
  in
  let d = desc ~epilogue:(col 1L) () in
  Fmt.pr "bias: %s@." (verdict (program ~bias:(F.buf 3) d));
  Fmt.pr "epilogue, no bias: %s@." (verdict (program d));
  Fmt.pr "bias, no epilogue: %s@." (verdict (program ~bias:(F.buf 3) (desc ())));
  Fmt.pr "bias of bfloat16: %s@."
    (verdict (program ~bias_format:Ssa_format.Bf16 ~bias:(F.buf 3) d));
  Fmt.pr "bias is C: %s@." (verdict (program ~bias:(F.buf 2) d));
  (* stride 2 over three columns reads cells 0, 2 and 4 *)
  Fmt.pr "stride 2 over 5 cells: %s@."
    (verdict
       (program ~bias_cells:5L ~bias:(F.buf 3) (desc ~epilogue:(col 2L) ())));
  Fmt.pr "stride 2 over 4 cells: %s@."
    (verdict
       (program ~bias_cells:4L ~bias:(F.buf 3) (desc ~epilogue:(col 2L) ())));
  [%expect
    {|
    bias: verifies
    epilogue, no bias: r0, stmt0: a contraction's bias operand and its epilogue disagree
    bias, no epilogue: r0, stmt0: a contraction's bias operand and its epilogue disagree
    bias of bfloat16: r0, stmt0: b3 is declared bf16 but accessed as f32
    bias is C: r0, stmt0: b2 is written by an operation that also reads it
    stride 2 over 5 cells: verifies
    stride 2 over 4 cells: r0, stmt0: a proof of an access staying in its buffer cannot be re-derived |}]

let%expect_test "a view call carries no epilogue" =
  let d = desc ~epilogue:(col 1L) () in
  Fmt.pr "%s@."
    (verdict
       (B.program ~buffers:(buffers ()) (fun bld ->
            let zero = B.index bld 0L in
            B.view_call bld d
              ~a:(F.buf 0, B.Base zero)
              ~b:(F.buf 1, B.Base zero)
              ~c:(F.buf 2, B.Base zero))));
  [%expect
    {| r0, stmt1: a view call with an epilogue, which has no bias operand |}]
