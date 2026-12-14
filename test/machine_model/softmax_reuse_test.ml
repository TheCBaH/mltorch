(* Softmax's reused exponential against its original definition: the per-node
   reference and the binary32 Loop oracle, bit for bit; the generic Machine IR
   interpreter under each planned target; and what the planned kernels compute
   an exponential in. See {!Softmax_reuse}. *)

module F = Native_test.Softmax_fixtures
open Ssa_ir

let%expect_test "both definitions: the reference and the binary32 oracle" =
  List.iter
    (fun (f : F.fixture) ->
      List.iter
        (fun (input_name, input) ->
          let g = F.graph f () in
          let inputs = F.inputs_of g input in
          let reference limits =
            List.map F.bits
              (Graph_ir.Tensor_id.Map.bindings
                 (Err.or_raise ~pp_error:Eval_direct.pp_error
                    (Eval_direct.run ~limits g ~constants:[] ~inputs))
              |> List.map snd)
          in
          let oracle limits =
            List.map F.bits
              (Softmax_reuse.oracle (Softmax_reuse.bundle ~limits g) ~inputs)
          in
          Fmt.pr "%s, %s: reference %b, oracle %b@." f.F.name input_name
            (reference Kernel.Limits.default = reference F.recompute_limits)
            (oracle Kernel.Limits.default = oracle F.recompute_limits))
        (F.inputs f))
    F.fixtures;
  [%expect
    {|
    softmax over C 16x16, ordinary: reference true, oracle true
    softmax over C 16x16, stress: reference true, oracle true
    softmax over C 16x64, ordinary: reference true, oracle true
    softmax over C 16x64, stress: reference true, oracle true
    softmax over C 16x67, ordinary: reference true, oracle true
    softmax over C 16x67, stress: reference true, oracle true
    softmax over W 16x16, ordinary: reference true, oracle true
    softmax over W 16x16, stress: reference true, oracle true
    softmax over W 16x64, ordinary: reference true, oracle true
    softmax over W 16x64, stress: reference true, oracle true
    softmax over W 16x67, ordinary: reference true, oracle true
    softmax over W 16x67, stress: reference true, oracle true
    softmax over C 16x1, ordinary: reference true, oracle true
    softmax over C 16x1, stress: reference true, oracle true
    softmax over W 1x16, ordinary: reference true, oracle true
    softmax over W 1x16, stress: reference true, oracle true |}]

let planned target =
  Ssa_backends.Pipeline.Planned { numerics = Ssa_numerics.Fp32_ordered; target }

let%expect_test "both definitions through the Machine IR interpreter" =
  List.iter
    (fun target ->
      Softmax_reuse.check ~pipeline:(planned target) target.Ssa_target.name)
    [ Ssa_target.neon128; Ssa_target.wasm128; Ssa_target.zve32f128 ];
  [%expect
    {|
    neon128, softmax over C 16x16, ordinary (1 invocations): same true, oracle true
    neon128, softmax over C 16x16, stress (1 invocations): same true, oracle true
    neon128, softmax over C 16x64, ordinary (1 invocations): same true, oracle true
    neon128, softmax over C 16x64, stress (1 invocations): same true, oracle true
    neon128, softmax over C 16x67, ordinary (1 invocations): same true, oracle true
    neon128, softmax over C 16x67, stress (1 invocations): same true, oracle true
    neon128, softmax over W 16x16, ordinary (1 invocations): same true, oracle true
    neon128, softmax over W 16x16, stress (1 invocations): same true, oracle true
    neon128, softmax over W 16x64, ordinary (1 invocations): same true, oracle true
    neon128, softmax over W 16x64, stress (1 invocations): same true, oracle true
    neon128, softmax over W 16x67, ordinary (1 invocations): same true, oracle true
    neon128, softmax over W 16x67, stress (1 invocations): same true, oracle true
    neon128, softmax over C 16x1, ordinary (1 invocations): same true, oracle true
    neon128, softmax over C 16x1, stress (1 invocations): same true, oracle true
    neon128, softmax over W 1x16, ordinary (1 invocations): same true, oracle true
    neon128, softmax over W 1x16, stress (1 invocations): same true, oracle true
    wasm128, softmax over C 16x16, ordinary (1 invocations): same true, oracle true
    wasm128, softmax over C 16x16, stress (1 invocations): same true, oracle true
    wasm128, softmax over C 16x64, ordinary (1 invocations): same true, oracle true
    wasm128, softmax over C 16x64, stress (1 invocations): same true, oracle true
    wasm128, softmax over C 16x67, ordinary (1 invocations): same true, oracle true
    wasm128, softmax over C 16x67, stress (1 invocations): same true, oracle true
    wasm128, softmax over W 16x16, ordinary (1 invocations): same true, oracle true
    wasm128, softmax over W 16x16, stress (1 invocations): same true, oracle true
    wasm128, softmax over W 16x64, ordinary (1 invocations): same true, oracle true
    wasm128, softmax over W 16x64, stress (1 invocations): same true, oracle true
    wasm128, softmax over W 16x67, ordinary (1 invocations): same true, oracle true
    wasm128, softmax over W 16x67, stress (1 invocations): same true, oracle true
    wasm128, softmax over C 16x1, ordinary (1 invocations): same true, oracle true
    wasm128, softmax over C 16x1, stress (1 invocations): same true, oracle true
    wasm128, softmax over W 1x16, ordinary (1 invocations): same true, oracle true
    wasm128, softmax over W 1x16, stress (1 invocations): same true, oracle true
    zve32f128, softmax over C 16x16, ordinary (1 invocations): same true, oracle true
    zve32f128, softmax over C 16x16, stress (1 invocations): same true, oracle true
    zve32f128, softmax over C 16x64, ordinary (1 invocations): same true, oracle true
    zve32f128, softmax over C 16x64, stress (1 invocations): same true, oracle true
    zve32f128, softmax over C 16x67, ordinary (1 invocations): same true, oracle true
    zve32f128, softmax over C 16x67, stress (1 invocations): same true, oracle true
    zve32f128, softmax over W 16x16, ordinary (1 invocations): same true, oracle true
    zve32f128, softmax over W 16x16, stress (1 invocations): same true, oracle true
    zve32f128, softmax over W 16x64, ordinary (1 invocations): same true, oracle true
    zve32f128, softmax over W 16x64, stress (1 invocations): same true, oracle true
    zve32f128, softmax over W 16x67, ordinary (1 invocations): same true, oracle true
    zve32f128, softmax over W 16x67, stress (1 invocations): same true, oracle true
    zve32f128, softmax over C 16x1, ordinary (1 invocations): same true, oracle true
    zve32f128, softmax over C 16x1, stress (1 invocations): same true, oracle true
    zve32f128, softmax over W 1x16, ordinary (1 invocations): same true, oracle true
    zve32f128, softmax over W 1x16, stress (1 invocations): same true, oracle true |}]

(* The exponentials of a planned kernel: lane-wise and scalar, and whether a
   loop that stores the output or an ordered sum evaluates one. The reused form
   has them only in the loops that fill the local. *)
let exps (p : Ssa_program.t) =
  let is_exp = function
    | Ssa_op.Float_unary (Expr.Value.Exp, _) -> `Scalar
    | Ssa_op.Lanewise (Ssa_op.Float_unary (Expr.Value.Exp, _)) -> `Vector
    | _ -> `None
  in
  let rec region (r : Ssa_region.t) = List.fold_left stmt (0, 0, false) r.body
  and add (v, s, o) (v', s', o') = (v + v', s + s', o || o')
  and stmt acc = function
    | Ssa_stmt.Instr i -> (
        match is_exp i.Ssa_instr.op with
        | `Vector -> add acc (1, 0, false)
        | `Scalar -> add acc (0, 1, false)
        | `None -> acc)
    | Ssa_stmt.For { body; _ } ->
        let ((v, s, _) as inner) = region body in
        let stores =
          List.exists
            (function
              | Ssa_stmt.Instr
                  { Ssa_instr.op = Ssa_op.Store _ | Ssa_op.Vec_store _; _ } ->
                  true
              | _ -> false)
            body.Ssa_region.body
        in
        add acc (if stores && v + s > 0 then (v, s, true) else inner)
    | Ssa_stmt.Ordered_sum { body; _ } ->
        let v, s, _ = region body in
        add acc (v, s, v + s > 0)
    | Ssa_stmt.If { then_; else_; _ } ->
        add (add acc (region then_)) (region else_)
  in
  region p.Ssa_program.entry

let%expect_test "one exponential per element: no second exp loop" =
  List.iter
    (fun (f : F.fixture) ->
      List.iter
        (fun target ->
          let g = F.graph f () in
          let line limits =
            let b = Softmax_reuse.bundle ~limits g in
            match
              Ssa_backends.plan ~contractions:true
                ~numerics:Ssa_numerics.Fp32_ordered ~target
                (List.hd b.Loop_ir.Loop_bundle.invocations)
            with
            | Error e -> e
            | Ok plan ->
                let v, s, in_use = exps plan.Ssa_plan.program in
                Fmt.str "%d invocation(s), exp vector %d scalar %d%s"
                  (List.length b.Loop_ir.Loop_bundle.invocations)
                  v s
                  (if in_use then ", in a sum or the output" else "")
          in
          Fmt.pr "%s, %s: reused %s; original %s@." f.F.name
            target.Ssa_target.name
            (line Kernel.Limits.default)
            (line F.recompute_limits))
        [ Ssa_target.neon128; Ssa_target.wasm128; Ssa_target.zve32f128 ])
    F.fixtures;
  [%expect
    {|
    softmax over C 16x16, neon128: reused 1 invocation(s), exp vector 1 scalar 0; original 1 invocation(s), exp vector 1 scalar 1, in a sum or the output
    softmax over C 16x16, wasm128: reused 1 invocation(s), exp vector 1 scalar 0; original 1 invocation(s), exp vector 1 scalar 1, in a sum or the output
    softmax over C 16x16, zve32f128: reused 1 invocation(s), exp vector 1 scalar 0; original 1 invocation(s), exp vector 1 scalar 1, in a sum or the output
    softmax over C 16x64, neon128: reused 1 invocation(s), exp vector 1 scalar 0; original 1 invocation(s), exp vector 1 scalar 1, in a sum or the output
    softmax over C 16x64, wasm128: reused 1 invocation(s), exp vector 1 scalar 0; original 1 invocation(s), exp vector 1 scalar 1, in a sum or the output
    softmax over C 16x64, zve32f128: reused 1 invocation(s), exp vector 1 scalar 0; original 1 invocation(s), exp vector 1 scalar 1, in a sum or the output
    softmax over C 16x67, neon128: reused 1 invocation(s), exp vector 1 scalar 1; original 1 invocation(s), exp vector 1 scalar 2, in a sum or the output
    softmax over C 16x67, wasm128: reused 1 invocation(s), exp vector 1 scalar 1; original 1 invocation(s), exp vector 1 scalar 2, in a sum or the output
    softmax over C 16x67, zve32f128: reused 1 invocation(s), exp vector 2 scalar 0; original 1 invocation(s), exp vector 2 scalar 1, in a sum or the output
    softmax over W 16x16, neon128: reused 1 invocation(s), exp vector 1 scalar 0; original 1 invocation(s), exp vector 1 scalar 1, in a sum or the output
    softmax over W 16x16, wasm128: reused 1 invocation(s), exp vector 1 scalar 0; original 1 invocation(s), exp vector 1 scalar 1, in a sum or the output
    softmax over W 16x16, zve32f128: reused 1 invocation(s), exp vector 1 scalar 0; original 1 invocation(s), exp vector 1 scalar 1, in a sum or the output
    softmax over W 16x64, neon128: reused 1 invocation(s), exp vector 1 scalar 0; original 1 invocation(s), exp vector 1 scalar 1, in a sum or the output
    softmax over W 16x64, wasm128: reused 1 invocation(s), exp vector 1 scalar 0; original 1 invocation(s), exp vector 1 scalar 1, in a sum or the output
    softmax over W 16x64, zve32f128: reused 1 invocation(s), exp vector 1 scalar 0; original 1 invocation(s), exp vector 1 scalar 1, in a sum or the output
    softmax over W 16x67, neon128: reused 1 invocation(s), exp vector 1 scalar 0; original 1 invocation(s), exp vector 1 scalar 1, in a sum or the output
    softmax over W 16x67, wasm128: reused 1 invocation(s), exp vector 1 scalar 0; original 1 invocation(s), exp vector 1 scalar 1, in a sum or the output
    softmax over W 16x67, zve32f128: reused 1 invocation(s), exp vector 1 scalar 0; original 1 invocation(s), exp vector 1 scalar 1, in a sum or the output
    softmax over C 16x1, neon128: reused 1 invocation(s), exp vector 0 scalar 1, in a sum or the output; original 1 invocation(s), exp vector 0 scalar 2, in a sum or the output
    softmax over C 16x1, wasm128: reused 1 invocation(s), exp vector 0 scalar 1, in a sum or the output; original 1 invocation(s), exp vector 0 scalar 2, in a sum or the output
    softmax over C 16x1, zve32f128: reused 1 invocation(s), exp vector 0 scalar 1, in a sum or the output; original 1 invocation(s), exp vector 0 scalar 2, in a sum or the output
    softmax over W 1x16, neon128: reused 1 invocation(s), exp vector 0 scalar 1, in a sum or the output; original 1 invocation(s), exp vector 0 scalar 2, in a sum or the output
    softmax over W 1x16, wasm128: reused 1 invocation(s), exp vector 0 scalar 1, in a sum or the output; original 1 invocation(s), exp vector 0 scalar 2, in a sum or the output
    softmax over W 1x16, zve32f128: reused 1 invocation(s), exp vector 0 scalar 1, in a sum or the output; original 1 invocation(s), exp vector 0 scalar 2, in a sum or the output |}]
