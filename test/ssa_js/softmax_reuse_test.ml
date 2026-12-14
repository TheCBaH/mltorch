(* Softmax's reused exponential against its original definition through the
   JavaScript bundle under node: the Loop emitter and the SSA kernels at
   binary64 against the per-node reference, and ordered binary32 against the
   binary32 Loop oracle. See {!Native_test.Softmax_fixtures.check}. *)

open Loop_ir
module F = Native_test.Softmax_fixtures

let bundle ~limits g =
  Err.or_raise ~pp_error:Loop_bundle.pp_error (Loop_bundle.build ~limits g)

let run ?kernel () ~limits g ~inputs =
  let b = bundle ~limits g in
  match
    Err.payload
      (Err.bind
         (Loop_bundle_exec.prepare ?kernel b ~constants:(fun _ -> None))
         (fun p ->
           Loop_bundle_exec.run p ~bind:(fun id -> List.assoc_opt id inputs)))
  with
  | Ok outs ->
      Ok
        ( List.length b.Loop_bundle.invocations,
          List.map
            (fun id -> Tensor_id.Map.find id outs)
            g.Graph_ir.Graph.outputs )
  | Error e -> Error (Fmt.str "%a" Loop_bundle_exec.pp_error e)

let reference g ~inputs =
  let outs =
    Err.or_raise ~pp_error:Eval_direct.pp_error
      (Eval_direct.run ~limits:F.recompute_limits g ~constants:[] ~inputs)
  in
  List.map (fun id -> Tensor_id.Map.find id outs) g.Graph_ir.Graph.outputs

let fp32 g ~inputs =
  Err.or_raise ~pp_error:Loop_bundle_oracle.pp_error
    (Loop_bundle_oracle.run ~accumulate:Loop_sum.Accumulate.Add
       (bundle ~limits:F.recompute_limits g)
       ~constants:(fun _ -> None)
       ~inputs:(fun id -> List.assoc_opt id inputs))

let%expect_test "softmax's two definitions through the JavaScript bundle" =
  F.check ~run:(run ()) ~expected:reference "loop";
  F.check
    ~run:
      (run ~kernel:(Ssa_backends.js ~pipeline:Ssa_backends.Pipeline.Exact) ())
    ~expected:reference "ssa exact";
  F.check
    ~run:
      (run
         ~kernel:
           (Ssa_backends.js
              ~pipeline:
                (Ssa_backends.Pipeline.Planned
                   {
                     numerics = Ssa_ir.Ssa_numerics.Fp32_ordered;
                     target = Ssa_ir.Ssa_target.scalar;
                   }))
         ())
    ~expected:fp32 "ssa fp32";
  [%expect
    {|
    loop, softmax over C 16x16, ordinary (1 invocations): same true, oracle true
    loop, softmax over C 16x16, stress (1 invocations): same true, oracle true
    loop, softmax over C 16x64, ordinary (1 invocations): same true, oracle true
    loop, softmax over C 16x64, stress (1 invocations): same true, oracle true
    loop, softmax over C 16x67, ordinary (1 invocations): same true, oracle true
    loop, softmax over C 16x67, stress (1 invocations): same true, oracle true
    loop, softmax over W 16x16, ordinary (1 invocations): same true, oracle true
    loop, softmax over W 16x16, stress (1 invocations): same true, oracle true
    loop, softmax over W 16x64, ordinary (1 invocations): same true, oracle true
    loop, softmax over W 16x64, stress (1 invocations): same true, oracle true
    loop, softmax over W 16x67, ordinary (1 invocations): same true, oracle true
    loop, softmax over W 16x67, stress (1 invocations): same true, oracle true
    loop, softmax over C 16x1, ordinary (1 invocations): same true, oracle true
    loop, softmax over C 16x1, stress (1 invocations): same true, oracle true
    loop, softmax over W 1x16, ordinary (1 invocations): same true, oracle true
    loop, softmax over W 1x16, stress (1 invocations): same true, oracle true
    ssa exact, softmax over C 16x16, ordinary (1 invocations): same true, oracle true
    ssa exact, softmax over C 16x16, stress (1 invocations): same true, oracle true
    ssa exact, softmax over C 16x64, ordinary (1 invocations): same true, oracle true
    ssa exact, softmax over C 16x64, stress (1 invocations): same true, oracle true
    ssa exact, softmax over C 16x67, ordinary (1 invocations): same true, oracle true
    ssa exact, softmax over C 16x67, stress (1 invocations): same true, oracle true
    ssa exact, softmax over W 16x16, ordinary (1 invocations): same true, oracle true
    ssa exact, softmax over W 16x16, stress (1 invocations): same true, oracle true
    ssa exact, softmax over W 16x64, ordinary (1 invocations): same true, oracle true
    ssa exact, softmax over W 16x64, stress (1 invocations): same true, oracle true
    ssa exact, softmax over W 16x67, ordinary (1 invocations): same true, oracle true
    ssa exact, softmax over W 16x67, stress (1 invocations): same true, oracle true
    ssa exact, softmax over C 16x1, ordinary (1 invocations): same true, oracle true
    ssa exact, softmax over C 16x1, stress (1 invocations): same true, oracle true
    ssa exact, softmax over W 1x16, ordinary (1 invocations): same true, oracle true
    ssa exact, softmax over W 1x16, stress (1 invocations): same true, oracle true
    ssa fp32, softmax over C 16x16, ordinary (1 invocations): same true, oracle true
    ssa fp32, softmax over C 16x16, stress (1 invocations): same true, oracle true
    ssa fp32, softmax over C 16x64, ordinary (1 invocations): same true, oracle true
    ssa fp32, softmax over C 16x64, stress (1 invocations): same true, oracle true
    ssa fp32, softmax over C 16x67, ordinary (1 invocations): same true, oracle true
    ssa fp32, softmax over C 16x67, stress (1 invocations): same true, oracle true
    ssa fp32, softmax over W 16x16, ordinary (1 invocations): same true, oracle true
    ssa fp32, softmax over W 16x16, stress (1 invocations): same true, oracle true
    ssa fp32, softmax over W 16x64, ordinary (1 invocations): same true, oracle true
    ssa fp32, softmax over W 16x64, stress (1 invocations): same true, oracle true
    ssa fp32, softmax over W 16x67, ordinary (1 invocations): same true, oracle true
    ssa fp32, softmax over W 16x67, stress (1 invocations): same true, oracle true
    ssa fp32, softmax over C 16x1, ordinary (1 invocations): same true, oracle true
    ssa fp32, softmax over C 16x1, stress (1 invocations): same true, oracle true
    ssa fp32, softmax over W 1x16, ordinary (1 invocations): same true, oracle true
    ssa fp32, softmax over W 1x16, stress (1 invocations): same true, oracle true |}]
