(* Softmax's reused exponential against its original definition through the C
   bundle host: the Loop emitter and the SSA kernels, binary64 against the
   per-node reference and ordered binary32 against the binary32 Loop oracle.
   See {!Native_test.Softmax_fixtures.check}. *)

open Loop_ir
module F = Native_test.Softmax_fixtures
module Host = Loop_wasm_exec.Host

let bundle ~limits g =
  Err.or_raise ~pp_error:Loop_bundle.pp_error
    (Loop_bundle.build ~limits ~config:Loop_bundle_wasm.default_config g)

let run ?kernel ?vector ?numerics () ~limits g ~inputs =
  let dir = Loop_c_exec.Proc.temp_dir "softmax_reuse_test" in
  Fun.protect
    ~finally:(fun () -> Loop_c_exec.Proc.remove_tree dir)
    (fun () ->
      let b = bundle ~limits g in
      match
        Err.payload
          (Err.bind
             (Host.prepare ?kernel ?vector ?numerics ~dir b ~constants:(fun _ ->
                  None))
             (fun p -> Host.run p ~bind:(fun id -> List.assoc_opt id inputs)))
      with
      | Ok outs -> Ok (List.length b.Loop_bundle.invocations, outs)
      | Error e -> Error (Fmt.str "%a" Host.pp_error e))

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

let planned =
  Ssa_backends.Pipeline.Planned
    {
      numerics = Ssa_ir.Ssa_numerics.Fp32_ordered;
      target = Ssa_ir.Ssa_target.wasm128;
    }

let%expect_test "softmax's two definitions through the Wasm host" =
  F.check ~run:(run ()) ~expected:reference "loop binary64";
  F.check
    ~run:
      (run ~kernel:(Ssa_backends.wasm ~pipeline:Ssa_backends.Pipeline.Exact) ())
    ~expected:reference "ssa exact";
  F.check
    ~run:
      (run ~vector:Loop_target.wasm128 ~numerics:Loop_numerics.Fp32_ordered ())
    ~expected:fp32 "loop fp32";
  F.check
    ~run:
      (run ~vector:Loop_target.wasm128 ~numerics:Loop_numerics.Fp32_ordered
         ~kernel:(Ssa_backends.wasm ~pipeline:planned)
         ())
    ~expected:fp32 "ssa planned";
  [%expect
    {|
    loop binary64, softmax over C 16x16, ordinary (1 invocations): same true, oracle true
    loop binary64, softmax over C 16x16, stress (1 invocations): same true, oracle true
    loop binary64, softmax over C 16x64, ordinary (1 invocations): same true, oracle true
    loop binary64, softmax over C 16x64, stress (1 invocations): same true, oracle true
    loop binary64, softmax over C 16x67, ordinary (1 invocations): same true, oracle true
    loop binary64, softmax over C 16x67, stress (1 invocations): same true, oracle true
    loop binary64, softmax over W 16x16, ordinary (1 invocations): same true, oracle true
    loop binary64, softmax over W 16x16, stress (1 invocations): same true, oracle true
    loop binary64, softmax over W 16x64, ordinary (1 invocations): same true, oracle true
    loop binary64, softmax over W 16x64, stress (1 invocations): same true, oracle true
    loop binary64, softmax over W 16x67, ordinary (1 invocations): same true, oracle true
    loop binary64, softmax over W 16x67, stress (1 invocations): same true, oracle true
    loop binary64, softmax over C 16x1, ordinary (1 invocations): same true, oracle true
    loop binary64, softmax over C 16x1, stress (1 invocations): same true, oracle true
    loop binary64, softmax over W 1x16, ordinary (1 invocations): same true, oracle true
    loop binary64, softmax over W 1x16, stress (1 invocations): same true, oracle true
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
    loop fp32, softmax over C 16x16, ordinary (1 invocations): same true, oracle true
    loop fp32, softmax over C 16x16, stress (1 invocations): same true, oracle true
    loop fp32, softmax over C 16x64, ordinary (1 invocations): same true, oracle true
    loop fp32, softmax over C 16x64, stress (1 invocations): same true, oracle true
    loop fp32, softmax over C 16x67, ordinary (1 invocations): same true, oracle true
    loop fp32, softmax over C 16x67, stress (1 invocations): same true, oracle true
    loop fp32, softmax over W 16x16, ordinary (1 invocations): same true, oracle true
    loop fp32, softmax over W 16x16, stress (1 invocations): same true, oracle true
    loop fp32, softmax over W 16x64, ordinary (1 invocations): same true, oracle true
    loop fp32, softmax over W 16x64, stress (1 invocations): same true, oracle true
    loop fp32, softmax over W 16x67, ordinary (1 invocations): same true, oracle true
    loop fp32, softmax over W 16x67, stress (1 invocations): same true, oracle true
    loop fp32, softmax over C 16x1, ordinary (1 invocations): same true, oracle true
    loop fp32, softmax over C 16x1, stress (1 invocations): same true, oracle true
    loop fp32, softmax over W 1x16, ordinary (1 invocations): same true, oracle true
    loop fp32, softmax over W 1x16, stress (1 invocations): same true, oracle true
    ssa planned, softmax over C 16x16, ordinary (1 invocations): same true, oracle true
    ssa planned, softmax over C 16x16, stress (1 invocations): same true, oracle true
    ssa planned, softmax over C 16x64, ordinary (1 invocations): same true, oracle true
    ssa planned, softmax over C 16x64, stress (1 invocations): same true, oracle true
    ssa planned, softmax over C 16x67, ordinary (1 invocations): same true, oracle true
    ssa planned, softmax over C 16x67, stress (1 invocations): same true, oracle true
    ssa planned, softmax over W 16x16, ordinary (1 invocations): same true, oracle true
    ssa planned, softmax over W 16x16, stress (1 invocations): same true, oracle true
    ssa planned, softmax over W 16x64, ordinary (1 invocations): same true, oracle true
    ssa planned, softmax over W 16x64, stress (1 invocations): same true, oracle true
    ssa planned, softmax over W 16x67, ordinary (1 invocations): same true, oracle true
    ssa planned, softmax over W 16x67, stress (1 invocations): same true, oracle true
    ssa planned, softmax over C 16x1, ordinary (1 invocations): same true, oracle true
    ssa planned, softmax over C 16x1, stress (1 invocations): same true, oracle true
    ssa planned, softmax over W 1x16, ordinary (1 invocations): same true, oracle true
    ssa planned, softmax over W 1x16, stress (1 invocations): same true, oracle true |}]
