(* Shared by the two softmax_reuse tests, which are separate files so each
   compiles and runs its half of the C host cases under the per-file time
   budget. *)

open Loop_ir
module F = Native_test.Softmax_fixtures
module Host = Loop_c_exec.Host

let bundle ~limits g =
  Err.or_raise ~pp_error:Loop_bundle.pp_error
    (Loop_bundle.build ~limits ~config:Loop_bundle_c.default_config g)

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
      target = Ssa_ir.Ssa_target.neon128;
    }
