(* Softmax's two definitions through one Machine IR route, each from its own
   bundle and context on the same inputs, against the binary32 Loop oracle of
   the original: {!Native_test.Softmax_fixtures.check}. *)

module F = Native_test.Softmax_fixtures
module M = Machine_model.Mir_model

let bundle ~limits g =
  Err.or_raise ~pp_error:Loop_ir.Loop_bundle.pp_error
    (Loop_ir.Loop_bundle.build ~limits g)

let oracle b ~inputs =
  Err.or_raise ~pp_error:Loop_ir.Loop_bundle_oracle.pp_error
    (Loop_ir.Loop_bundle_oracle.run ~accumulate:Loop_ir.Loop_sum.Accumulate.Add
       b
       ~constants:(fun _ -> None)
       ~inputs:(fun id -> List.assoc_opt id inputs))

(* the binary32 oracle of the original definition *)
let expected g ~inputs = oracle (bundle ~limits:F.recompute_limits g) ~inputs

(* the per-node binary64 reference of the original definition *)
let reference g ~inputs =
  let outs =
    Err.or_raise ~pp_error:Eval_direct.pp_error
      (Eval_direct.run ~limits:F.recompute_limits g ~constants:[] ~inputs)
  in
  List.map (fun id -> Tensor_id.Map.find id outs) g.Graph_ir.Graph.outputs

let run ?route ~pipeline ~limits g ~inputs =
  match M.prepare ?route ~contractions:true ~pipeline (bundle ~limits g) with
  | Error rs ->
      Error (Fmt.str "refused: %a" Fmt.(list ~sep:(any "; ") M.Refusal.pp) rs)
  | Ok m -> (
      match M.Context.create m ~constants:(fun _ -> None) with
      | Error s -> Error (Fmt.str "%a" M.Stop.pp s)
      | Ok cx -> (
          match
            M.Context.run cx ~inputs:(fun id -> List.assoc_opt id inputs)
          with
          | Error s -> Error (Fmt.str "%a" M.Stop.pp s)
          | Ok outs -> Ok (M.invocations m, outs)))

let check ?route ?fixtures ?(expected = expected) ~pipeline label =
  F.check ?fixtures ~run:(run ?route ~pipeline) ~expected label
