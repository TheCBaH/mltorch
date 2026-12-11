open Native4d

let dialect : (Op.t, Eval_direct4.error) Loop_ir.Loop_dialect.t =
  {
    Loop_ir.Loop_dialect.fresh_synthetic_ids = Eval_direct4.fresh_synthetic_ids;
    granted_only = (fun _ -> None);
    is_region_authored = Region_computation4.is_region_authored;
    node_program =
      (fun ~limits ~activation g node ->
        Eval_symbolic4.node_program ~limits ~activation g node);
    region_group = Region_computation4.group;
    region_program = Region_computation4.program;
    storage_script =
      (fun ~retain ~reads config g ->
        Eval_storage4.storage_script ~retain ~reads config g
        |> Err.map_error (fun e -> (e :> Eval_direct4.error)));
  }

let build ?limits ?config ?plan ?activation g =
  Loop_ir.Loop_bundle.build_with ~dialect ?limits ?config ?plan ?activation g

let pp_error ppf e =
  Loop_ir.Loop_bundle.pp_generic_error Eval_direct4.pp_error ppf e
