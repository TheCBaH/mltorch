(* Count ordinary softmax separately from attention after PT2 lowering.
   Distinguish singleton reduction axes from useful timing cases. *)
open Loop_ir

let check path =
  let archive = Result.get_ok (Err.payload (Pt2_archive.open_pt2 path)) in
  let lowered =
    Result.get_ok (Err.payload (Native_interp.lower_archive archive))
  in
  let graph = lowered.Pt2_native_graph.graph in
  let bundle = Result.get_ok (Err.payload (Loop_bundle.build graph)) in
  let ids matches =
    List.filter_map
      (fun (n : Graph_ir.node) ->
        if matches n.Graph_ir.Node.op then Some n.id else None)
      graph.Graph_ir.Graph.nodes
  in
  let extents =
    List.filter_map
      (fun (n : Graph_ir.node) ->
        match n.op with
        | Graph_ir.Softmax { params; _ } ->
            let sg =
              Graph_ir.Tensor_id.Map.find (List.hd n.outputs)
                graph.Graph_ir.Graph.tensors
            in
            let extent =
              Dim.to_int (Vec6.get sg.Tensor_sig.shape params.axis)
            in
            Some (n.id, extent)
        | _ -> None)
      graph.Graph_ir.Graph.nodes
  in
  let softmax = List.map fst extents in
  let count_extent pred =
    List.length (List.filter (fun (_, n) -> pred n) extents)
  in
  let sdpa = ids (function Graph_ir.Sdpa _ -> true | _ -> false) in
  let calls =
    List.filter
      (fun (inv : Loop_bundle.invocation) -> List.mem inv.node softmax)
      bundle.Loop_bundle.invocations
  in
  let count target =
    List.fold_left
      (fun total inv ->
        match
          Ssa_backends.plan ~numerics:Ssa_ir.Ssa_numerics.Fp32_ordered ~target
            inv
        with
        | Ok _ -> total + 1
        | Error _ -> total)
      0 calls
  in
  Printf.printf
    "%s softmax=%d singleton=%d extent_gt_1=%d invocations=%d neon128=%d \
     wasm128=%d sdpa=%d\n\
     %!"
    (Filename.basename path) (List.length softmax)
    (count_extent (( = ) 1))
    (count_extent (fun n -> n > 1))
    (List.length calls)
    (count Ssa_ir.Ssa_target.neon128)
    (count Ssa_ir.Ssa_target.wasm128)
    (List.length sdpa)

let () = List.iter check (List.tl (Array.to_list Sys.argv))
