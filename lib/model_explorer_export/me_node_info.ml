(* Pane-only node metadata. See the .mli. *)

module ME = Model_explorer

(* What stays in the session. Everything else on a stage graph is the pane's.
   Alphabetical. *)
let eager_node = [ "canonical_native_node"; "canonical_output_slot" ]
let eager_output = [ "dtype"; "shape" ]

module Info = struct
  type t = {
    graph : string;
    node : string;
    attrs : ME.NodeAttribute.t list;
    outputs : ME.MetadataItem.t list;
  }

  let jsont =
    Jsont.Object.map ~kind:"nodeInfo" (fun graph node attrs outputs ->
        { graph; node; attrs; outputs })
    |> Jsont.Object.mem "graph" Jsont.string ~enc:(fun t -> t.graph)
    |> Jsont.Object.mem "node" Jsont.string ~enc:(fun t -> t.node)
    |> Jsont.Object.mem "attrs" ME.NodeAttributeList.jsont ~enc:(fun t ->
        t.attrs)
    |> Jsont.Object.mem "outputs" (Jsont.list ME.MetadataItem.jsont)
         ~enc:(fun t -> t.outputs)
    |> Jsont.Object.finish
end

module Strings = Map.Make (String)

module Table = struct
  type t = Info.t Strings.t Strings.t

  let empty = Strings.empty

  let find t ~graph ~node =
    Option.bind (Strings.find_opt graph t) (Strings.find_opt node)
end

let split_node ~graph (n : ME.GraphNode.t) =
  let attrs = Option.value n.ME.GraphNode.attrs ~default:[] in
  let keep, pane =
    List.partition
      (fun (a : ME.NodeAttribute.t) ->
        List.mem a.ME.NodeAttribute.key eager_node)
      attrs
  in
  let outputs = Option.value n.ME.GraphNode.outputsMetadata ~default:[] in
  let kept, pane_outputs =
    List.split
      (List.map
         (fun (m : ME.MetadataItem.t) ->
           let keep, pane =
             List.partition
               (fun (kv : ME.KeyValue.t) ->
                 List.mem kv.ME.KeyValue.key eager_output)
               m.ME.MetadataItem.attrs
           in
           ( { m with ME.MetadataItem.attrs = keep },
             { m with ME.MetadataItem.attrs = pane } ))
         outputs)
  in
  let node =
    {
      n with
      ME.GraphNode.attrs = Option.map (fun _ -> keep) n.ME.GraphNode.attrs;
      outputsMetadata =
        Option.map (fun _ -> kept) n.ME.GraphNode.outputsMetadata;
    }
  in
  ( node,
    {
      Info.graph;
      node = n.ME.GraphNode.id;
      attrs = pane;
      outputs =
        List.filter
          (fun (m : ME.MetadataItem.t) -> m.ME.MetadataItem.attrs <> [])
          pane_outputs;
    } )

let split ~graphs gs =
  let gs, table =
    List.fold_left
      (fun (acc, table) (g : ME.Graph.t) ->
        let id = g.ME.Graph.id in
        if not (List.mem id graphs) then (g :: acc, table)
        else
          let nodes, infos =
            List.split (List.map (split_node ~graph:id) g.ME.Graph.nodes)
          in
          let infos =
            List.fold_left
              (fun m (i : Info.t) -> Strings.add i.Info.node i m)
              Strings.empty infos
          in
          ({ g with ME.Graph.nodes } :: acc, Strings.add id infos table))
      ([], Table.empty) gs
  in
  (List.rev gs, table)

let inline table gs =
  List.map
    (fun (g : ME.Graph.t) ->
      let id = g.ME.Graph.id in
      {
        g with
        ME.Graph.nodes =
          List.map
            (fun (n : ME.GraphNode.t) ->
              match Table.find table ~graph:id ~node:n.ME.GraphNode.id with
              | None -> n
              | Some info ->
                  let outputs =
                    List.map
                      (fun (m : ME.MetadataItem.t) ->
                        match
                          List.find_opt
                            (fun (p : ME.MetadataItem.t) ->
                              String.equal p.ME.MetadataItem.id
                                m.ME.MetadataItem.id)
                            info.Info.outputs
                        with
                        | None -> m
                        | Some p ->
                            {
                              m with
                              ME.MetadataItem.attrs =
                                m.ME.MetadataItem.attrs
                                @ p.ME.MetadataItem.attrs;
                            })
                      (Option.value n.ME.GraphNode.outputsMetadata ~default:[])
                  in
                  {
                    n with
                    ME.GraphNode.attrs =
                      Option.map
                        (fun a -> a @ info.Info.attrs)
                        n.ME.GraphNode.attrs;
                    outputsMetadata =
                      Option.map
                        (fun _ -> outputs)
                        n.ME.GraphNode.outputsMetadata;
                  })
            g.ME.Graph.nodes;
      })
    gs
