(* [Me_detail]: expression detail, and the merge (the `.ai/` model explorer design).

   The rules here are all about what {!Me_detail.apply} must REFUSE, and none of
   them is visible in a merge that happens to succeed:

   - a delta whose graph and view do not carry the key's id — the case that
     exists because the payload deliberately has no key field of its own to
     compare against;
   - a key that names no value in its parent graph, which is a valid request
     about something absent rather than a malformed one;
   - a re-request REPLACING rather than accumulating, so aggregates cannot be
     inflated by asking twice;
   - two deltas that each pass alone where the second merge does not. *)

module MR = Me_request
module ME = Model_explorer
module L = Me_limits.Limits

let limits = L.untrusted

(* A real session, from the same tiny model the export suite uses: a hand-built
   one would be a session nobody produces, and the detail rules are about
   merging into what the exporter actually emits. The two operators differ, so
   the session holds two expression graphs; [model_of "relu"] is the model
   whose two operators share one. *)
let model_of second =
  Printf.sprintf
    {|{"graph_module":{"graph":{
        "inputs":[{"as_tensor":{"name":"x"}}],
        "outputs":[{"as_tensor":{"name":"y"}}],
        "nodes":[{"target":"torch.ops.aten.relu.default",
                  "inputs":[{"name":"self","arg":{"as_tensor":{"name":"x"}},"kind":1}],
                  "outputs":[{"as_tensor":{"name":"w"}}],
                  "metadata":{}},
                 {"target":"torch.ops.aten.%s.default",
                  "inputs":[{"name":"self","arg":{"as_tensor":{"name":"w"}},"kind":1}],
                  "outputs":[{"as_tensor":{"name":"y"}}],
                  "metadata":{}}],
        "tensor_values":{"x":%s,"w":%s,"y":%s},
        "sym_int_values":{},"sym_bool_values":{},"is_single_tensor_return":true},
      "signature":{"input_specs":[{"user_input":{"arg":{"as_tensor":{"name":"x"}}}}],
                   "output_specs":[{"user_output":{"arg":{"as_tensor":{"name":"y"}}}}]},
      "module_call_graph":[]},
      "opset_version":{"aten":15},"range_constraints":{},
      "schema_version":{"major":8,"minor":5}}|}
    second
    {|{"dtype":7,"sizes":[{"as_int":1},{"as_int":4}],"requires_grad":false,"device":{"type":"cpu"},"strides":[{"as_int":4},{"as_int":1}],"storage_offset":{"as_int":0},"layout":7}|}
    {|{"dtype":7,"sizes":[{"as_int":1},{"as_int":4}],"requires_grad":false,"device":{"type":"cpu"},"strides":[{"as_int":4},{"as_int":1}],"storage_offset":{"as_int":0},"layout":7}|}
    {|{"dtype":7,"sizes":[{"as_int":1},{"as_int":4}],"requires_grad":false,"device":{"type":"cpu"},"strides":[{"as_int":4},{"as_int":1}],"storage_offset":{"as_int":0},"layout":7}|}

let model = model_of "tanh"

let session_of ?(model = model) ~limits () =
  Err.or_raise ~pp_error:Me_export.pp_error
    (Me_export.session ~limits
       ~options:
         {
           Me_export.Options.stages = Me_session.Capability.all_stages;
           fold = false;
           verify_symbolic = None;
           name = "tiny";
           source_bytes = Int64.of_int (String.length model);
           source_sha256 = None;
         }
       ~bytes:model)

let session = session_of ~limits ()
let kernel_id = Me_ids.graph Me_ids.Layer.Kernel 0

(* The value nodes the kernel graph actually offers -- read off the session, not
   guessed, so the fixture cannot drift from the projection. *)
let kernel_value_nodes s =
  List.concat_map
    (fun (c : ME.GraphCollection.t) ->
      List.concat_map
        (fun (g : ME.Graph.t) ->
          if String.equal g.ME.Graph.id kernel_id then
            List.filter_map
              (fun (n : ME.GraphNode.t) ->
                let id = n.ME.GraphNode.id in
                if String.length id > 1 && id.[0] = 'v' then
                  int_of_string_opt (String.sub id 1 (String.length id - 1))
                else None)
              g.ME.Graph.nodes
          else [])
        c.ME.GraphCollection.graphs)
    s.Me_session.Session.graph_collections

let%expect_test "the kernel graph offers value nodes to ask about" =
  Printf.printf "%s\n"
    (String.concat " " (List.map string_of_int (kernel_value_nodes session)));
  [%expect {| 1 2 |}]

let operator_key node =
  Err.or_raise ~pp_error:MR.Request.pp_error
    (MR.Detail_key.create_operator ~limits ~parent_graph:"g/native/001"
       ~node:(Graph_ir.Node_id.of_int node))

let key ?(parent = kernel_id) v =
  Err.or_raise ~pp_error:MR.Request.pp_error
    (MR.Detail_key.create ~limits ~parent_graph:parent
       ~value:(Graph_ir.Tensor_id.of_int v))

let collection = "mltorch:tiny"

let delta ?graph ?view k =
  let id = MR.Detail_key.id k in
  {
    Me_detail.Delta.schema_version = 1;
    collection;
    graph =
      Option.value graph
        ~default:
          (ME.Graph.create ~id
             ~nodes:
               [
                 ME.GraphNode.create ~id:"e0" ~label:"const 1" ~namespace:""
                   ~incomingEdges:[] ~outputsMetadata:[] ();
               ]
             ());
    view =
      Option.value view
        ~default:
          {
            Me_session.View.id;
            label = "expression";
            kind = Me_session.View.Stage Me_session.Capability.Kernel;
            collection;
            graph = id;
          };
    node_data = [];
    diagnostics = [];
  }

let pp ppf r =
  Core.Pretty.err_result
    ~ok:(fun ppf (s : Me_session.Session.t) ->
      Fmt.pf ppf "graphs=%d views=%d"
        (List.length
           (List.concat_map
              (fun (c : ME.GraphCollection.t) -> c.ME.GraphCollection.graphs)
              s.Me_session.Session.graph_collections))
        (List.length s.Me_session.Session.views))
    ~error:Me_detail.pp_error ppf r

(* --- two details, then a replacement --- *)

let%expect_test "two details on two different value nodes" =
  let values = kernel_value_nodes session in
  let a = key (List.nth values 0) and b = key (List.nth values 1) in
  let after_a = Me_detail.apply ~key:a ~limits session (delta a) in
  Format.printf "one   %a@." pp after_a;
  (match after_a with
  | Error _ -> ()
  | Ok s ->
      Format.printf "two   %a@." pp (Me_detail.apply ~key:b ~limits s (delta b)));
  [%expect {|
    one   graphs=9 views=9
    two   graphs=10 views=10 |}]

let%expect_test "an operator detail links its canonical Native parent" =
  let k = operator_key 0 in
  Format.printf "%a@." pp (Me_detail.apply ~key:k ~limits session (delta k));
  [%expect {| graphs=9 views=9 |}]

let%expect_test "an operator detail also links its Stage and Kernel values" =
  let stage_id = Me_ids.graph Me_ids.Layer.Symbolic 0 in
  let k = operator_key 0 in
  let linked =
    Err.or_raise ~pp_error:Me_detail.pp_error
      (Me_detail.apply ~key:k ~limits session (delta k))
  in
  List.iter
    (fun (c : ME.GraphCollection.t) ->
      List.iter
        (fun (g : ME.Graph.t) ->
          if
            String.equal g.ME.Graph.id stage_id
            || String.equal g.ME.Graph.id kernel_id
          then
            List.iter
              (fun (n : ME.GraphNode.t) ->
                let origin =
                  List.find_map
                    (fun (attr : ME.NodeAttribute.t) ->
                      if
                        String.equal attr.ME.NodeAttribute.key
                          "canonical_native_node"
                      then
                        match attr.ME.NodeAttribute.value with
                        | ME.NodeAttributeValue.Str value -> Some value
                        | ME.NodeAttributeValue.NodeIds _
                        | ME.NodeAttributeValue.NodeWithAttrs _ ->
                            None
                      else None)
                    (Option.value n.ME.GraphNode.attrs ~default:[])
                in
                if origin = Some "n0" then
                  Fmt.pr "%s %s -> [%s]@." g.ME.Graph.id n.ME.GraphNode.id
                    (String.concat " "
                       (Option.value n.ME.GraphNode.subgraphIds ~default:[])))
              g.ME.Graph.nodes)
        c.ME.GraphCollection.graphs)
    linked.Me_session.Session.graph_collections;
  [%expect
    {|
    g/symbolic/000 v1 -> [expr/g/native/001/n0 expr/s/86e77f6ab482de3f885304cef9ddea05]
    g/kernel/000 v1 -> [expr/g/native/001/n0 expr/s/86e77f6ab482de3f885304cef9ddea05] |}]

let%expect_test "re-requesting one REPLACES it" =
  (* Aggregates are counted over what is installed, so an accumulating merge
     would let a caller inflate them by asking twice. The graph and the view
     carry the same id, so one predicate removes both. *)
  let a = key (List.hd (kernel_value_nodes session)) in
  let once =
    Err.or_raise ~pp_error:Me_detail.pp_error
      (Me_detail.apply ~key:a ~limits session (delta a))
  in
  Format.printf "once  %a@." pp (Ok once);
  Format.printf "twice %a@." pp (Me_detail.apply ~key:a ~limits once (delta a));
  [%expect {|
    once  graphs=9 views=9
    twice graphs=9 views=9 |}]

let%expect_test "the initial session already links the parent node" =
  (* The canonical operator detail is part of the initial session, so the
     Stage/Kernel value starts with its native Model Explorer link. A later
     value delta remains an additional, independently keyed link. *)
  let a = key (List.hd (kernel_value_nodes session)) in
  let node =
    Me_ids.value_node
      (Graph_ir.Tensor_id.of_int (List.hd (kernel_value_nodes session)))
  in
  let show label (s : Me_session.Session.t) =
    List.iter
      (fun (c : ME.GraphCollection.t) ->
        List.iter
          (fun (g : ME.Graph.t) ->
            if String.equal g.ME.Graph.id kernel_id then
              List.iter
                (fun (n : ME.GraphNode.t) ->
                  if String.equal n.ME.GraphNode.id node then
                    Printf.printf "%-7s %s -> %s\n" label node
                      (Core.Pretty.to_string
                         (Core.Pretty.option_or ~none:"absent" (fun ppf l ->
                              Fmt.pf ppf "[%s]" (String.concat " " l)))
                         n.ME.GraphNode.subgraphIds))
                g.ME.Graph.nodes)
          c.ME.GraphCollection.graphs)
      s.Me_session.Session.graph_collections
  in
  show "before" session;
  show "after"
    (Err.or_raise ~pp_error:Me_detail.pp_error
       (Me_detail.apply ~key:a ~limits session (delta a)));
  [%expect
    {|
    before  v1 -> [expr/s/86e77f6ab482de3f885304cef9ddea05]
    after   v1 -> [expr/g/kernel/000/t1/t1 expr/s/86e77f6ab482de3f885304cef9ddea05] |}]

let%expect_test "operators with one computation share one graph" =
  (* relu(x) and relu(w) differ only in the tensor they read, which the graph
     names by operand slot. So the session holds ONE expression graph, linked
     from both canonical operators and from each one's Stage and Kernel value,
     and it names no tensor or operator of either. *)
  let s = session_of ~model:(model_of "relu") ~limits () in
  let graphs =
    List.concat_map
      (fun (c : ME.GraphCollection.t) -> c.ME.GraphCollection.graphs)
      s.Me_session.Session.graph_collections
  in
  List.iter
    (fun (g : ME.Graph.t) ->
      if String.starts_with ~prefix:"expr/" g.ME.Graph.id then begin
        Format.printf "%s@." g.ME.Graph.id;
        List.iter
          (fun (p : ME.Graph.t) ->
            List.iter
              (fun (n : ME.GraphNode.t) ->
                if
                  List.mem g.ME.Graph.id
                    (Option.value n.ME.GraphNode.subgraphIds ~default:[])
                then
                  Format.printf "  from %s %s@." p.ME.Graph.id n.ME.GraphNode.id)
              p.ME.Graph.nodes)
          graphs;
        List.iter
          (fun (n : ME.GraphNode.t) ->
            let l = n.ME.GraphNode.label in
            if
              List.mem l [ "operator"; "output 0" ]
              || String.starts_with ~prefix:"load" l
            then Format.printf "  node %s@." l)
          g.ME.Graph.nodes
      end)
    graphs;
  [%expect
    {|
    expr/s/86e77f6ab482de3f885304cef9ddea05
      from g/native/001 n0
      from g/native/001 n1
      from g/symbolic/000 v1
      from g/symbolic/000 v2
      from g/kernel/000 v1
      from g/kernel/000 v2
      node operator
      node output 0
      node load in0
      node load in0 |}]

(* --- what it refuses --- *)

let%expect_test "a delta whose ids are not the key's" =
  (* The payload carries NO key of its own, so this is the only check that can
     catch a shell announcing key A with a payload for key B -- and it works
     because the validated key arrives as an argument rather than in the
     document. *)
  let values = kernel_value_nodes session in
  let a = key (List.nth values 0) and b = key (List.nth values 1) in
  let mismatched =
    { (delta a) with Me_detail.Delta.graph = (delta b).Me_detail.Delta.graph }
  in
  Format.printf "%a@." pp (Me_detail.apply ~key:a ~limits session mismatched);
  [%expect {| the delta's graph and view do not carry the key's id |}]

let%expect_test "a key naming no value in that graph" =
  (* Well-formed, and about something absent -- which is a different fact from a
     malformed key and carries a different code on the wire. *)
  Format.printf "absent value %a@." pp
    (let k = key 9999 in
     Me_detail.apply ~key:k ~limits session (delta k));
  Format.printf "absent graph %a@." pp
    (let k =
       key ~parent:"g/native/000" (List.hd (kernel_value_nodes session))
     in
     Me_detail.apply ~key:k ~limits session (delta k));
  [%expect
    {|
    absent value the key names no value in that graph
    absent graph the key names no value in that graph |}]

(* The eager expression graphs degrade at the aggregate ceilings instead of
   failing the session on the graph that crosses them: what fits is installed
   and one diagnostic records the rest. *)
let session_with tight =
  Me_export.session ~limits:tight
    ~options:
      {
        Me_export.Options.stages = Me_session.Capability.all_stages;
        fold = false;
        verify_symbolic = None;
        name = "tiny";
        source_bytes = Int64.of_int (String.length model);
        source_sha256 = None;
      }
    ~bytes:model

let%expect_test "the initial details degrade at the aggregate ceilings" =
  let all_graphs s =
    List.concat_map
      (fun (c : ME.GraphCollection.t) -> c.ME.GraphCollection.graphs)
      s.Me_session.Session.graph_collections
  in
  let detail_count s =
    List.length
      (List.filter
         (fun (g : ME.Graph.t) ->
           String.starts_with ~prefix:"expr/" g.ME.Graph.id)
         (all_graphs s))
  in
  let baseline = session in
  let total = List.length (all_graphs baseline) in
  let details = detail_count baseline in
  Format.printf "graphs=%d details=%d@." total details;
  let show label tight =
    let tight = Err.or_raise ~pp_error:Me_limits.pp_error tight in
    match session_with tight with
    | Error e ->
        Format.printf "%s: %a@." label Me_export.pp_error (Err.Error.kind e)
    | Ok s ->
        let omitted =
          List.filter
            (fun (d : Me_limits.Diagnostic.t) ->
              d.Me_limits.Diagnostic.code = Me_limits.Diagnostic.Code.Over_limit)
            s.Me_session.Session.diagnostics
        in
        Format.printf "%s: graphs=%d details=%d omitted-diagnostics=%d@." label
          (List.length (all_graphs s))
          (detail_count s) (List.length omitted)
  in
  show "detail ceiling = details" (L.create ~max_detail_graphs:details limits);
  show "detail ceiling = 1" (L.create ~max_detail_graphs:1 limits);
  show "graph ceiling = total" (L.create ~max_graphs:total limits);
  show "graph ceiling = total - 1" (L.create ~max_graphs:(total - 1) limits);
  show "graph ceiling = no room" (L.create ~max_graphs:(total - details) limits);
  [%expect
    {|
    graphs=8 details=2
    detail ceiling = details: graphs=8 details=2 omitted-diagnostics=0
    detail ceiling = 1: graphs=7 details=1 omitted-diagnostics=1
    graph ceiling = total: graphs=8 details=2 omitted-diagnostics=0
    graph ceiling = total - 1: graphs=7 details=1 omitted-diagnostics=1
    graph ceiling = no room: graphs=6 details=0 omitted-diagnostics=1 |}]

let%expect_test "the initial details degrade at the session byte ceiling" =
  (* The graph ceilings above count graphs, not bytes, so a model whose
     expression graphs are large reached [encode_bounded] over
     [max_session_bytes] and had no session at all. *)
  let encoded s =
    Err.or_raise ~pp_error:Me_export.pp_error
      (Me_export.encode_bounded ~max_bytes:max_int Me_session.Session.jsont s)
    |> String.length
  in
  let ok tight =
    Err.or_raise ~pp_error:Me_export.pp_error
      (session_with (Err.or_raise ~pp_error:Me_limits.pp_error tight))
  in
  let details s =
    List.length
      (List.filter
         (fun (v : Me_session.View.t) ->
           String.starts_with ~prefix:"expr/" v.Me_session.View.id)
         s.Me_session.Session.views)
  in
  let full = encoded session in
  let bare =
    let total =
      List.length
        (List.concat_map
           (fun (c : ME.GraphCollection.t) -> c.ME.GraphCollection.graphs)
           session.Me_session.Session.graph_collections)
    in
    encoded (ok (L.create ~max_graphs:(total - details session) limits))
  in
  let show label bytes =
    let s = ok (L.create ~max_session_bytes:bytes limits) in
    Format.printf "%s: details=%d fits=%b@." label (details s)
      (encoded s <= bytes)
  in
  show "bytes = full" full;
  show "bytes = full - 1" (full - 1);
  show "bytes = no details" bare;
  show "bytes = below no details" (bare - 1);
  [%expect
    {|
    bytes = full: details=2 fits=true
    bytes = full - 1: details=1 fits=true
    bytes = no details: details=0 fits=true
    bytes = below no details: details=0 fits=false
    |}]

(* --- the expression graph --- *)

let%expect_test "an expression becomes one node per AST node" =
  let body =
    Expr.Value.add
      (Expr.Value.mul (Expr.Value.const 2.) (Expr.Value.const 3.))
      (Expr.Value.round_f32 (Expr.Value.const 4.))
  in
  let v =
    {
      Kernel.Value.id = Graph_ir.Tensor_id.of_int 7;
      sg =
        Tensor_sig.create
          ~id:(Graph_ir.Tensor_id.of_int 7)
          ~name:""
          ~shape:(Vec6.shape ~n:1 ~t:1 ~d:1 ~h:1 ~w:1 ~c:1)
          ~fmt:(Payload.Fmt Payload.F32) ();
      computation = Region_group.Ref.Solo (Region_program.pixel body);
      result = Kernel.Result_conversion.Round_f32;
    }
  in
  Format.printf "%a@."
    (Core.Pretty.err_result
       ~ok:(fun ppf (g : ME.Graph.t) ->
         Fmt.pf ppf "%s@\n%a" g.ME.Graph.id
           (Fmt.list ~sep:(Fmt.any "@\n") (fun ppf (n : ME.GraphNode.t) ->
                Fmt.pf ppf "  %-3s %-9s from [%s]" n.ME.GraphNode.id
                  n.ME.GraphNode.label
                  (String.concat " "
                     (List.map
                        (fun (e : ME.IncomingEdge.t) ->
                          e.ME.IncomingEdge.sourceNodeId)
                        (Option.value n.ME.GraphNode.incomingEdges ~default:[])))))
           g.ME.Graph.nodes)
       ~error:Me_detail.pp_error)
    (Me_detail.of_value ~limits ~key:(key 7) v);
  [%expect
    {|
    expr/g/kernel/000/t7/t7
      e0  round_f32 from []
      e1  region    from [e0]
      e2  emitter   from [e1]
      e3  +         from [e2]
      e4  *         from [e3]
      e5  const 2   from [e4]
      e6  const 3   from [e4]
      e7  round_f32 from [e3]
      e8  const 4   from [e7] |}]

let%expect_test "the size ceiling is checked BEFORE the walk" =
  let tight =
    Err.or_raise ~pp_error:Me_limits.pp_error
      (L.create ~max_detail_nodes:2 limits)
  in
  let body = Expr.Value.add (Expr.Value.const 1.) (Expr.Value.const 2.) in
  let v =
    {
      Kernel.Value.id = Graph_ir.Tensor_id.of_int 7;
      sg =
        Tensor_sig.create
          ~id:(Graph_ir.Tensor_id.of_int 7)
          ~name:""
          ~shape:(Vec6.shape ~n:1 ~t:1 ~d:1 ~h:1 ~w:1 ~c:1)
          ~fmt:(Payload.Fmt Payload.F32) ();
      computation = Region_group.Ref.Solo (Region_program.pixel body);
      result = Kernel.Result_conversion.Round_f32;
    }
  in
  Format.printf "%a@."
    (Core.Pretty.err_result ~ok:(Fmt.any "built") ~error:Me_detail.pp_error)
    (Me_detail.of_value ~limits:tight ~key:(key 7) v);
  [%expect {| detail expressionNodes = 3 is over the ceiling |}]

let%expect_test "a Region detail includes its locals and emitter" =
  let partition =
    Err.or_raise ~pp_error:Region_partition.pp_error
      (Region_partition.of_whole_axes [ Expr.Axis.C ])
  in
  let program =
    Err.or_raise ~pp_error:Region_program.pp_error
      (Region_program.Builder.run
         (Region_program.Builder.scalar (Expr.Value.const 2.) (fun local ->
              Region_program.Builder.finish ~max_size:16 ~max_depth:8 ~partition
                ~output:(Expr.Value.add local (Expr.Value.const 1.)))))
  in
  let v =
    {
      Kernel.Value.id = Graph_ir.Tensor_id.of_int 7;
      sg =
        Tensor_sig.create
          ~id:(Graph_ir.Tensor_id.of_int 7)
          ~name:""
          ~shape:(Vec6.shape ~n:1 ~t:1 ~d:1 ~h:1 ~w:1 ~c:2)
          ~fmt:(Payload.Fmt Payload.F32) ();
      computation = Region_group.Ref.Solo program;
      result = Kernel.Result_conversion.Round_f32;
    }
  in
  let graph =
    Err.or_raise ~pp_error:Me_detail.pp_error
      (Me_detail.of_value ~limits ~key:(key 7) v)
  in
  List.iter
    (fun (n : ME.GraphNode.t) ->
      Printf.printf "%s %s\n" n.ME.GraphNode.id n.ME.GraphNode.label)
    graph.ME.Graph.nodes;
  [%expect
    {|
    e0 round_f32
    e1 region
    e2 local l0
    e3 l0
    e4 const 2
    e5 emitter
    e6 +
    e7 local
    e8 const 1 |}]
