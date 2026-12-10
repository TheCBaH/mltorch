(* Model bytes in, session document out. See the .mli.

   This file is now the public entry points only: Options, load, session,
   detail, handle. Small independent helpers (format detection, the error
   vocabulary, encode_bounded, the staged/shape types) live in
   me_export_types.ml, and the two shape-construction functions in
   me_export_shape.ml.. *)

type source_format = Me_export_types.source_format = Model_json | Pt2_archive

let detect = Me_export_types.detect

type error = Me_export_types.error

let pp_error = Me_export_types.pp_error
let diagnostic_code = Me_export_types.diagnostic_code
let encode_bounded = Me_export_types.encode_bounded

open Me_export_types
open Me_export_shape

(* --- the two loaders ----------------------------------------------------- *)

module Options = struct
  type t = {
    stages : Me_session.Capability.graph_stage list;
        (** {!session} only -- {!detail} reaches the kernel through its own
            smaller pipeline and does not read this field. *)
    fold : bool;
    verify_symbolic : Map_verify.Effort.t option;
    name : string;
    source_bytes : int64;
    source_sha256 : string option;
  }
end

(* Both end at a [Pt2_native_graph.t], which is what [transform_lowered] takes:
   the archive is a prerequisite of binding payloads and of nothing else, so a
   payload-free [model.json] reaches the same pipeline.

   The PROGRAM comes back too, not only what was lowered from it -- the source
   view is a projection of the exported graph itself, and it is the one stage
   that survives a lowering failure. And the lowering comes back as a RESULT
   rather than short-circuiting: a model this repository cannot lower is an
   ordinary outcome the capability matrix has a row for. *)
let classify_lowering result =
  match result with
  | Ok lowered -> Err.return (Ok lowered)
  | Error e -> (
      let detail =
        Core.Pretty.to_string Native_interp.pp_error (Err.Error.kind e)
      in
      match Me_classify.lowering (Err.Error.kind e) with
      | Me_classify.Unavailable reason -> Err.return (Error (reason, detail))
      | Me_classify.Fatal -> Err.fail (`Lowering (Err.Error.kind e)))

let load ~empty_caches ~limits ~bytes =
  let normalize program =
    match empty_caches with
    | None -> Err.return program
    | Some report ->
        let* program, normalization =
          wrap
            (fun e -> `Lowering e)
            (Native_interp.normalize_empty_caches program)
        in
        report normalization;
        Err.return program
  in
  let* format = detect ~bytes in
  match format with
  | Pt2_archive ->
      let* archive =
        wrap
          (fun e -> `Archive e)
          (Pt2_archive.of_string ~limits:limits.Me_limits.Limits.zip
             ~name:"model.pt2" bytes)
      in
      let* () =
        match empty_caches with
        | None -> Err.return ()
        | Some _ -> Err.fail `Unrecognised_format
      in
      let* lowering = classify_lowering (Native_interp.lower_archive archive) in
      Err.return
        ( Pt2_archive.program archive,
          lowering,
          Me_session.Model_summary.Pt2,
          Some archive )
  | Model_json ->
      let* program =
        Jsont_bytesrw.decode_string Pytorch_types.ExportedProgram.jsont bytes
        |> Err.import ~pos:__POS__ (fun e -> `Model_json_decode e)
      in
      let* program = normalize program in
      let* lowering = classify_lowering (Native_interp.lower program) in
      Err.return (program, lowering, Me_session.Model_summary.Json, None)

(* --- the session --------------------------------------------------------- *)

let split_at n xs =
  let rec go n acc = function
    | x :: rest when n > 0 -> go (n - 1) (x :: acc) rest
    | rest -> (List.rev acc, rest)
  in
  go n [] xs

(* The encoded length of [v], or [None] once it passes [max_bytes]. *)
let encoded_length ~max_bytes jsont v =
  match encode_bounded ~max_bytes jsont v with
  | Ok json -> Some (String.length json)
  | Error _ -> None

(* What installing [d] adds to a session, short of the [subGraphIds] links
   [Me_detail.apply] writes onto existing nodes: its graph, view, node data and
   diagnostics, each with the separator a list entry carries. An estimate, not
   a bound — [fit_details] verifies against the real encoding. *)
let detail_bytes ~max_bytes (d : Me_detail.Delta.t) =
  let entry jsont v = Option.map succ (encoded_length ~max_bytes jsont v) in
  List.fold_left
    (fun acc n ->
      match (acc, n) with Some a, Some b -> Some (a + b) | _ -> None)
    (Some 0)
    (entry Model_explorer.Graph.jsont d.Me_detail.Delta.graph
     :: entry Me_session.View.jsont d.Me_detail.Delta.view
     :: List.map
          (entry Me_session.Node_data_set.jsont)
          d.Me_detail.Delta.node_data
    @ List.map (entry Me_limits.Diagnostic.jsont) d.Me_detail.Delta.diagnostics
    )

(* The eager details are bounded by [max_session_bytes] as well as by the graph
   ceilings: a session over it is refused whole at encoding, so a model whose
   expression graphs outgrow it would otherwise have no session at all. Installs
   the longest prefix of [candidates] whose estimated bytes fit the room the
   detail-free session leaves, then checks the real encoding and sheds from the
   tail until it fits. [install] builds the session from the details it is
   given. *)
let fit_details ~limits ~install candidates =
  let max_bytes = limits.Me_limits.Limits.max_session_bytes in
  let* base = install [] in
  match encoded_length ~max_bytes Me_session.Session.jsont base with
  | None -> Err.return base
  | Some base_bytes ->
      let rec take room acc = function
        | ((_, d) as x) :: rest -> (
            match detail_bytes ~max_bytes:room d with
            | Some b when b <= room -> take (room - b) ((x, b) :: acc) rest
            | _ -> List.rev acc)
        | [] -> List.rev acc
      in
      (* Drops from the tail until the estimates dropped cover [over]: at
         least one, so [settle] terminates. *)
      let shed over fitted =
        let rec go dropped = function
          | (_, b) :: rest when dropped < over -> go (dropped + b) rest
          | rest -> List.rev rest
        in
        go 0 (List.rev fitted)
      in
      let rec settle = function
        | [] -> Err.return base
        | fitted -> (
            let* session = install (List.map fst fitted) in
            match
              encoded_length ~max_bytes:Me_limits.Hard.max_session_bytes
                Me_session.Session.jsont session
            with
            | Some n when n <= max_bytes -> Err.return session
            | Some n -> settle (shed (n - max_bytes) fitted)
            | None -> settle [])
      in
      settle (take (max_bytes - base_bytes) [] candidates)

let session_parts ~empty_caches ~limits ~(options : Options.t) ~bytes =
  let* () =
    let n = Int64.of_int (String.length bytes) in
    if Int64.compare n (max_bytes_for ~limits bytes) > 0 then
      Err.fail (`Too_large n)
    else Err.return ()
  in
  let* program, lowering, source_kind, archive =
    load ~empty_caches ~limits ~bytes
  in
  let graph_module = program.Pytorch_types.ExportedProgram.graph_module in
  let pt2_graph = graph_module.Pytorch_types.GraphModule.graph in
  let* source =
    wrap (fun e -> `Source_view e) (Me_source.graph ~limits graph_module)
  in
  let source_id = source.Model_explorer.Graph.id in
  let* label =
    wrap
      (fun e -> `Identifier e)
      (Me_ids.collection ~limits options.Options.name)
  in
  let source_view =
    {
      Me_session.View.id = "v/source";
      label = "Exported Program";
      kind = Me_session.View.Stage Me_session.Capability.Source;
      collection = label;
      graph = source_id;
    }
  in
  let* shape =
    match lowering with
    | Error (reason, detail) ->
        Err.return
          (unlowered_shape ~stages:options.Options.stages ~source ~source_id
             ~source_view ~reason ~detail)
    | Ok lowered ->
        lowered_shape ~limits ~label ~source ~source_id ~source_view ~pt2_graph
          ~source_kind ~fold:options.Options.fold
          ~verify_symbolic:options.Options.verify_symbolic ~archive
          ~stages:options.Options.stages lowered
  in
  (* The stage graphs' pane-only metadata leaves the session here, BEFORE the
     expression graphs are fitted, so the room they are fitted into is the
     split session's. *)
  let graphs, node_info =
    Me_node_info.split
      ~graphs:
        (List.filter_map
           (fun (v : Me_session.View.t) ->
             match v.Me_session.View.kind with
             | Me_session.View.Stage _ -> Some v.Me_session.View.graph
             | Me_session.View.Compare | Me_session.View.Detail _
             | Me_session.View.Flow ->
                 None)
           shape.views)
      shape.graphs
  in
  let collection = Model_explorer.GraphCollection.create ~label ~graphs () in
  (* One expression graph per distinct computation is eager, but a model with
     more of them than the graph ceilings or the session bytes leave room for
     would otherwise fail the whole session on the graph that crosses them.
     Install what fits and say how many operators were left without one;
     [detail] serves each of those on demand. *)
  let candidates, _ =
    let room =
      min limits.Me_limits.Limits.max_detail_graphs
        (limits.Me_limits.Limits.max_graphs - List.length shape.graphs)
    in
    split_at (max 0 room) shape.details
  in
  let operators keyed =
    List.fold_left (fun n (keys, _) -> n + List.length keys) 0 keyed
  in
  let total_operators = operators shape.details in
  (* A diagnostic per unavailable-with-a-reason capability. The vector already
     says WHICH rows are missing; a diagnostic is what carries the free-text
     detail, bounded, in the one type that crosses every boundary here. *)
  let diagnostics ~omitted =
    List.filter_map
      (fun (c : Me_session.Capability.t) ->
        match c.Me_session.Capability.status with
        | Me_session.Capability.Unavailable { reason; detail = Some detail } ->
            Some
              (Me_limits.Diagnostic.create ~limits ~graph:source_id
                 (Me_classify.diagnostic_code reason)
                 detail)
        | _ -> None)
      shape.capabilities
    @ shape.diagnostics
    @
    match omitted with
    | 0 -> []
    | n ->
        [
          Me_limits.Diagnostic.create ~limits ~graph:source_id
            Me_limits.Diagnostic.Code.Over_limit
            (Fmt.str "%d of %d operators have no installed expression graph" n
               total_operators);
        ]
  in
  let install details =
    let diagnostics =
      diagnostics ~omitted:(total_operators - operators details)
    in
    let session =
      {
        Me_session.Session.schema_version = 1;
        producer = { Me_session.Producer.tool = "mltorch"; session_schema = 1 };
        model =
          {
            Me_session.Model_summary.name = options.Options.name;
            (* the DETECTED kind, not a declared one: [--fold] on a
               payload-free model.json is decided by what the bytes are *)
            source_kind;
            source_bytes = options.Options.source_bytes;
            source_sha256 = options.Options.source_sha256;
            pt2_graph_count = 1;
            op_targets = op_targets pt2_graph;
          };
        graph_collections = [ collection ];
        views = shape.views;
        comparisons = shape.comparisons;
        node_data_sets = shape.node_data_sets;
        flow = shape.flow;
        capabilities = shape.capabilities;
        diagnostics;
        default_view = shape.default_view;
      }
    in
    let* () =
      wrap (fun e -> `Document e) (Me_session.Session.validate ~limits session)
    in
    Err.List.fold_left
      (fun session (keys, (detail : Me_detail.Delta.t)) ->
        wrap
          (fun e -> `Detail e)
          (Me_detail.apply_shared ~keys
             ~id:detail.Me_detail.Delta.graph.Model_explorer.Graph.id ~limits
             session detail))
      session details
  in
  let+ session = fit_details ~limits ~install candidates in
  (session, node_info)

let session_with_empty_caches ~empty_caches ~limits ~options ~bytes =
  let+ session, _ = session_parts ~empty_caches ~limits ~options ~bytes in
  session

let session_and_node_info ~limits ~options ~bytes =
  session_parts ~empty_caches:None ~limits ~options ~bytes

let session ~limits ~options ~bytes =
  let+ session, _ = session_and_node_info ~limits ~options ~bytes in
  session

(* --- one value's expression ---------------------------------------------- *)

(* A SMALLER pipeline than [session]'s, on purpose. A detail needs the kernel
   and nothing else -- no source view, no comparisons, no flow -- so projecting
   all of that to reach one value would make the on-demand path pay for the
   eager one it was introduced to avoid.

   It re-lowers rather than caching, which is what "self-contained request"
   means: the worker holds no session between requests, so there is nothing that
   could be stale. *)
(* The canonical graph both [detail] and [canonical_bundle] start from: size
   check, load, lowering, optional constant folding, the canonical pipeline.
   One import path, so a lowering the inspector shows is the graph a detail
   expression was read from. *)
let canonical ~limits ~(options : Options.t) ~bytes =
  let* () =
    let n = Int64.of_int (String.length bytes) in
    if Int64.compare n (max_bytes_for ~limits bytes) > 0 then
      Err.fail (`Too_large n)
    else Err.return ()
  in
  let* _, lowering, _, archive = load ~empty_caches:None ~limits ~bytes in
  let* lowered =
    match lowering with
    | Ok l -> Err.return l
    | Error (reason, _) ->
        (* The one row that cannot become a capability here: a request about
           a model that does not lower is asking for something that was never
           offered, and the session it would have been offered by already
           said so. *)
        ignore reason;
        Err.fail `Unsupported_detail_key
  in
  let* constants =
    match (options.Options.fold, archive) with
    | false, _ | _, None -> Err.return Graph_ir.Tensor_id.Map.empty
    | true, Some archive ->
        wrap (fun e -> `Lowering e) (Native_interp.preload archive lowered)
  in
  wrap
    (fun e -> `Lowering e)
    (Native_interp.transform_lowered ~constants lowered
       ~passes:(passes ~fold:options.Options.fold))

let canonical_bundle_with ~activation ~dialect ~limits ~options ~bytes =
  let* transformed = canonical ~limits ~options ~bytes in
  let (Native_interp.Transformed t) = transformed in
  match dialect with
  | Lowering_key.Dialect.Native ->
      wrap (fun e -> `Bundle e) (Loop_ir.Loop_bundle.build ~activation t.graph)
  | Lowering_key.Dialect.Native4d ->
      (* The session projects the same conversion, from the same canonical
         graph, so a node id here is the one its Native4D view shows. *)
      let* snapshot = wrap (fun e -> `View e) (Snapshot.create t.graph) in
      let (Snapshot.Pack src) = snapshot in
      let* (Native4d.Lower.Pack r) =
        wrap
          (fun e -> `Native4d e)
          (Native4d.Lower.convert ~constants:t.constants
             ~constant_store:t.constant_store src)
      in
      wrap
        (fun e -> `Native4d_bundle e)
        (Loop_native4d.build ~activation (Native4d.Lower.graph r))

let canonical_bundle =
  canonical_bundle_with ~activation:Activation_policy.Reference

let detail ~limits ~(options : Options.t) ~key ~bytes =
  let* transformed = canonical ~limits ~options ~bytes in
  let (Native_interp.Transformed t) = transformed in
  let stage_program = Eval_symbolic.run t.graph in
  let* graph =
    match Me_request.Detail_key.value key with
    | Some value ->
        let* kernel =
          wrap
            (fun e -> `Kernel e)
            (Kernel_adapt.of_stage_program stage_program)
        in
        let* value =
          Err.of_option `Unsupported_detail_key (Kernel.value kernel value)
        in
        wrap (fun e -> `Value_graph e) (Me_detail.of_value ~limits ~key value)
    | None -> (
        match Me_request.Detail_key.operator_node key with
        | None -> Err.fail `Unsupported_detail_key
        | Some node_id ->
            let node =
              List.find_opt
                (fun (node : Graph_ir.node) ->
                  Graph_ir.Node_id.equal node.id node_id)
                t.graph.Graph_ir.Graph.nodes
            in
            let* node = Err.of_option `Unsupported_detail_key node in
            let stage id =
              List.find_opt
                (fun (stage : Stage_program.Stage.t) ->
                  Graph_ir.Tensor_id.equal stage.id id)
                stage_program.Stage_program.stages
            in
            let i64_stage id =
              List.find_opt
                (fun (st : Stage_program.Stage_i64.t) ->
                  Graph_ir.Tensor_id.equal st.Stage_program.Stage_i64.id id)
                stage_program.Stage_program.stages_i64
            in
            let kernel = Kernel_adapt.of_stage_program stage_program in
            let kernel_available = Result.is_ok kernel in
            let fallback (stage : Stage_program.Stage.t) =
              {
                Kernel.Value.id = stage.id;
                sg = stage.sg;
                computation = stage.computation;
                result = Kernel.Result_conversion.Round_f32;
              }
            in
            let* values =
              Err.List.map
                (fun output ->
                  match stage output with
                  | Some stage ->
                      Err.return
                        (match kernel with
                        | Ok kernel ->
                            Option.value ~default:(fallback stage)
                              (Kernel.value kernel stage.id)
                        | Error _ -> fallback stage)
                  | None -> (
                      match i64_stage output with
                      | Some st ->
                          Err.return (Me_detail.display_of_i64_stage st)
                      | None -> Err.fail `Unsupported_detail_key))
                node.Graph_ir.Node.outputs
            in
            let* graph =
              wrap
                (fun e -> `Value_graph e)
                (Me_detail.of_operator ~limits
                   ~id:(Me_request.Detail_key.id key)
                   ~operands:(Graph_ir.operands node.Graph_ir.Node.op)
                   ~outputs:values ())
            in
            let graph =
              if kernel_available then graph
              else
                {
                  graph with
                  Model_explorer.Graph.nodes =
                    List.map
                      (fun (node : Model_explorer.GraphNode.t) ->
                        if
                          String.length node.id > 3
                          && String.sub node.id (String.length node.id - 3) 3
                             = "/e0"
                        then
                          {
                            node with
                            Model_explorer.GraphNode.label =
                              "kernel boundary unavailable";
                          }
                        else node)
                      graph.nodes;
                }
            in
            Err.return graph)
  in
  let* collection =
    wrap
      (fun e -> `Identifier e)
      (Me_ids.collection ~limits options.Options.name)
  in
  Err.return
    {
      Me_detail.Delta.schema_version = 1;
      collection;
      graph;
      view =
        {
          Me_session.View.id = Me_request.Detail_key.id key;
          label = "expression";
          kind =
            Me_session.View.Detail
              {
                parent_graph = Me_request.Detail_key.parent_graph key;
                parent_node = Me_request.Detail_key.session_node key;
              };
          collection;
          graph = Me_request.Detail_key.id key;
        };
      node_data = [];
      diagnostics = [];
    }

(* --- the worker entry point ---------------------------------------------- *)

let declared_format_disagrees (source : Me_request.Source.t)
    (s : Me_session.Session.t) =
  let detected =
    match s.Me_session.Session.model.Me_session.Model_summary.source_kind with
    | Me_session.Model_summary.Json -> `Model_json
    | Me_session.Model_summary.Pt2 -> `Pt2
  in
  detected <> source.Me_request.Source.format

let node_info_table ~limits ~options ~bytes =
  let+ _, table = session_and_node_info ~limits ~options ~bytes in
  table

let handle ?lower ?summary ?(bundle = canonical_bundle)
    ?(node_info = node_info_table) ~emit request ~bytes =
  let id = Me_request.Request.id request in
  let key = Me_request.Request.key request in
  let limits =
    Me_limits.Wire_limits.limits (Me_request.Request.limits request)
  in
  let source = Me_request.Request.source request in
  let request_options = Me_request.Request.options request in
  let progress phase done_ total =
    emit { Me_response.Progress.id; phase; done_; total }
  in
  let failed (e : error) : Me_response.Handle_result.t =
    Me_response.Handle_result.Failed
      {
        Me_response.Failed.id;
        key;
        lowering = Me_request.Request.lowering request;
        error =
          Me_limits.Diagnostic.create ~limits (diagnostic_code e)
            (Core.Pretty.to_string pp_error e);
      }
  in
  progress Me_response.Phase.Decode 0L None;
  let options =
    {
      Options.stages = request_options.Me_request.Options.stages;
      fold = request_options.Me_request.Options.fold;
      verify_symbolic = request_options.Me_request.Options.verify_symbolic;
      name = source.Me_request.Source.name;
      source_bytes = source.Me_request.Source.bytes;
      source_sha256 = Me_request.Source.verified_sha256 source;
    }
  in
  match Me_request.Request.node_info request with
  | Some k -> (
      match
        let open Err.Syntax in
        let* table = node_info ~limits ~options ~bytes in
        let* info =
          Err.of_option `Unknown_node
            (Me_node_info.Table.find table
               ~graph:k.Me_request.Node_info_key.graph
               ~node:k.Me_request.Node_info_key.node)
        in
        progress Me_response.Phase.Encode 0L None;
        encode_bounded ~max_bytes:limits.Me_limits.Limits.max_detail_bytes
          Me_node_info.Info.jsont info
      with
      | Error e -> failed (Err.Error.kind e)
      | Ok json ->
          Me_response.Handle_result.Node_info
            { Me_response.Node_info.id; key = k; json })
  | None -> (
      match
        ( Me_request.Request.lowering request,
          Me_request.Request.summary request,
          key )
      with
      | Some lowering, _, _ -> (
          match lower with
          | None -> failed `Lowering_not_provided
          | Some lower -> (
              match
                bundle ~dialect:lowering.Lowering_key.dialect ~limits ~options
                  ~bytes
              with
              | Error e -> failed (Err.Error.kind e)
              | Ok bundle -> (
                  progress Me_response.Phase.Encode 0L None;
                  match
                    encode_bounded
                      ~max_bytes:Me_limits.Hard.max_response_document_bytes
                      Me_artifact.jsont
                      (lower ~limits lowering bundle)
                  with
                  | Error e -> failed (Err.Error.kind e)
                  | Ok json ->
                      Me_response.Handle_result.Artifact
                        { Me_response.Artifact.id; key = lowering; json })))
      | None, Some summary_key, _ -> (
          match summary with
          | None -> failed `Lowering_not_provided
          | Some summary -> (
              let { Me_request.Summary_wire.dialect; metric } = summary_key in
              match bundle ~dialect ~limits ~options ~bytes with
              | Error e -> failed (Err.Error.kind e)
              | Ok bundle -> (
                  let invocations = bundle.Loop_ir.Loop_bundle.invocations in
                  let total = List.length invocations in
                  match
                    let open Err.Syntax in
                    (* The count is bounded BEFORE the walk that is linear in it,
                   and the walk reports its position: a metric costs seconds
                   on a large model, and the page can show it is alive. *)
                    let* () =
                      wrap
                        (fun e -> `Summary e)
                        (Me_summary.check_count ~limits total)
                    in
                    let values =
                      List.mapi
                        (fun i (inv : Loop_ir.Loop_bundle.invocation) ->
                          if i land 15 = 0 then
                            progress Me_response.Phase.Lower (Int64.of_int i)
                              (Some (Int64.of_int total));
                          ( inv.Loop_ir.Loop_bundle.node,
                            summary ~dialect metric inv ))
                        invocations
                    in
                    progress Me_response.Phase.Encode 0L None;
                    let* values =
                      wrap
                        (fun e -> `Summary e)
                        (Me_summary.create ~limits ~metric values)
                    in
                    encode_bounded
                      ~max_bytes:Me_limits.Hard.max_response_document_bytes
                      Me_summary.jsont values
                  with
                  | Error e -> failed (Err.Error.kind e)
                  | Ok json ->
                      Me_response.Handle_result.Summary
                        { Me_response.Summary.id; key = summary_key; json })))
      | None, None, Some key -> (
          match detail ~limits ~options ~key ~bytes with
          | Error e -> failed (Err.Error.kind e)
          | Ok d -> (
              match
                encode_bounded
                  ~max_bytes:limits.Me_limits.Limits.max_detail_bytes
                  Me_detail.Delta.jsont d
              with
              | Error e -> failed (Err.Error.kind e)
              | Ok json ->
                  Me_response.Handle_result.Delta
                    { Me_response.Delta.id; key; json }))
      | None, None, None -> (
          match session ~limits ~options ~bytes with
          | Error e -> failed (Err.Error.kind e)
          | Ok s when declared_format_disagrees source s ->
              (* The request DECLARED a format; the bytes are content-validated
         regardless, and a disagreement is a fact about the source rather than
         about the model. *)
              failed `Declared_format_disagrees
          | Ok s -> (
              progress Me_response.Phase.Encode 0L None;
              match
                encode_bounded
                  ~max_bytes:limits.Me_limits.Limits.max_session_bytes
                  Me_session.Session.jsont s
              with
              | Error e -> failed (Err.Error.kind e)
              | Ok json ->
                  Me_response.Handle_result.Session
                    {
                      Me_response.Session.id;
                      limits = Me_request.Request.limits request;
                      json;
                    })))
