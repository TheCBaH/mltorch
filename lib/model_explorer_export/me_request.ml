(* The worker request. See the .mli. *)

module Hard = Me_limits.Hard

(* Every checked constructor below crosses into Jsont at the end, and this is
   the one place the framework wrapper is dropped. Named, per CLAUDE.md, so it
   reads as a deliberate crossing rather than a lost backtrace; [Err.export]
   supplies the [Export] mark that makes the drop visible. *)
let or_jsont pp r =
  match Err.export ~pos:__POS__ r with
  | Error k -> Jsont.Error.msgf Jsont.Meta.none "%a" pp k
  | Ok v -> v

(* --- request identity --------------------------------------------------- *)

module Request_id = struct
  type t = string

  let is_hex c = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')

  (* Canonical lowercase hyphenated UUID: 8-4-4-4-12. Uppercase is NOT accepted:
     two spellings of one id would make [epoch] a non-injective projection, and
     the epoch is what a delta binds against. *)
  let is_uuid s =
    String.length s = 36
    &&
    let ok = ref true in
    String.iteri
      (fun i c ->
        match i with
        | 8 | 13 | 18 | 23 -> if c <> '-' then ok := false
        | _ -> if not (is_hex c) then ok := false)
      s;
    !ok

  (* 1-10 decimal digits, no leading zero, and BELOW the ceiling. The value goes
     to [Int64.of_string]: an [int] parse wraps under js_of_ocaml before the
     comparison, and a check on a wrapped value is not a check. *)
  let is_seq s =
    let n = String.length s in
    n >= 1 && n <= 10
    && (n = 1 || s.[0] <> '0')
    && String.for_all (fun c -> c >= '0' && c <= '9') s
    &&
    match Int64.of_string_opt s with
    | None -> false
    | Some v -> Int64.compare v Hard.max_seq_exclusive < 0

  let of_string s =
    (* The UUID's own length is fixed, so the split point is fixed too: the
       LAST hyphen would be ambiguous with the four inside a UUID. *)
    if String.length s > 37 && s.[36] = '-' then
      let uuid = String.sub s 0 36 in
      let seq = String.sub s 37 (String.length s - 37) in
      if is_uuid uuid && is_seq seq then Err.return s
      else Err.fail `Malformed_request_id
    else Err.fail `Malformed_request_id

  let epoch t = String.sub t 0 36
  let to_string t = t
  let equal = String.equal

  let jsont =
    Jsont.map ~kind:"requestId"
      ~dec:(fun s ->
        or_jsont
          (fun fmt `Malformed_request_id ->
            Fmt.string fmt "malformed request id")
          (of_string s))
      ~enc:to_string Jsont.string
end

(* --- what a detail request names ---------------------------------------- *)

module Detail_key = struct
  module Value = struct
    type t = { parent_graph : string; value : Graph_ir.Tensor_id.t }
  end

  module Operator = struct
    type t = { parent_graph : string; node : Graph_ir.Node_id.t }
  end

  type t = Operator of Operator.t | Value of Value.t
  type invalid = [ `Derived_id_too_long | `Parent_too_long ]

  let pp_invalid fmt : [< invalid ] -> unit = function
    | `Derived_id_too_long -> Fmt.string fmt "derived detail id is too long"
    | `Parent_too_long -> Fmt.string fmt "detail key parent graph is too long"

  let parent_graph = function
    | Operator t -> t.Operator.parent_graph
    | Value t -> t.Value.parent_graph

  let parent_node = function
    | Operator t -> Core.Pretty.to_string Graph_ir.Node_id.pp t.Operator.node
    | Value t -> Core.Pretty.to_string Graph_ir.Tensor_id.pp t.Value.value

  let session_node = function
    | Operator t -> Fmt.str "n%d" (Graph_ir.Node_id.to_int t.Operator.node)
    | Value t -> Fmt.str "v%d" (Graph_ir.Tensor_id.to_int t.Value.value)

  let value = function Value t -> Some t.Value.value | Operator _ -> None

  let operator_node = function
    | Operator t -> Some t.Operator.node
    | Value _ -> None

  (* The same string [Me_ids.detail] assembles, built here without a ceiling so
     that [id] is total: the LENGTH rule belongs to [create]/[validate], which
     have a profile, and recomputing the string is not where it lives. *)
  let id = function
    | Value t ->
        Printf.sprintf "expr/%s/%s/t%d" t.Value.parent_graph
          (Core.Pretty.to_string Graph_ir.Tensor_id.pp t.Value.value)
          (Graph_ir.Tensor_id.to_int t.Value.value)
    | Operator t ->
        Printf.sprintf "expr/%s/n%d" t.Operator.parent_graph
          (Graph_ir.Node_id.to_int t.Operator.node)

  let equal a b =
    match (a, b) with
    | Value a, Value b ->
        String.equal a.Value.parent_graph b.Value.parent_graph
        && Graph_ir.Tensor_id.equal a.Value.value b.Value.value
    | Operator a, Operator b ->
        String.equal a.Operator.parent_graph b.Operator.parent_graph
        && Graph_ir.Node_id.equal a.Operator.node b.Operator.node
    | Operator _, Value _ | Value _, Operator _ -> false

  let validate ~limits t =
    let max = limits.Me_limits.Limits.max_id_bytes in
    if String.length (parent_graph t) > max then
      Err.fail (`Invalid_detail_key `Parent_too_long)
    else if String.length (id t) > max then
      Err.fail (`Invalid_detail_key `Derived_id_too_long)
    else Err.return ()

  let create ~limits ~parent_graph ~value =
    let open Err.Syntax in
    let t = Value { Value.parent_graph; value } in
    let+ () = validate ~limits t in
    t

  let create_operator ~limits ~parent_graph ~node =
    let open Err.Syntax in
    let t = Operator { Operator.parent_graph; node } in
    let+ () = validate ~limits t in
    t

  let jsont =
    (* [Limits.trusted] is the FIXED half: a parameterless codec cannot pick a
       profile, and picking the wrong one is the defect [Wire_limits] exists to
       prevent. [Request.jsont] runs [validate] under the decoded profile. *)
    Jsont.Object.map ~kind:"detailKey" (fun kind parent_graph value node ->
        let invalid r =
          or_jsont pp_invalid
            (Err.map_error (fun (`Invalid_detail_key e) -> e) r)
        in
        match (kind, value, node) with
        | "value", Some value, None ->
            invalid
              (create ~limits:Me_limits.Limits.trusted ~parent_graph
                 ~value:(Graph_ir.Tensor_id.of_int value))
        | "operator", None, Some node ->
            invalid
              (create_operator ~limits:Me_limits.Limits.trusted ~parent_graph
                 ~node:(Graph_ir.Node_id.of_int node))
        | _ -> Jsont.Error.msgf Jsont.Meta.none "invalid detail key variant")
    |> Jsont.Object.mem "kind" Jsont.string ~enc:(function
      | Value _ -> "value"
      | Operator _ -> "operator")
    |> Jsont.Object.mem "parentGraph" Jsont.string ~enc:(fun t ->
        parent_graph t)
    |> Jsont.Object.opt_mem "value" Jsont.int ~enc:(function
      | Value t -> Some (Graph_ir.Tensor_id.to_int t.Value.value)
      | Operator _ -> None)
    |> Jsont.Object.opt_mem "node" Jsont.int ~enc:(function
      | Operator t -> Some (Graph_ir.Node_id.to_int t.Operator.node)
      | Value _ -> None)
    |> Jsont.Object.finish
end

(* --- what a lowering request names -------------------------------------- *)

module Lowering_wire = struct
  (* The variant keeps the spelling [Lowering_key.name] writes, so the wire, the
     CLI flag and the UI share one grammar; only the node and the dialect are
     separate members. *)
  let jsont =
    Jsont.Object.map ~kind:"loweringKey" (fun dialect node variant ->
        let dialect =
          match Lowering_key.Dialect.of_name dialect with
          | Some d -> d
          | None ->
              Jsont.Error.msgf Jsont.Meta.none "unknown lowering dialect %S"
                dialect
        in
        match Lowering_key.of_name variant with
        | Ok variant ->
            Lowering_key.make ~dialect (Graph_ir.Node_id.of_int node) variant
        | Error e ->
            Jsont.Error.msgf Jsont.Meta.none "%a" Lowering_key.Parse_error.pp e)
    |> Jsont.Object.mem "dialect" Jsont.string ~enc:(fun k ->
        Lowering_key.Dialect.name k.Lowering_key.dialect)
    |> Jsont.Object.mem "node" Jsont.int ~enc:(fun k ->
        Graph_ir.Node_id.to_int k.Lowering_key.node)
    |> Jsont.Object.mem "variant" Jsont.string ~enc:(fun k ->
        Lowering_key.name k.Lowering_key.variant)
    |> Jsont.Object.finish
end

module Summary_wire = struct
  type t = { dialect : Lowering_key.Dialect.t; metric : Lowering_key.Metric.t }

  let named kind all name =
    Jsont.enum ~kind (List.map (fun v -> (name v, v)) all)

  let jsont =
    Jsont.Object.map ~kind:"loweringSummaryKey" (fun dialect metric ->
        { dialect; metric })
    |> Jsont.Object.mem "dialect"
         (named "loweringDialect" Lowering_key.Dialect.all
            Lowering_key.Dialect.name) ~enc:(fun t -> t.dialect)
    |> Jsont.Object.mem "metric"
         (named "loweringMetric" Lowering_key.Metric.all
            Lowering_key.Metric.name) ~enc:(fun t -> t.metric)
    |> Jsont.Object.finish
end

module Node_info_key = struct
  type t = { graph : string; node : string }
  type invalid = [ `Node_info_key_too_long ]

  let pp_invalid fmt : [< invalid ] -> unit = function
    | `Node_info_key_too_long -> Fmt.string fmt "node-info key is too long"

  let validate ~limits t =
    let max = limits.Me_limits.Limits.max_id_bytes in
    if String.length t.graph > max || String.length t.node > max then
      Err.fail (`Invalid_node_info_key `Node_info_key_too_long)
    else Err.return ()

  let jsont =
    Jsont.Object.map ~kind:"nodeInfoKey" (fun graph node -> { graph; node })
    |> Jsont.Object.mem "graph" Jsont.string ~enc:(fun t -> t.graph)
    |> Jsont.Object.mem "node" Jsont.string ~enc:(fun t -> t.node)
    |> Jsont.Object.finish
end

(* --- where the bytes came from ------------------------------------------ *)

module Source = struct
  module Origin = struct
    module Catalog = struct
      type t = { url : string; ref_ : string; verified_sha256 : string }
    end

    type t = Catalog of Catalog.t | Local
  end

  type t = {
    origin : Origin.t;
    name : string;
    bytes : int64;
    format : [ `Model_json | `Pt2 ];
  }

  module Invalid = struct
    type kind =
      | Bad_digest
      | Name_too_long
      | Negative_bytes
      | Ref_too_long
      | Url_too_long

    type t = { kind : kind }
  end

  let pp_invalid fmt (i : Invalid.t) =
    Fmt.string fmt
      (match i.Invalid.kind with
      | Invalid.Bad_digest -> "source digest is not 64 lowercase hex bytes"
      | Invalid.Name_too_long -> "source name is too long"
      | Invalid.Negative_bytes -> "source byte count is negative"
      | Invalid.Ref_too_long -> "source ref is too long"
      | Invalid.Url_too_long -> "source url is too long")

  let fail kind = Err.fail (`Invalid_source { Invalid.kind })

  let is_digest s =
    String.length s = Hard.max_digest_bytes
    && String.for_all
         (fun c -> (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))
         s

  let create ~limits ~origin ~name ~bytes ~format =
    let open Err.Syntax in
    let* () =
      if Int64.compare bytes 0L < 0 then fail Invalid.Negative_bytes
      else Err.return ()
    in
    let* () =
      if String.length name > limits.Me_limits.Limits.max_label_bytes then
        fail Invalid.Name_too_long
      else Err.return ()
    in
    let+ () =
      match origin with
      | Origin.Local -> Err.return ()
      | Origin.Catalog c ->
          let max = limits.Me_limits.Limits.max_url_bytes in
          if String.length c.Origin.Catalog.url > max then
            fail Invalid.Url_too_long
          else if String.length c.Origin.Catalog.ref_ > max then
            fail Invalid.Ref_too_long
          else if not (is_digest c.Origin.Catalog.verified_sha256) then
            fail Invalid.Bad_digest
          else Err.return ()
    in
    { origin; name; bytes; format }

  let verified_sha256 t =
    match t.origin with
    | Origin.Local -> None
    | Origin.Catalog c -> Some c.Origin.Catalog.verified_sha256

  let bytes t = t.bytes

  let format_jsont =
    Jsont.enum ~kind:"sourceFormat"
      [ ("model_json", `Model_json); ("pt2", `Pt2) ]

  let catalog_jsont =
    Jsont.Object.map ~kind:"catalogOrigin" (fun url ref_ verified_sha256 ->
        { Origin.Catalog.url; ref_; verified_sha256 })
    |> Jsont.Object.mem "url" Jsont.string ~enc:(fun c -> c.Origin.Catalog.url)
    |> Jsont.Object.mem "ref" Jsont.string ~enc:(fun c -> c.Origin.Catalog.ref_)
    |> Jsont.Object.mem "verifiedSha256" Jsont.string ~enc:(fun c ->
        c.Origin.Catalog.verified_sha256)
    |> Jsont.Object.finish

  let jsont =
    Jsont.Object.map ~kind:"source" (fun catalog name bytes format ->
        or_jsont pp_invalid
          (Err.map_error
             (fun (`Invalid_source i) -> i)
             (create ~limits:Me_limits.Limits.trusted
                ~origin:
                  (match catalog with
                  | None -> Origin.Local
                  | Some c -> Origin.Catalog c)
                ~name ~bytes ~format)))
    |> Jsont.Object.opt_mem "catalog" catalog_jsont ~enc:(fun t ->
        match t.origin with Origin.Local -> None | Origin.Catalog c -> Some c)
    |> Jsont.Object.mem "name" Jsont.string ~enc:(fun t -> t.name)
    |> Jsont.Object.mem "bytes" Jsont.int64_as_string ~enc:(fun t -> t.bytes)
    |> Jsont.Object.mem "format" format_jsont ~enc:(fun t -> t.format)
    |> Jsont.Object.finish
end

(* --- what changes the projection ---------------------------------------- *)

module Options = struct
  type namespace = Module | Structural

  type t = {
    fold : bool;
    namespace : namespace;
    stages : Me_session.Capability.graph_stage list;
    verify_symbolic : Map_verify.Effort.t option;
  }

  (* NORMALISED against [all_stages], which both removes duplicates and imposes
     the constructor order in one pass -- so the result is bounded by that
     type's cardinality by construction, and two requests differing only in the
     order a user typed them are the same request. *)
  let normalise stages =
    List.filter
      (fun s -> List.exists (fun x -> x = s) stages)
      Me_session.Capability.all_stages

  let create ~stages ~fold ~verify_symbolic ~namespace () =
    match normalise stages with
    | [] -> Err.fail `Invalid_options
    | stages -> Err.return { fold; namespace; stages; verify_symbolic }

  let stage_jsont =
    Jsont.enum ~kind:"graphStage"
      (List.map
         (fun s -> (Me_session.Capability.stage_name s, s))
         Me_session.Capability.all_stages)

  let effort_jsont =
    Jsont.enum ~kind:"effort"
      (List.map
         (fun e -> (Map_verify.Effort.to_string e, e))
         Map_verify.Effort.all)

  let namespace_jsont =
    Jsont.enum ~kind:"namespaceMode"
      [ ("module", Module); ("structural", Structural) ]

  let jsont =
    Jsont.Object.map ~kind:"options"
      (fun fold namespace stages verify_symbolic ->
        or_jsont
          (fun fmt `Invalid_options ->
            Fmt.string fmt "a request must ask for at least one stage")
          (create ~stages ~fold ~verify_symbolic ~namespace ()))
    |> Jsont.Object.mem "fold" Jsont.bool ~enc:(fun t -> t.fold)
    |> Jsont.Object.mem "namespace" namespace_jsont ~enc:(fun t -> t.namespace)
    |> Jsont.Object.mem "stages" (Jsont.list stage_jsont) ~enc:(fun t ->
        t.stages)
    |> Jsont.Object.opt_mem "verifySymbolic" effort_jsont ~enc:(fun t ->
        t.verify_symbolic)
    |> Jsont.Object.finish
end

(* --- the request -------------------------------------------------------- *)

module Request = struct
  module Build_session = struct
    type t = {
      id : Request_id.t;
      source : Source.t;
      options : Options.t;
      limits : Me_limits.Wire_limits.t;
    }
  end

  module Build_detail = struct
    type t = {
      id : Request_id.t;
      source : Source.t;
      options : Options.t;
      limits : Me_limits.Wire_limits.t;
      key : Detail_key.t;
    }
  end

  module Build_lowering = struct
    type t = {
      id : Request_id.t;
      source : Source.t;
      options : Options.t;
      limits : Me_limits.Wire_limits.t;
      lowering : Lowering_key.t;
    }
  end

  module Build_lowering_summary = struct
    type t = {
      id : Request_id.t;
      source : Source.t;
      options : Options.t;
      limits : Me_limits.Wire_limits.t;
      summary : Summary_wire.t;
    }
  end

  module Build_node_info = struct
    type t = {
      id : Request_id.t;
      source : Source.t;
      options : Options.t;
      limits : Me_limits.Wire_limits.t;
      node_info : Node_info_key.t;
    }
  end

  type t =
    | Build_detail of Build_detail.t
    | Build_lowering of Build_lowering.t
    | Build_lowering_summary of Build_lowering_summary.t
    | Build_node_info of Build_node_info.t
    | Build_session of Build_session.t

  type error =
    [ `Invalid_detail_key of Detail_key.invalid
    | `Invalid_limits of Me_limits.error
    | `Invalid_node_info_key of Node_info_key.invalid
    | `Invalid_options
    | `Invalid_source of Source.Invalid.t
    | `Malformed_request_id ]

  let pp_error fmt : [< error ] -> unit = function
    | `Invalid_detail_key i -> Detail_key.pp_invalid fmt i
    | `Invalid_limits e -> Me_limits.pp_error fmt e
    | `Invalid_node_info_key i -> Node_info_key.pp_invalid fmt i
    | `Invalid_options ->
        Fmt.string fmt "a request must ask for at least one stage"
    | `Invalid_source i -> Source.pp_invalid fmt i
    | `Malformed_request_id -> Fmt.string fmt "malformed request id"

  (* REVALIDATION, not a witness check. A [Source.t] keeps no record of the
     profile it was built under, so "was it built under this one" is
     unobtainable; re-running the profile-dependent checks under the request's
     own profile is obtainable and is what [handle] will enforce. *)
  let revalidate ~limits ~source ~key =
    let open Err.Syntax in
    let l = Me_limits.Wire_limits.limits limits in
    let* _ =
      Source.create ~limits:l ~origin:source.Source.origin
        ~name:source.Source.name ~bytes:source.Source.bytes
        ~format:source.Source.format
    in
    match key with
    | None -> Err.return ()
    | Some k -> Detail_key.validate ~limits:l k

  let build_session ~id ~source ~options ~limits =
    let open Err.Syntax in
    let+ () = revalidate ~limits ~source ~key:None in
    Build_session { Build_session.id; source; options; limits }

  let build_detail ~id ~source ~options ~limits ~key =
    let open Err.Syntax in
    let+ () = revalidate ~limits ~source ~key:(Some key) in
    Build_detail { Build_detail.id; source; options; limits; key }

  let build_lowering ~id ~source ~options ~limits ~lowering =
    let open Err.Syntax in
    let+ () = revalidate ~limits ~source ~key:None in
    Build_lowering { Build_lowering.id; source; options; limits; lowering }

  let build_lowering_summary ~id ~source ~options ~limits ~summary =
    let open Err.Syntax in
    let+ () = revalidate ~limits ~source ~key:None in
    Build_lowering_summary
      { Build_lowering_summary.id; source; options; limits; summary }

  let build_node_info ~id ~source ~options ~limits ~node_info =
    let open Err.Syntax in
    let* () = revalidate ~limits ~source ~key:None in
    let+ () =
      Node_info_key.validate
        ~limits:(Me_limits.Wire_limits.limits limits)
        node_info
    in
    Build_node_info { Build_node_info.id; source; options; limits; node_info }

  let id = function
    | Build_detail d -> d.Build_detail.id
    | Build_lowering l -> l.Build_lowering.id
    | Build_lowering_summary l -> l.Build_lowering_summary.id
    | Build_node_info n -> n.Build_node_info.id
    | Build_session s -> s.Build_session.id

  let epoch t = Request_id.epoch (id t)

  let key = function
    | Build_detail d -> Some d.Build_detail.key
    | Build_lowering _ | Build_lowering_summary _ | Build_node_info _
    | Build_session _ ->
        None

  let lowering = function
    | Build_lowering l -> Some l.Build_lowering.lowering
    | Build_detail _ | Build_lowering_summary _ | Build_node_info _
    | Build_session _ ->
        None

  let summary = function
    | Build_lowering_summary l -> Some l.Build_lowering_summary.summary
    | Build_detail _ | Build_lowering _ | Build_node_info _ | Build_session _ ->
        None

  let node_info = function
    | Build_node_info n -> Some n.Build_node_info.node_info
    | Build_detail _ | Build_lowering _ | Build_lowering_summary _
    | Build_session _ ->
        None

  let limits = function
    | Build_detail d -> d.Build_detail.limits
    | Build_lowering l -> l.Build_lowering.limits
    | Build_lowering_summary l -> l.Build_lowering_summary.limits
    | Build_node_info n -> n.Build_node_info.limits
    | Build_session s -> s.Build_session.limits

  let source = function
    | Build_detail d -> d.Build_detail.source
    | Build_lowering l -> l.Build_lowering.source
    | Build_lowering_summary l -> l.Build_lowering_summary.source
    | Build_node_info n -> n.Build_node_info.source
    | Build_session s -> s.Build_session.source

  let options = function
    | Build_detail d -> d.Build_detail.options
    | Build_lowering l -> l.Build_lowering.options
    | Build_lowering_summary l -> l.Build_lowering_summary.options
    | Build_node_info n -> n.Build_node_info.options
    | Build_session s -> s.Build_session.options

  (* STAGED. Jsont decodes an object's fields independently, but [Source.create]
     and [Detail_key.validate] need the DECODED profile -- so the members are
     decoded as raw pieces and validated in a fixed order, each step taking what
     the step before it produced. And the last step is [build_session] /
     [build_detail], so encoder and decoder share one domain rather than two
     that happen to agree. *)
  let jsont =
    Jsont.Object.map ~kind:"request"
      (fun id limits lowering node_info options source key summary ->
        let named =
          List.length
            (List.filter Fun.id
               [
                 Option.is_some key;
                 Option.is_some lowering;
                 Option.is_some node_info;
                 Option.is_some summary;
               ])
        in
        if named > 1 then
          Jsont.Error.msgf Jsont.Meta.none
            "a request names one of a detail key, a lowering key, a node-info \
             key and a summary key"
        else
          or_jsont pp_error
            (let open Err.Syntax in
             let* id = Request_id.of_string id in
             match (key, lowering, node_info, summary) with
             | Some key, _, _, _ ->
                 build_detail ~id ~source ~options ~limits ~key
             | None, Some lowering, _, _ ->
                 build_lowering ~id ~source ~options ~limits ~lowering
             | None, None, Some node_info, _ ->
                 build_node_info ~id ~source ~options ~limits ~node_info
             | None, None, None, Some summary ->
                 build_lowering_summary ~id ~source ~options ~limits ~summary
             | None, None, None, None ->
                 build_session ~id ~source ~options ~limits))
    |> Jsont.Object.mem "id" Jsont.string ~enc:(fun t ->
        Request_id.to_string (id t))
    |> Jsont.Object.mem "limits" Me_limits.Wire_limits.jsont ~enc:limits
    |> Jsont.Object.opt_mem "lowering" Lowering_wire.jsont ~enc:lowering
    |> Jsont.Object.opt_mem "nodeInfo" Node_info_key.jsont ~enc:node_info
    |> Jsont.Object.mem "options" Options.jsont ~enc:options
    |> Jsont.Object.mem "source" Source.jsont ~enc:source
    |> Jsont.Object.opt_mem "key" Detail_key.jsont ~enc:key
    |> Jsont.Object.opt_mem "summary" Summary_wire.jsont ~enc:summary
    |> Jsont.Object.finish
end
