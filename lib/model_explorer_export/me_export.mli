(* Model bytes in, session document out — and the ONE implementation of that.

   This is the body the CLI used to hold. It moved here because the browser
   compiles this library rather than a second implementation of it, so a
   divergence between what the CLI exports and what the page renders is not
   expressible; a session builder living in [bin/] would have made it
   expressible again the moment the worker gained one.

   IN MEMORY THROUGHOUT. The worker receives a transferred [ArrayBuffer], not a
   path, so detection, archive opening and decoding all take a string. The CLI
   still rejects an oversized file from [stat] before reading it — that is a
   thing only a filesystem caller can do, and it belongs there.

   See the `.ai/` model explorer design. *)

type source_format = Model_json | Pt2_archive

val detect : bytes:string -> (source_format, [> `Unrecognised_format ]) Err.t
(** CONTENT, never a declared extension: a mislabelled file is the ordinary case
    rather than the adversarial one, and the two loaders fail very differently
    on each other's input. [PK\x03\x04] is an archive, ['{'] a [model.json]. *)

type error =
  [ `Archive of Pt2_archive.error
  | `Bundle of Loop_ir.Loop_bundle.error
    (** the canonical graph lowered to no schedulable bundle *)
  | `Declared_format_disagrees
    (** the request declared a format the bytes are not. DECLARED is a hint; the
        content decides, and a disagreement is a fact about the source *)
  | `Detail of Me_detail.error
  | `Detail_key of [ `Invalid_detail_key of Me_request.Detail_key.invalid ]
  | `Document of Me_session.Session.error
  | `Document_too_large
    (** the ENCODED document overran [max_session_bytes]/[max_detail_bytes]. No
        byte count: the writer aborts mid-stream once the limit is hit, so
        unlike [`Too_large] there is no final length to report. *)
  | `Flow_graph of Me_flow_graph.error
  | `Fusion of Me_fusion.error
  | `Identifier of Me_ids.error
  | `Kernel of Kernel_adapt.error
    (** a FATAL row only, again: an over-limit or unsupported-shape kernel is a
        capability carrying the reason *)
  | `Lowering of Native_interp.error
    (** a FATAL row only. A row [Me_classify.lowering] calls recoverable never
        reaches here: it becomes a session whose capabilities say what is
        missing. *)
  | `Lowering_not_provided
    (** a lowering or summary request reached a {!handle} given no [~lower] or
        [~summary]: the worker that answers one supplies it *)
  | `Model_json_decode of string
    (** the model.json decoder's own message — a THIRD-PARTY payload, named for
        its source so it is not mistaken for a case this module declined to
        classify *)
  | `Native4d of Native4d.Error.t
    (** a FATAL row only, for the same reason as [`Lowering]: a graph outside
        the dialect's domain is a capability carrying a reason, not an error *)
  | `Native4d_bundle of
    Native4d.Eval_direct4.error Loop_ir.Loop_bundle.generic_error
    (** the converted Native4D graph scheduled to no bundle *)
  | `Navigation of Me_pt2.error
  | `Project of Me_build.error
  | `Source_view of Me_source.error
  | `Summary of Me_summary.error
    (** a whole-graph summary with more nodes than the overlay ceiling *)
  | `Too_large of int64  (** the byte count offered *)
  | `Unknown_node
    (** a node-info request naming no node of a stage graph of this session *)
  | `Unrecognised_format
  | `Unsupported_detail_key
    (** a detail request naming a value this model does not produce — or one it
        could not lower to a kernel at all *)
  | `Value_graph of Me_kernel.error
  | `Verification of Me_verify.error
  | `View of Graph_view.error ]

val pp_error : Format.formatter -> [< error ] -> unit

val diagnostic_code : [< error ] -> Me_limits.Diagnostic.Code.t
(** Which closed code a failure crosses the wire as. Total, and it draws the
    same line [Me_classify] draws: a model that is not what it claimed is
    [Invalid_source], a ceiling is [Over_limit], and an invariant of ours is
    [Internal]. *)

(** {1 The session} *)

module Options : sig
  type t = {
    stages : Me_session.Capability.graph_stage list;
        (** {!session} only -- {!detail} reaches the kernel through its own
            smaller pipeline and does not read this field. A stage not listed
            here is [Not_requested] in the result and its graph is not
            projected. Symbolic evaluation and kernel adaptation still run to
            construct the initial expression-detail subgraphs. *)
    fold : bool;
    verify_symbolic : Map_verify.Effort.t option;
    name : string;  (** the model's own name, which becomes the collection *)
    source_bytes : int64;
    source_sha256 : string option;
        (** Populated ONLY when a caller supplied an expected digest. A local
            file has nothing to verify against, and recording one we computed
            ourselves would assert a provenance nobody checked. *)
  }
end

val session :
  limits:Me_limits.Limits.t ->
  options:Options.t ->
  bytes:string ->
  (Me_session.Session.t, [> error ]) Err.t
(** Detect, decode, lower, transform, project, validate.

    A model this repository cannot LOWER is not an error here: the exported
    program decoded, which is the whole of what [Graph_stage Source] claims, so
    the result is a successful session whose capabilities say what is missing
    and why. Only a [Me_classify.Fatal] row fails.

    Its stage graphs carry only the eager node metadata; the rest is served per
    node ({!session_and_node_info}). *)

val session_and_node_info :
  limits:Me_limits.Limits.t ->
  options:Options.t ->
  bytes:string ->
  (Me_session.Session.t * Me_node_info.Table.t, [> error ]) Err.t
(** {!session}, with the pane-only node metadata its stage graphs no longer
    carry ({!Me_node_info.split}): what a node-info request answers from. *)

val node_info_table :
  limits:Me_limits.Limits.t ->
  options:Options.t ->
  bytes:string ->
  (Me_node_info.Table.t, [> error ]) Err.t
(** The second half of {!session_and_node_info}: [handle]'s default [node_info].
*)

val session_with_empty_caches :
  empty_caches:(Native_interp.Empty_cache_report.t -> unit) option ->
  limits:Me_limits.Limits.t ->
  options:Options.t ->
  bytes:string ->
  (Me_session.Session.t, [> error ]) Err.t
(** Explicit graph-only normalization, retaining the reported empty sources.
    Archive inputs refuse this route. Source bytes are never rewritten on disk.
*)

val detail :
  limits:Me_limits.Limits.t ->
  options:Options.t ->
  key:Me_request.Detail_key.t ->
  bytes:string ->
  (Me_detail.Delta.t, [> error ]) Err.t
(** One value's expression, as a delta.

    A SMALLER pipeline than {!session}'s: a detail needs the kernel and nothing
    else — no source view, no comparisons, no flow — so projecting all of that
    to reach one value would make the on-demand path pay for the eager one it
    exists to avoid.

    It re-lowers rather than caching, which is what a self-contained request
    means: the worker holds no session between requests, so there is nothing
    that could be stale. *)

val canonical_bundle :
  dialect:Lowering_key.Dialect.t ->
  limits:Me_limits.Limits.t ->
  options:Options.t ->
  bytes:string ->
  (Loop_ir.Loop_bundle.t, [> error ]) Err.t
(** The canonical graph as a {!Loop_ir.Loop_bundle.t}: the lowering inspector's
    input. It takes the path {!detail} takes to the canonical graph (one import
    pipeline), so the invocation a node's lowering is shown from is the one its
    detail expression was read from. A model that does not lower fails with
    [`Unsupported_detail_key], as {!detail} does.

    [dialect] selects the graph the bundle is built from: [Native] is the
    canonical graph itself, [Native4d] the four-axis graph converted from it
    (the one the session's Native4D stage shows). A graph outside the Native4D
    domain fails with [`Native4d]. *)

val canonical_bundle_with :
  activation:Activation_policy.t ->
  dialect:Lowering_key.Dialect.t ->
  limits:Me_limits.Limits.t ->
  options:Options.t ->
  bytes:string ->
  (Loop_ir.Loop_bundle.t, [> error ]) Err.t
(** {!canonical_bundle} with tanh GELU's inner tanh as [activation] says: what
    the inspector shows for a key naming the approximate activation. *)

val encode_bounded :
  max_bytes:int -> 'a Jsont.t -> 'a -> (string, [> error ]) Err.t
(** Encode through a writer that refuses to grow past [max_bytes], failing with
    [`Document_too_large] rather than returning a string already over the
    ceiling. {!session} and {!detail} return VALUES rather than JSON, on
    purpose, so this is the one place a caller can encode either without
    re-deriving the bound: {!handle} uses it for both, and so should any other
    caller building session or detail JSON, CLI included. *)

(** {1 The worker entry point} *)

val handle :
  ?lower:
    (limits:Me_limits.Limits.t ->
    Lowering_key.t ->
    Loop_ir.Loop_bundle.t ->
    Me_artifact.t) ->
  ?summary:
    (dialect:Lowering_key.Dialect.t ->
    Lowering_key.Metric.t ->
    Loop_ir.Loop_bundle.invocation ->
    float option) ->
  ?bundle:
    (dialect:Lowering_key.Dialect.t ->
    limits:Me_limits.Limits.t ->
    options:Options.t ->
    bytes:string ->
    (Loop_ir.Loop_bundle.t, error) Err.t) ->
  ?node_info:
    (limits:Me_limits.Limits.t ->
    options:Options.t ->
    bytes:string ->
    (Me_node_info.Table.t, error) Err.t) ->
  emit:(Me_response.Progress.t -> unit) ->
  Me_request.Request.t ->
  bytes:string ->
  Me_response.Handle_result.t
(** TOTAL. Every failure a valid request can produce is already a constructor of
    the return type, so there is no error row left to widen and no second place
    where a failure could be turned into a message.

    It holds a validated request, so it always knows which request it is failing
    about — which is exactly the condition under which the answer is [Failed]
    rather than a protocol failure. {!Me_response.Handle_result} makes the other
    one unwritable here.

    [lower] answers a lowering request: it is given the canonical bundle (see
    {!canonical_bundle}) and the key, and returns the protocol-level artifact.
    It is a parameter because the lowering view is a separate library the
    session worker must not link; a worker that answers lowering requests
    supplies it, and without one a lowering request fails with
    [`Lowering_not_provided]. The artifact document is bounded by
    [Hard.max_response_document_bytes], the ceiling the page checks.

    [summary] answers a summary request: the value of one metric of one
    invocation. It is a parameter for the reason [lower] is, and per invocation
    so that this function owns the walk: the invocation count is checked against
    [max_node_data_results_per_graph] before it, a [Lower] progress message is
    emitted every 16 invocations, and the encoded document is bounded by
    [Hard.max_response_document_bytes].

    [bundle] is where a lowering or summary request gets its canonical bundle
    for the request's dialect; it defaults to {!canonical_bundle}. A worker that
    answers many requests about one model passes a one-entry memo of it: the
    function is pure in its arguments, so a cache keyed on all of them cannot be
    stale.

    [node_info] is where a node-info request gets the pane-only metadata table
    ({!session_and_node_info}); it defaults to building it. The lowering worker
    passes a one-entry memo, as for [bundle], so only the first selection on a
    model pays for the export. An absent node is [`Unknown_node]; the answer is
    bounded by [max_detail_bytes].

    The request carries no separate identity: [id] is a field of the request, so
    a response cannot name one request in its id and another beside it. *)
