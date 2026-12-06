(* The worker request: self-contained, epoch-bound, and closed by construction.

   Self-contained means the request carries everything the worker enforces —
   including the {b profile}. Leaving the worker to pick its own default would
   let a page build a session under one profile and a worker validate it under
   another, which is the disagreement [Me_limits.Wire_limits] exists to prevent;
   so [limits] is a field, and [handle] has no fallback.

   Closed by construction means every textual field goes through a checked
   constructor and the record types are [private]. A checked DECODER does not
   make a public encoder safe: with a public record the encoder can emit JSON
   its own decoder rejects, and the round-trip property then holds only of
   whichever values a fixture happened to pick.

   PROVENANCE ONLY — never the model bytes. Those travel beside this as a
   transferable [ArrayBuffer], because a pure OCaml type cannot hold a
   js_of_ocaml value and putting the bytes in the JSON would defeat the
   transfer. What is here is exactly the set the session's determinism claim
   quantifies over: two loads agreeing on [Source.t] and [Options.t] produce
   byte-identical session JSON.

   See the `.ai/` model explorer design. *)

(** {1 Request identity} *)

module Request_id : sig
  type t = private string
  (** [<uuid>-<seq>]. *)

  val of_string : string -> (t, [> `Malformed_request_id ]) Err.t
  (** A GRAMMAR, not a length. 36 characters of canonical lowercase hyphenated
      UUID, a ['-'], then 1–10 decimal digits with no leading zero (bare ["0"]
      allowed) whose value is below [Me_limits.Hard.max_seq_exclusive].

      Exact rather than merely bounded, because the builder is the sole producer
      and an exact check costs one fixed-width parse — which makes [Hard]'s two
      byte constants consequences of this grammar rather than a second rule that
      can drift from it. A length ceiling alone admits [9999999999], a sequence
      no producer bounded by 2^32 can issue, so "consumer and producer accept
      the same strings" would be false in the direction that matters.

      The sequence is compared through [Int64.of_string] and NEVER through
      [int]: an [int] parse wraps under js_of_ocaml before the comparison, which
      is the defect the ceiling exists to prevent. *)

  val epoch : t -> string
  (** The UUID half. There is no [epoch] field anywhere in this module — it is a
      projection of the id, so a message cannot name one epoch in its id and
      another beside it. *)

  val to_string : t -> string
  val equal : t -> t -> bool
  val jsont : t Jsont.t
end

(** {1 What a detail request names} *)

module Detail_key : sig
  type t
  (** Value and operator parents are distinct variants. A request can therefore
      never make a canonical Native operator look like a Kernel value merely
      because their rendered ids happen to share a graph prefix. *)

  type invalid = [ `Derived_id_too_long | `Parent_too_long ]

  val pp_invalid : Format.formatter -> [< invalid ] -> unit

  val create :
    limits:Me_limits.Limits.t ->
    parent_graph:string ->
    value:Graph_ir.Tensor_id.t ->
    (t, [> `Invalid_detail_key of invalid ]) Err.t
  (** The advanced Kernel-value key. Kept for the existing Kernel view.

      [parent_graph] against [max_id_bytes] AND the derived {!id} against it,
      since a component can expand threefold under encoding — checking only the
      input would approve a key whose rendered id is over.

      Distinct from an unsupported key, which is a well-formed key naming no
      value: one is a malformed request and the other a valid request about
      something absent, and they carry different diagnostic codes. *)

  val create_operator :
    limits:Me_limits.Limits.t ->
    parent_graph:string ->
    node:Graph_ir.Node_id.t ->
    (t, [> `Invalid_detail_key of invalid ]) Err.t
  (** A canonical Native operator key. Its outputs are derived by the exporter
      from the rebuilt graph; the request never carries a user-supplied list. *)

  val validate :
    limits:Me_limits.Limits.t ->
    t ->
    (unit, [> `Invalid_detail_key of invalid ]) Err.t
  (** The profile-dependent half, separated from construction because a [t]
      carries no witness of the profile it was built under — a key valid under
      [untrusted] can be invalid in a [small] request, and only the enclosing
      request knows which profile applies. *)

  val parent_node : t -> string
  (** ["t<k>"] for a value parent or ["n<k>"] for an operator parent. *)

  val parent_graph : t -> string

  val session_node : t -> string
  (** The exact parent graph-node id: [v<k>] for a Kernel value and [n<k>] for a
      canonical Native operator. *)

  val value : t -> Graph_ir.Tensor_id.t option
  val operator_node : t -> Graph_ir.Node_id.t option

  val id : t -> string
  (** The derived detail graph/view id,
      [expr/<parent graph>/<parent node>/t<k>]. Its last two components are the
      SAME tensor id, and visibly so: that is what "one identity, not two" looks
      like once the parent stopped being a field. The parents are ids already
      produced elsewhere and are not re-encoded — encoding an encoded id is not
      idempotent. *)

  val equal : t -> t -> bool

  val jsont : t Jsont.t
  (** Enforces the FIXED ceilings only. A parameterless codec cannot silently
      pick a profile, and picking the wrong one is exactly the class of defect
      [Wire_limits] exists to prevent; the profile check is {!validate}, run by
      {!Request.jsont} once the profile has been decoded. *)
end

(** {1 What a lowering request names} *)

module Lowering_wire : sig
  val jsont : Lowering_key.t Jsont.t
  (** [{dialect; node; variant}], the variant in [Lowering_key]'s one spelling.
      An unknown dialect, an unparseable variant or a malformed node is a decode
      error; a node absent from the model is not -- that is a fact about the
      model, answered by the lowering itself. *)
end

module Summary_wire : sig
  type t = { dialect : Lowering_key.Dialect.t; metric : Lowering_key.Metric.t }
  (** What a whole-graph summary request names: the dialect whose canonical
      bundle to read and the number to take of every node. *)

  val jsont : t Jsont.t
  (** [{dialect; metric}], each in its closed type's own spelling. An unknown
      name is a decode error. *)
end

(** {1 What a node-info request names} *)

module Node_info_key : sig
  type t = { graph : string; node : string }
  (** A node of a stage graph, by the session's own ids. *)

  type invalid = [ `Node_info_key_too_long ]

  val pp_invalid : Format.formatter -> [< invalid ] -> unit

  val validate :
    limits:Me_limits.Limits.t ->
    t ->
    (unit, [> `Invalid_node_info_key of invalid ]) Err.t
  (** Each id within [max_id_bytes]: they name session ids, which are. *)

  val jsont : t Jsont.t
  (** [{graph; node}]. *)
end

(** {1 Where the bytes came from} *)

module Source : sig
  module Origin : sig
    module Catalog : sig
      type t = { url : string; ref_ : string; verified_sha256 : string }
    end

    type t =
      | Catalog of Catalog.t
          (** The digest lives INSIDE [Catalog]. A sibling
              [verified_sha256 option] would permit a [Local] source claiming a
              verified digest — a false verification claim entering the
              deterministic session — and a [Catalog] source with none. Neither
              is constructible, so the session's digest rule needs no validation
              at all. *)
      | Local
  end

  type t = private {
    origin : Origin.t;
    name : string;
    bytes : int64;
    format : [ `Model_json | `Pt2 ];  (** declared; still content-validated *)
  }

  module Invalid : sig
    type kind =
      | Bad_digest
      | Name_too_long
      | Negative_bytes
      | Ref_too_long
      | Url_too_long

    type t = { kind : kind }
  end

  val pp_invalid : Format.formatter -> Invalid.t -> unit

  val create :
    limits:Me_limits.Limits.t ->
    origin:Origin.t ->
    name:string ->
    bytes:int64 ->
    format:[ `Model_json | `Pt2 ] ->
    (t, [> `Invalid_source of Invalid.t ]) Err.t
  (** [bytes >= 0]; the digest as exactly 64 lowercase hex bytes; [name] against
      [max_label_bytes] and [url]/[ref_] against [max_url_bytes].

      It does NOT check the buffer length: only the shell owns the buffer, so
      that equality stays there. *)

  val verified_sha256 : t -> string option
  (** [Some] exactly when the origin is [Catalog]. *)

  val bytes : t -> int64
  (** Declared byte length; the transferable-buffer shell compares it before
      making an OCaml string. *)

  val jsont : t Jsont.t
end

(** {1 What changes the projection} *)

module Options : sig
  type namespace = Module | Structural

  type t = private {
    fold : bool;
    namespace : namespace;
    stages : Me_session.Capability.graph_stage list;
    verify_symbolic : Map_verify.Effort.t option;
  }

  val create :
    stages:Me_session.Capability.graph_stage list ->
    fold:bool ->
    verify_symbolic:Map_verify.Effort.t option ->
    namespace:namespace ->
    unit ->
    (t, [> `Invalid_options ]) Err.t
  (** [stages] is NORMALISED, not merely validated: duplicates removed and the
      result in [Capability.all_stages] order. So the list is bounded by that
      type's cardinality by construction — no separate ceiling — and two
      requests differing only in the order a user typed them are the SAME
      request, which is what makes "same options implies identical JSON" a
      statement about a canonical value rather than about a spelling.

      An empty list is [`Invalid_options]: a request asking for nothing is a
      caller defect, not an empty session. *)

  val jsont : t Jsont.t
end

(** {1 The request} *)

module Request : sig
  module Build_session : sig
    type t = private {
      id : Request_id.t;
      source : Source.t;
      options : Options.t;
      limits : Me_limits.Wire_limits.t;
    }
  end

  module Build_detail : sig
    type t = private {
      id : Request_id.t;
      source : Source.t;
      options : Options.t;
      limits : Me_limits.Wire_limits.t;
      key : Detail_key.t;
    }
  end

  module Build_lowering : sig
    type t = private {
      id : Request_id.t;
      source : Source.t;
      options : Options.t;
      limits : Me_limits.Wire_limits.t;
      lowering : Lowering_key.t;
    }
  end

  module Build_lowering_summary : sig
    type t = private {
      id : Request_id.t;
      source : Source.t;
      options : Options.t;
      limits : Me_limits.Wire_limits.t;
      summary : Summary_wire.t;
    }
  end

  module Build_node_info : sig
    type t = private {
      id : Request_id.t;
      source : Source.t;
      options : Options.t;
      limits : Me_limits.Wire_limits.t;
      node_info : Node_info_key.t;
    }
  end

  type t = private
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

  val pp_error : Format.formatter -> [< error ] -> unit

  val build_session :
    id:Request_id.t ->
    source:Source.t ->
    options:Options.t ->
    limits:Me_limits.Wire_limits.t ->
    (t, [> error ]) Err.t

  val build_detail :
    id:Request_id.t ->
    source:Source.t ->
    options:Options.t ->
    limits:Me_limits.Wire_limits.t ->
    key:Detail_key.t ->
    (t, [> error ]) Err.t
  (** The ONLY producers, and what they do is REVALIDATE every profile-dependent
      component under this request's own profile — [Source]'s
      [name]/[url]/[ref_] and [Detail_key.validate] — not verify that the
      components were built under it. A [Source.t] keeps no witness of the
      profile it was checked against, so that property is unobtainable;
      revalidation is both obtainable and sufficient, since it is the request's
      profile the worker will enforce.

      So the [`Invalid_source] and [`Invalid_detail_key] rows are REACHABLE for
      a caller using the checked constructors, and that is the point: a source
      built under [untrusted] and combined with a [small] wire profile is valid
      alone and invalid here. *)

  val build_lowering :
    id:Request_id.t ->
    source:Source.t ->
    options:Options.t ->
    limits:Me_limits.Wire_limits.t ->
    lowering:Lowering_key.t ->
    (t, [> error ]) Err.t
  (** The lowering inspector's request. The identity grammar is
      {!build_detail}'s: the same id, the same revalidation of the source under
      the request's own profile. The key carries no text, so it has no
      profile-dependent half. *)

  val build_lowering_summary :
    id:Request_id.t ->
    source:Source.t ->
    options:Options.t ->
    limits:Me_limits.Wire_limits.t ->
    summary:Summary_wire.t ->
    (t, [> error ]) Err.t
  (** The overlay request: one metric of every node. Same identity grammar and
      revalidation as {!build_lowering}. *)

  val build_node_info :
    id:Request_id.t ->
    source:Source.t ->
    options:Options.t ->
    limits:Me_limits.Wire_limits.t ->
    node_info:Node_info_key.t ->
    (t, [> error ]) Err.t
  (** One stage-graph node's pane-only metadata. Same identity grammar and
      revalidation as {!build_lowering}, plus the key's ids under the request's
      own profile. *)

  val id : t -> Request_id.t
  val epoch : t -> string

  val key : t -> Detail_key.t option
  (** [None] for a session AND for a lowering, summary or node-info request: use
      {!lowering}, {!summary} or {!node_info}. *)

  val lowering : t -> Lowering_key.t option

  val summary : t -> Summary_wire.t option
  (** [Some] exactly for a {!build_lowering_summary} request. *)

  val node_info : t -> Node_info_key.t option
  (** [Some] exactly for a {!build_node_info} request. *)

  val limits : t -> Me_limits.Wire_limits.t
  val source : t -> Source.t
  val options : t -> Options.t

  val jsont : t Jsont.t
  (** Decoding is STAGED, not a flat object codec. Jsont decodes an object's
      fields independently, but [Source.create ~limits] needs the decoded limits
      — so this decodes an intermediate record of raw pieces, then validates in
      order: the id, the profile, the options, the source, the key. The last two
      take the profile the step before them produced, which is why the order is
      fixed and not an implementation detail.

      And it FINISHES THROUGH {!build_session}/{!build_detail} rather than
      assembling the record itself. That is what makes encoder and decoder one
      domain rather than two that happen to agree — the closure property has
      something to be true about instead of being tested on whichever values a
      fixture picked. *)
end
