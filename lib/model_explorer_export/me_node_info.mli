(** Pane-only node metadata, out of the session and fetched on selection.

    A stage graph's nodes carry metadata nothing on the page reads except the
    side pane: a Stage value's printed [body], an operator's [params], each
    output's [tensor_id], the source graph's ATen arguments. On the catalogue's
    larger models that is a third of the session, so it scaled the one document
    the element must hold. {!split} takes it out of the stage graphs and keeps
    it in a {!Table.t}; a node-info request answers one node from it.

    The rule is an {b eager allowlist}, so new metadata defaults to the pane: a
    node keeps only what {!Me_detail.apply} reads ([canonical_native_node],
    [canonical_output_slot]) and an output only what the renderer shows and
    searches ([dtype], [shape]). *)

module Info : sig
  type t = {
    graph : string;
    node : string;
    attrs : Model_explorer.NodeAttribute.t list;  (** the node's pane-only *)
    outputs : Model_explorer.MetadataItem.t list;
        (** per output slot, its pane-only attributes; a slot with none is
            absent *)
  }

  val jsont : t Jsont.t
end

module Table : sig
  type t

  val empty : t

  val find : t -> graph:string -> node:string -> Info.t option
  (** Every node of a split graph has an entry, with empty lists when it had
      nothing pane-only: absence means the node is not in a split graph. *)
end

val split :
  graphs:string list ->
  Model_explorer.Graph.t list ->
  Model_explorer.Graph.t list * Table.t
(** Strips the pane-only metadata from each graph whose id is in [graphs] and
    returns what it took. Other graphs pass unchanged. *)

val inline :
  Table.t -> Model_explorer.Graph.t list -> Model_explorer.Graph.t list
(** The inverse of {!split} on its own output, for a consumer holding a document
    it reads offline (the CLI's [--node-info inline]): each node's pane-only
    metadata appended back. *)
