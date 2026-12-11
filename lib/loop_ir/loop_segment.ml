(* Pointwise segments of a Native graph, each lowered as one kernel. See the
   .mli. *)

open Graph_ir

type t = {
  root : Node_id.t;
  members : Node_id.t list;
  reads : Tensor_id.t list;
  placed : Fusion_plan.t;
  program : Loop_program.t;
}

(* A node a segment may hold: one output, lowered per node (no Region body, no
   granted stub), every value of its kernel pointwise. *)
let eligible ~limits ~activation (g : graph) (n : node) =
  match n.Node.outputs with
  | [ _ ] when not (Region_computation.is_region_authored n.Node.op) -> (
      match n.Node.op with
      | Attention_layer _ -> false
      | _ -> (
          match
            Err.payload
              (Loop_node_program.kernel ~limits ~activation g n
                 ~output:Output_ordinal.zero)
          with
          | Ok k -> Fusion_plan.pointwise (Fusion_plan.default k)
          | Error _ -> false))
  | _ -> false

(* The candidate groups, each in node order with its root last: a node joins
   the group of the one reader of its output, when both are eligible and the
   output is not a graph output. *)
let groups ~limits ~activation (g : graph) =
  let ok =
    List.fold_left
      (fun m (n : node) ->
        Node_id.Map.add n.Node.id (eligible ~limits ~activation g n) m)
      Node_id.Map.empty g.Graph.nodes
  in
  let producer =
    List.fold_left
      (fun m (n : node) ->
        List.fold_left (fun m o -> Tensor_id.Map.add o n m) m n.Node.outputs)
      Tensor_id.Map.empty g.Graph.nodes
  in
  let readers =
    List.fold_left
      (fun m (n : node) ->
        List.fold_left
          (fun m r ->
            Tensor_id.Map.update r
              (fun c -> Some (1 + Option.value c ~default:0))
              m)
          m
          (List.sort_uniq Tensor_id.compare (operands n.Node.op)))
      Tensor_id.Map.empty g.Graph.nodes
  in
  let joins x =
    match Tensor_id.Map.find_opt x producer with
    | Some (p : node)
      when Node_id.Map.find p.Node.id ok
           && Tensor_id.Map.find_opt x readers = Some 1
           && not (List.mem x g.Graph.outputs) ->
        Some p
    | _ -> None
  in
  (* root -> its members in node order, the root last *)
  let groups =
    List.fold_left
      (fun groups (c : node) ->
        if not (Node_id.Map.find c.Node.id ok) then groups
        else
          let absorbed =
            List.filter_map joins
              (List.sort_uniq Tensor_id.compare (operands c.Node.op))
          in
          let members =
            List.concat_map
              (fun (p : node) ->
                Option.value
                  (Node_id.Map.find_opt p.Node.id groups)
                  ~default:[ p ])
              absorbed
          in
          let groups =
            List.fold_left
              (fun m (p : node) -> Node_id.Map.remove p.Node.id m)
              groups absorbed
          in
          Node_id.Map.add c.Node.id (members @ [ c ]) groups)
      Node_id.Map.empty g.Graph.nodes
  in
  let position =
    List.fold_left
      (fun (m, k) (n : node) -> (Node_id.Map.add n.Node.id k m, k + 1))
      (Node_id.Map.empty, 0) g.Graph.nodes
    |> fst
  in
  Node_id.Map.fold
    (fun _ nodes acc ->
      match nodes with
      | _ :: _ :: _ ->
          List.sort
            (fun (a : node) (b : node) ->
              compare
                (Node_id.Map.find a.Node.id position)
                (Node_id.Map.find b.Node.id position))
            nodes
          :: acc
      | _ -> acc)
    groups []

let plan ?(limits = Kernel.Limits.default)
    ?(activation = Activation_policy.Reference) (g : graph) =
  let open Err.Syntax in
  Err.List.fold_left
    (fun acc nodes ->
      let root = List.nth nodes (List.length nodes - 1) in
      let members = List.filter (fun n -> n != root) nodes in
      let program = Eval_symbolic.segment_program ~limits ~activation g nodes in
      let+ lowered =
        Loop_node_program.lower_segment ~limits program
          ~members:(List.concat_map (fun (n : node) -> n.Node.outputs) members)
          ~oid:(List.hd root.Node.outputs)
      in
      match lowered with
      | None -> acc
      | Some (placed, loop) ->
          {
            root = root.Node.id;
            members = List.map (fun (n : node) -> n.Node.id) members;
            reads = List.map fst program.Stage_program.inputs;
            placed;
            program = loop;
          }
          :: acc)
    []
    (groups ~limits ~activation g)
  |> Err.map List.rev
