(* Fold a bfloat16 narrowing copy into the node that produces its operand: the
   producer stores bfloat16 itself, and the copy disappears.

   [To_copy { target = Bfloat16; x }] stores [x]'s binary32 value rounded to
   bfloat16. A covered producer computes in binary32 or binary64 and rounds
   once, at its store, by its output's declared format
   ([Kernel_adapt]'s [Result_conversion], [Output_spec.store]): [Round_bf16]
   rounds through binary32 first ([Expr.Value.bf16_value]), so declaring the
   producer's output bfloat16 stores exactly the bits the copy would have.
   Nothing else changes, so the fold is bitwise by the storage-only contract.

   It applies only where that holds: the copy's operand has the copy as its
   one consumer and is not a graph output (another reader wants binary32), its
   producer has that one output, it is declared binary32 without
   quantization, and the producer's operation is one whose arithmetic does not
   read its output's format. The covered operations are listed, each with a
   fixture. A contraction's C becomes bfloat16, which no contraction helper
   writes yet: the recognizer keeps the scratch buffer (reason
   [output_format]) and the kept loops narrow, so the result is bitwise and
   one invocation shorter.

   A direct rewrite rather than a [Pass]: the producer keeps its node id and
   the copy's output keeps its tensor id, so graph outputs, granted node ids
   and every caller's bindings are unchanged. [Loop_bundle.build] applies it
   before planning storage; the reference evaluators keep the unfolded graph,
   which is what a folded bundle is compared against. *)

open Graph_ir

let covered = function
  | Add _ | Bmm _ | Gelu _ | Linear _ | Mul _ | Rms_norm _ -> true
  | _ -> false

module Fold = struct
  (* the copy removed; the producer's operand edge [x] replaced by the copy's
     output [y] *)
  type t = {
    copy : Node_id.t;
    producer : Node_id.t;
    x : Tensor_id.t;
    y : Tensor_id.t;
  }
end

let binary32 (g : graph) id =
  match Tensor_id.Map.find_opt id g.Graph.tensors with
  | Some { Tensor_sig.fmt = Payload.Fmt Payload.F32; quant = None; _ } -> true
  | _ -> false

let folds (g : graph) =
  let producer =
    List.fold_left
      (fun acc (n : node) ->
        List.fold_left
          (fun acc o -> Tensor_id.Map.add o n acc)
          acc n.Node.outputs)
      Tensor_id.Map.empty g.Graph.nodes
  in
  let uses =
    List.fold_left
      (fun acc (n : node) ->
        List.fold_left
          (fun acc r ->
            Tensor_id.Map.update r
              (fun c -> Some (1 + Option.value c ~default:0))
              acc)
          acc
          (List.sort_uniq Tensor_id.compare (operands n.Node.op)))
      Tensor_id.Map.empty g.Graph.nodes
  in
  List.filter_map
    (fun (c : node) ->
      match (c.Node.op, c.Node.outputs) with
      | ( To_copy { Pointwise.To_copy.target = Pointwise.To_copy.Bfloat16; x },
          [ y ] ) -> (
          match Tensor_id.Map.find_opt x producer with
          | Some (p : node)
            when covered p.Node.op && p.Node.outputs = [ x ]
                 && Tensor_id.Map.find_opt x uses = Some 1
                 && (not (List.mem x g.Graph.outputs))
                 && binary32 g x ->
              Some { Fold.copy = c.Node.id; producer = p.Node.id; x; y }
          | _ -> None)
      | _ -> None)
    g.Graph.nodes

let rec without copies (grp : Group.t) =
  {
    grp with
    Group.items =
      List.filter_map
        (function
          | Group.Node id when Node_id.Set.mem id copies -> None
          | Group.Node _ as i -> Some i
          | Group.Group sub -> Some (Group.Group (without copies sub)))
        grp.Group.items;
  }

let apply (g : graph) =
  match folds g with
  | [] -> g
  | fs ->
      let copies =
        Node_id.Set.of_list (List.map (fun (f : Fold.t) -> f.Fold.copy) fs)
      in
      let output_of =
        List.fold_left
          (fun acc (f : Fold.t) -> Node_id.Map.add f.Fold.producer f.Fold.y acc)
          Node_id.Map.empty fs
      in
      {
        g with
        Graph.nodes =
          List.filter_map
            (fun (n : node) ->
              if Node_id.Set.mem n.Node.id copies then None
              else
                match Node_id.Map.find_opt n.Node.id output_of with
                | Some y -> Some { n with Node.outputs = [ y ] }
                | None -> Some n)
            g.Graph.nodes;
        root = without copies g.Graph.root;
        tensors =
          List.fold_left
            (fun acc (f : Fold.t) -> Tensor_id.Map.remove f.Fold.x acc)
            g.Graph.tensors fs;
      }
