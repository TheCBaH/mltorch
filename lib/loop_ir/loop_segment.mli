(* Pointwise segments of a Native graph, each lowered as one kernel
   ({!Loop_bundle.build}'s [fuse]).

   A segment is a root node and the nodes whose outputs reach it through
   single-reader edges: a node joins the segment of the one node reading its
   output, when that output is not a graph output and both nodes have one
   output, are lowered per node (no Region body, no granted stub) and are
   pointwise ({!Fusion_plan.pointwise}). The nodes are adapted as one kernel
   ({!Eval_symbolic.segment_program}) and placed by {!Fusion_plan.plan}; a
   segment whose plan leaves any member stored is dropped, and its nodes run
   by themselves. The graph is unchanged: fusion is a placement, so every
   member keeps its result conversion and the segment is bitwise the nodes run
   one at a time. *)

open Graph_ir

type t = {
  root : Node_id.t;  (** the last node, whose output the kernel writes *)
  members : Node_id.t list;  (** the others, in node order: not run *)
  reads : Tensor_id.t list;
      (** every edge the kernel reads: the root is their last reader, so they
          stay live until it runs *)
  placed : Fusion_plan.t;
  program : Loop_program.t;
}

val plan :
  ?limits:Kernel.Limits.t ->
  ?activation:Activation_policy.t ->
  graph ->
  (t list, Loop_node_program.error) Err.t
(** Every segment of two or more nodes that fuses, by root in node order. *)
