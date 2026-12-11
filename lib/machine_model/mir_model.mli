(** Whole-model bundles through generic Machine IR. Each invocation's placed
    kernel is lowered to SSA by the bundle path's own producer
    ({!Ssa_backends.program}) and then to generic Machine IR; the bundle's
    schedule, its argument convention (every program buffer, positionally, bound
    to an edge) and its failure-record invocation numbering are kept.

    A {!Context} owns the storage: one memory instance per graph tensor, which
    persists across the context's calls, so a kernel that read a tensor it had
    not been given — or its own output before writing it — would see bytes of an
    earlier call. Neither is allowed to: before each invocation its output
    tensors' bytes become undefined, and the interpreter reports a read of an
    undefined byte as a defect. Each invocation's own scratch (locals, the scan
    meter, parameter tables) is fresh for that invocation. *)

open Graph_ir
open Machine_ir

(** Why an invocation has no Machine IR kernel. *)
module Reason : sig
  type t =
    | Activation of Ssa_ir.Ssa_numerics.activation_refused
        (** the bundle's activation is one the pipeline's policy does not admit
            (an unplanned pipeline is the binary64 reference) *)
    | Attention of string
        (** the selected attention's roles bind no buffer, or its program does
            not take one effect *)
    | Lowering of Machine_lower.Mir_lower.Refusal.t
    | Route of string
        (** the route's selection refusal, or its allocation's rejection *)
    | Source of string  (** the SSA producer's own refusal *)

  val pp : Format.formatter -> t -> unit
end

module Refusal : sig
  type t = { invocation : int32; node : Node_id.t; reason : Reason.t }
  (** [invocation]: the position in the schedule, as a failure record numbers it
  *)

  val pp : Format.formatter -> t -> unit
end

module Route = Mir_model_route.Route
(** Where a kernel runs: the generic interpreter, or a target's selected
    program, or that program reference-allocated, verified and checked. *)

module Stage = Mir_model_route.Stage

val sites : Loop_ir.Loop_bundle.invocation -> Mir_failure.Site_entry.t array
(** An invocation's failure-site table as a record decodes it: its Loop
    program's table, of which only local and scan entries name anything. *)

type t

val prepare :
  ?route:Route.t ->
  ?blocking:Mir_blocking.Policy.t ->
  ?contractions:bool ->
  ?bf16_pairs:bool ->
  ?attention:(Node_id.t -> Attention_site.t option) ->
  ?layer:(Node_id.t -> Layer_site.t option) ->
  ?prepack:bool ->
  ?on_program:
    (Loop_ir.Loop_bundle.invocation ->
    Ssa_ir.Ssa_program.t ->
    (Ssa_ir.Ssa_id.Buffer.t * Machine_ir.Mir_id.Region.t) list ->
    unit) ->
  ?candidates:
    (Loop_ir.Loop_bundle.invocation -> (Route.t * Ssa_backends.Pipeline.t) list) ->
  pipeline:Ssa_backends.Pipeline.t ->
  Loop_ir.Loop_bundle.t ->
  (t, Refusal.t list) result
(** Every invocation lowered (and made executable on [route], [Generic] by
    default, its failure sites bound against the invocation's Loop table), or
    every refusal. [contractions] (default [false]) makes each recognized matrix
    product of a binary32 plan one helper call ({!Ssa_ir.Ssa_contract}), a
    bfloat16 one with the matrix engine's pair rounding when [bf16_pairs]
    (default [false]) says so ({!Ssa_ir.Ssa_plan.resolve}); [prepack] (default
    [false]) makes each one whose B is a constant with strided columns read a
    packed copy, built once when a context is created ({!Ssa_ir.Ssa_prepack});
    Custom routes finalize implementation choices after SSA prepacking and
    before lowering; a recorded contraction engine is carried into the
    compilation summary. [on_program] sees that final SSA program, exactly the
    one lowered (what a cost estimate counts), with the Machine IR region of
    each of its buffers, once the route has made the invocation executable. A
    [Planned] pipeline is admitted unblocked: each invocation is lowered with
    the plan's own summary (its numerics, working precision and target), so its
    comparison oracle is the plan's, not the binary64 reference; a vector form
    the target does not admit is a refusal. [blocking] ([Unblocked] by default)
    needs the [Exact] pipeline; [Feedback] measures through the route's target,
    and on the generic route, which has none, stays unblocked. [attention] names
    the nodes computed as one fused attention: each such node's invocation is
    its program replaced by one {!Ssa_ir.Ssa_op.Attend} over the buffers its
    roles bind (unblocked pipelines only); a role no buffer binds is a refusal.
    [layer] names the nodes computed as one granted attention layer
    ({!Layer_site}), whose bundle was built granting them: each such node's
    invocation is the layer's sequence over its roles' buffers, expanded and
    checked against the plan exactly as a binary32 attention is. [candidates]
    (none by default) chooses per invocation: the routes and pipelines to try,
    in preference order, in place of [route] and [pipeline]; the first that
    lowers is taken and, when none does, the last one's refusal is reported (an
    empty list means [route] and [pipeline]). [on_program] runs once a route has
    made a candidate executable, so it sees only the one taken. *)

type lowered
(** One invocation lowered on a route: its kernel and the constants it asks to
    have packed. *)

val lower_one :
  ?route:Route.t ->
  ?blocking:Mir_blocking.Policy.t ->
  ?contractions:bool ->
  ?bf16_pairs:bool ->
  ?attention:(Node_id.t -> Attention_site.t option) ->
  ?layer:(Node_id.t -> Layer_site.t option) ->
  ?prepack:bool ->
  ?on_program:
    (Loop_ir.Loop_bundle.invocation ->
    Ssa_ir.Ssa_program.t ->
    (Ssa_ir.Ssa_id.Buffer.t * Machine_ir.Mir_id.Region.t) list ->
    unit) ->
  ?constants:Tensor_id.Set.t ->
  pipeline:Ssa_backends.Pipeline.t ->
  invocation:int32 ->
  Loop_ir.Loop_bundle.invocation ->
  (lowered, Refusal.t) result
(** What {!prepare} does for one invocation, the same options meaning the same;
    [invocation] is its position in the schedule, and [constants] (default none)
    the bundle's constant edges, which [prepack] consults. *)

(** One invocation's program as a target's stage holds it, printed. *)
module Stage_text : sig
  type t = { text : string; note : string option }
  (** [note]: the published artifact's summary, on the realized and scanned
      stages *)

  val render :
    sites:Mir_failure.Site_entry.t array ->
    Lowering_key.Target.t ->
    Lowering_key.Mir_stage.t ->
    Mir_verify.Generic.t ->
    (t, Reason.t) result
  (** A generic program ([Generic] prints it as it is, whatever the target), or
      the target's selection, allocation or realization of it. A refusal is the
      stage's own: a selection the target does not admit, a frame that does not
      fit, a checker rejection of the published artifact, or register groups
      asked of the reference allocator ([Riscv32_grouped] with [Allocated] or
      [Realized]). *)

  val of_lowered :
    Lowering_key.Target.t ->
    Lowering_key.Mir_stage.t ->
    lowered ->
    (t, Reason.t) result
  (** {!render} of one {!lower_one} result, its failure sites those of its
      invocation. *)
end

(** One {!lower_one} result's published artifact per target ({!Stage_text}'s
    realized stage, as the Rivet routes consume it); register groups come from
    the scanned allocator, which alone places them. *)
module Artifact : sig
  type 'a t = lowered -> ('a, Reason.t) result

  val aarch64 :
    ( Machine_target_aarch64.A64_op.t,
      Machine_target_aarch64.A64_op.test )
    Mir_artifact.t
    t

  val riscv32 :
    ( Machine_target_riscv32.Rv32_op.t,
      Machine_target_riscv32.Rv32_op.test )
    Mir_artifact.t
    t

  val riscv32_grouped :
    ( Machine_target_riscv32.Rv32_op.t,
      Machine_target_riscv32.Rv32_op.test )
    Mir_artifact.t
    t

  val x86_64 :
    ( Machine_target_x86_64.X64_op.t,
      Machine_target_x86_64.X64_op.test )
    Mir_artifact.t
    t
end

val invocations : t -> int
(** How many invocations the schedule holds. *)

val packed : t -> int
(** How many packed constants the model builds ([prepack]). *)

(** One invocation as a host that runs it by itself needs it: the program, which
    tensor each buffer region binds, and the regions it writes. *)
module Kernel_view : sig
  type t = {
    invocation : Loop_ir.Loop_bundle.invocation;
    program : Mir_verify.Generic.t;
    edges : (Mir_id.Region.t * Tensor_id.t) list;
    outputs : Mir_id.Region.t list;
  }
end

val lowered_view : lowered -> Kernel_view.t
(** The generic program and edge binding of one lowered invocation. *)

val kernel_views : t -> Kernel_view.t list
(** Each invocation, in schedule order. *)

val bundle : t -> Loop_ir.Loop_bundle.t

val tensor_sig : t -> Tensor_id.t -> Tensor_sig.t option
(** The signature of every edge a buffer binds. *)

val blocking : t -> (Node_id.t * Mir_blocking.Decision.t) list
(** Each feedback decision, by the node of its invocation, in schedule order. *)

val generic : t -> Mir_verify.Generic.t list
(** Each invocation's generic program, in schedule order. *)

(** Why a call stopped. *)
module Stop : sig
  type t =
    | At of {
        invocation : int32;
        node : Node_id.t;
        status : Mir_observation.Status.t;
      }  (** the first invocation that did not succeed, and how *)
    | Bind of string  (** a region the interpreter could not bind *)
    | Missing of Tensor_id.t  (** a tensor the call was not given *)
    | Undefined_output of Tensor_id.t
        (** a graph output with a byte no invocation wrote *)

  val pp : Format.formatter -> t -> unit
end

val traffic :
  t ->
  (Loop_ir.Loop_bundle.invocation
  * Machine_interp.Mir_phys_interp.Traffic.t option)
  list
(** Per invocation, what its runs so far executed of the allocation's making:
    frame stores and reloads, register moves, rematerializations and other
    instructions — [None] on a stage that allocates nothing. *)

module Context : sig
  type model := t
  type t

  val create :
    model ->
    constants:(Tensor_id.t -> Tensor.packed option) ->
    (t, Stop.t) result
  (** Storage for every constant, written once. *)

  val run :
    ?fuel:int64 ->
    t ->
    inputs:(Tensor_id.t -> Tensor.packed option) ->
    (Tensor.packed list, Stop.t) result
  (** One call: the inputs written, every invocation run in schedule order on
      the model's route with the math helpers' models, and the graph's outputs
      read back in order. [fuel] bounds each invocation. *)

  val run_prefix :
    ?fuel:int64 ->
    t ->
    inputs:(Tensor_id.t -> Tensor.packed option) ->
    count:int ->
    (Tensor_id.t list, Stop.t) result
  (** An explicit invocation sequence: the inputs written and the first [count]
      invocations run; the tensors they wrote, in schedule order. *)

  val tensor : t -> Tensor_id.t -> (Tensor.packed, Stop.t) result
  (** A tensor's current bytes, decoded by its signature. *)
end
