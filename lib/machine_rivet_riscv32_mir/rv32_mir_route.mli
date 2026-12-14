(** The RV32 route of a model bundle: each invocation's generic program is
    selected onto ILP32, allocated, framed and published, then emitted as a
    typed Rivet module and run as one process under qemu-riscv32. The allocator
    instances the implementation applies are not exported. *)

module Art = Machine_model.Mir_artifact
module Route = Machine_model.Mir_model_route
module H = Machine_rivet_riscv32.Rv32_harness
module Profile = Machine_rivet_riscv32.Rv32_profile

(** Which allocator makes the physical program. *)
module Allocation : sig
  type t =
    | Reference  (** the stack-based reference allocator *)
    | Scanned  (** sink scheduling, then split linear scan *)

  val name : t -> string
end

(** How wide a vector register the selection uses: one register of four binary32
    lanes, or an aligned group of four registers of sixteen (LMUL 4), which only
    the scanned allocator places. *)
module Registers : sig
  type t = Grouped | Grouped8 | Single

  val name : t -> string
  val bytes : t -> int64

  val auto : t list
  (** The groupings a kernel tries on a Zve32f core, in order: groups of eight,
      then four, then one register. The wider grouping is the faster on every
      transformer kernel measured on Coral's RTL core. A relaxed RMS norm of
      sixty-seven terms preferred four while two vectors were too few to
      schedule its sum; at LMUL 8 two now schedule, with one accumulator. *)

  val target : t -> Ssa_ir.Ssa_target.t
  (** The Zve32f target at VLEN 128 a grouping's kernel is planned against:
      thirty-two binary32 lanes for groups of eight, sixteen otherwise. The
      physical width and the planned one differ for [Single]: four lanes a
      register, but planned at sixteen like [Grouped], so a loop too short for
      one stays scalar for both. *)

  val order : vectorized:(t -> Ssa_ir.Ssa_vectorize.report option) -> t list
  (** {!auto}, except groups of four first ([Grouped; Grouped8; Single]) when
      the plan at {!target}[ Grouped8] vectorizes no loop, keeps one scalar as
      too short with between {!target}[ Grouped]'s lanes and fewer than
      [Grouped8]'s trips, and the plan at [Grouped] vectorizes a loop: a
      lowering at LMUL 8 then succeeds holding only scalar code. [vectorized r]
      is the vectorizer's report of the plan at {!target}[ r], [None] when
      planning failed, which keeps {!auto}; [Grouped]'s is asked only when the
      first test passes. A plan that vectorizes anything at LMUL 8 keeps it,
      since one enclosing vector loop can subsume several inner ones. *)

  val ordered_fp32 :
    ?contractions:bool ->
    ?in_place:Ssa_ir.Ssa_contract.Capability.t ->
    Loop_ir.Loop_bundle.invocation ->
    t list
  (** {!order} over [Fp32_ordered] plans of the invocation ({!Ssa_backends.plan}
      with the same [contractions] and [in_place] the route lowers with): the
      automatic order of an ordered binary32 kernel. *)
end

type published = {
  artifact :
    ( Machine_target_riscv32.Rv32_op.t,
      Machine_target_riscv32.Rv32_op.test )
    Art.t;
  record : Machine_ir.Mir_id.Region.t;
}

val publish :
  ?select_mutation:Machine_target_riscv32.Rv32_select.Mutation.t ->
  ?scan_mutation:Machine_alloc.Mir_scan.Mutation.t ->
  ?bf16:Machine_ir.Mir_bf16.Forms.t ->
  ?registers:Registers.t ->
  allocation:Allocation.t ->
  sites:Machine_ir.Mir_failure.Site_entry.t array ->
  Machine_ir.Mir_verify.Generic.t ->
  (published, string) result
(** Selection, allocation, frame realization and publication. *)

val harness_slots :
  record:Machine_ir.Mir_id.Region.t ->
  ('a, 'b) Rv32_mir_module.Table.Art.t ->
  (H.slot list, string) result

val generated : ('a, 'b) Art.t -> Contraction.t list
val attentions : ('a, 'b) Art.t -> Attention_block.t list

val contraction_engine :
  ('a, 'b) Art.t -> Contraction.t -> Contraction.Select.Engine.t option

val bf16_forms :
  (Machine_target_riscv32.Rv32_op.t, 'b) Art.t -> Machine_ir.Mir_bf16.Forms.t
(** The bfloat16 forms the artifact's selected code uses: what legalization
    left, which admission checks against an executor's approvals. *)

val approved_forms :
  Coral_bf16_approval.Identity.t -> Machine_ir.Mir_bf16.Forms.t
(** The forms {!Coral_bf16_approval} approves for an identity, in Machine IR's
    vocabulary: none for a binary the table does not know, whatever extensions
    it declares. *)

(** The qemu a route runs on, resolved once when the route is built. The offered
    forms and admission both read it, so they cannot disagree, and every run
    launches its resolved path, so the binary that runs is the one hashed. *)
module Executor : sig
  type t = {
    qemu : Machine_rivet_riscv32.Rv32_process.Executable.t;
        (** the resolved [qemu-riscv32]: real path, SHA-256, [--version] line *)
    cpu : string option;
        (** the exact [-cpu] every run passes; [None] for the encoder profile's
        *)
  }

  val resolve : ?cpu:string -> unit -> (t, string) result

  val identity : t -> Coral_bf16_approval.Identity.t option
  (** The approval table's key: the executable's digest and version and the
      [-cpu]. None without a [-cpu], since the launch would then take the
      profile's, which the forms chosen decide. *)

  val approved : t -> Machine_ir.Mir_bf16.Forms.t
  (** {!approved_forms} of the {!identity}; none without one. *)
end

(** Where a route's bfloat16 forms come from. *)
module Approvals : sig
  (* @alphabetical *)
  type t =
    | Executor
        (** the executor's rows in the approval table (the default): forms the
            probe found bitwise on this binary at this [-cpu] *)
    | Synthetic of Machine_ir.Mir_bf16.Forms.t
        (** a set given in place of any row, offered and admitted as if
            approved: an override for tests of forms no row approves (VLEN 1024,
            widening), not evidence *)

  val forms : t -> (Executor.t, string) result -> Machine_ir.Mir_bf16.Forms.t
  (** The set: the executor's approvals ({!Executor.approved}; none when it did
      not resolve), or the synthetic one. *)
end

val profile : ('a, 'b) Art.t -> Profile.t
(** The encoder profile the artifact's selected forms need: the BF16 vector one
    when a form is a native bfloat16 conversion (its features name [Zvfbfmin]),
    the vector one for any other vector form or a generated function, else the
    default. For encoding only: qemu's CPU is the executor's when one is given.
*)

val rvv_module :
  ?mutation:Coralnpu_kernels.Rvv_contraction.Mutation.t ->
  ?plan:Coral_transfer.Transfer_plan.Witness.t ->
  ?narrow_v:bool ->
  ?mac:Coralnpu_kernels.Rvv_contraction.Mac.t ->
  Contraction.t ->
  ( Rivet_riscv32_encode.Instruction.t Rivet_asm_core.Normalized_ast.module_,
    string )
  result

(** The generated functions' modules, and the bfloat16 forms their code uses
    beyond the artifact's own. *)
module Helpers : sig
  type 'm t = { modules : 'm list; bf16 : Machine_ir.Mir_bf16.Form.t list }
end

val helpers :
  ?kernel_mutation:Coralnpu_kernels.Rvv_contraction.Mutation.t ->
  ?bf16:Machine_ir.Mir_bf16.Forms.t ->
  ?plan:
    (Contraction.t ->
    (Coral_transfer.Transfer_plan.Witness.t option, string) result) ->
  ?other:
    (Contraction.t ->
    ( Rivet_riscv32_encode.Instruction.t Rivet_asm_core.Normalized_ast.module_,
      string )
    result
    option) ->
  ?attention:
    (Attention_block.t ->
    ( Rivet_riscv32_encode.Instruction.t Rivet_asm_core.Normalized_ast.module_,
      string )
    result) ->
  ('a, 'b) Art.t ->
  ( Rivet_riscv32_encode.Instruction.t Rivet_asm_core.Normalized_ast.module_
    Helpers.t,
    string )
  result
(** The generated functions' modules: [other]'s realization where it has one (a
    matrix engine's, say), else the RVV one under [plan]'s checked transfer
    plan, if any (one call per function, in the order the artifact lists them).
    The RVV function takes Zvfbfwma's multiply-add where [bf16] (default none:
    the executor's approved forms) has [Wmacc_vf] and the product takes it
    ({!Coralnpu_kernels.Rvv_contraction.mac}); [bf16] in the result names it,
    for admission. An RVV function whose text ({!emitted_bf16}) holds other
    forms than its variant predicts is an [Error]. *)

val emitted_bf16 :
  Rivet_riscv32_encode.Instruction.t Rivet_asm_core.Normalized_ast.module_ ->
  Machine_ir.Mir_bf16.Forms.t
(** The bfloat16 forms a generated function's text uses, by mnemonic; a vector
    narrowing reads as [Narrow_v]. *)

val helper_modules :
  ?kernel_mutation:Coralnpu_kernels.Rvv_contraction.Mutation.t ->
  ?plan:
    (Contraction.t ->
    (Coral_transfer.Transfer_plan.Witness.t option, string) result) ->
  ?other:
    (Contraction.t ->
    ( Rivet_riscv32_encode.Instruction.t Rivet_asm_core.Normalized_ast.module_,
      string )
    result
    option) ->
  ?attention:
    (Attention_block.t ->
    ( Rivet_riscv32_encode.Instruction.t Rivet_asm_core.Normalized_ast.module_,
      string )
    result) ->
  ('a, 'b) Art.t ->
  ( Rivet_riscv32_encode.Instruction.t Rivet_asm_core.Normalized_ast.module_ list,
    string )
  result
(** {!helpers}' modules, every RVV function with the widened multiply-add. *)

val image_profile :
  (Machine_target_riscv32.Rv32_op.t, 'b) Art.t -> 'm Helpers.t -> Profile.t
(** {!profile}, or the BF16 vector one when a helper uses a native bfloat16
    form. *)

val prepare :
  ?mutation:Rv32_mir_module.F.Mutation.t ->
  ?kernel_mutation:Coralnpu_kernels.Rvv_contraction.Mutation.t ->
  ?bf16:Machine_ir.Mir_bf16.Forms.t ->
  published ->
  (H.prepared, string) result
(** The process image of a published artifact and its helpers. [bf16] (default
    none) is the forms approved for the executor it runs on: a form the
    artifact's code ({!bf16_forms}) or a helper's uses outside it refuses the
    image ("bf16 form not approved: narrow_v"). *)

val regions_program :
  ('a, 'b) Machine_ir.Mir_phys.Program.t -> ('c, 'd) Machine_ir.Mir_program.t

val region_bytes :
  Machine_interp.Mir_memory.t ->
  Machine_interp.Mir_interp.Binding.t ->
  Machine_ir.Mir_id.Region.t ->
  Core.Storage_units.Byte_size.t ->
  (Machine_interp.Mir_memory.Key.t * string, string) result

val run_once :
  executor:Executor.t ->
  ?on_run:(H.outcome -> unit) ->
  H.prepared ->
  published:published ->
  Machine_interp.Mir_memory.t ->
  Machine_interp.Mir_interp.Binding.t ->
  (int32, string) result

val exec_of :
  ?mutation:Rv32_mir_module.F.Mutation.t ->
  ?kernel_mutation:Coralnpu_kernels.Rvv_contraction.Mutation.t ->
  ?select_mutation:Machine_target_riscv32.Rv32_select.Mutation.t ->
  ?scan_mutation:Machine_alloc.Mir_scan.Mutation.t ->
  ?bf16:Machine_ir.Mir_bf16.Forms.t ->
  ?registers:Registers.t ->
  executor:(Executor.t, string) result ->
  ?on_run:(H.outcome -> unit) ->
  allocation:Allocation.t ->
  sites:Machine_ir.Mir_failure.Site_entry.t array ->
  Machine_ir.Mir_verify.Generic.t ->
  (Route.Exec.t, string) result

val route :
  ?mutation:Rv32_mir_module.F.Mutation.t ->
  ?kernel_mutation:Coralnpu_kernels.Rvv_contraction.Mutation.t ->
  ?select_mutation:Machine_target_riscv32.Rv32_select.Mutation.t ->
  ?scan_mutation:Machine_alloc.Mir_scan.Mutation.t ->
  ?approvals:Approvals.t ->
  ?registers:Registers.t ->
  ?cpu:string ->
  ?on_run:(H.outcome -> unit) ->
  ?allocation:Allocation.t ->
  unit ->
  Route.Route.t
(** The executor is resolved once, here ({!Executor.resolve}): [cpu] is its
    [-cpu], which every run passes to qemu as given (the encoder profile,
    {!profile}, never picks it), and every run launches its resolved path.
    [approvals] (default [Executor]) is where the offered forms come from: the
    lowering and selection are offered them and {!prepare} admits against them.
    [on_run] sees each run's outcome, which records the executable and the
    [-cpu] the process ran on. *)
