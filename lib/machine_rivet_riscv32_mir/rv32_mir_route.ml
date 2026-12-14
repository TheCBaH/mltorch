(* The RV32 route of a model bundle: each invocation's generic program is
   selected onto ILP32, allocated, framed and published, then emitted as a
   typed Rivet module and planned with the process harness into a static ELF,
   built once. A run is one process under qemu-riscv32: the invocation's
   bound regions and failure record are slots of the shared output file,
   written before and read back after, so the tensors stay the context's own
   memory and a bundle's routes compare byte for byte; the other regions are
   the ELF's zero-filled data. *)

open Machine_ir
open Machine_interp
open Machine_target_riscv32
module A = Machine_alloc.Mir_ref_alloc.Make (Rv32) (Rv32_regs)
module Ls = Machine_alloc.Mir_linear_scan.Make (Rv32) (Rv32_regs)

module Ls_grouped =
  Machine_alloc.Mir_linear_scan.Make (Rv32) (Rv32_regs.Grouped)

module Ls_grouped8 =
  Machine_alloc.Mir_linear_scan.Make (Rv32) (Rv32_regs.Grouped8)

module Sch = Machine_alloc.Mir_schedule.Make (Rv32)
module Fr = Machine_alloc.Mir_frame.Make (Rv32) (Rv32_frame)
module Pub = Machine_model.Mir_artifact.Make (Rv32)
module Art = Machine_model.Mir_artifact
module Route = Machine_model.Mir_model_route
module Table = Machine_rivet_common.Rivet_table
module H = Machine_rivet_riscv32.Rv32_harness
module U = Core.Storage_units
module Profile = Machine_rivet_riscv32.Rv32_profile

let ( let* ) = Result.bind

(* Which allocator makes the physical program. *)
module Allocation = struct
  type t =
    | Reference  (** the stack-based reference allocator *)
    | Scanned  (** sink scheduling, then split linear scan *)

  let name = function Reference -> "reference" | Scanned -> "scanned"
end

(* How wide a vector register the selection uses: one register of four
   binary32 lanes, or an aligned group of four registers of sixteen (LMUL 4),
   which only the scanned allocator places. *)
module Registers = struct
  type t = Grouped | Grouped8 | Single

  let name = function
    | Grouped -> "grouped"
    | Grouped8 -> "grouped8"
    | Single -> "single"

  let bytes = function Grouped -> 64L | Grouped8 -> 128L | Single -> 16L

  (* the preference order a kernel tries *)
  let auto = [ Grouped8; Grouped; Single ]

  let target = function
    | Grouped8 -> Ssa_ir.Ssa_target.zve32f128_m8
    | Grouped | Single -> Ssa_ir.Ssa_target.zve32f128

  (* the binary32 lanes one vector iteration of the grouping's plan covers *)
  let lanes r =
    Int64.of_int
      (Ssa_ir.Ssa_type.Lanes.to_int
         (Ssa_ir.Ssa_target.f32 (target r)).Ssa_ir.Ssa_target.lanes)

  let order ~vectorized =
    let open Ssa_ir.Ssa_vectorize in
    let vector (d : Decision.t) = d.Decision.outcome = Decision.Vectorized in
    (* a loop LMUL 4 covers in full vectors but LMUL 8 finds too short *)
    let short (d : Decision.t) =
      match d.Decision.outcome with
      | Decision.Kept_scalar (Reason.Too_short { trips; _ }) ->
          lanes Grouped <= trips && trips < lanes Grouped8
      | _ -> false
    in
    match vectorized Grouped8 with
    | Some m8 when (not (List.exists vector m8)) && List.exists short m8 -> (
        match vectorized Grouped with
        | Some m4 when List.exists vector m4 -> [ Grouped; Grouped8; Single ]
        | _ -> auto)
    | _ -> auto

  let ordered_fp32 ?contractions ?in_place inv =
    order ~vectorized:(fun r ->
        Result.to_option
          (Result.map
             (fun (p : Ssa_ir.Ssa_plan.t) -> p.Ssa_ir.Ssa_plan.vectorized)
             (Ssa_backends.plan ?contractions ?in_place
                ~numerics:Ssa_ir.Ssa_numerics.Fp32_ordered ~target:(target r)
                inv)))
end

type published = {
  artifact : (Rv32_op.t, Rv32_op.test) Art.t;
  record : Mir_id.Region.t;
}

(* Selection, allocation, frame realization and publication. *)
let publish ?select_mutation ?scan_mutation ?bf16
    ?(registers = Registers.Single) ~allocation ~sites
    (g : Mir_verify.Generic.t) =
  let* planning =
    Option.to_result ~none:"a generic program with no planning summary"
      (Mir_verify.Generic.program g).Mir_program.planning
  in
  let* res =
    Result.map_error
      (Fmt.str "%a" Rv32_select.Refusal.pp)
      (Err.payload
         (Rv32_select.program ?mutation:select_mutation ?bf16
            ~register_bytes:(Registers.bytes registers)
            ~sites ~unlisted:Mir_failure.Unlisted.Unreachable g))
  in
  let* v, phys =
    match (allocation, registers) with
    | Allocation.Reference, (Registers.Grouped | Registers.Grouped8) ->
        Error "the reference allocator does not allocate register groups"
    | Allocation.Reference, Registers.Single ->
        Ok (res.Rv32_select.selected, A.allocate res.Rv32_select.selected)
    | Allocation.Scanned, _ ->
        let* s =
          Result.map_error
            (Fmt.str "schedule: %a" Machine_alloc.Mir_schedule.Refusal.pp)
            (Sch.schedule Machine_alloc.Mir_schedule.Policy.Sink
               res.Rv32_select.selected)
        in
        Ok
          ( s,
            match registers with
            | Registers.Grouped -> Ls_grouped.allocate ?mutation:scan_mutation s
            | Registers.Grouped8 ->
                Ls_grouped8.allocate ?mutation:scan_mutation s
            | Registers.Single -> Ls.allocate ?mutation:scan_mutation s )
  in
  let* real =
    Result.map_error
      (Fmt.str "frame: %a" Machine_alloc.Mir_frame.Refusal.pp)
      (Fr.realize phys)
  in
  let* artifact =
    Result.map_error (( ^ ) "publish: ") (Pub.publish ~planning v real)
  in
  let sel = Rv32_stage.Sel.Verified.selected v in
  let* view =
    Option.to_result ~none:"the failure record names no view"
      (Mir_program.find_view sel.Rv32_stage.Sel.program res.Rv32_select.record)
  in
  Ok { artifact; record = view.Mir_view.region }

(* The process slots, in the table's order: a bound region or the record is
   in the output file, so its bytes go in and come back; any other region is
   zero-filled memory of the ELF. *)
let harness_slots ~record artifact =
  let checked r = Result.map_error (Fmt.str "%a" U.pp_error) (Err.payload r) in
  List.fold_right
    (fun (s : Table.slot) acc ->
      let* acc = acc in
      let placement =
        match s.Table.section with
        | Art.Section.Bound -> H.Placement.Out
        | _ when Mir_id.Region.equal s.Table.region record -> H.Placement.Out
        | _ -> H.Placement.Bss
      in
      let* size = checked (U.Byte_size.of_int64 s.Table.size) in
      let* align = checked (U.Byte_alignment.of_int64 s.Table.align) in
      Ok ({ H.size; align; placement } :: acc))
    (Rv32_mir_module.slots artifact)
    (Ok [])

(* The contractions an artifact calls, each a function generated beside it. *)
let generated artifact =
  List.filter_map
    (fun (s : Art.Symbol.t) ->
      match s.Art.Symbol.kind with
      | Art.Symbol.Generated_function d -> Some d
      | Art.Symbol.Data _ | Art.Symbol.External_function _
      | Art.Symbol.Function _ | Art.Symbol.Generated_attention _ ->
          None)
    (Art.symbols artifact)

(* The attentions an artifact calls, each a function generated beside it. *)
let attentions artifact =
  List.filter_map
    (fun (s : Art.Symbol.t) ->
      match s.Art.Symbol.kind with
      | Art.Symbol.Generated_attention d -> Some d
      | Art.Symbol.Data _ | Art.Symbol.External_function _
      | Art.Symbol.Function _ | Art.Symbol.Generated_function _ ->
          None)
    (Art.symbols artifact)

let contraction_engine artifact d =
  Mir_planning.contraction_engine (Art.identity artifact).Art.Identity.planning
    d

(* The profile an artifact needs: the vector one when it uses Zve32f forms or
   calls a generated contraction (an RVV function), else the default. Rivet's
   feature set and qemu's CPU follow it. *)
let profile artifact =
  let features = (Art.identity artifact).Art.Identity.features in
  if List.mem Mir_target.Feature.Zvfbfmin features then
    Profile.Rv32imf_zve32f_zvfbfwma_ilp32f
  else if
    List.mem Mir_target.Feature.Zve32f features
    || generated artifact <> []
    || attentions artifact <> []
  then Profile.Rv32imf_zve32f_ilp32f
  else Profile.Rv32imf_ilp32f

(* The bfloat16 forms an artifact's selected code uses, read back from its
   forms ({!Machine_target_riscv32.Rv32_op.bf16_form}): what legalization
   left, never what the lowering was offered. *)
let bf16_forms artifact =
  let phys = Art.program artifact in
  Mir_bf16.Forms.of_list
    (List.concat_map
       (fun (f : _ Mir_phys.Func.t) ->
         List.concat_map
           (fun (b : _ Mir_phys.Block.t) ->
             List.filter_map
               (function
                 | Mir_phys.Instr.Exec
                     { instr = { Mir_instr.op = Mir_sel.Op.Machine o; _ }; _ }
                 | Mir_phys.Instr.Remat
                     { instr = { Mir_instr.op = Mir_sel.Op.Machine o; _ }; _ }
                   ->
                     Rv32_op.bf16_form o
                 | _ -> None)
               b.Mir_phys.Block.body)
           f.Mir_phys.Func.blocks)
       phys.Mir_phys.Program.funcs)

(* An approved form in Machine IR's vocabulary. *)
let mir_form : Coral_bf16_approval.Form.t -> Mir_bf16.Form.t = function
  | Coral_bf16_approval.Form.Flh -> Mir_bf16.Form.Flh
  | Coral_bf16_approval.Form.Narrow_v -> Mir_bf16.Form.Narrow_v
  | Coral_bf16_approval.Form.Narrow_v_nan_fixup ->
      Mir_bf16.Form.Narrow_v_nan_fixup
  | Coral_bf16_approval.Form.Scalar_narrow -> Mir_bf16.Form.Scalar_narrow
  | Coral_bf16_approval.Form.Scalar_widen -> Mir_bf16.Form.Scalar_widen
  | Coral_bf16_approval.Form.Widen_v -> Mir_bf16.Form.Widen_v
  | Coral_bf16_approval.Form.Widen_v_nan_canonical ->
      Mir_bf16.Form.Widen_v_nan_canonical
  | Coral_bf16_approval.Form.Wmacc_vf -> Mir_bf16.Form.Wmacc_vf
  | Coral_bf16_approval.Form.Wmacc_vv -> Mir_bf16.Form.Wmacc_vv

(* The forms an identity is approved for: none for a binary the table does
   not know, whatever extensions it declares. *)
let approved_forms identity =
  Mir_bf16.Forms.of_list
    (List.map
       (fun (a : Coral_bf16_approval.Approval.t) ->
         mir_form a.Coral_bf16_approval.Approval.form)
       (Coral_bf16_approval.approvals identity))

(* The qemu a route runs on, resolved once when the route is built: the
   executable's path, digest and version, and the exact [-cpu]. The offered
   forms and admission both read it, and every run launches its path. *)
module Executor = struct
  type t = {
    qemu : Machine_rivet_riscv32.Rv32_process.Executable.t;
    cpu : string option;
  }

  let resolve ?cpu () =
    Result.map
      (fun qemu -> { qemu; cpu })
      (Machine_rivet_riscv32.Rv32_process.Executable.resolve ())

  (* No identity without a [-cpu]: the launch then takes the profile's, which
     depends on the forms the identity would choose. *)
  let identity t =
    Option.map
      (fun cpu ->
        Coral_bf16_approval.Identity.Qemu
          {
            executable_sha256 =
              t.qemu.Machine_rivet_riscv32.Rv32_process.Executable.sha256;
            version =
              t.qemu.Machine_rivet_riscv32.Rv32_process.Executable.version;
            cpu;
          })
      t.cpu

  let approved t =
    match identity t with
    | Some identity -> approved_forms identity
    | None -> Mir_bf16.Forms.empty
end

(* Where a route's bfloat16 forms come from. *)
module Approvals = struct
  type t =
    | Executor  (** the executor's rows in the approval table *)
    | Synthetic of Mir_bf16.Forms.t
        (** a set given in place of any row: an override, not evidence *)

  let forms t (executor : (Executor.t, string) result) =
    match (t, executor) with
    | Executor, Ok e -> Executor.approved e
    | Executor, Error _ -> Mir_bf16.Forms.empty
    | Synthetic forms, _ -> forms
end

(* Every bfloat16 form the code uses must be among the executor's approved
   forms: checked against its approvals, never its extensions. *)
let admit_bf16 ~approved forms =
  match List.find_opt (fun f -> not (Mir_bf16.Forms.mem f approved)) forms with
  | None -> Ok ()
  | Some f -> Error (Fmt.str "bf16 form not approved: %a" Mir_bf16.Form.pp f)

(* The bfloat16 forms a generated function's text uses, read from its
   mnemonics: what the helper emitted, checked against what its variant
   predicted. A narrowing is [Narrow_v] (a helper has no NaN fixup). *)
let emitted_bf16
    (m :
      Rivet_riscv32_encode.Instruction.t Rivet_asm_core.Normalized_ast.module_)
    =
  Mir_bf16.Forms.of_list
    (List.filter_map
       (function
         | Rivet_asm_core.Normalized_ast.Instruction { insn; _ } -> (
             let text = Fmt.str "%a" Rivet_riscv32_encode.Instruction.pp insn in
             match String.index_opt text ' ' with
             | Some n -> (
                 match String.sub text 0 n with
                 | "fcvt.bf16.s" -> Some Mir_bf16.Form.Scalar_narrow
                 | "fcvt.s.bf16" -> Some Mir_bf16.Form.Scalar_widen
                 | "flh" -> Some Mir_bf16.Form.Flh
                 | "vfncvtbf16.f.f.w" -> Some Mir_bf16.Form.Narrow_v
                 | "vfwcvtbf16.f.f.v" -> Some Mir_bf16.Form.Widen_v
                 | "vfwmaccbf16.vf" -> Some Mir_bf16.Form.Wmacc_vf
                 | "vfwmaccbf16.vv" -> Some Mir_bf16.Form.Wmacc_vv
                 | _ -> None)
             | None -> None)
         | _ -> None)
       m.Rivet_asm_core.Normalized_ast.items)

(* The RVV function, its refusal rendered for this route's text errors. *)
let rvv_module ?mutation ?plan ?narrow_v ?mac d =
  Result.map_error Coralnpu_kernels.Kernel_refusal.to_string
    (Coralnpu_kernels.Rvv_contraction.module_ ?mutation ?plan ?narrow_v ?mac d)

module Helpers = struct
  type 'm t = { modules : 'm list; bf16 : Mir_bf16.Form.t list }
end

(* The generated functions' modules: [other]'s realization where it has one
   (a matrix engine's, say), else the RVV one, under [plan]'s checked
   transfer plan for it, if any (one call per function, in the order the
   artifact lists them). *)
let helpers ?kernel_mutation ?(bf16 = Mir_bf16.Forms.empty)
    ?(plan = fun _ -> Ok None) ?(other = fun _ -> None)
    ?(attention =
      fun _ -> Error "an attention has no realization on this route") artifact =
  let* attended =
    List.fold_left
      (fun acc d ->
        let* acc = acc in
        let* m =
          Result.map_error
            (fun why -> Fmt.str "attention %s: %s" (Attention_block.name d) why)
            (attention d)
        in
        Ok (acc @ [ m ]))
      (Ok []) (attentions artifact)
  in
  (* the RVV function, with Zvfbfwma's multiply-add where the executor is
     approved for it and the product takes it, and a bfloat16 C narrowed by
     the vector narrowing where it is approved *)
  let rvv d =
    let* plan = plan d in
    let mac =
      Coralnpu_kernels.Rvv_contraction.mac
        ~wmacc:(Mir_bf16.Forms.mem Mir_bf16.Form.Wmacc_vf bf16)
        ~flh:(Mir_bf16.Forms.mem Mir_bf16.Form.Flh bf16)
        ?plan d
    in
    let narrow_v = Mir_bf16.Forms.mem Mir_bf16.Form.Narrow_v bf16 in
    let* m = rvv_module ?mutation:kernel_mutation ?plan ~narrow_v ~mac d in
    let predicted =
      Mir_bf16.Forms.of_list
        ((if narrow_v && d.Contraction.c_format = Contraction.C_format.Bf16 then
            [ Mir_bf16.Form.Narrow_v ]
          else [])
        @
        match mac with
        | Coralnpu_kernels.Rvv_contraction.Mac.Widened -> []
        | Coralnpu_kernels.Rvv_contraction.Mac.Wmacc_vf ->
            [ Mir_bf16.Form.Wmacc_vf ]
        | Coralnpu_kernels.Rvv_contraction.Mac.Wmacc_vf_flh ->
            [ Mir_bf16.Form.Flh; Mir_bf16.Form.Wmacc_vf ])
    in
    (* the forms admission and the encoder profile are chosen from must be
       the ones the text holds *)
    let emitted = emitted_bf16 m in
    if emitted = predicted then Ok (m, predicted)
    else
      Error
        (Fmt.str
           "the function emits bfloat16 forms %a, its variant predicted %a"
           Mir_bf16.Forms.pp emitted Mir_bf16.Forms.pp predicted)
  in
  let without m = Result.map (fun m -> (m, [])) m in
  let* contracted =
    List.fold_left
      (fun acc d ->
        let* acc = acc in
        let* m =
          Result.map_error
            (fun why -> Fmt.str "contraction %s: %s" (Contraction.name d) why)
            (match contraction_engine artifact d with
            | Some Contraction.Select.Engine.Loops ->
                Error
                  "a planned loop contraction must be expanded before lowering"
            | Some Contraction.Select.Engine.Zvt -> (
                match other d with
                | Some m -> without m
                | None ->
                    Error "the route cannot realize the planned matrix engine")
            | Some Contraction.Select.Engine.Rvv -> rvv d
            | None -> (
                match other d with Some m -> without m | None -> rvv d))
        in
        Ok (acc @ [ m ]))
      (Ok []) (generated artifact)
  in
  Ok
    {
      Helpers.modules = List.map fst contracted @ attended;
      bf16 = List.sort_uniq compare (List.concat_map snd contracted);
    }

let helper_modules ?kernel_mutation ?plan ?other ?attention artifact =
  Result.map
    (fun h -> h.Helpers.modules)
    (helpers ?kernel_mutation ?plan ?other ?attention artifact)

(* The artifact's profile, the BF16 vector one when a helper uses a native
   bfloat16 form. *)
let image_profile artifact (h : _ Helpers.t) =
  if h.Helpers.bf16 <> [] then Profile.Rv32imf_zve32f_zvfbfwma_ilp32f
  else profile artifact

(* The artifact as a process image: its module and the harness, planned
   under its profile, once every bfloat16 form its code and its helpers use
   is admitted against [bf16], the executor's approved forms. *)
let prepare ?mutation ?kernel_mutation ?(bf16 = Mir_bf16.Forms.empty)
    { artifact; record } =
  let* () = admit_bf16 ~approved:bf16 (bf16_forms artifact) in
  let* m =
    Result.map_error
      (Fmt.str "%a" Rv32_mir_form.Refusal.pp)
      (Err.payload (Rv32_mir_module.of_artifact ?mutation artifact))
  in
  let* h = helpers ?kernel_mutation ~bf16 artifact in
  let* () = admit_bf16 ~approved:bf16 h.Helpers.bf16 in
  let* slots = harness_slots ~record artifact in
  H.prepare ~profile:(image_profile artifact h) ~entry:Table.entry
    ~kernel:(m :: h.Helpers.modules) slots

let regions_program (p : (_, _) Mir_phys.Program.t) =
  {
    Mir_program.data_model = p.Mir_phys.Program.data_model;
    regions = p.Mir_phys.Program.regions;
    views = p.Mir_phys.Program.views;
    helpers = [];
    funcs = [];
    main = p.Mir_phys.Program.main;
    planning = None;
    revision = Mir_id.Revision.of_int 0;
  }

let region_bytes memory binding (region : Mir_id.Region.t)
    (size : U.Byte_size.t) =
  match Mir_interp.Binding.instance binding region with
  | None -> Error "a region with no memory instance"
  | Some key ->
      Ok
        ( key,
          String.init
            (Int64.to_int (U.Byte_size.to_int64 size))
            (fun i ->
              match
                Mir_memory.read_byte memory key ~offset:(Int64.of_int i)
              with
              | Some b -> Char.chr b
              | None -> '\000') )

(* One run of a prepared image over a context's memory: its bound regions
   in, the process (the executor's qemu, by its resolved path, on its [-cpu]),
   its bound regions and record out. [on_run] sees the process's outcome,
   which names the executable and the [-cpu] it ran on. *)
let run_once ~(executor : Executor.t) ?(on_run = fun _ -> ())
    (prepared : H.prepared) ~published memory binding =
  let slots = Rv32_mir_module.slots published.artifact in
  let* bound =
    List.fold_left
      (fun acc (s : Table.slot) ->
        let* acc = acc in
        match s.Table.section with
        | Art.Section.Bound ->
            let* _, bytes =
              region_bytes memory binding s.Table.region
                (Machine_rivet_common.Rivet_storage.region_bytes s)
            in
            Ok (Some bytes :: acc)
        | _ -> Ok (None :: acc))
      (Ok []) slots
  in
  let bound = Array.of_list (List.rev bound) in
  let* outcome =
    H.run
      ~executable:
        executor.Executor.qemu
          .Machine_rivet_riscv32.Rv32_process.Executable.path
      ?cpu:executor.Executor.cpu prepared ~bound:(fun k -> bound.((k :> int)))
  in
  on_run outcome;
  let* () =
    List.fold_left
      (fun acc (k, bytes) ->
        let* () = acc in
        let s = List.nth slots k in
        match Mir_interp.Binding.instance binding s.Table.region with
        | None -> Error "a region with no memory instance"
        | Some key ->
            Mir_memory.write_string memory key ~offset:0L bytes;
            Ok ())
      (Ok ())
      (List.map
         (fun ((k : Core.Table_slot.t), b) -> ((k :> int), b))
         outcome.H.outputs)
  in
  Ok outcome.H.status

let exec_of ?mutation ?kernel_mutation ?select_mutation ?scan_mutation ?bf16
    ?registers ~executor ?on_run ~allocation ~sites (g : Mir_verify.Generic.t) =
  let* published =
    publish ?select_mutation ?scan_mutation ?bf16 ?registers ~allocation ~sites
      g
  in
  let* prepared = prepare ?mutation ?kernel_mutation ?bf16 published in
  let phys = Art.program published.artifact in
  let run ?fuel:_ memory binding ~invocation:_ =
    match
      Result.bind executor (fun executor ->
          run_once ~executor ?on_run prepared ~published memory binding)
    with
    | Error e -> Mir_observation.Status.Unsupported e
    | Ok status ->
        Mir_record.of_outcome memory binding ~sites ~record:published.record
          (Mir_interp.Outcome.Success
             [
               Mir_datum.Bits
                 (Int64.logand (Int64.of_int32 status) 0xFFFF_FFFFL);
             ])
  in
  Ok
    {
      Route.Exec.instantiate =
        (fun memory ~shared ->
          Mir_interp.instantiate ~shared (regions_program phys) memory
            ~bound:(fun _ -> None));
      run;
      artifact = Some (fun fmt -> Art.pp_summary fmt published.artifact);
      traffic = (fun () -> None);
    }

let route ?mutation ?kernel_mutation ?select_mutation ?scan_mutation
    ?(approvals = Approvals.Executor) ?registers ?cpu ?on_run
    ?(allocation = Allocation.Scanned) () =
  (* the executor, resolved once: its approvals are the forms offered to the
     lowering and to selection and the ones admission checks, and every run
     launches it; none when it cannot be resolved, which a run then reports *)
  let executor = Executor.resolve ?cpu () in
  let bf16 = Approvals.forms approvals executor in
  Route.Route.Custom
    {
      Route.Custom.plan = Result.ok;
      bf16;
      in_place =
        (* the RVV helper adds an epilogue and writes a bfloat16 C, and is
           never streamed here *)
        Some
          {
            Ssa_ir.Ssa_contract.Capability.bf16_c = true;
            epilogue = true;
            may_stream_a = false;
          };
      Route.Custom.name =
        Fmt.str "riscv32 qemu %s%s"
          (Allocation.name allocation)
          (match registers with
          | Some Registers.Grouped -> " grouped"
          | Some Registers.Grouped8 -> " grouped8"
          | Some Registers.Single | None -> "");
      exec =
        (fun ~sites g ->
          exec_of ?mutation ?kernel_mutation ?select_mutation ?scan_mutation
            ~bf16 ?registers ~executor ?on_run ~allocation ~sites g);
    }
