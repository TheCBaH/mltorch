(* One invocation's generic program made executable on a route: the generic
   interpreter, or a target's selected program — as selected or scheduled — on
   its semantic interpreter, or that program reference-allocated, verified
   physically and checked symbolically, on the physical interpreter — or
   realized with its frames and published as an artifact, which re-verifies and
   re-checks it, and only then run. A checker rejection is a compiler error:
   the kernel is refused, never run. *)

open Machine_ir
open Machine_interp

module Stage = struct
  type t =
    | Allocated  (** reference allocation *)
    | Realized  (** reference allocation, frames, publication *)
    | Scanned
        (** sink scheduling, linear-scan allocation, frames, publication *)
    | Scheduled of Machine_alloc.Mir_schedule.Policy.t
    | Selected

  let name = function
    | Allocated -> "allocated"
    | Realized -> "realized"
    | Scanned -> "scanned"
    | Scheduled p -> "scheduled " ^ Machine_alloc.Mir_schedule.Policy.name p
    | Selected -> "selected"
end

(* What a context needs of a kernel: its storage, and a run's status. *)
module Exec = struct
  type t = {
    instantiate :
      Mir_memory.t ->
      shared:(Mir_id.Region.t -> Mir_memory.Key.t option) ->
      (Mir_interp.Binding.t, string) result;
    run :
      ?fuel:int64 ->
      Mir_memory.t ->
      Mir_interp.Binding.t ->
      invocation:int32 ->
      Mir_observation.Status.t;
    artifact : (Format.formatter -> unit) option;
        (** the published artifact's summary, on the realized stage *)
    traffic : unit -> Mir_phys_interp.Traffic.t option;
        (** what this kernel's runs so far executed of the allocation's making,
            on an allocated stage *)
  }
end

(* A route the caller supplies: a back end this library does not link (native
   code), made executable from an invocation's generic program. *)
module Custom = struct
  type t = {
    name : string;
    plan : Ssa_ir.Ssa_program.t -> (Ssa_ir.Ssa_program.t, string) result;
        (** Final implementation decisions, before generic MIR lowering. *)
    bf16 : Machine_ir.Mir_bf16.Forms.t;
        (** the bfloat16 forms its lowering may emit natively: those its
            executor is approved for *)
    in_place : Ssa_ir.Ssa_contract.Capability.t option;
        (** what its contraction helpers realize of an output written in place
            ([None]: every product keeps its scratch buffer) *)
    exec :
      sites:Mir_failure.Site_entry.t array ->
      Mir_verify.Generic.t ->
      (Exec.t, string) result;
  }
end

module Route = struct
  type t =
    | Aarch64 of Stage.t
    | Custom of Custom.t
    | Generic
    | Riscv32 of Stage.t
    | Riscv32_grouped of Stage.t
        (** sixteen-lane vectors in groups of four registers (LMUL 4); only the
            scanned allocator places them *)
    | X86_64 of Stage.t

  let name = function
    | Aarch64 s -> "aarch64 " ^ Stage.name s
    | Custom c -> c.Custom.name
    | Generic -> "generic"
    | Riscv32 s -> "riscv32 " ^ Stage.name s
    | Riscv32_grouped s -> "riscv32 grouped " ^ Stage.name s
    | X86_64 s -> "x86_64 " ^ Stage.name s
end

let finalize route program =
  match route with
  | Route.Custom c -> c.Custom.plan program
  | Route.Aarch64 _ | Route.Generic | Route.Riscv32 _ | Route.Riscv32_grouped _
  | Route.X86_64 _ ->
      Ok program

(* The forms a route's lowering emits natively: a custom route's own; none
   for the others, whose targets take none. *)
let bf16 = function
  | Route.Custom c -> c.Custom.bf16
  | Route.Aarch64 _ | Route.Generic | Route.Riscv32 _ | Route.Riscv32_grouped _
  | Route.X86_64 _ ->
      Machine_ir.Mir_bf16.Forms.empty

(* The interpreters' helper model adds every epilogue, writes a bfloat16 C and
   streams nothing. *)
let in_place = function
  | Route.Custom c -> c.Custom.in_place
  | Route.Aarch64 _ | Route.Generic | Route.Riscv32 _ | Route.Riscv32_grouped _
  | Route.X86_64 _ ->
      Some
        {
          Ssa_ir.Ssa_contract.Capability.bf16_c = true;
          epilogue = true;
          may_stream_a = false;
        }

let instantiate program memory ~shared =
  Mir_interp.instantiate ~shared program memory ~bound:(fun _ -> None)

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

(* The helper models a program's interpreters run: the math helpers, and one
   per contraction it declares. *)
let models_of (g : Mir_verify.Generic.t) =
  Mir_math_model.all
  @ Mir_contract_model.models (Mir_verify.Generic.program g).Mir_program.helpers
  @ Mir_attention_model.models
      (Mir_verify.Generic.program g).Mir_program.helpers

(* Seconds spent in each back-end stage of one kernel, and what its published
   artifact holds; the clock is the caller's. *)
module Timing = struct
  type t = {
    select : float;
    schedule : float;  (** sink scheduling *)
    allocate : float;  (** reference allocation *)
    scan : float;  (** linear-scan allocation of the scheduled program *)
    realize : float;
    publish : float;  (** re-verification and re-checking included *)
    relocations : int;
    symbols : int;
  }
end

let generic (g : Mir_verify.Generic.t) =
  {
    Exec.instantiate = instantiate (Mir_verify.Generic.program g);
    run =
      (fun ?fuel memory binding ~invocation ->
        match
          (Mir_interp.run ?fuel ~invocation ~models:(models_of g) g memory
             binding ~args:[])
            .Mir_interp.outcome
        with
        | Mir_interp.Outcome.Success _ -> Mir_observation.Status.Success
        | Mir_interp.Outcome.Failure row -> Mir_observation.Status.Failure row
        | Mir_interp.Outcome.Defect (d, _) -> Mir_observation.Status.Defect d
        | Mir_interp.Outcome.Fuel_exhausted ->
            Mir_observation.Status.Fuel_exhausted
        | Mir_interp.Outcome.Unsupported s ->
            Mir_observation.Status.Unsupported s);
    artifact = None;
    traffic = (fun () -> None);
  }

(* The selected and allocated routes of one target. *)
module Target
    (T : Mir_sel_interp.SEMANTICS)
    (R : Machine_alloc.Mir_linear_scan.POOL)
    (F : Machine_alloc.Mir_frame.FRAME with type op = T.op)
    (X : sig
      type result

      val select :
        sites:Mir_failure.Site_entry.t array ->
        Mir_verify.Generic.t ->
        (result, string) Stdlib.result

      val selected : result -> Mir_sel.Make(T).Verified.t
      val record : result -> Mir_id.View.t
    end) =
struct
  module I = Mir_sel_interp.Make (T)
  module A = Machine_alloc.Mir_ref_alloc.Make (T) (R)
  module Ls = Machine_alloc.Mir_linear_scan.Make (T) (R)
  module Sch = Machine_alloc.Mir_schedule.Make (T)
  module V = Mir_phys_verify.Make (T)
  module C = Machine_check.Mir_checker.Make (T)
  module P = Mir_phys_interp.Make (T)
  module Fr = Machine_alloc.Mir_frame.Make (T) (F)
  module Pub = Mir_artifact.Make (T)
  module Pr = Machine_alloc.Mir_pressure.Make (T)
  module Ph = Mir_phys_pp.Make (T)

  let ( let* ) = Result.bind

  let measure ~now ~sites g =
    let timed f =
      let t0 = now () in
      let r = f () in
      (r, now () -. t0)
    in
    let* planning =
      Option.to_result ~none:"a generic program with no planning summary"
        (Mir_verify.Generic.program g).Mir_program.planning
    in
    let res, select = timed (fun () -> X.select ~sites g) in
    let* res = res in
    let v = X.selected res in
    let s, schedule =
      timed (fun () -> Sch.schedule Machine_alloc.Mir_schedule.Policy.Sink v)
    in
    let* s =
      Result.map_error
        (Fmt.str "schedule: %a" Machine_alloc.Mir_schedule.Refusal.pp)
        s
    in
    let _, scan = timed (fun () -> Ls.allocate s) in
    let phys, allocate = timed (fun () -> A.allocate v) in
    let real, realize = timed (fun () -> Fr.realize phys) in
    let* real =
      Result.map_error
        (Fmt.str "frame: %a" Machine_alloc.Mir_frame.Refusal.pp)
        real
    in
    let artifact, publish = timed (fun () -> Pub.publish ~planning v real) in
    let* artifact = Result.map_error (fun e -> "publish: " ^ e) artifact in
    Ok
      {
        Timing.select;
        schedule;
        allocate;
        scan;
        realize;
        publish;
        relocations = List.length (Mir_artifact.relocations artifact);
        symbols = List.length (Mir_artifact.symbols artifact);
      }

  (* The production pipeline's pressure: sink scheduling, linear scan and
     frames. *)
  let pressure ~sites g =
    let* res = X.select ~sites g in
    let* s =
      Result.map_error
        (Fmt.str "schedule: %a" Machine_alloc.Mir_schedule.Refusal.pp)
        (Sch.schedule Machine_alloc.Mir_schedule.Policy.Sink (X.selected res))
    in
    let* real =
      Result.map_error
        (Fmt.str "frame: %a" Machine_alloc.Mir_frame.Refusal.pp)
        (Fr.realize (Ls.allocate s))
    in
    Ok (Pr.report s real)

  (* The artifact a program publishes once framed: the one printers,
     assemblers and loaders consume. *)
  let published_artifact g s phys =
    let* planning =
      Option.to_result ~none:"a generic program with no planning summary"
        (Mir_verify.Generic.program g).Mir_program.planning
    in
    let* real =
      Result.map_error
        (Fmt.str "frame: %a" Machine_alloc.Mir_frame.Refusal.pp)
        (Fr.realize phys)
    in
    Result.map_error (fun e -> "publish: " ^ e) (Pub.publish ~planning s real)

  (* The published artifact of the realized stage (reference allocation) or of
     the scanned one (sink scheduling, linear scan). *)
  let artifact ~scanned ~sites g =
    let* res = X.select ~sites g in
    let v = X.selected res in
    if not scanned then published_artifact g v (A.allocate v)
    else
      let* s =
        Result.map_error
          (Fmt.str "schedule: %a" Machine_alloc.Mir_schedule.Refusal.pp)
          (Sch.schedule Machine_alloc.Mir_schedule.Policy.Sink v)
      in
      published_artifact g s (Ls.allocate s)

  (* A stage's program as text, and the published artifact's summary on a
     realized one. *)
  let text stage ~sites g =
    let* res = X.select ~sites g in
    let v = X.selected res in
    let scheduled policy =
      Result.map_error
        (Fmt.str "schedule: %a" Machine_alloc.Mir_schedule.Refusal.pp)
        (Sch.schedule policy v)
    in
    let selected v =
      Fmt.str "%a" (I.S.pp ?origins:None) (I.S.Verified.selected v)
    in
    let published s phys =
      let* artifact = published_artifact g s phys in
      Ok
        ( Fmt.str "%a" Ph.pp (Mir_artifact.program artifact),
          Some (Fmt.str "%a" Mir_artifact.pp_summary artifact) )
    in
    match stage with
    | Stage.Selected -> Ok (selected v, None)
    | Stage.Scheduled policy ->
        Result.map (fun s -> (selected s, None)) (scheduled policy)
    | Stage.Allocated -> Ok (Fmt.str "%a" Ph.pp (A.allocate v), None)
    | Stage.Realized -> published v (A.allocate v)
    | Stage.Scanned ->
        let* s = scheduled Machine_alloc.Mir_schedule.Policy.Sink in
        published s (Ls.allocate s)

  let exec stage ~sites g =
    let* res = X.select ~sites g in
    let v = X.selected res in
    let program = (I.S.Verified.selected v).I.S.program in
    let record =
      (Option.get (Mir_program.find_view program (X.record res)))
        .Mir_view.region
    in
    let status memory binding outcome =
      Mir_record.of_outcome memory binding ~sites ~record outcome
    in
    let scheduled policy =
      Result.map_error
        (Fmt.str "schedule: %a" Machine_alloc.Mir_schedule.Refusal.pp)
        (Sch.schedule policy v)
    in
    let selected v =
      {
        Exec.instantiate = instantiate program;
        run =
          (fun ?fuel memory binding ~invocation:_ ->
            status memory binding
              (I.run ?fuel ~models:(models_of g) v memory binding ~args:[])
                .I.outcome);
        artifact = None;
        traffic = (fun () -> None);
      }
    in
    match stage with
    | Stage.Selected -> Ok (selected v)
    | Stage.Scheduled policy -> Result.map selected (scheduled policy)
    | Stage.Realized | Stage.Scanned -> (
        let* planning =
          Option.to_result ~none:"a generic program with no planning summary"
            (Mir_verify.Generic.program g).Mir_program.planning
        in
        let* v, phys =
          if stage = Stage.Scanned then
            Result.map
              (fun s -> (s, Ls.allocate s))
              (scheduled Machine_alloc.Mir_schedule.Policy.Sink)
          else Ok (v, A.allocate v)
        in
        let* real =
          Result.map_error
            (Fmt.str "frame: %a" Machine_alloc.Mir_frame.Refusal.pp)
            (Fr.realize phys)
        in
        match Pub.publish ~planning v real with
        | Error e -> Error ("publish: " ^ e)
        | Ok artifact ->
            let phys = Mir_artifact.program artifact in
            let traffic = ref Mir_phys_interp.Traffic.zero in
            Ok
              {
                Exec.instantiate = instantiate (regions_program phys);
                run =
                  (fun ?fuel memory binding ~invocation:_ ->
                    let r =
                      P.run ?fuel ~models:(models_of g) ~realized:true phys
                        memory binding ~args:[]
                    in
                    traffic := Mir_phys_interp.Traffic.add !traffic r.P.traffic;
                    status memory binding r.P.outcome);
                artifact =
                  Some (fun fmt -> Mir_artifact.pp_summary fmt artifact);
                traffic = (fun () -> Some !traffic);
              })
    | Stage.Allocated -> (
        let phys = A.allocate v in
        match Err.payload (V.verify phys) with
        | Error d -> Error (Fmt.str "physical verifier: %a" Mir_diagnostic.pp d)
        | Ok phys -> (
            match Err.payload (C.check v phys) with
            | Error e ->
                Error
                  (Fmt.str "checker: %a" Machine_check.Mir_checker.pp_error e)
            | Ok () ->
                let traffic = ref Mir_phys_interp.Traffic.zero in
                Ok
                  {
                    Exec.instantiate = instantiate (regions_program phys);
                    run =
                      (fun ?fuel memory binding ~invocation:_ ->
                        let r =
                          P.run ?fuel ~models:(models_of g) phys memory binding
                            ~args:[]
                        in
                        traffic :=
                          Mir_phys_interp.Traffic.add !traffic r.P.traffic;
                        status memory binding r.P.outcome);
                    artifact = None;
                    traffic = (fun () -> Some !traffic);
                  }))
end

module A64_route =
  Target (Machine_target_aarch64.A64) (Machine_target_aarch64.A64_regs)
    (Machine_target_aarch64.A64_frame)
    (struct
      type result = Machine_target_aarch64.A64_select.result

      let select ~sites g =
        Result.map_error
          (Fmt.str "%a" Machine_target_aarch64.A64_select.Refusal.pp)
          (Err.payload
             (Machine_target_aarch64.A64_select.program ~sites
                ~unlisted:Mir_failure.Unlisted.Unreachable g))

      let selected r = r.Machine_target_aarch64.A64_select.selected
      let record r = r.Machine_target_aarch64.A64_select.record
    end)

module X64_route =
  Target (Machine_target_x86_64.X64) (Machine_target_x86_64.X64_regs)
    (Machine_target_x86_64.X64_frame)
    (struct
      type result = Machine_target_x86_64.X64_select.result

      let select ~sites g =
        Result.map_error
          (Fmt.str "%a" Machine_target_x86_64.X64_select.Refusal.pp)
          (Err.payload
             (Machine_target_x86_64.X64_select.program ~sites
                ~unlisted:Mir_failure.Unlisted.Unreachable g))

      let selected r = r.Machine_target_x86_64.X64_select.selected
      let record r = r.Machine_target_x86_64.X64_select.record
    end)

module Rv32_route =
  Target (Machine_target_riscv32.Rv32) (Machine_target_riscv32.Rv32_regs)
    (Machine_target_riscv32.Rv32_frame)
    (struct
      type result = Machine_target_riscv32.Rv32_select.result

      let select ~sites g =
        Result.map_error
          (Fmt.str "%a" Machine_target_riscv32.Rv32_select.Refusal.pp)
          (Err.payload
             (Machine_target_riscv32.Rv32_select.program ~sites
                ~unlisted:Mir_failure.Unlisted.Unreachable g))

      let selected r = r.Machine_target_riscv32.Rv32_select.selected
      let record r = r.Machine_target_riscv32.Rv32_select.record
    end)

module Rv32_grouped_route =
  Target
    (Machine_target_riscv32.Rv32)
    (Machine_target_riscv32.Rv32_regs.Grouped)
    (Machine_target_riscv32.Rv32_frame)
    (struct
      type result = Machine_target_riscv32.Rv32_select.result

      let select ~sites g =
        Result.map_error
          (Fmt.str "%a" Machine_target_riscv32.Rv32_select.Refusal.pp)
          (Err.payload
             (Machine_target_riscv32.Rv32_select.program ~register_bytes:64L
                ~sites ~unlisted:Mir_failure.Unlisted.Unreachable g))

      let selected r = r.Machine_target_riscv32.Rv32_select.selected
      let record r = r.Machine_target_riscv32.Rv32_select.record
    end)

(* A target route's stage timings for one kernel; the generic route has no
   back end. *)
let measure route ~now ~sites g =
  match route with
  | Route.Aarch64 _ -> A64_route.measure ~now ~sites g
  | Route.Custom _ -> Error "a custom route has no back end to measure"
  | Route.Generic -> Error "the generic route has no back end to measure"
  | Route.Riscv32 _ -> Rv32_route.measure ~now ~sites g
  | Route.Riscv32_grouped _ -> Rv32_grouped_route.measure ~now ~sites g
  | Route.X86_64 _ -> X64_route.measure ~now ~sites g

(* A target route's pressure for one kernel, whatever its stage. *)
let pressure route ~sites g =
  match route with
  | Route.Aarch64 _ -> A64_route.pressure ~sites g
  | Route.Custom _ -> Error "a custom route has no registers"
  | Route.Generic -> Error "the generic route has no registers"
  | Route.Riscv32 _ -> Rv32_route.pressure ~sites g
  | Route.Riscv32_grouped _ -> Rv32_grouped_route.pressure ~sites g
  | Route.X86_64 _ -> X64_route.pressure ~sites g

let exec route ~sites g =
  match route with
  | Route.Aarch64 stage -> A64_route.exec stage ~sites g
  | Route.Custom c -> c.Custom.exec ~sites g
  | Route.Generic -> Ok (generic g)
  | Route.Riscv32 stage -> Rv32_route.exec stage ~sites g
  | Route.Riscv32_grouped ((Stage.Allocated | Stage.Realized) as s) ->
      Error
        (Fmt.str
           "the reference allocator does not allocate register groups (%s)"
           (Stage.name s))
  | Route.Riscv32_grouped stage -> Rv32_grouped_route.exec stage ~sites g
  | Route.X86_64 stage -> X64_route.exec stage ~sites g

let text route ~sites g =
  match route with
  | Route.Aarch64 stage -> A64_route.text stage ~sites g
  | Route.Custom _ -> Error "a custom route has no stages to print"
  | Route.Generic ->
      Ok
        ( Fmt.str "%a"
            (Mir_pp.generic ?origins:None)
            (Mir_verify.Generic.program g),
          None )
  | Route.Riscv32 stage -> Rv32_route.text stage ~sites g
  | Route.Riscv32_grouped ((Stage.Allocated | Stage.Realized) as s) ->
      Error
        (Fmt.str
           "the reference allocator does not allocate register groups (%s)"
           (Stage.name s))
  | Route.Riscv32_grouped stage -> Rv32_grouped_route.text stage ~sites g
  | Route.X86_64 stage -> X64_route.text stage ~sites g

let aarch64_artifact ~sites g = A64_route.artifact ~scanned:false ~sites g
let riscv32_artifact ~sites g = Rv32_route.artifact ~scanned:false ~sites g

let riscv32_grouped_artifact ~sites g =
  Rv32_grouped_route.artifact ~scanned:true ~sites g

let x86_64_artifact ~sites g = X64_route.artifact ~scanned:false ~sites g
