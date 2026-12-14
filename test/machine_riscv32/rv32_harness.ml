(* The RV32 routes of a lowered case: selected, allocated (reference) and
   realized, each against the generic route and the SSA oracle. *)
open Machine_ir
open Machine_interp
open Machine_target_riscv32
module Src = Machine_source_test.Mir_source
module A = Machine_alloc.Mir_ref_alloc.Make (Rv32) (Rv32_regs)
module V = Mir_phys_verify.Make (Rv32)
module C = Machine_check.Mir_checker.Make (Rv32)
module P = Mir_phys_interp.Make (Rv32)
module Fr = Machine_alloc.Mir_frame.Make (Rv32) (Rv32_frame)

let regions_program = Machine_alloc_test.Alloc_harness.regions_program

let record_region (res : Rv32_select.result) =
  let sel = Rv32_stage.Sel.Verified.selected res.Rv32_select.selected in
  (Option.get
     (Mir_program.find_view sel.Rv32_stage.Sel.program res.Rv32_select.record))
    .Mir_view.region

let selected ?mutation ?(sites = [||]) (case : Src.Case.t) =
  match
    Err.payload
      (Rv32_select.program ?mutation ~sites
         case.Src.Case.lowered.Machine_lower.Mir_lower.program)
  with
  | Error r -> Error (Fmt.str "%a" Rv32_select.Refusal.pp r)
  | Ok res ->
      let sel = Rv32_stage.Sel.Verified.selected res.Rv32_select.selected in
      let memory = Mir_memory.create () in
      let binding =
        Result.get_ok
          (Mir_interp.instantiate sel.Rv32_stage.Sel.program memory
             ~bound:case.Src.Case.bound)
      in
      let r =
        Rv32_stage.Interp.run ~models:Machine_interp.Mir_math_model.all
          res.Rv32_select.selected memory binding ~args:[]
      in
      Ok
        ( res,
          Src.selected_observation
            ~layout:case.Src.Case.lowered.Machine_lower.Mir_lower.layout ~sites
            ~record:(record_region res) memory binding
            r.Rv32_stage.Interp.outcome r.Rv32_stage.Interp.events )

(* Callee-saved registers as a caller might leave them. *)
let caller_state regs =
  List.iter
    (fun k ->
      P.seed regs (Rv32_reg.x k)
        ~lo:(Int64.of_int (0x5A00 + Rv32_reg.Num.to_int k))
        ~hi:0L)
    (Rv32_reg.Num_seq.of_ints [ 8; 9; 18; 20; 26 ])

type stage = Allocated | Realized | Selected

let route ?mutation ?(sites = [||]) ?alloc_mutation ?frame_mutation ?pad stage
    (case : Src.Case.t) =
  match selected ?mutation ~sites case with
  | Error e -> Error ("refused: " ^ e)
  | Ok (res, obs) -> (
      match stage with
      | Selected -> Ok obs
      | Allocated | Realized -> (
          let phys =
            A.allocate ?mutation:alloc_mutation res.Rv32_select.selected
          in
          let realized = stage = Realized in
          let phys =
            if realized then
              Result.map_error
                (Fmt.str "frame: %a" Machine_alloc.Mir_frame.Refusal.pp)
                (Fr.realize ?mutation:frame_mutation ?pad phys)
            else Ok phys
          in
          match phys with
          | Error e -> Error ("rejected: " ^ e)
          | Ok phys -> (
              match Err.payload (V.verify phys) with
              | Error d ->
                  Error
                    (Fmt.str "rejected: physical verifier: %a" Mir_diagnostic.pp
                       d)
              | Ok phys -> (
                  match Err.payload (C.check res.Rv32_select.selected phys) with
                  | Error e ->
                      Error
                        (Fmt.str "rejected: checker: %a"
                           Machine_check.Mir_checker.pp_error e)
                  | Ok () ->
                      let memory = Mir_memory.create () in
                      let binding =
                        Result.get_ok
                          (Mir_interp.instantiate (regions_program phys) memory
                             ~bound:case.Src.Case.bound)
                      in
                      let r =
                        P.run ~models:Machine_interp.Mir_math_model.all
                          ~realized
                          ~seed:(if realized then caller_state else fun _ -> ())
                          phys memory binding ~args:[]
                      in
                      Ok
                        (Src.selected_observation
                           ~layout:
                             case.Src.Case.lowered
                               .Machine_lower.Mir_lower.layout ~sites
                           ~record:(record_region res) memory binding
                           r.P.outcome r.P.events)))))

let report ?mutation ?sites ?alloc_mutation ?frame_mutation ?pad
    ?(stage = Selected) case =
  match
    route ?mutation ?sites ?alloc_mutation ?frame_mutation ?pad stage case
  with
  | Error e -> e
  | Ok obs -> (
      let x = { Src.Route.name = "riscv32"; observation = obs } in
      let ds =
        List.filter_map Fun.id
          [
            Src.verdict ~expected:case.Src.Case.generic ~actual:x;
            Src.verdict ~expected:case.Src.Case.oracle ~actual:x;
          ]
      in
      Src.status_name obs
      ^ match ds with [] -> "" | d -> " DISAGREE " ^ String.concat "; " d)

let plan ?mutation ?alloc_mutation ?frame_mutation ?pad ?stage kernel ~bind =
  match Src.case_of_plan (Fusion_plan.default kernel) ~bind with
  | Error e -> e
  | Ok c -> report ?mutation ?alloc_mutation ?frame_mutation ?pad ?stage c

let planned ?mutation ?alloc_mutation ?frame_mutation ?pad ?stage ~target
    ~numerics kernel ~bind =
  match
    Src.case_of_planned ~target ~numerics (Fusion_plan.default kernel) ~bind
  with
  | Error e -> e
  | Ok c -> report ?mutation ?alloc_mutation ?frame_mutation ?pad ?stage c

let program ?mutation ?sites ?alloc_mutation ?frame_mutation ?pad ?stage ?fma
    ?precision ?planning p ~inputs =
  match Src.case_of_program p ~inputs ?fma ?precision ?planning () with
  | Error e -> e
  | Ok c ->
      report ?mutation ?sites ?alloc_mutation ?frame_mutation ?pad ?stage c
