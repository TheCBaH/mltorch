(* The LOADER of Loop_c_embed over the F-only CompCert extraction for riscv32. The unit is
   compiled to assembly and lowered once; a call maps the caller's region as the
   shared output file of an RV32 process, so the model reads its weights and
   inputs from the mapping and writes its outputs into it, and the file is read
   back. No libc is in the process: the functions of {!Rv32_libc} are linked,
   and a unit that references another is refused when the image is planned.

   The F32 ABI extraction is paired with {!Rv32_profile.Rv32imf_ilp32f}: its assembly
   is lowered with exactly the M and F components and run with D disabled. *)

module H = Machine_rivet_riscv32.Rv32_harness
module I = Machine_rivet_riscv32.Rv32_image
module Rv32_profile = Machine_rivet_riscv32.Rv32_profile
module TP = Rivet_text_pipeline.Pipeline.Make (Rivet_riscv32)

module Ilp32f = struct
  module R = Rivet_compcert_embed_riscv32_fp32

  type loaded = {
    lowered :
      Rivet_riscv32_encode.fixup_kind Rivet_asm_core.Lowered_ast.module_ list;
    mutable elf : (Core.Storage_units.Byte_size.t * H.prepared) option;
        (** by region size *)
  }

  type error = string

  let dialect = Loop_ir.Loop_c_dialect.Compcert_ilp32
  let profile = Rv32_profile.Rv32imf_ilp32f
  let pp_error = Fmt.string
  let ( let* ) = Result.bind
  let render pp e = Fmt.str "%a" pp e
  let state = Rv32_profile.state profile
  let text_state = Rivet_riscv32.initial_state (Rv32_profile.config profile)

  let lower_typed m =
    match I.P.lower ~state m with
    | Ok l -> Ok l
    | Error e -> Error (Rivet_foundation.Diag.render e)

  (* CompCert's assembly through Rivet's text pipeline, from the profile's
     state, so a form outside its feature set is refused here. *)
  let lower_text (unit_name, text) =
    let source = Rivet_foundation.Span.source ~name:unit_name ~contents:text in
    Result.map_error Rivet_foundation.Diag.render
      (let* src = TP.parse ~unit_name ~source in
       let* norm, _ = TP.simplify ~state:text_state src in
       TP.lower ~state:text_state norm)

  let load ~host_symbols:_ source =
    let* asm =
      Result.map_error
        (render Rivet_compcert_embed.pp_error)
        (R.compile_to_asm ~name:"model.c" source)
    in
    (* a developer's hook: keep the last unit's assembly *)
    Option.iter
      (fun keep ->
        Out_channel.with_open_bin keep (fun oc -> output_string oc asm))
      (Sys.getenv_opt "MLTORCH_RV32_ASM");
    let* units =
      Result.map_error
        (render Rivet_compcert_embed.pp_error)
        (R.with_runtime [ ("model", asm) ])
    in
    let* lowered =
      List.fold_left
        (fun acc u ->
          let* acc = acc in
          let* l = lower_text u in
          Ok (l :: acc))
        (Ok []) units
    in
    let* libc =
      Result.bind
        (Result.map_error (Fmt.str "no form for %s")
           (Machine_rivet_riscv32.Rv32_libc.module_ ~profile ()))
        lower_typed
    in
    Ok { lowered = libc :: List.rev lowered; elf = None }

  (* The harness is generated for the region's size, which the mapping length
     depends on. *)
  let prepared l size =
    match l.elf with
    | Some (n, p) when Core.Storage_units.Byte_size.equal n size -> Ok p
    | _ ->
        let* align =
          Result.map_error
            (render Core.Storage_units.pp_error)
            (Err.payload (Core.Storage_units.Byte_alignment.of_int64 4096L))
        in
        let slots = [ { H.size; align; placement = H.Placement.Out } ] in
        let* lay = H.layout slots in
        let* harness =
          Result.bind
            (Result.map_error (Fmt.str "no form for %s")
               (H.harness ~abi:H.Abi.Slot0 ~entry:"entry" lay))
            lower_typed
        in
        let render_i e = Fmt.str "%a" I.Error.pp e in
        let* laid =
          Result.map_error render_i
            (Err.payload
               (I.plan_lowered ~entry:"_start" (harness :: l.lowered)))
        in
        let* image =
          Result.map_error render_i (Err.payload (I.bind ~base:H.base laid))
        in
        let* elf = Machine_rivet_riscv32.Rv32_elf.write ~profile image in
        let p = { H.elf; lay; profile } in
        l.elf <- Some (size, p);
        Ok p

  let call l ~io =
    let dim = Bigarray.Array1.dim io in
    let* size =
      Result.map_error
        (render Core.Storage_units.pp_error)
        (Err.payload (Core.Storage_units.Byte_size.of_int64 (Int64.of_int dim)))
    in
    let* p = prepared l size in
    let region = String.init dim (fun i -> Bigarray.Array1.get io i) in
    let* { H.status; outputs; _ } =
      H.run p ~bound:(fun k ->
          let k = (k : Core.Table_slot.t :> int) in
          if k = 0 then Some region else None)
    in
    match List.assoc_opt (Core.Table_slot.of_int 0) outputs with
    | None -> Error "the process returned no region"
    | Some bytes ->
        String.iteri (fun i c -> Bigarray.Array1.set io i c) bytes;
        Ok (Int64.of_int32 status)

  let close (_ : loaded) = ()
end
