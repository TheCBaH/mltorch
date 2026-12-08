(* [bf16_probe.exe EXECUTOR [traced]]: every probe program on one executor (a
   Coral configuration from the archive at CORALNPU_DATA, its traced build with
   [traced], or [qemu]), its golden on standard output. The golden names the configuration (or qemu's [-cpu] and
   version), not the artifact's digest, so one golden serves every host of a
   configuration, except where the simulator computes with the host's floating
   point: MPACT's x86-64 build returns a negative NaN for an invalid operation,
   so its goldens there are under [golden/amd64]. The executor's full identity
   is checked against the approval table here instead: a row for it must give
   exactly the approvals this run derives. *)

module P = Bf16_programs
module A = Coral_bf16_approval
module K = Coralnpu_kernels.Peak_kernels
module L = Coral_layout
module H = Machine_rivet_riscv32.Rv32_harness
module U = Core.Storage_units

let rv32_profile = K.rv32_profile

let qemu_cpu =
  Option.get (Machine_rivet_riscv32.Rv32_profile.qemu_cpu rv32_profile)

(* Wall-clock seconds one program may take. A traced build runs each of the
   exhaustive sweeps several times slower, and on a CI runner beside the other
   probes one passed ten minutes, so it gets half an hour. *)
let deadline ~traced =
  match Sys.getenv_opt "CORALNPU_RUN_DEADLINE" with
  | Some s -> float_of_string s
  | None -> if traced then 1800. else 600.

let ( let* ) = Result.bind

let module_ (p : P.t) =
  Result.bind
    (K.to_cli (p.items ()))
    (fun items ->
      K.to_cli (K.typed_module ~name:"bf16" ~extensions:[] items rv32_profile))

(* The bytes of the In slots, by index. *)
let bound (p : P.t) k = List.nth_opt p.inputs (k : Core.Table_slot.t :> int)
let out_slot (p : P.t) = Core.Table_slot.of_int (List.length p.inputs)

(* {1 Coral} *)

let coral_run ~traced dir profile (p : P.t) =
  let size n = Coral_transfer.Transfer_units.Bytes.of_int n in
  let slots =
    List.map (fun s -> K.slot L.Placement.In (size (String.length s))) p.inputs
    @ [ K.slot L.Placement.Out (size p.out_bytes) ]
  in
  let* m = module_ p in
  let* image =
    Result.map_error
      (Fmt.str "%a" Coral_image.pp_error)
      (Err.payload
         (Coral_image.build ~rv32_profile profile ~entry:K.entry ~kernel:[ m ]
            slots))
  in
  let per = Int64.of_int (max 1 p.iterations) in
  let* o =
    Result.map_error
      (Fmt.str "%a" Coral_run.Run_error.pp)
      (Err.payload
         (Coral_run.run ~deadline:(deadline ~traced) ~label:("bf16 " ^ p.name)
            ~expect_cycles:(Int64.mul 400L per)
            ~expect_instructions:(Int64.mul 40L per) ~dir image ~bound:(bound p)))
  in
  Ok (List.assoc (out_slot p) o.Coral_run.outputs)

(* {1 qemu} *)

let sha256_file path =
  In_channel.with_open_bin path (fun ic ->
      let h = Pt2_sha256.create () in
      let buf = Bytes.create 65536 in
      let rec go () =
        match In_channel.input ic buf 0 (Bytes.length buf) with
        | 0 -> Pt2_sha256.Digest.to_hex (Pt2_sha256.finish h)
        | n ->
            Pt2_sha256.add_string h ~len:n (Bytes.unsafe_to_string buf);
            go ()
      in
      go ())

(* [qemu-riscv32] as [Rv32_process] runs it: the first on PATH. *)
let qemu_identity () =
  let path =
    List.find_map
      (fun d ->
        let p = Filename.concat d Machine_rivet_riscv32.Rv32_process.qemu in
        if Sys.file_exists p && not (Sys.is_directory p) then Some p else None)
      (String.split_on_char ':'
         (Option.value (Sys.getenv_opt "PATH") ~default:""))
  in
  match path with
  | None -> Error "qemu-riscv32 is not on PATH"
  | Some path ->
      let ic = Unix.open_process_args_in path [| path; "--version" |] in
      let version = Option.value (In_channel.input_line ic) ~default:"" in
      ignore (Unix.close_process_in ic);
      Ok
        (A.Identity.Qemu
           {
             executable_sha256 = sha256_file (Unix.realpath path);
             version;
             cpu = qemu_cpu;
           })

let qemu_run (p : P.t) =
  let size n = Result.get_ok (Err.payload (U.Byte_size.of_int64 n)) in
  let align = Result.get_ok (Err.payload (U.Byte_alignment.of_int64 64L)) in
  let slot placement n = { H.size = size (Int64.of_int n); align; placement } in
  let slots =
    List.map (fun s -> slot H.Placement.In (String.length s)) p.inputs
    @ [ slot H.Placement.Out p.out_bytes ]
  in
  let* m = module_ p in
  let* prepared =
    H.prepare ~profile:rv32_profile ~entry:K.entry ~kernel:[ m ] slots
  in
  let* o = H.run ~timeout:600 ~cpu:qemu_cpu prepared ~bound:(bound p) in
  Ok (List.assoc (out_slot p) o.H.outputs)

(* {1 The golden} *)

(* The bfloat16 extensions an executor declares, by name. *)
let bf16_extensions names =
  List.sort_uniq compare
    (List.filter
       (fun e -> List.mem e names)
       (List.map A.Form.extension A.Form.all))

let report ~identity ~declared ~run =
  Fmt.pr "declared:%a@."
    Fmt.(list ~sep:nop (fun ppf e -> pf ppf " %s" e))
    declared;
  let results =
    List.filter_map
      (fun (p : P.t) ->
        Fmt.pr "%s@."
          (match p.form with
          | Some f -> "form " ^ A.Form.to_string f
          | None -> "control " ^ p.name);
        match run p with
        | Error e ->
            Fmt.pr "  failed: %s@." e;
            None
        | Ok out ->
            let lines, results = p.check out in
            List.iter (Fmt.pr "%s@.") lines;
            Option.map (fun f -> (f, results)) p.form)
      P.all
  in
  let derived = A.derive ~declared results in
  Fmt.pr "approved:%a@."
    Fmt.(
      list ~sep:nop (fun ppf (a : A.Approval.t) ->
          pf ppf " %a" A.Form.pp a.form))
    derived;
  let forms l = List.map (fun (a : A.Approval.t) -> a.form) l in
  match
    List.find_opt
      (fun (r : A.Row.t) -> A.Identity.equal r.identity identity)
      A.table
  with
  | None ->
      Fmt.epr "bf16_probe: identity not in the approval table: %a@."
        A.Identity.pp identity;
      Fmt.pr "approval table: not contradicted@."
  | Some r ->
      if forms r.approvals = forms derived then
        Fmt.pr "approval table: not contradicted@."
      else
        Fmt.pr "approval table: row %s approves%a@." r.executor
          Fmt.(list ~sep:nop (fun ppf f -> pf ppf " %a" A.Form.pp f))
          (forms r.approvals)

let () =
  match Sys.argv with
  | [| _; "qemu" |] -> (
      match qemu_identity () with
      | Error e ->
          Fmt.epr "bf16_probe: %s@." e;
          exit 1
      | Ok identity ->
          Fmt.pr "executor qemu@.";
          (match identity with
          | A.Identity.Qemu { version; cpu; _ } ->
              Fmt.pr "version %s@.cpu %s@." version cpu
          | A.Identity.Coral _ -> ());
          report ~identity
            ~declared:(bf16_extensions (A.declared_by_cpu qemu_cpu))
            ~run:qemu_run)
  | [| _; name |] | [| _; name; "traced" |] -> (
      let traced = Array.length Sys.argv = 3 in
      let dir = Sys.getenv "CORALNPU_DATA" in
      match Err.payload (Coral_profile.load ~traced ~dir name) with
      | Error e ->
          Fmt.epr "bf16_probe: %a@." Coral_profile.pp_error e;
          exit 1
      | Ok profile ->
          Fmt.pr "executor %s@.configuration %s@."
            (if traced then name ^ "-traced" else name)
            profile.Coral_profile.configuration_id;
          report
            ~identity:(A.Identity.of_profile profile)
            ~declared:(bf16_extensions profile.Coral_profile.extensions)
            ~run:(coral_run ~traced dir profile))
  | _ ->
      Fmt.epr "usage: bf16_probe.exe (CONFIGURATION [traced] | qemu)@.";
      exit 2
