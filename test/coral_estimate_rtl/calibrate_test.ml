(* Each case's invocations on the VME core: cycles (mcycle around the kernel
   call) and instructions retired, the data the estimate's rates are fitted
   to. The simulator's wall seconds are the host's, not the core's, so they
   stay out of the golden: with CORAL_ESTIMATE_WALL naming a file, each run's
   cycles and wall seconds are appended there, the emulator model's data. *)

module T = Machine_model_test.Model_test
module Cases = Coral_estimate_cases
module C = Machine_rivet_riscv32_coral.Rv32_mir_coral

let config =
  {
    C.Config.dir = Sys.getenv "CORALNPU_DATA";
    configuration = "vme-core-mini-axi";
    deadline = 3600.;
    flags = [ "--cycles=2000000000" ];
  }

(* For a waveform study (not the golden): [CORAL_ESTIMATE_ONLY] runs the cases
   of those names alone (separated by [|]), and [CORAL_ESTIMATE_FLAGS] adds simulator flags, each
   [{case}] in them the case's name made a file name ([--trace_file=],
   [--trace_select=]). *)
let only = Sys.getenv_opt "CORAL_ESTIMATE_ONLY"

let config_for name =
  match Sys.getenv_opt "CORAL_ESTIMATE_FLAGS" with
  | None -> config
  | Some extra ->
      let file =
        String.map
          (fun ch ->
            match ch with
            | 'a' .. 'z' | 'A' .. 'Z' | '0' .. '9' -> ch
            | _ -> '_')
          name
      in
      let subst f = Str.global_replace (Str.regexp_string "{case}") file f in
      {
        config with
        C.Config.flags =
          config.C.Config.flags
          @ List.map subst (String.split_on_char ' ' (String.trim extra));
      }

let wall_log name i (r : C.Run.t) =
  match Sys.getenv_opt "CORAL_ESTIMATE_WALL" with
  | None -> ()
  | Some path ->
      Out_channel.with_open_gen [ Open_append; Open_creat ] 0o644 path
        (fun oc ->
          Printf.fprintf oc "%s\t%s\t%d\t%Ld\t%Ld\t%.3f\n"
            config.C.Config.configuration name i r.C.Run.mcycle r.C.Run.minstret
            r.C.Run.wall)

let run (c : Cases.t) =
  let runs = ref [] and rams = ref [] and image = ref [] in
  let on_run (o : C.Run.t) = runs := o :: !runs in
  let on_image placed = image := placed in
  (* the buffers of each invocation the layout put outside the DTCM *)
  let on_program _ _ regions =
    let off =
      List.filter_map
        (fun (b, r) ->
          match List.assoc_opt r !image with
          | Some Coral_profile.Role.Dtcm | None -> None
          | Some _ -> Some (b : Ssa_ir.Ssa_id.Buffer.t :> int))
        regions
    in
    rams := List.sort_uniq compare off :: !rams
  in
  let home =
    match c.Cases.home with
    | Cases.Home.Bound_ram ->
        Some
          (fun (s : Machine_rivet_common.Rivet_table.slot) ->
            match s.Machine_rivet_common.Rivet_table.section with
            | Machine_model.Mir_artifact.Section.Bound -> Coral_layout.Home.Ram
            | _ -> Coral_layout.Home.Any)
    | Cases.Home.Default -> None
    | Cases.Home.Ram -> Some (fun _ -> Coral_layout.Home.Ram)
  in
  T.check
    ~route:
      (C.route ?home ~stage:c.Cases.stage ~on_run ~on_image ~label:c.Cases.name
         (config_for c.Cases.name))
    ~on_program ~contractions:c.Cases.contractions
    ~bf16_pairs:c.Cases.bf16_pairs ?attention:c.Cases.attention
    ?layer:c.Cases.layer ~pipeline:(Cases.pipeline c) ~oracle:c.Cases.oracle
    ~same:T.same_portable ~calls:1 ~input:c.Cases.input
    ~constant:(fun sg -> T.in_format sg (T.values ~salt:3 sg))
    c.Cases.name
    (fun () -> c.Cases.graph);
  List.iteri
    (fun i ((r : C.Run.t), ram) ->
      wall_log c.Cases.name i r;
      Fmt.pr "  [%d] cycles %Ld instret %Ld%s@." i r.C.Run.mcycle
        r.C.Run.minstret
        (if ram = [] then ""
         else " ram " ^ String.concat "," (List.map string_of_int ram)))
    (List.combine (List.rev !runs) (List.rev !rams))

(* A view-call case: the banded program planned as the route plans it, run on
   the core, its output bitwise the SSA interpreter's. The inputs are the
   case's own deterministic values. *)
module View = struct
  open Ssa_ir
  open Machine_ir
  open Machine_interp
  open Machine_lower
  module Src = Machine_source_test.Mir_source

  let inputs (p : Ssa_program.t) =
    let lcg = ref 5 in
    let value () =
      lcg := ((!lcg * 1103515245) + 12345) land 0x3FFFFFFF;
      F32_math.round32 (float_of_int ((!lcg / 7 mod 4001) - 2000) /. 977.)
    in
    List.filter_map
      (fun (b : Ssa_buffer.t) ->
        match b.Ssa_buffer.role with
        | Ssa_buffer.Input ->
            let n =
              Int64.to_int
                (Option.get (Ssa_buffer.elements b.Ssa_buffer.extents))
            in
            Some ((b.Ssa_buffer.id :> int), Array.init n (fun _ -> value ()))
        | _ -> None)
      p.Ssa_program.buffers

  let bits x =
    Int64.logand (Int64.of_int32 (Int32.bits_of_float x)) 0xFFFF_FFFFL

  let reference (p : Ssa_program.t) ~inputs =
    let memory =
      List.fold_left
        (fun m (b : Ssa_buffer.t) ->
          let cells =
            match List.assoc_opt (b.Ssa_buffer.id :> int) inputs with
            | Some c -> c
            | None ->
                Array.make
                  (Int64.to_int
                     (Option.get (Ssa_buffer.elements b.Ssa_buffer.extents)))
                  0.
          in
          Ssa_id.Buffer.Map.add b.Ssa_buffer.id (Ssa_memory.Floats cells) m)
        Ssa_id.Buffer.Map.empty p.Ssa_program.buffers
    in
    Err.or_raise ~pp_error:Ssa_interp.pp_error (Ssa_interp.run p ~memory);
    List.filter_map
      (fun (b : Ssa_buffer.t) ->
        match
          (b.Ssa_buffer.role, Ssa_id.Buffer.Map.find b.Ssa_buffer.id memory)
        with
        | Ssa_buffer.Output, Ssa_memory.Floats cs -> Some (Array.map bits cs)
        | _ -> None)
      p.Ssa_program.buffers

  let run ?engine_mutation (v : Cases.View.t) =
    let p = Cases.View.program v in
    let inputs = inputs p in
    let want = reference p ~inputs in
    let cfg = config_for v.Cases.View.name in
    let p =
      match C.finalize ~prove:v.Cases.View.prove cfg p with
      | Ok p -> p
      | Error e -> failwith ("finalize: " ^ e)
    in
    let planning =
      Mir_planning.make ~subject:(Mir_lower.subject p) ~policy:"reference_f64"
        ~schedule:"scalar" ~precision:Mir_planning.Precision.F32
        ~lanes:(Mir_type.Lanes.of_int 1) ~fma:Mir_planning.Fma.Forbidden
        ~capabilities:[]
    in
    let lowered =
      match Err.payload (Mir_lower.program ~planning:(Some planning) p) with
      | Ok l -> l
      | Error r -> Fmt.failwith "lower: %a" Mir_lower.Refusal.pp r
    in
    let runs = ref [] in
    let exec =
      match
        C.route
          ~on_run:(fun r -> runs := r :: !runs)
          ?engine_mutation ~label:v.Cases.View.name cfg
      with
      | Machine_model.Mir_model_route.Route.Custom c -> (
          match
            c.Machine_model.Mir_model_route.Custom.exec ~sites:[||]
              lowered.Mir_lower.program
          with
          | Ok e -> e
          | Error e -> failwith ("exec: " ^ e))
      | _ -> assert false
    in
    let memory = Mir_memory.create () in
    let binding =
      match
        exec.Machine_model.Mir_model_route.Exec.instantiate memory
          ~shared:(fun _ -> None)
      with
      | Ok b -> b
      | Error e -> failwith e
    in
    List.iter
      (fun (e : Mir_layout_map.Entry.t) ->
        let b = e.Mir_layout_map.Entry.buffer in
        match List.assoc_opt (b.Ssa_buffer.id :> int) inputs with
        | None -> ()
        | Some cells ->
            Mir_memory.write_string memory
              (Option.get
                 (Mir_interp.Binding.instance binding
                    e.Mir_layout_map.Entry.region))
              ~offset:0L
              (Src.pack_cells b (Ssa_memory.Floats cells)))
      lowered.Mir_lower.layout;
    (match
       exec.Machine_model.Mir_model_route.Exec.run memory binding ~invocation:0l
     with
    | Mir_observation.Status.Unsupported e -> Fmt.failwith "unsupported: %s" e
    | _ -> ());
    let got =
      List.map
        (fun (o : Mir_observation.Output.t) ->
          Array.map
            (function
              | Some (c : Mir_const.t) ->
                  Int64.logand c.Mir_const.bits 0xFFFF_FFFFL
              | None -> -1L)
            o.Mir_observation.Output.cells)
        (Src.mir_outputs memory binding lowered.Mir_lower.layout)
    in
    Fmt.pr "%s%s (1 invocations): %s@." v.Cases.View.name
      (if engine_mutation = None then "" else ", mutated")
      (if got = want then "bitwise" else "DIFFERS");
    if engine_mutation = None then
      List.iteri
        (fun i (r : C.Run.t) ->
          wall_log v.Cases.View.name i r;
          Fmt.pr "  [%d] cycles %Ld instret %Ld@." i r.C.Run.mcycle
            r.C.Run.minstret)
        (List.rev !runs)

  let all () =
    List.iter
      (fun (v : Cases.View.t) ->
        if
          match only with
          | None -> true
          | Some n -> String.starts_with ~prefix:n v.Cases.View.name
        then
          try run v
          with e ->
            Fmt.pr "%s: raised %s@." v.Cases.View.name
              (List.hd (String.split_on_char '\n' (Printexc.to_string e))))
      Cases.View.all

  (* The cases the route refuses: the message is the golden, so a chain that
     starts to fit, or a size that moves, shows. *)
  let refused () =
    List.iter
      (fun (v : Cases.View.t) ->
        try run v
        with e ->
          Fmt.pr "%s: raised %s@." v.Cases.View.name
            (List.hd (String.split_on_char '\n' (Printexc.to_string e))))
      Cases.View.refused
end

(* The cases in parallel: one forked worker per case, at most the CPU pool's
   size at once (each simulator also holds its own slots), each writing its
   report to a file of its own; the reports are printed in case order, so the
   golden does not depend on which finished first. *)
let parallel cases =
  let cases =
    match only with
    | None -> cases
    | Some n ->
        let names = String.split_on_char '|' n in
        List.filter (fun (c : Cases.t) -> List.mem c.Cases.name names) cases
  in
  let dir = Filename.temp_file "coral_calibrate_" "" in
  Sys.remove dir;
  Sys.mkdir dir 0o700;
  let file i = Filename.concat dir (string_of_int i) in
  let width = Coral_cpus.pool () in
  let running = ref [] in
  let reap () =
    let pid, _ = Unix.wait () in
    running := List.filter (fun p -> p <> pid) !running
  in
  Format.print_flush ();
  flush stdout;
  flush stderr;
  List.iteri
    (fun i c ->
      while List.length !running >= width do
        reap ()
      done;
      match Unix.fork () with
      | 0 ->
          let fd =
            Unix.openfile (file i)
              [ Unix.O_WRONLY; Unix.O_CREAT; Unix.O_TRUNC ]
              0o600
          in
          Unix.dup2 fd Unix.stdout;
          (try run c
           with e ->
             (* the first line: the rest is a backtrace *)
             Fmt.pr "%s: raised %s@." c.Cases.name
               (List.hd (String.split_on_char '\n' (Printexc.to_string e))));
          Format.print_flush ();
          flush stdout;
          Unix._exit 0
      | pid -> running := pid :: !running)
    cases;
  while !running <> [] do
    reap ()
  done;
  List.iteri
    (fun i _ ->
      print_string
        (try In_channel.with_open_bin (file i) In_channel.input_all
         with Sys_error _ -> "");
      try Sys.remove (file i) with Sys_error _ -> ())
    cases;
  try Sys.rmdir dir with Sys_error _ -> ()

let%expect_test "the fit set" =
  parallel Cases.fit;
  [%expect
    {|
    cos 16x16 (1 invocations): bitwise
      [0] cycles 17799 instret 8105
    cos 16x16, scalar (1 invocations): bitwise
      [0] cycles 71730 instret 40334
    cos 32x32 (1 invocations): bitwise
      [0] cycles 70983 instret 32297
    cos 32x32, scalar (1 invocations): bitwise
      [0] cycles 286475 instret 160951
    exp 16x16 (1 invocations): bitwise
      [0] cycles 7511 instret 4137
    exp 16x16, scalar (1 invocations): bitwise
      [0] cycles 39318 instret 25908
    exp 32x32 (1 invocations): bitwise
      [0] cycles 29831 instret 16425
    exp 32x32, scalar (1 invocations): bitwise
      [0] cycles 156774 instret 103264
    log 16x16 (1 invocations): bitwise
      [0] cycles 25975 instret 12521
    log 16x16, scalar (1 invocations): bitwise
      [0] cycles 107686 instret 53730
    log 32x32 (1 invocations): bitwise
      [0] cycles 103687 instret 49961
    log 32x32, scalar (1 invocations): bitwise
      [0] cycles 430297 instret 214538
    sin 16x16 (1 invocations): bitwise
      [0] cycles 18151 instret 8281
    sin 16x16, scalar (1 invocations): bitwise
      [0] cycles 70624 instret 39963
    sin 32x32 (1 invocations): bitwise
      [0] cycles 72391 instret 33001
    sin 32x32, scalar (1 invocations): bitwise
      [0] cycles 282044 instret 159469
    sqrt 16x16 (1 invocations): bitwise
      [0] cycles 1219 instret 473
    sqrt 16x16, scalar (1 invocations): bitwise
      [0] cycles 6970 instret 2216
    sqrt 32x32 (1 invocations): bitwise
      [0] cycles 4675 instret 1769
    sqrt 32x32, scalar (1 invocations): bitwise
      [0] cycles 27404 instret 8488
    add 16x64 (1 invocations): bitwise
      [0] cycles 2628 instret 2091
    add 16x64, scalar (1 invocations): bitwise
      [0] cycles 14553 instret 10443
    add 32x128 (1 invocations): bitwise
      [0] cycles 16452 instret 8235 ram 1,2
    add 32x128, scalar (1 invocations): bitwise
      [0] cycles 74025 instret 41323 ram 1,2
    div 16x64 (1 invocations): bitwise
      [0] cycles 4968 instret 2283
    div 16x64, scalar (1 invocations): bitwise
      [0] cycles 26724 instret 10443
    div 32x128 (1 invocations): bitwise
      [0] cycles 20694 instret 9003 ram 1,2
    div 32x128, scalar (1 invocations): bitwise
      [0] cycles 122721 instret 41323 ram 1,2
    mul 16x64 (1 invocations): bitwise
      [0] cycles 2628 instret 2091
    mul 16x64, scalar (1 invocations): bitwise
      [0] cycles 14553 instret 10443
    mul 32x128 (1 invocations): bitwise
      [0] cycles 16452 instret 8235 ram 1,2
    mul 32x128, scalar (1 invocations): bitwise
      [0] cycles 74025 instret 41323 ram 1,2
    x*2 16x64 (1 invocations): bitwise
      [0] cycles 1862 instret 1579
    x*2 16x64, scalar (1 invocations): bitwise
      [0] cycles 11462 instret 8363
    x*2 32x128 (1 invocations): bitwise
      [0] cycles 11334 instret 6187 ram 1
    x*2 32x128, scalar (1 invocations): bitwise
      [0] cycles 53510 instret 33067 ram 1
    x*x+x 16x64 (2 invocations): bitwise
      [0] cycles 1861 instret 1577
      [1] cycles 2628 instret 2091
    x*x+x 16x64, scalar (2 invocations): bitwise
      [0] cycles 11478 instret 8361
      [1] cycles 14553 instret 10443
    x*x+x 32x128 (2 invocations): bitwise
      [0] cycles 11333 instret 6185 ram 1
      [1] cycles 16452 instret 8235 ram 0,2
    x*x+x 32x128, scalar (2 invocations): bitwise
      [0] cycles 53542 instret 33065 ram 1
      [1] cycles 74025 instret 41323 ram 0,2
    x+y+z 16x64 (2 invocations): bitwise
      [0] cycles 2628 instret 2091
      [1] cycles 2628 instret 2091
    x+y+z 16x64, scalar (2 invocations): bitwise
      [0] cycles 14553 instret 10443
      [1] cycles 14553 instret 10443
    x+y+z 32x128 (2 invocations): bitwise
      [0] cycles 16452 instret 8235 ram 1,3
      [1] cycles 16452 instret 8235 ram 2,4
    x+y+z 32x128, scalar (2 invocations): bitwise
      [0] cycles 74025 instret 41323 ram 1,3
      [1] cycles 74025 instret 41323 ram 2,4
    add 16x64, in RAM (1 invocations): bitwise
      [0] cycles 4676 instret 2091 ram 0,1,2
    add 32x128, in RAM (1 invocations): bitwise
      [0] cycles 18500 instret 8235 ram 0,1,2
    div 16x64, in RAM (1 invocations): bitwise
      [0] cycles 5735 instret 2283 ram 0,1,2
    div 32x128, in RAM (1 invocations): bitwise
      [0] cycles 22741 instret 9003 ram 0,1,2
    exp 32x32, in RAM (1 invocations): bitwise
      [0] cycles 30981 instret 16425 ram 0,1
    add 16x64, scalar, in RAM (1 invocations): bitwise
      [0] cycles 20665 instret 10443 ram 0,1,2
    softmax over C 16x16 (1 invocations): bitwise
      [0] cycles 22482 instret 12020
    softmax over C 32x32 (1 invocations): bitwise
      [0] cycles 88280 instret 47031
    sum over C 16x64 (1 invocations): bitwise
      [0] cycles 1635 instret 1672
    sum over C 32x128 (1 invocations): bitwise
      [0] cycles 6266 instret 6496
    sum over W 16x64 (1 invocations): bitwise
      [0] cycles 1193 instret 1356
    transpose 32x32 (1 invocations): bitwise
      [0] cycles 2793 instret 2060
    transpose 64x64 (1 invocations): bitwise
      [0] cycles 14729 instret 7660 ram 1
    transpose 32x32, in RAM (1 invocations): bitwise
      [0] cycles 4329 instret 2060 ram 0,1
    head split 16x64, 2 heads (2 invocations): bitwise
      [0] cycles 73497 instret 44547
      [1] cycles 2004 instret 1646
    head split 32x128, 4 heads (2 invocations): bitwise
      [0] cycles 317429 instret 177664 ram 1
      [1] cycles 11768 instret 6363 ram 2
    head split 49x64, 2 heads (2 invocations): bitwise
      [0] cycles 248692 instret 139423 ram 1
      [1] cycles 9034 instret 4880 ram 2
    linear 9x32 k64 (1 invocations): bitwise
      [0] cycles 4760 instret 2085
    linear 16x64 k64 (1 invocations): bitwise
      [0] cycles 13759 instret 4827 ram 2,3
    linear 64x64 k64 (1 invocations): bitwise
      [0] cycles 56644 instret 19080 ram 1,2,3
    linear 16x128 k32 (1 invocations): bitwise
      [0] cycles 18139 instret 6635 ram 2,3
    linear 32x32 k128 (1 invocations): bitwise
      [0] cycles 22990 instret 7775 ram 1,3
    linear 48x80 k32 (1 invocations): bitwise
      [0] cycles 33912 instret 12922 ram 2,3
    linear bf16 9x32 k64 (1 invocations): bitwise
      [0] cycles 4113 instret 1740
    linear bf16 16x64 k64 (1 invocations): bitwise
      [0] cycles 10249 instret 3847 ram 2,3
    linear bf16 64x64 k64 (1 invocations): bitwise
      [0] cycles 27570 instret 11208 ram 1,2,3
    linear bf16 32x128 k32 (1 invocations): bitwise
      [0] cycles 23333 instret 9649 ram 2,3
    linear bf16 48x48 k48 (1 invocations): bitwise
      [0] cycles 16015 instret 7280 ram 2,3
    sdpa bf16 32x32 d32 (1 invocations): bitwise
      [0] cycles 87679 instret 30256
    sdpa bf16 64x64 d64 (1 invocations): bitwise
      [0] cycles 373849 instret 127358 ram 0,1,2,8
    sdpa bf16 16x48 d32 (1 invocations): bitwise
      [0] cycles 66192 instret 23479
    sdpa bf16 16x16 d32 bk16 (1 invocations): bitwise
      [0] cycles 25118 instret 8690
    sdpa bf16 32x64 d64 bk16 (1 invocations): bitwise
      [0] cycles 202789 instret 72454 ram 1,2,8
    sdpa bf16 64x32 d32 (1 invocations): bitwise
      [0] cycles 175341 instret 60394 ram 8
    linear 9x32 k64, in RAM (1 invocations): bitwise
      [0] cycles 5760 instret 2085 ram 0,1,2,3
    linear 32x32 k64, in RAM (1 invocations): bitwise
      [0] cycles 14798 instret 4959 ram 0,1,2,3
    linear bf16 16x256 k64 (1 invocations): bitwise
      [0] cycles 52499 instret 15171 ram 1,3
    linear bf16 32x128 k128 (1 invocations): bitwise
      [0] cycles 95525 instret 22975 ram 1,2,3
    linear bf16 49x512 k64 (1 invocations): bitwise
      [0] cycles 391020 instret 110488 ram 1,2,3
    linear bf16 16x256 k64, in RAM (1 invocations): bitwise
      [0] cycles 58643 instret 15171 ram 0,1,2,3
    linear bf16 16x64 k64, in RAM (1 invocations): bitwise
      [0] cycles 10441 instret 3847 ram 0,1,2,3
    linear bf16 64x64 k64, in RAM (1 invocations): bitwise
      [0] cycles 27698 instret 11208 ram 0,1,2,3
    sdpa bf16 32x32 d32, in RAM (1 invocations): bitwise
      [0] cycles 88127 instret 30256 ram 0,1,2,7,8
    sdpa bf16 16x16 d32 bk16, in RAM (1 invocations): bitwise
      [0] cycles 25278 instret 8690 ram 0,1,2,7,8
    sdpa bf16 64x64 d64, in RAM (1 invocations): bitwise
      [0] cycles 373849 instret 127358 ram 0,1,2,7,8
    sdpa bf16 9x29 d64 masked (1 invocations): bitwise
      [0] cycles 44625 instret 15376 ram 2,4
    layer, bare 16x32 (1 invocations): bitwise
      [0] cycles 109642 instret 78056 ram 7,8,9,10,11,12,13,14,15
    layer, bare 32x64 (1 invocations): bitwise
      [0] cycles 533645 instret 340113 ram 0,1,2,3,4,5,7,8,9,10,11,12,13,14,15
    depthwise 3x3 8x8x32, in RAM (1 invocations): bitwise
      [0] cycles 82740 instret 61058 ram 0,1,2,3
    depthwise 3x3 8x8x32, staged (1 invocations): bitwise
      [0] cycles 78002 instret 63017 ram 0,1,2,3
    depthwise 7x7 8x8x32, in RAM (1 invocations): bitwise
      [0] cycles 280141 instret 200426 ram 0,1,2,3
    depthwise 7x7 8x8x32, staged (1 invocations): bitwise
      [0] cycles 266618 instret 211345 ram 0,1,2,3
    depthwise 3x3 8x8x32, in DTCM (1 invocations): bitwise
      [0] cycles 67652 instret 61058
    depthwise 7x7 8x8x32, in DTCM (1 invocations): bitwise
      [0] cycles 228621 instret 200426
    avg pool 3x3 10x10x32, in DTCM (1 invocations): bitwise
      [0] cycles 49039 instret 48780 ram 1
    avg pool 3x3 10x10x32, in RAM (1 invocations): bitwise
      [0] cycles 55891 instret 48780 ram 0,1
    avg pool 7x7 8x8x32, in DTCM (1 invocations): bitwise
      [0] cycles 93104 instret 101088
    avg pool 7x7 8x8x32, in RAM (1 invocations): bitwise
      [0] cycles 106996 instret 101088 ram 0,1 |}]

let%expect_test "the check set" =
  parallel Cases.check;
  [%expect
    {|
    exp 64x64 (1 invocations): bitwise
      [0] cycles 123207 instret 65577 ram 1
    softmax over C 64x64 (1 invocations): bitwise
      [0] cycles 350040 instret 186167 ram 1
    softmax over W 16x16 (1 invocations): bitwise
      [0] cycles 54663 instret 33554
    layer norm over C 16x64 (1 invocations): bitwise
      [0] cycles 19796 instret 8223
    rms norm over C 16x64 (1 invocations): bitwise
      [0] cycles 10715 instret 4610
    linear 32x96 k48 (1 invocations): bitwise
      [0] cycles 32144 instret 12104 ram 1,3
    sdpa bf16 41x61 d32 (1 invocations): bitwise
      [0] cycles 241297 instret 84947 ram 8
    layer, bare (1 invocations): bitwise
      [0] cycles 229883 instret 157681 ram 1,2,3,4,5,7,8,9,10,11,12,13,14,15
    layer, all flags (1 invocations): bitwise
      [0] cycles 260924 instret 172180 ram 1,3,5,7,10,11,12,13,14,15,16,17,18,19,20
    layer, pre layer norm, rope (1 invocations): bitwise
      [0] cycles 351846 instret 215438 ram 3,5,7,9,12,13,14,15,16,17,18,19,20,21,22,23,24
    layer, post rms (1 invocations): bitwise
      [0] cycles 300800 instret 188835 ram 2,4,6,8,11,12,13,14,15,16,17,18,19,20,21,22
    layer decomposed, bare (14 invocations): bitwise
      [0] cycles 13759 instret 4827 ram 5,6
      [1] cycles 73497 instret 44547
      [2] cycles 2004 instret 1646
      [3] cycles 13759 instret 4827 ram 8,9
      [4] cycles 73497 instret 44547
      [5] cycles 2004 instret 1646
      [6] cycles 13759 instret 4827 ram 11,12
      [7] cycles 73497 instret 44547
      [8] cycles 2004 instret 1646
      [9] cycles 759266 instret 477740
      [10] cycles 2106 instret 1802
      [11] cycles 129681 instret 78031
      [12] cycles 13759 instret 4827 ram 17,18
      [13] cycles 2628 instret 2091
    depthwise 3x3 14x14x32, in RAM (1 invocations): bitwise
      [0] cycles 268824 instret 197738 ram 0,1,2,3
    depthwise 3x3 14x14x32, staged (1 invocations): bitwise
      [0] cycles 246185 instret 199793 ram 0,1,2,3
    depthwise 7x7 10x10x32, in RAM (1 invocations): bitwise
      [0] cycles 476932 instret 340986 ram 0,1,2,3
    depthwise 7x7 10x10x32, staged (1 invocations): bitwise
      [0] cycles 440270 instret 351869 ram 0,1,2,3
    depthwise 3x3 28x28x48, in RAM (1 invocations): bitwise
      [0] cycles 1707591 instret 1251918 ram 0,1,2,3
    depthwise 3x3 28x28x48, staged (1 invocations): bitwise
      [0] cycles 1546442 instret 1254113 ram 0,1,2,3 |}]

let%expect_test "the view-call set" =
  View.all ();
  Format.print_flush ();
  [%expect
    {|
    view pointwise 3 stages, 16 rows, block 2, looped (1 invocations): bitwise
      [0] cycles 3983 instret 3213
    view pointwise 3 stages, 12 rows, block 1, looped (1 invocations): bitwise
      [0] cycles 3668 instret 3184
    view pointwise 3 stages, 32 rows, block 1, looped (1 invocations): bitwise
      [0] cycles 11478 instret 9536
    view pointwise 2 stages, 32 rows, block 4, looped (1 invocations): bitwise
      [0] cycles 10326 instret 6246
    view pointwise 2 stages, 16 rows, block 2, looped (1 invocations): bitwise
      [0] cycles 8542 instret 5542
    view pointwise 1 stage, 24 rows, block 2, looped (1 invocations): bitwise
      [0] cycles 6532 instret 4587
    view window 1 stage, 3x3, 16 rows, block 2, looped (1 invocations): bitwise
      [0] cycles 15971 instret 13115
    view window 1 stage, 3x3, 24 rows, block 1, looped (1 invocations): bitwise
      [0] cycles 19491 instret 16883
    view window 1 stage, 3x3, 20 rows, block 4, looped (1 invocations): bitwise
      [0] cycles 30871 instret 23705
    view window 1 stage, 3x3, 16 rows, block 2, wide (1 invocations): bitwise
      [0] cycles 16545 instret 12989
    view chain pointwise then 3x3, 16 rows, block 2, proven (1 invocations): bitwise
      [0] cycles 14380 instret 9984
    view chain pointwise then 3x3, 32 rows, block 4, proven (1 invocations): bitwise
      [0] cycles 30412 instret 20922
    view chain 3x3 then pointwise, 16 rows, block 2 (1 invocations): bitwise
      [0] cycles 15557 instret 11879
    view pointwise 3 stages, 20 rows, block 2, wide (1 invocations): bitwise
      [0] cycles 8147 instret 5531
    view window 1 stage, 3x3, 18 rows, block 2, wide (1 invocations): bitwise
      [0] cycles 27741 instret 19109 |}]

let%expect_test "pointwise-then-window chains without proof exceed the ITCM" =
  View.refused ();
  Format.print_flush ();
  [%expect
    {|
    view chain pointwise then 3x3, 16 rows, block 2, looped: raised Failure("exec: itcm: 23880 bytes needed, 8192 available")
    view chain pointwise then 3x3, 32 rows, block 4, looped: raised Failure("exec: itcm: 46652 bytes needed, 8192 available") |}]

(* A window's rows after the first add into C: with the tile started from zero
   instead of C's rows the output differs. *)
let%expect_test "a seed mutation is red on the core" =
  View.run
    ~engine_mutation:Coralnpu_kernels_zvt.Zvt_contraction.Mutation.Seed_zeroed
    (List.find
       (fun (v : Cases.View.t) ->
         v.Cases.View.name
         = "view window 1 stage, 3x3, 16 rows, block 2, looped")
       Cases.View.all);
  Format.print_flush ();
  [%expect
    {| view window 1 stage, 3x3, 16 rows, block 2, looped, mutated (1 invocations): DIFFERS |}]
