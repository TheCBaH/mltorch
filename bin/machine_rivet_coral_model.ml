(* A model's bundle on a Coral NPU simulator: every invocation planned
   binary32 ([Fp32_ordered]) for Zve32f at VLEN 128, its recognized matrix
   products made generated helper calls (with [--contractions]: on the matrix
   engine where the configuration has one, else the vector unit), built into
   its own image with the tensors in the configuration's RAM, and run once on
   the archive's own weights and a deterministic synthetic input; every graph
   output is compared with the binary32 oracle bit for bit, and the cycles of
   every invocation are reported.

   [--prepack] reads each Linear's weight as a packed copy with contiguous
   columns, built once before the first invocation. [--stage] copies each
   invocation's much-read binary32 inputs (a depthwise convolution's weights)
   into DTCM at entry ([Rv32_mir_coral.finalize]).

   The graph is the canonical one (permutes and batch norms removed, weights
   folded), the graph the profile and the capacity census are taken on;
   [--lowered] runs the PT2 import unchanged instead.

   argv: <model.pt2> --dir=<extracted emulators archive>
   --configuration=<name> [--contractions] [--prepack] [--stage] [--lowered]
   [--deadline=SECONDS]   (per invocation, default 3600)
   [--activation=approx|coarse|reference]   (tanh GELU's inner tanh, default
   reference; the binary32 policy admits both)
   [--fuse]   (each pointwise segment one invocation, [Loop_bundle.build]'s
   [fuse])
   [--registers=auto|single|grouped|grouped8|widest]   (the vector registers
   a kernel takes on a Zve32f core: one register, groups of four (LMUL 4) or
   of eight (LMUL 8); [auto], the default, tries each invocation's
   [Rv32_mir_route.Registers.ordered_fp32] order, taking the first that
   compiles; [widest] always tries [Registers.auto]'s, eight then four then
   one, for comparison) *)

open Loop_ir
module M = Machine_model.Mir_model
module C = Machine_rivet_riscv32_coral.Rv32_mir_coral
module R = Machine_rivet_riscv32_mir.Rv32_mir_route.Registers

let bits (Tensor.Tensor t as packed) =
  let acc = ref [] in
  Vec6.iter t.Tensor.shape (fun c ->
      acc := Int64.bits_of_float (Tensor.read packed c) :: !acc);
  List.rev !acc

let same a b =
  List.for_all2
    (fun x y ->
      Core.Float_bits.equal_portable (Int64.float_of_bits x)
        (Int64.float_of_bits y))
    (bits a) (bits b)

let home (s : Machine_rivet_common.Rivet_table.slot) =
  match s.Machine_rivet_common.Rivet_table.section with
  | Machine_model.Mir_artifact.Section.Bound -> Coral_layout.Home.Ram
  | _ -> Coral_layout.Home.Any

let () =
  let dir = ref None
  and configuration = ref None
  and contractions = ref false
  and prepack = ref false
  and deadline = ref 3600.
  and lowered_graph = ref false
  and fuse = ref false in
  let activation =
    List.fold_left
      (fun acc a ->
        match String.split_on_char '=' a with
        | [ "--activation"; n ] -> (
            match Activation_policy.of_name n with
            | Some v -> v
            | None ->
                Printf.eprintf "coral model: unknown --activation=%S\n" n;
                exit 2)
        | _ -> acc)
      Activation_policy.Reference
      (List.tl (Array.to_list Sys.argv))
  in
  let args =
    List.filter
      (fun a ->
        match String.split_on_char '=' a with
        | [ "--dir"; d ] ->
            dir := Some d;
            false
        | [ "--configuration"; c ] ->
            configuration := Some c;
            false
        | [ "--contractions" ] ->
            contractions := true;
            false
        | [ "--deadline"; d ] when float_of_string_opt d <> None ->
            deadline := float_of_string d;
            false
        | [ "--prepack" ] ->
            prepack := true;
            false
        | [ "--stage" ] -> false
        | [ "--activation"; _ ] -> false
        | [ "--registers"; _ ] -> false
        | [ "--fuse" ] ->
            fuse := true;
            false
        | [ "--lowered" ] ->
            lowered_graph := true;
            false
        | _ -> true)
      (List.tl (Array.to_list Sys.argv))
  in
  let stage = Array.mem "--stage" Sys.argv in
  let registers =
    List.fold_left
      (fun acc a ->
        match String.split_on_char '=' a with
        | [ "--registers"; "auto" ] -> None
        | [ "--registers"; "grouped" ] -> Some [ R.Grouped ]
        | [ "--registers"; "grouped8" ] -> Some [ R.Grouped8 ]
        | [ "--registers"; "single" ] -> Some [ R.Single ]
        | [ "--registers"; "widest" ] -> Some R.auto
        | [ "--registers"; n ] ->
            Printf.eprintf "coral model: unknown --registers=%S\n" n;
            exit 2
        | _ -> acc)
      None
      (List.tl (Array.to_list Sys.argv))
  in
  match (args, !dir, !configuration) with
  | [ path ], Some dir, Some configuration -> (
      let result =
        let open Err.Syntax in
        let lift e =
          (e :> [ Pt2_archive.error | Native_interp.error | Loop_bundle.error ])
        in
        let* archive = Pt2_archive.open_pt2 path |> Err.map_error lift in
        let* lowered =
          Native_interp.lower_archive archive |> Err.map_error lift
        in
        let* constants0 =
          Native_interp.preload archive lowered |> Err.map_error lift
        in
        let* graph, constants =
          if !lowered_graph then
            Err.return (lowered.Pt2_native_graph.graph, constants0)
          else
            let* (Native_interp.Transformed t) =
              Native_interp.transform_lowered ~constants:constants0 lowered
                ~passes:[ Pipeline.canonical ~fold:true ]
              |> Err.map_error lift
            in
            (* a folded weight lives only in the transform's store *)
            let* store, _ =
              Const_ssa_materialize.materialize
                (Native_interp.capture_resolver archive)
                t.constant_store
              |> Err.map_error (fun e -> lift (`Materialize e))
            in
            Err.return
              ( t.graph,
                Graph_ir.Tensor_id.Map.union
                  (fun _ _ planned -> Some planned)
                  t.constants
                  (Constant_store.materialized store) )
        in
        let* b =
          Loop_bundle.build ~activation ~fuse:!fuse graph |> Err.map_error lift
        in
        Err.return (b, constants, graph)
      in
      match Err.payload result with
      | Error _ ->
          prerr_endline "coral model: could not open or lower the archive";
          exit 1
      | Ok (b, constants, graph) -> (
          let profile =
            match Err.payload (Coral_profile.load ~dir configuration) with
            | Ok p -> p
            | Error e ->
                Fmt.epr "coral model: %a@." Coral_profile.pp_error e;
                exit 1
          in
          (* a cycle budget is the RTL testbench's flag; MPACT rejects it *)
          let config =
            {
              C.Config.dir;
              configuration;
              deadline = !deadline;
              flags =
                (match profile.Coral_profile.simulator with
                | Coral_profile.Simulator.Rtl -> [ "--cycles=2000000000" ]
                | Coral_profile.Simulator.Mpact ->
                    [ "--max_instructions=100000000000" ]
                | Coral_profile.Simulator.Subsystem -> []);
            }
          in
          let runs = ref [] in
          let on_run registers (o : C.Run.t) =
            runs := (registers, o) :: !runs
          in
          (* the target follows the configuration: a core without Zve32f is
             planned scalar *)
          let vector = List.mem "zve32f" profile.Coral_profile.extensions in
          let target =
            if vector then Ssa_ir.Ssa_target.zve32f128
            else Ssa_ir.Ssa_target.scalar
          in
          let numerics = Ssa_ir.Ssa_numerics.Fp32_ordered in
          let planned target =
            Ssa_backends.Pipeline.Planned { numerics; target }
          in
          let target_of r = if vector then R.target r else target in
          let pipeline = planned target in
          let route registers =
            C.route ~registers ~home ~stage ~on_run:(on_run registers) config
          in
          let candidate registers =
            (route registers, planned (target_of registers))
          in
          (* a scalar core plans no vector, so its route takes one register *)
          let candidates inv =
            if not vector then []
            else
              List.map candidate
                (match registers with
                | Some order -> order
                | None ->
                    R.ordered_fp32 ~contractions:!contractions
                      ?in_place:
                        (Machine_model.Mir_model_route.in_place
                           (route R.Grouped8))
                      inv)
          in
          let t0 = Unix.gettimeofday () in
          match
            M.prepare ~route:(route R.Single) ~candidates
              ~contractions:!contractions ~prepack:!prepack ~pipeline b
          with
          | Error refusals ->
              List.iter
                (fun (r : M.Refusal.t) ->
                  Fmt.pr "refused: %a@." M.Reason.pp r.M.Refusal.reason)
                refusals;
              exit 1
          | Ok m -> (
              Fmt.pr
                "%s on %s (activation %s): %d invocations compiled (%.1f s)@."
                (Filename.basename path) configuration
                (Activation_policy.name activation)
                (List.length b.Loop_bundle.invocations)
                (Unix.gettimeofday () -. t0);
              let inputs =
                List.map
                  (fun id ->
                    let sg =
                      Graph_ir.Tensor_id.Map.find id
                        graph.Graph_ir.Graph.tensors
                    in
                    ( id,
                      Tensor.materialize sg.Tensor_sig.shape (fun c ->
                          let k = (Vec6.offset sg.Tensor_sig.shape c :> int) in
                          float_of_int ((k mod 17) - 8) /. 8.) ))
                  b.Loop_bundle.inputs
              in
              let constant id = Graph_ir.Tensor_id.Map.find_opt id constants in
              let oracle =
                Err.or_raise ~pp_error:Loop_bundle_oracle.pp_error
                  (Loop_bundle_oracle.run b ~constants:constant
                     ~inputs:(fun id -> List.assoc_opt id inputs))
              in
              match M.Context.create m ~constants:constant with
              | Error s ->
                  Fmt.pr "context: %a@." M.Stop.pp s;
                  exit 1
              | Ok cx -> (
                  let t0 = Unix.gettimeofday () in
                  match
                    M.Context.run cx ~inputs:(fun id ->
                        List.assoc_opt id inputs)
                  with
                  | Error s ->
                      Fmt.pr "run: %a@." M.Stop.pp s;
                      exit 1
                  | Ok outs ->
                      let runs = List.rev !runs in
                      let differ =
                        List.length
                          (List.filter not (List.map2 same outs oracle))
                      in
                      List.iteri
                        (fun i (r, (o : C.Run.t)) ->
                          Fmt.pr "invocation %d: %Ld cycles (%s)@." i
                            o.C.Run.mcycle (R.name r))
                        runs;
                      Fmt.pr
                        "%d runs, %Ld cycles; %d outputs, %d differ from the \
                         oracle (%.1f s)@."
                        (List.length runs)
                        (List.fold_left
                           (fun a (_, (o : C.Run.t)) ->
                             Int64.add a o.C.Run.mcycle)
                           0L runs)
                        (List.length outs) differ
                        (Unix.gettimeofday () -. t0);
                      if differ > 0 then exit 1))))
  | _ ->
      prerr_endline
        "usage: machine_rivet_coral_model <model.pt2> --dir=DIR \
         --configuration=NAME [--contractions] [--prepack] [--lowered] [--fuse]\n\
        \         [--deadline=SECONDS] [--activation=approx|coarse|reference]\n\
        \         [--registers=auto|single|grouped|grouped8|widest]";
      exit 2
