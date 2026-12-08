(* The transfer model against the subsystem: every candidate plan of each
   matrix product, operands in SRAM, measured on subsystem-vector-normal
   beside the cycles {!Coral_transfer.Transfer_model} predicts for it, and
   the plan it chooses against the measured best. Bitwise throughout. About
   five hours of simulation, so a target of its own (make
   coralnpu.transfer.runtest), outside the subsystem suite. *)

module T = Machine_model_test.Model_test
module C = Machine_rivet_riscv32_coral.Rv32_mir_coral
module P = Coral_transfer.Transfer_plan
module Tm = Coral_transfer.Transfer_model

let subsystem =
  {
    C.Config.dir = Sys.getenv "CORALNPU_SUBSYSTEM_DATA";
    configuration = "subsystem-vector-normal";
    deadline = 1800.;
    flags = [];
  }

let home (s : Machine_rivet_common.Rivet_table.slot) =
  match s.Machine_rivet_common.Rivet_table.section with
  | Machine_model.Mir_artifact.Section.Bound -> Coral_layout.Home.Ram
  | _ -> Coral_layout.Home.Any

(* The suite runs for hours inside one expect test, whose stdout and stderr are
   both captured until it ends. Progress goes to a duplicate of stderr taken
   before the capture starts, so a CI log shows the case being simulated. *)
let progress_out = Unix.out_channel_of_descr (Unix.dup Unix.stderr)
let start = Unix.gettimeofday ()

let progress name =
  let now = Unix.gettimeofday () in
  let t = Unix.gmtime now in
  Printf.fprintf progress_out "%04d-%02d-%02dT%02d:%02d:%02dZ +%.0fs %s\n%!"
    (t.Unix.tm_year + 1900) (t.Unix.tm_mon + 1) t.Unix.tm_mday t.Unix.tm_hour
    t.Unix.tm_min t.Unix.tm_sec (now -. start) name

let measure ~prepack ~numerics ~plan name g =
  progress name;
  let cycles = ref 0L and seen = ref None in
  let on_run (o : C.Run.t) = cycles := Int64.add !cycles o.C.Run.mcycle in
  let transfer ~budget d =
    seen := Some (d, budget);
    match plan with Some p -> p ~budget d | None -> Tm.choose ~budget d
  in
  T.check
    ~route:(C.route ~transfer ~home ~on_run ~budget:32768L subsystem)
    ~contractions:true ~prepack
    ~pipeline:
      (Ssa_backends.Pipeline.Planned
         { numerics; target = Ssa_ir.Ssa_target.zve32f128 })
    ~oracle:
      (match numerics with
      | Ssa_ir.Ssa_numerics.Fp32_contracted -> T.Fp32_contracted
      | _ -> T.Fp32)
    ~constant:T.positive ~calls:1 name g;
  (!cycles, !seen)

(* Every candidate plan of each product, measured beside its prediction;
   the plan chosen against the measured best, and what choosing it costs
   over the best; the worst error. *)
let grid shapes =
  let errors = ref [] in
  List.iter
    (fun (name, prepack, numerics, g) ->
      (* the descriptor and the budget the route offers, from a first run *)
      let _, seen =
        measure ~prepack ~numerics ~plan:None (name ^ ", chosen") g
      in
      match seen with
      | None -> Fmt.pr "%s: no contraction@." name
      | Some (d, budget) ->
          let chosen = Tm.choose ~budget d in
          let runs =
            List.map
              (fun p ->
                let c, _ =
                  measure ~prepack ~numerics
                    ~plan:(Some (fun ~budget:_ _ -> p))
                    (Fmt.str "%s, %a" name P.pp p)
                    g
                in
                let predicted = Tm.predict d p in
                let error =
                  100. *. (predicted -. Int64.to_float c) /. Int64.to_float c
                in
                errors := error :: !errors;
                Fmt.pr "  measured %Ld, predicted %.0f (%+.1f%%)@." c predicted
                  error;
                (p, c))
              (P.candidates ~budget d)
          in
          let best, bc =
            List.fold_left
              (fun (bp, bc) (p, c) -> if c < bc then (p, c) else (bp, bc))
              (List.hd runs) runs
          in
          let cc = List.assoc chosen runs in
          Fmt.pr "  chosen: %a; measured best: %a; chosen/best %.3f@." P.pp
            chosen P.pp best
            (Int64.to_float cc /. Int64.to_float bc))
    shapes;
  let worst =
    List.fold_left (fun a e -> Float.max a (Float.abs e)) 0. !errors
  in
  Fmt.pr "worst error %.1f%% over %d plans@." worst (List.length !errors)

let fused = Ssa_ir.Ssa_numerics.Fp32_contracted
and ordered = Ssa_ir.Ssa_numerics.Fp32_ordered

(* the 16 shapes the rates are fitted to: full and tail tiles of 8 to 32
   lanes, both requirements, B strided and contiguous, A from 9 to 192 rows *)
let shapes =
  [
    ( "linear 48x32 k64",
      false,
      fused,
      T.linear_fixture ~m:48 ~n:32 ~k:64 ~bias:false );
    ( "linear 48x32 k64 packed",
      true,
      fused,
      T.linear_fixture ~m:48 ~n:32 ~k:64 ~bias:false );
    ( "linear 48x32 k64 packed, ordered",
      true,
      ordered,
      T.linear_fixture ~m:48 ~n:32 ~k:64 ~bias:false );
    ( "linear 192x32 k128 packed",
      true,
      fused,
      T.linear_fixture ~m:192 ~n:32 ~k:128 ~bias:false );
    ("bmm 1x9x32 k64", false, fused, T.bmm_fixture ~batch:1 ~m:9 ~n:32 ~k:64);
    ( "linear 24x64 k32 packed",
      true,
      fused,
      T.linear_fixture ~m:24 ~n:64 ~k:32 ~bias:false );
    ( "linear 36x48 k96 packed",
      true,
      fused,
      T.linear_fixture ~m:36 ~n:48 ~k:96 ~bias:false );
    ( "linear 60x32 k64, ordered",
      false,
      ordered,
      T.linear_fixture ~m:60 ~n:32 ~k:64 ~bias:false );
    ( "linear 96x32 k64 packed",
      true,
      fused,
      T.linear_fixture ~m:96 ~n:32 ~k:64 ~bias:false );
    ("bmm 1x12x64 k32", false, fused, T.bmm_fixture ~batch:1 ~m:12 ~n:64 ~k:32);
    ( "linear 30x40 k48 packed, ordered",
      true,
      ordered,
      T.linear_fixture ~m:30 ~n:40 ~k:48 ~bias:false );
    ( "linear 45x56 k80 packed",
      true,
      fused,
      T.linear_fixture ~m:45 ~n:56 ~k:80 ~bias:false );
    ( "linear 33x20 k40, ordered",
      false,
      ordered,
      T.linear_fixture ~m:33 ~n:20 ~k:40 ~bias:false );
    ("bmm 1x18x40 k48", false, fused, T.bmm_fixture ~batch:1 ~m:18 ~n:40 ~k:48);
    ( "linear 120x24 k64 packed, ordered",
      true,
      ordered,
      T.linear_fixture ~m:120 ~n:24 ~k:64 ~bias:false );
    ( "linear 21x72 k56 packed",
      true,
      fused,
      T.linear_fixture ~m:21 ~n:72 ~k:56 ~bias:false );
  ]

(* The CI cut: the shapes whose candidates are fewest, so about thirty
   simulator runs where the full grid is some two hundred, which cost about
   five hours. *)
let reduced =
  List.filter
    (fun (name, _, _, _) ->
      List.mem name
        [
          "bmm 1x9x32 k64"; "linear 36x48 k96 packed"; "linear 45x56 k80 packed";
        ])
    shapes

let%expect_test "the transfer model against the subsystem, reduced" =
  grid reduced;
  [%expect
    {|
    bmm 1x9x32 k64, chosen (1 invocations): bitwise
    bmm 1x9x32 k64, A in place, B in place (1 invocations): bitwise
      measured 6234, predicted 7080 (+13.6%)
    bmm 1x9x32 k64, A copied, B in place (1 invocations): bitwise
      measured 6438, predicted 7488 (+16.3%)
    bmm 1x9x32 k64, A streamed by 9 rows, B in place (1 invocations): bitwise
      measured 6474, predicted 7488 (+15.7%)
    bmm 1x9x32 k64, A streamed by 9 rows, B in place, C by the DMA (1 invocations): bitwise
      measured 7372, predicted 8595 (+16.6%)
    bmm 1x9x32 k64, A in place, B copied (1 invocations): bitwise
      measured 12384, predicted 13588 (+9.7%)
    bmm 1x9x32 k64, A copied, B copied (1 invocations): bitwise
      measured 12551, predicted 13995 (+11.5%)
    bmm 1x9x32 k64, A streamed by 9 rows, B copied (1 invocations): bitwise
      measured 12630, predicted 13995 (+10.8%)
    bmm 1x9x32 k64, A streamed by 9 rows, B copied, C by the DMA (1 invocations): bitwise
      measured 13528, predicted 15103 (+11.6%)
    bmm 1x9x32 k64, A in place, B shared (1 invocations): bitwise
      measured 7432, predicted 8902 (+19.8%)
    bmm 1x9x32 k64, A copied, B shared (1 invocations): bitwise
      measured 7599, predicted 9309 (+22.5%)
    bmm 1x9x32 k64, A streamed by 9 rows, B shared (1 invocations): bitwise
      measured 7678, predicted 9309 (+21.2%)
    bmm 1x9x32 k64, A streamed by 9 rows, B shared, C by the DMA (1 invocations): bitwise
      measured 8576, predicted 10417 (+21.5%)
      chosen: A in place, B in place; measured best: A in place, B in place; chosen/best 1.000
    linear 36x48 k96 packed, chosen (1 invocations, 1 packed): bitwise
    linear 36x48 k96 packed, A in place, B in place (1 invocations, 1 packed): bitwise
      measured 73686, predicted 76748 (+4.2%)
    linear 36x48 k96 packed, A copied, B in place (1 invocations, 1 packed): bitwise
      measured 64243, predicted 68918 (+7.3%)
    linear 36x48 k96 packed, A streamed by 24 rows, B in place (1 invocations, 1 packed): bitwise
      measured 61686, predicted 64886 (+5.2%)
    linear 36x48 k96 packed, A streamed by 15 rows, B in place, C by the DMA (1 invocations, 1 packed): bitwise
      measured 61838, predicted 65701 (+6.2%)
    linear 36x48 k96 packed, A in place, B copied (1 invocations, 1 packed): bitwise
      measured 82952, predicted 86477 (+4.2%)
    linear 36x48 k96 packed, A in place, B shared (1 invocations, 1 packed): bitwise
      measured 71832, predicted 76005 (+5.8%)
      chosen: A streamed by 24 rows, B in place; measured best: A streamed by 24 rows, B in place; chosen/best 1.000
    linear 45x56 k80 packed, chosen (1 invocations, 1 packed): bitwise
    linear 45x56 k80 packed, A in place, B in place (1 invocations, 1 packed): bitwise
      measured 88703, predicted 83916 (-5.4%)
    linear 45x56 k80 packed, A copied, B in place (1 invocations, 1 packed): bitwise
      measured 81294, predicted 75757 (-6.8%)
    linear 45x56 k80 packed, A streamed by 30 rows, B in place (1 invocations, 1 packed): bitwise
      measured 77501, predicted 71557 (-7.7%)
    linear 45x56 k80 packed, A streamed by 18 rows, B in place, C by the DMA (1 invocations, 1 packed): bitwise
      measured 78790, predicted 73916 (-6.2%)
    linear 45x56 k80 packed, A in place, B copied (1 invocations, 1 packed): bitwise
      measured 98645, predicted 91807 (-6.9%)
    linear 45x56 k80 packed, A streamed by 3 rows, B copied (1 invocations, 1 packed): bitwise
      measured 79088, predicted 71889 (-9.1%)
    linear 45x56 k80 packed, A in place, B shared (1 invocations, 1 packed): bitwise
      measured 87936, predicted 81571 (-7.2%)
    linear 45x56 k80 packed, A streamed by 3 rows, B shared (1 invocations, 1 packed): bitwise
      measured 68374, predicted 61653 (-9.8%)
      chosen: A streamed by 3 rows, B shared; measured best: A streamed by 3 rows, B shared; chosen/best 1.000
    worst error 22.5% over 26 plans |}]

let%expect_test ("the transfer model against the subsystem" [@tags "disabled"])
    =
  grid shapes;
  [%expect
    {|
    linear 48x32 k64, chosen (1 invocations): bitwise
    linear 48x32 k64, A in place, B in place (1 invocations): bitwise
      measured 62371, predicted 61697 (-1.1%)
    linear 48x32 k64, A copied, B in place (1 invocations): bitwise
      measured 63199, predicted 63625 (+0.7%)
    linear 48x32 k64, A streamed by 39 rows, B in place (1 invocations): bitwise
      measured 62487, predicted 61609 (-1.4%)
    linear 48x32 k64, A streamed by 24 rows, B in place, C by the DMA (1 invocations): bitwise
      measured 63892, predicted 63907 (+0.0%)
    linear 48x32 k64, A in place, B copied (1 invocations): bitwise
      measured 66016, predicted 65547 (-0.7%)
    linear 48x32 k64, A copied, B copied (1 invocations): bitwise
      measured 67862, predicted 67475 (-0.6%)
    linear 48x32 k64, A streamed by 24 rows, B copied (1 invocations): bitwise
      measured 63103, predicted 62099 (-1.6%)
    linear 48x32 k64, A streamed by 15 rows, B copied, C by the DMA (1 invocations): bitwise
      measured 63335, predicted 62381 (-1.5%)
    linear 48x32 k64, A in place, B shared (1 invocations): bitwise
      measured 61064, predicted 60861 (-0.3%)
    linear 48x32 k64, A copied, B shared (1 invocations): bitwise
      measured 62935, predicted 62788 (-0.2%)
    linear 48x32 k64, A streamed by 24 rows, B shared (1 invocations): bitwise
      measured 58146, predicted 57412 (-1.3%)
    linear 48x32 k64, A streamed by 15 rows, B shared, C by the DMA (1 invocations): bitwise
      measured 58381, predicted 57695 (-1.2%)
      chosen: A streamed by 24 rows, B shared; measured best: A streamed by 24 rows, B shared; chosen/best 1.000
    linear 48x32 k64 packed, chosen (1 invocations, 1 packed): bitwise
    linear 48x32 k64 packed, A in place, B in place (1 invocations, 1 packed): bitwise
      measured 37827, predicted 37760 (-0.2%)
    linear 48x32 k64 packed, A copied, B in place (1 invocations, 1 packed): bitwise
      measured 38655, predicted 39688 (+2.7%)
    linear 48x32 k64 packed, A streamed by 39 rows, B in place (1 invocations, 1 packed): bitwise
      measured 37943, predicted 37672 (-0.7%)
    linear 48x32 k64 packed, A streamed by 24 rows, B in place, C by the DMA (1 invocations, 1 packed): bitwise
      measured 39351, predicted 39970 (+1.6%)
    linear 48x32 k64 packed, A in place, B copied (1 invocations, 1 packed): bitwise
      measured 41520, predicted 41159 (-0.9%)
    linear 48x32 k64 packed, A copied, B copied (1 invocations, 1 packed): bitwise
      measured 43366, predicted 43087 (-0.6%)
    linear 48x32 k64 packed, A streamed by 24 rows, B copied (1 invocations, 1 packed): bitwise
      measured 38559, predicted 37711 (-2.2%)
    linear 48x32 k64 packed, A streamed by 15 rows, B copied, C by the DMA (1 invocations, 1 packed): bitwise
      measured 38629, predicted 38771 (+0.4%)
    linear 48x32 k64 packed, A in place, B shared (1 invocations, 1 packed): bitwise
      measured 36568, predicted 36473 (-0.3%)
    linear 48x32 k64 packed, A copied, B shared (1 invocations, 1 packed): bitwise
      measured 38439, predicted 38401 (-0.1%)
    linear 48x32 k64 packed, A streamed by 24 rows, B shared (1 invocations, 1 packed): bitwise
      measured 33602, predicted 33025 (-1.7%)
    linear 48x32 k64 packed, A streamed by 15 rows, B shared, C by the DMA (1 invocations, 1 packed): bitwise
      measured 33678, predicted 34085 (+1.2%)
      chosen: A streamed by 24 rows, B shared; measured best: A streamed by 24 rows, B shared; chosen/best 1.000
    linear 48x32 k64 packed, ordered, chosen (1 invocations, 1 packed): bitwise
    linear 48x32 k64 packed, ordered, A in place, B in place (1 invocations, 1 packed): bitwise
      measured 45075, predicted 48139 (+6.8%)
    linear 48x32 k64 packed, ordered, A copied, B in place (1 invocations, 1 packed): bitwise
      measured 54831, predicted 56819 (+3.6%)
    linear 48x32 k64 packed, ordered, A streamed by 40 rows, B in place (1 invocations, 1 packed): bitwise
      measured 54327, predicted 55027 (+1.3%)
    linear 48x32 k64 packed, ordered, A streamed by 26 rows, B in place, C by the DMA (1 invocations, 1 packed): bitwise
      measured 55933, predicted 57549 (+2.9%)
    linear 48x32 k64 packed, ordered, A in place, B copied (1 invocations, 1 packed): bitwise
      measured 51720, predicted 53235 (+2.9%)
    linear 48x32 k64 packed, ordered, A copied, B copied (1 invocations, 1 packed): bitwise
      measured 62494, predicted 64044 (+2.5%)
    linear 48x32 k64 packed, ordered, A streamed by 24 rows, B copied (1 invocations, 1 packed): bitwise
      measured 57651, predicted 58668 (+1.8%)
    linear 48x32 k64 packed, ordered, A streamed by 16 rows, B copied, C by the DMA (1 invocations, 1 packed): bitwise
      measured 59025, predicted 60742 (+2.9%)
    linear 48x32 k64 packed, ordered, A in place, B shared (1 invocations, 1 packed): bitwise
      measured 46768, predicted 48549 (+3.8%)
    linear 48x32 k64 packed, ordered, A copied, B shared (1 invocations, 1 packed): bitwise
      measured 57567, predicted 59358 (+3.1%)
    linear 48x32 k64 packed, ordered, A streamed by 24 rows, B shared (1 invocations, 1 packed): bitwise
      measured 52692, predicted 53982 (+2.4%)
    linear 48x32 k64 packed, ordered, A streamed by 16 rows, B shared, C by the DMA (1 invocations, 1 packed): bitwise
      measured 54066, predicted 56056 (+3.7%)
      chosen: A in place, B in place; measured best: A in place, B in place; chosen/best 1.000
    linear 192x32 k128 packed, chosen (1 invocations, 1 packed): bitwise
    linear 192x32 k128 packed, A in place, B in place (1 invocations, 1 packed): bitwise
      measured 282067, predicted 286666 (+1.6%)
    linear 192x32 k128 packed, A streamed by 18 rows, B in place (1 invocations, 1 packed): bitwise
      measured 216558, predicted 223738 (+3.3%)
    linear 192x32 k128 packed, A streamed by 15 rows, B in place, C by the DMA (1 invocations, 1 packed): bitwise
      measured 217698, predicted 226377 (+4.0%)
    linear 192x32 k128 packed, A in place, B copied (1 invocations, 1 packed): bitwise
      measured 271056, predicted 270454 (-0.2%)
    linear 192x32 k128 packed, A streamed by 3 rows, B copied (1 invocations, 1 packed): bitwise
      measured 204667, predicted 200806 (-1.9%)
    linear 192x32 k128 packed, A streamed by 3 rows, B copied, C by the DMA (1 invocations, 1 packed): bitwise
      measured 205364, predicted 202436 (-1.4%)
    linear 192x32 k128 packed, A in place, B shared (1 invocations, 1 packed): bitwise
      measured 261160, predicted 261139 (-0.0%)
    linear 192x32 k128 packed, A streamed by 3 rows, B shared (1 invocations, 1 packed): bitwise
      measured 194766, predicted 191490 (-1.7%)
    linear 192x32 k128 packed, A streamed by 3 rows, B shared, C by the DMA (1 invocations, 1 packed): bitwise
      measured 195463, predicted 193121 (-1.2%)
      chosen: A streamed by 3 rows, B shared; measured best: A streamed by 3 rows, B shared; chosen/best 1.000
    bmm 1x9x32 k64, chosen (1 invocations): bitwise
    bmm 1x9x32 k64, A in place, B in place (1 invocations): bitwise
      measured 6234, predicted 7080 (+13.6%)
    bmm 1x9x32 k64, A copied, B in place (1 invocations): bitwise
      measured 6438, predicted 7488 (+16.3%)
    bmm 1x9x32 k64, A streamed by 9 rows, B in place (1 invocations): bitwise
      measured 6474, predicted 7488 (+15.7%)
    bmm 1x9x32 k64, A streamed by 9 rows, B in place, C by the DMA (1 invocations): bitwise
      measured 7372, predicted 8595 (+16.6%)
    bmm 1x9x32 k64, A in place, B copied (1 invocations): bitwise
      measured 12384, predicted 13588 (+9.7%)
    bmm 1x9x32 k64, A copied, B copied (1 invocations): bitwise
      measured 12551, predicted 13995 (+11.5%)
    bmm 1x9x32 k64, A streamed by 9 rows, B copied (1 invocations): bitwise
      measured 12630, predicted 13995 (+10.8%)
    bmm 1x9x32 k64, A streamed by 9 rows, B copied, C by the DMA (1 invocations): bitwise
      measured 13528, predicted 15103 (+11.6%)
    bmm 1x9x32 k64, A in place, B shared (1 invocations): bitwise
      measured 7432, predicted 8902 (+19.8%)
    bmm 1x9x32 k64, A copied, B shared (1 invocations): bitwise
      measured 7599, predicted 9309 (+22.5%)
    bmm 1x9x32 k64, A streamed by 9 rows, B shared (1 invocations): bitwise
      measured 7678, predicted 9309 (+21.2%)
    bmm 1x9x32 k64, A streamed by 9 rows, B shared, C by the DMA (1 invocations): bitwise
      measured 8576, predicted 10417 (+21.5%)
      chosen: A in place, B in place; measured best: A in place, B in place; chosen/best 1.000
    linear 24x64 k32 packed, chosen (1 invocations, 1 packed): bitwise
    linear 24x64 k32 packed, A in place, B in place (1 invocations, 1 packed): bitwise
      measured 21600, predicted 20807 (-3.7%)
    linear 24x64 k32 packed, A copied, B in place (1 invocations, 1 packed): bitwise
      measured 19549, predicted 19111 (-2.2%)
    linear 24x64 k32 packed, A streamed by 24 rows, B in place (1 invocations, 1 packed): bitwise
      measured 19586, predicted 19111 (-2.4%)
    linear 24x64 k32 packed, A streamed by 24 rows, B in place, C by the DMA (1 invocations, 1 packed): bitwise
      measured 25227, predicted 24769 (-1.8%)
    linear 24x64 k32 packed, A in place, B copied (1 invocations, 1 packed): bitwise
      measured 26829, predicted 26119 (-2.6%)
    linear 24x64 k32 packed, A copied, B copied (1 invocations, 1 packed): bitwise
      measured 24740, predicted 24423 (-1.3%)
    linear 24x64 k32 packed, A streamed by 24 rows, B copied (1 invocations, 1 packed): bitwise
      measured 24822, predicted 24423 (-1.6%)
    linear 24x64 k32 packed, A streamed by 15 rows, B copied, C by the DMA (1 invocations, 1 packed): bitwise
      measured 29648, predicted 29074 (-1.9%)
    linear 24x64 k32 packed, A in place, B shared (1 invocations, 1 packed): bitwise
      measured 21877, predicted 21433 (-2.0%)
    linear 24x64 k32 packed, A copied, B shared (1 invocations, 1 packed): bitwise
      measured 19788, predicted 19737 (-0.3%)
    linear 24x64 k32 packed, A streamed by 24 rows, B shared (1 invocations, 1 packed): bitwise
      measured 19869, predicted 19737 (-0.7%)
    linear 24x64 k32 packed, A streamed by 15 rows, B shared, C by the DMA (1 invocations, 1 packed): bitwise
      measured 24695, predicted 24387 (-1.2%)
      chosen: A copied, B in place; measured best: A copied, B in place; chosen/best 1.000
    linear 36x48 k96 packed, chosen (1 invocations, 1 packed): bitwise
    linear 36x48 k96 packed, A in place, B in place (1 invocations, 1 packed): bitwise
      measured 73686, predicted 76748 (+4.2%)
    linear 36x48 k96 packed, A copied, B in place (1 invocations, 1 packed): bitwise
      measured 64243, predicted 68918 (+7.3%)
    linear 36x48 k96 packed, A streamed by 24 rows, B in place (1 invocations, 1 packed): bitwise
      measured 61686, predicted 64886 (+5.2%)
    linear 36x48 k96 packed, A streamed by 15 rows, B in place, C by the DMA (1 invocations, 1 packed): bitwise
      measured 61838, predicted 65701 (+6.2%)
    linear 36x48 k96 packed, A in place, B copied (1 invocations, 1 packed): bitwise
      measured 82952, predicted 86477 (+4.2%)
    linear 36x48 k96 packed, A in place, B shared (1 invocations, 1 packed): bitwise
      measured 71832, predicted 76005 (+5.8%)
      chosen: A streamed by 24 rows, B in place; measured best: A streamed by 24 rows, B in place; chosen/best 1.000
    linear 60x32 k64, ordered, chosen (1 invocations): bitwise
    linear 60x32 k64, ordered, A in place, B in place (1 invocations): bitwise
      measured 102027, predicted 105055 (+3.0%)
    linear 60x32 k64, ordered, A copied, B in place (1 invocations): bitwise
      measured 103047, predicted 107451 (+4.3%)
    linear 60x32 k64, ordered, A streamed by 40 rows, B in place (1 invocations): bitwise
      measured 100315, predicted 102971 (+2.6%)
    linear 60x32 k64, ordered, A streamed by 26 rows, B in place, C by the DMA (1 invocations): bitwise
      measured 100593, predicted 103982 (+3.4%)
    linear 60x32 k64, ordered, A in place, B copied (1 invocations): bitwise
      measured 102984, predicted 105952 (+2.9%)
    linear 60x32 k64, ordered, A streamed by 24 rows, B copied (1 invocations): bitwise
      measured 98268, predicted 100283 (+2.1%)
    linear 60x32 k64, ordered, A streamed by 16 rows, B copied, C by the DMA (1 invocations): bitwise
      measured 99483, predicted 101966 (+2.5%)
    linear 60x32 k64, ordered, A in place, B shared (1 invocations): bitwise
      measured 98032, predicted 101266 (+3.3%)
    linear 60x32 k64, ordered, A streamed by 24 rows, B shared (1 invocations): bitwise
      measured 93309, predicted 95597 (+2.5%)
    linear 60x32 k64, ordered, A streamed by 16 rows, B shared, C by the DMA (1 invocations): bitwise
      measured 94524, predicted 97280 (+2.9%)
      chosen: A streamed by 24 rows, B shared; measured best: A streamed by 24 rows, B shared; chosen/best 1.000
    linear 96x32 k64 packed, chosen (1 invocations, 1 packed): bitwise
    linear 96x32 k64 packed, A in place, B in place (1 invocations, 1 packed): bitwise
      measured 75507, predicted 75520 (+0.0%)
    linear 96x32 k64 packed, A streamed by 39 rows, B in place (1 invocations, 1 packed): bitwise
      measured 67526, predicted 66550 (-1.4%)
    linear 96x32 k64 packed, A streamed by 24 rows, B in place, C by the DMA (1 invocations, 1 packed): bitwise
      measured 68901, predicted 69074 (+0.3%)
    linear 96x32 k64 packed, A in place, B copied (1 invocations, 1 packed): bitwise
      measured 76176, predicted 75093 (-1.4%)
    linear 96x32 k64 packed, A streamed by 24 rows, B copied (1 invocations, 1 packed): bitwise
      measured 65341, predicted 62764 (-3.9%)
    linear 96x32 k64 packed, A streamed by 15 rows, B copied, C by the DMA (1 invocations, 1 packed): bitwise
      measured 65766, predicted 65163 (-0.9%)
    linear 96x32 k64 packed, A in place, B shared (1 invocations, 1 packed): bitwise
      measured 71224, predicted 70407 (-1.1%)
    linear 96x32 k64 packed, A streamed by 24 rows, B shared (1 invocations, 1 packed): bitwise
      measured 60384, predicted 58078 (-3.8%)
    linear 96x32 k64 packed, A streamed by 15 rows, B shared, C by the DMA (1 invocations, 1 packed): bitwise
      measured 60815, predicted 60476 (-0.6%)
      chosen: A streamed by 24 rows, B shared; measured best: A streamed by 24 rows, B shared; chosen/best 1.000
    bmm 1x12x64 k32, chosen (1 invocations): bitwise
    bmm 1x12x64 k32, A in place, B in place (1 invocations): bitwise
      measured 8503, predicted 10403 (+22.3%)
    bmm 1x12x64 k32, A copied, B in place (1 invocations): bitwise
      measured 7508, predicted 9584 (+27.7%)
    bmm 1x12x64 k32, A streamed by 12 rows, B in place (1 invocations): bitwise
      measured 7543, predicted 9584 (+27.1%)
    bmm 1x12x64 k32, A streamed by 12 rows, B in place, C by the DMA (1 invocations): bitwise
      measured 9810, predicted 12442 (+26.8%)
    bmm 1x12x64 k32, A in place, B copied (1 invocations): bitwise
      measured 14476, predicted 16672 (+15.2%)
    bmm 1x12x64 k32, A copied, B copied (1 invocations): bitwise
      measured 13443, predicted 15853 (+17.9%)
    bmm 1x12x64 k32, A streamed by 12 rows, B copied (1 invocations): bitwise
      measured 13523, predicted 15853 (+17.2%)
    bmm 1x12x64 k32, A streamed by 12 rows, B copied, C by the DMA (1 invocations): bitwise
      measured 15790, predicted 18710 (+18.5%)
    bmm 1x12x64 k32, A in place, B shared (1 invocations): bitwise
      measured 9524, predicted 11986 (+25.8%)
    bmm 1x12x64 k32, A copied, B shared (1 invocations): bitwise
      measured 8491, predicted 11166 (+31.5%)
    bmm 1x12x64 k32, A streamed by 12 rows, B shared (1 invocations): bitwise
      measured 8570, predicted 11166 (+30.3%)
    bmm 1x12x64 k32, A streamed by 12 rows, B shared, C by the DMA (1 invocations): bitwise
      measured 10837, predicted 14024 (+29.4%)
      chosen: A copied, B in place; measured best: A copied, B in place; chosen/best 1.000
    linear 30x40 k48 packed, ordered, chosen (1 invocations, 1 packed): bitwise
    linear 30x40 k48 packed, ordered, A in place, B in place (1 invocations, 1 packed): bitwise
      measured 40150, predicted 41904 (+4.4%)
    linear 30x40 k48 packed, ordered, A copied, B in place (1 invocations, 1 packed): bitwise
      measured 43496, predicted 45990 (+5.7%)
    linear 30x40 k48 packed, ordered, A streamed by 30 rows, B in place (1 invocations, 1 packed): bitwise
      measured 43533, predicted 45990 (+5.6%)
    linear 30x40 k48 packed, ordered, A streamed by 28 rows, B in place, C by the DMA (1 invocations, 1 packed): bitwise
      measured 48240, predicted 50087 (+3.8%)
    linear 30x40 k48 packed, ordered, A in place, B copied (1 invocations, 1 packed): bitwise
      measured 45327, predicted 47670 (+5.2%)
    linear 30x40 k48 packed, ordered, A copied, B copied (1 invocations, 1 packed): bitwise
      measured 49670, predicted 52767 (+6.2%)
    linear 30x40 k48 packed, ordered, A streamed by 30 rows, B copied (1 invocations, 1 packed): bitwise
      measured 51220, predicted 52767 (+3.0%)
    linear 30x40 k48 packed, ordered, A streamed by 18 rows, B copied, C by the DMA (1 invocations, 1 packed): bitwise
      measured 52907, predicted 55184 (+4.3%)
    linear 30x40 k48 packed, ordered, A in place, B shared (1 invocations, 1 packed): bitwise
      measured 40796, predicted 43220 (+5.9%)
    linear 30x40 k48 packed, ordered, A copied, B shared (1 invocations, 1 packed): bitwise
      measured 45139, predicted 48317 (+7.0%)
    linear 30x40 k48 packed, ordered, A streamed by 30 rows, B shared (1 invocations, 1 packed): bitwise
      measured 46689, predicted 48317 (+3.5%)
    linear 30x40 k48 packed, ordered, A streamed by 18 rows, B shared, C by the DMA (1 invocations, 1 packed): bitwise
      measured 48370, predicted 50734 (+4.9%)
      chosen: A in place, B in place; measured best: A in place, B in place; chosen/best 1.000
    linear 45x56 k80 packed, chosen (1 invocations, 1 packed): bitwise
    linear 45x56 k80 packed, A in place, B in place (1 invocations, 1 packed): bitwise
      measured 88703, predicted 83916 (-5.4%)
    linear 45x56 k80 packed, A copied, B in place (1 invocations, 1 packed): bitwise
      measured 81294, predicted 75757 (-6.8%)
    linear 45x56 k80 packed, A streamed by 30 rows, B in place (1 invocations, 1 packed): bitwise
      measured 77501, predicted 71557 (-7.7%)
    linear 45x56 k80 packed, A streamed by 18 rows, B in place, C by the DMA (1 invocations, 1 packed): bitwise
      measured 78790, predicted 73916 (-6.2%)
    linear 45x56 k80 packed, A in place, B copied (1 invocations, 1 packed): bitwise
      measured 98645, predicted 91807 (-6.9%)
    linear 45x56 k80 packed, A streamed by 3 rows, B copied (1 invocations, 1 packed): bitwise
      measured 79088, predicted 71889 (-9.1%)
    linear 45x56 k80 packed, A in place, B shared (1 invocations, 1 packed): bitwise
      measured 87936, predicted 81571 (-7.2%)
    linear 45x56 k80 packed, A streamed by 3 rows, B shared (1 invocations, 1 packed): bitwise
      measured 68374, predicted 61653 (-9.8%)
      chosen: A streamed by 3 rows, B shared; measured best: A streamed by 3 rows, B shared; chosen/best 1.000
    linear 33x20 k40, ordered, chosen (1 invocations): bitwise
    linear 33x20 k40, ordered, A in place, B in place (1 invocations): bitwise
      measured 31889, predicted 30167 (-5.4%)
    linear 33x20 k40, ordered, A copied, B in place (1 invocations): bitwise
      measured 32280, predicted 31028 (-3.9%)
    linear 33x20 k40, ordered, A streamed by 34 rows, B in place (1 invocations): bitwise
      measured 32317, predicted 31028 (-4.0%)
    linear 33x20 k40, ordered, A streamed by 34 rows, B in place, C by the DMA (1 invocations): bitwise
      measured 35020, predicted 33492 (-4.4%)
    linear 33x20 k40, ordered, A in place, B copied (1 invocations): bitwise
      measured 32511, predicted 31623 (-2.7%)
    linear 33x20 k40, ordered, A copied, B copied (1 invocations): bitwise
      measured 32864, predicted 32484 (-1.2%)
    linear 33x20 k40, ordered, A streamed by 34 rows, B copied (1 invocations): bitwise
      measured 32944, predicted 32484 (-1.4%)
    linear 33x20 k40, ordered, A streamed by 34 rows, B copied, C by the DMA (1 invocations): bitwise
      measured 35647, predicted 34948 (-2.0%)
    linear 33x20 k40, ordered, A in place, B shared (1 invocations): bitwise
      measured 30648, predicted 29718 (-3.0%)
    linear 33x20 k40, ordered, A copied, B shared (1 invocations): bitwise
      measured 31001, predicted 30579 (-1.4%)
    linear 33x20 k40, ordered, A streamed by 34 rows, B shared (1 invocations): bitwise
      measured 31081, predicted 30579 (-1.6%)
    linear 33x20 k40, ordered, A streamed by 34 rows, B shared, C by the DMA (1 invocations): bitwise
      measured 33784, predicted 33043 (-2.2%)
      chosen: A in place, B shared; measured best: A in place, B shared; chosen/best 1.000
    bmm 1x18x40 k48, chosen (1 invocations): bitwise
    bmm 1x18x40 k48, A in place, B in place (1 invocations): bitwise
      measured 16792, predicted 19944 (+18.8%)
    bmm 1x18x40 k48, A copied, B in place (1 invocations): bitwise
      measured 14476, predicted 18030 (+24.5%)
    bmm 1x18x40 k48, A streamed by 18 rows, B in place (1 invocations): bitwise
      measured 14512, predicted 18030 (+24.2%)
    bmm 1x18x40 k48, A streamed by 18 rows, B in place, C by the DMA (1 invocations): bitwise
      measured 16590, predicted 20712 (+24.8%)
    bmm 1x18x40 k48, A in place, B copied (1 invocations): bitwise
      measured 21401, predicted 25376 (+18.6%)
    bmm 1x18x40 k48, A copied, B copied (1 invocations): bitwise
      measured 19048, predicted 23462 (+23.2%)
    bmm 1x18x40 k48, A streamed by 18 rows, B copied (1 invocations): bitwise
      measured 19127, predicted 23462 (+22.7%)
    bmm 1x18x40 k48, A streamed by 18 rows, B copied, C by the DMA (1 invocations): bitwise
      measured 21205, predicted 26144 (+23.3%)
    bmm 1x18x40 k48, A in place, B shared (1 invocations): bitwise
      measured 16870, predicted 20927 (+24.0%)
    bmm 1x18x40 k48, A copied, B shared (1 invocations): bitwise
      measured 14517, predicted 19012 (+31.0%)
    bmm 1x18x40 k48, A streamed by 18 rows, B shared (1 invocations): bitwise
      measured 14596, predicted 19012 (+30.3%)
    bmm 1x18x40 k48, A streamed by 18 rows, B shared, C by the DMA (1 invocations): bitwise
      measured 16674, predicted 21695 (+30.1%)
      chosen: A copied, B in place; measured best: A copied, B in place; chosen/best 1.000
    linear 120x24 k64 packed, ordered, chosen (1 invocations, 1 packed): bitwise
    linear 120x24 k64 packed, ordered, A in place, B in place (1 invocations, 1 packed): bitwise
      measured 121465, predicted 111477 (-8.2%)
    linear 120x24 k64 packed, ordered, A streamed by 40 rows, B in place (1 invocations, 1 packed): bitwise
      measured 133372, predicted 116923 (-12.3%)
    linear 120x24 k64 packed, ordered, A streamed by 28 rows, B in place, C by the DMA (1 invocations, 1 packed): bitwise
      measured 133262, predicted 117738 (-11.6%)
    linear 120x24 k64 packed, ordered, A in place, B copied (1 invocations, 1 packed): bitwise
      measured 126339, predicted 113339 (-10.3%)
    linear 120x24 k64 packed, ordered, A streamed by 28 rows, B copied (1 invocations, 1 packed): bitwise
      measured 135888, predicted 119668 (-11.9%)
    linear 120x24 k64 packed, ordered, A streamed by 20 rows, B copied, C by the DMA (1 invocations, 1 packed): bitwise
      measured 136837, predicted 121715 (-11.1%)
    linear 120x24 k64 packed, ordered, A in place, B shared (1 invocations, 1 packed): bitwise
      measured 122622, predicted 109810 (-10.4%)
    linear 120x24 k64 packed, ordered, A streamed by 28 rows, B shared (1 invocations, 1 packed): bitwise
      measured 132163, predicted 116139 (-12.1%)
    linear 120x24 k64 packed, ordered, A streamed by 20 rows, B shared, C by the DMA (1 invocations, 1 packed): bitwise
      measured 133118, predicted 118186 (-11.2%)
      chosen: A in place, B shared; measured best: A in place, B in place; chosen/best 1.010
    linear 21x72 k56 packed, chosen (1 invocations, 1 packed): bitwise
    linear 21x72 k56 packed, A in place, B in place (1 invocations, 1 packed): bitwise
      measured 41858, predicted 41259 (-1.4%)
    linear 21x72 k56 packed, A copied, B in place (1 invocations, 1 packed): bitwise
      measured 35158, predicted 35233 (+0.2%)
    linear 21x72 k56 packed, A streamed by 21 rows, B in place (1 invocations, 1 packed): bitwise
      measured 35195, predicted 35233 (+0.1%)
    linear 21x72 k56 packed, A streamed by 18 rows, B in place, C by the DMA (1 invocations, 1 packed): bitwise
      measured 40696, predicted 40215 (-1.2%)
    linear 21x72 k56 packed, A in place, B copied (1 invocations, 1 packed): bitwise
      measured 51559, predicted 52133 (+1.1%)
    linear 21x72 k56 packed, A streamed by 9 rows, B copied (1 invocations, 1 packed): bitwise
      measured 44507, predicted 43754 (-1.7%)
    linear 21x72 k56 packed, A streamed by 3 rows, B copied, C by the DMA (1 invocations, 1 packed): bitwise
      measured 44937, predicted 44369 (-1.3%)
    linear 21x72 k56 packed, A in place, B shared (1 invocations, 1 packed): bitwise
      measured 41873, predicted 42936 (+2.5%)
    linear 21x72 k56 packed, A streamed by 9 rows, B shared (1 invocations, 1 packed): bitwise
      measured 34820, predicted 34557 (-0.8%)
    linear 21x72 k56 packed, A streamed by 3 rows, B shared, C by the DMA (1 invocations, 1 packed): bitwise
      measured 35247, predicted 35172 (-0.2%)
      chosen: A streamed by 9 rows, B shared; measured best: A streamed by 9 rows, B shared; chosen/best 1.000
    worst error 31.5% over 169 plans |}]
