(* The rates fitted to the RTL calibration data, and the estimate checked
   against cases the fit never saw. The measured cycles are read from the
   calibration suite's own golden, so this suite is hermetic: it re-plans every
   case, counts it, and compares. *)

module Cases = Coral_estimate_cases
module CE = Coral_estimate.Coral_census
module CM = Coral_estimate.Coral_model

(* name -> each invocation's measured cycles, from the calibration golden *)
let measured_in path =
  let text = In_channel.with_open_bin path In_channel.input_all in
  (* a block's last line ends in its closing delimiter, which is not part of
     the record: left on, it hid the last case's placement *)
  let strip l =
    let l = String.trim l in
    if String.ends_with ~suffix:"|}]" l then
      String.trim (String.sub l 0 (String.length l - 3))
    else l
  in
  let lines = List.map strip (String.split_on_char '\n' text) in
  let rec go acc current = function
    | [] -> List.rev (match current with Some c -> c :: acc | None -> acc)
    | l :: rest -> (
        match String.index_opt l '(' with
        | Some i
          when String.length l > i + 1
               &&
                 try
                   ignore
                     (Scanf.sscanf
                        (String.sub l i (String.length l - i))
                        "(%d invocations)" Fun.id);
                   true
                 with Scanf.Scan_failure _ | Failure _ | End_of_file -> false ->
            let name = String.trim (String.sub l 0 i) in
            go
              (match current with Some c -> c :: acc | None -> acc)
              (Some (name, []))
              rest
        | _ -> (
            match
              ( current,
                try
                  Some
                    (Scanf.sscanf l "[%d] cycles %Ld instret %Ld%s@\n"
                       (fun _ c _ rest ->
                         let ram =
                           match
                             String.split_on_char ' ' (String.trim rest)
                           with
                           | [ "ram"; ids ] ->
                               List.map int_of_string
                                 (String.split_on_char ',' ids)
                           | _ -> []
                         in
                         (Int64.to_float c, ram)))
                with Scanf.Scan_failure _ | End_of_file | Failure _ -> (
                  (* another suite's [cycles N]: one run, no placement *)
                  try
                    Some
                      (Scanf.sscanf l "cycles %Ld" (fun c ->
                           (Int64.to_float c, [])))
                  with Scanf.Scan_failure _ | End_of_file | Failure _ -> None)
              )
            with
            | Some (n, cs), Some c -> go acc (Some (n, cs @ [ c ])) rest
            | _ -> go acc current rest))
  in
  go [] None lines

let measured = measured_in "../coral_estimate_rtl/calibrate_test.ml"
let cycles name = Option.map (List.map fst) (List.assoc_opt name measured)

let ram name i =
  match List.assoc_opt name measured with
  | Some l when i < List.length l -> snd (List.nth l i)
  | _ -> []

(* The route's rule: the packed function for a paired bfloat16 product whose
   panels fit the five eighths of the DTCM every function's panels share
   (taken in order; one product here at a time). [fast] refuses any other
   product with an exception it does not export. *)
let core =
  let module P = Coralnpu_kernels_zvt.Zvt_packed_contraction in
  CM.Core.vme ~packed:(fun d ->
      d.Contraction.numerics = Contraction.Numerics.Paired
      &&
      (* [panel_bytes] refuses first: [fast] raises on what it refuses *)
      match P.panel_bytes d with
      | Ok b -> (b :> int) <= 32768 * 5 / 8 && P.fast d
      | Error _ -> false)

(* planning a case is the slow part, and the fit asks for its features once
   per round *)
let censuses =
  let memo = Hashtbl.create 64 in
  fun (c : Cases.t) ->
    match Hashtbl.find_opt memo c.Cases.name with
    | Some cs -> cs
    | None ->
        let cs =
          match Census_test.censuses ~ram:(ram c.Cases.name) c with
          | Ok cs -> cs
          | Error e -> Fmt.failwith "%s: %s" c.Cases.name e
        in
        Hashtbl.replace memo c.Cases.name cs;
        cs

let features ?rates c = List.map (CM.features ?rates core) (censuses c)

let view_features ?rates (v : Cases.View.t) =
  [ CM.features ?rates core (Census_test.view_census v) ]

let samples ?rates role =
  List.concat_map
    (fun (c : Cases.t) ->
      if c.Cases.role <> role then []
      else
        match cycles c.Cases.name with
        | None -> []
        | Some ys -> List.combine (features ?rates c) ys)
    Cases.all
  @ List.concat_map
      (fun (v : Cases.View.t) ->
        if v.Cases.View.role <> role then []
        else
          match cycles v.Cases.View.name with
          | None -> []
          | Some ys -> List.combine (view_features ?rates v) ys)
      Cases.View.all

(* What the memory instructions cost on the VME core, read from waveforms
   with coralview (`commits --profile`, plan of commits, stalls, memory and
   tiles): lw/flw 4 cycles from the TCM, 6 from the testbench RAM (7 before the
   release that put the LSU on TileLink-UL); sw/fsw/sh 3 and 8; vle32.v 3 to 5 and 6 to 8; vse32.v 4 and 8;
   vlse32.v 6 and 8 a register group (a depthwise convolution's weights and a
   transpose's rows alike); a scratch cell (a local) is a word in the
   DTCM's stack, read or written like lw/sw. In the cases each memory
   class rises with the others, so on their own they are not told apart; these
   rows pull each toward what the hardware does. *)
let priors =
  [
    ("class.load_dtcm", 4.);
    ("class.load_ram", 6.);
    ("class.local", 4.);
    ("class.store_dtcm", 3.);
    ("class.store_ram", 8.);
    ("class.vec_load_dtcm", 4.);
    ("class.vec_load_ram", 7.);
    ("class.vec_load_strided_dtcm", 6.);
    ("class.vec_load_strided_ram", 8.);
    ("class.vec_store_dtcm", 4.);
    ("class.vec_store_strided_dtcm", 7.);
    ("class.vec_store_ram", 8.);
  ]

(* The overlap feature is made from rates, so the fit is a fixed point: fit
   without it, make it from those rates, fit again, until the rates stop
   moving. *)
let rates =
  let fit ?rates () =
    Coral_estimate.Coral_fit.fit ~priors ~weight:2.
      (samples ?rates Cases.Role.Fit)
  in
  let rec go n r =
    let r' = fit ~rates:r () in
    let moved =
      List.exists
        (fun (k, v) ->
          Float.abs (v -. Option.value (List.assoc_opt k r) ~default:0.)
          > 1e-6 *. Float.max 1. v)
        r'
    in
    if (not moved) || n = 0 then r' else go (n - 1) r'
  in
  go 30 (fit ())

(* The error in percent, rounded to the printed tenth. An exact fit leaves a
   residual of either sign, and "%+.1f" prints it as "-0.0" on one platform and
   "+0.0" on another; adding 0. turns a rounded -0. into +0. *)
let percent ~predicted ~measured =
  (Float.round (1000. *. (predicted -. measured) /. measured) /. 10.) +. 0.

let report (c : Cases.t) =
  match cycles c.Cases.name with
  | None -> Fmt.pr "%s: not measured@." c.Cases.name
  | Some ys ->
      let committed = Coral_estimate.Coral_rates.vme in
      let fs = features ~rates:committed c in
      let ps = List.map (CM.Rates.predict committed) fs in
      let m = List.fold_left ( +. ) 0. ys and p = List.fold_left ( +. ) 0. ps in
      Fmt.pr "%-34s measured %10.0f predicted %10.0f %+6.1f%%@." c.Cases.name m
        p
        (percent ~predicted:p ~measured:m)

let report_view (v : Cases.View.t) =
  match cycles v.Cases.View.name with
  | None -> Fmt.pr "%s: not measured@." v.Cases.View.name
  | Some ys ->
      let committed = Coral_estimate.Coral_rates.vme in
      let ps =
        List.map (CM.Rates.predict committed) (view_features ~rates:committed v)
      in
      let m = List.fold_left ( +. ) 0. ys and p = List.fold_left ( +. ) 0. ps in
      Fmt.pr "%-34s measured %10.0f predicted %10.0f %+6.1f%%@."
        v.Cases.View.name m p
        (percent ~predicted:p ~measured:m)

let%expect_test "rates" =
  List.iter (fun (k, v) -> Fmt.pr "%-28s %10.3f@." k v) rates;
  [%expect
    {|
    attend.dwork.ram                  0.363
    attend.kblocks.ram              977.821
    attend.out.ram                   70.042
    attend.qblocks.dtcm           11180.724
    attend.qblocks.ram             4676.670
    attend.scores                    57.327
    class.bf16_round                  9.498
    class.check_index                22.355
    class.f32_cos                   270.306
    class.f32_div                    11.464
    class.f32_exp                   143.671
    class.f32_log                   410.759
    class.f32_sin                   265.983
    class.f32_sqrt                   17.319
    class.int_div                    15.471
    class.int_op                      2.418
    class.load_dtcm                   4.059
    class.load_ram                    5.726
    class.local                       4.000
    class.scalar_iteration            2.526
    class.store_dtcm                  3.086
    class.store_ram                   7.376
    class.vec_cos                   270.345
    class.vec_exp                   112.873
    class.vec_f32_div                 7.061
    class.vec_load_dtcm               3.537
    class.vec_load_ram                6.217
    class.vec_load_strided_dtcm       5.909
    class.vec_load_strided_ram        8.216
    class.vec_log                   398.095
    class.vec_other                  10.333
    class.vec_sin                   275.845
    class.vec_sqrt                   11.290
    class.vec_store_dtcm              3.811
    class.vec_store_ram               7.438
    class.vec_store_strided_dtcm      6.993
    class.vec_sum_step                1.191
    overlap                           0.561
    zvt.bf16.cols_k.ram               1.371
    zvt.bf16.packed.call           3137.007
    zvt.bf16.packed.rows_k.dtcm       0.489
    zvt.bf16.packed.rows_k.ram        0.551
    zvt.bf16.packed.tiles.ram       162.429
    zvt.bf16.rows_k.dtcm              1.029
    zvt.bf16.rows_k.ram               1.177
    zvt.bf16.tiles.ram              160.499
    zvt.f32.cols_k.dtcm               1.447
    zvt.f32.cols_k.ram                1.551
    zvt.f32.rows_k.dtcm               0.829
    zvt.f32.rows_k.ram                0.980
    zvt.f32.tiles.dtcm              124.441
    zvt.f32.tiles.ram               203.788
    zvt.f32.view.cols_k.dtcm          3.033
    zvt.f32.view.rows_k.dtcm          0.235
    zvt.f32.view.tiles.dtcm         102.886 |}]

let%expect_test "committed predictions on fit and check sets" =
  List.iter report Cases.all;
  List.iter report_view Cases.View.all;
  [%expect
    {|
    cos 16x16                          measured      17799 predicted      17772   -0.1%
    cos 16x16, scalar                  measured      71730 predicted      71675   -0.1%
    cos 32x32                          measured      70983 predicted      71089   +0.1%
    cos 32x32, scalar                  measured     286475 predicted     286700   +0.1%
    exp 16x16                          measured       7511 predicted       7693   +2.4%
    exp 16x16, scalar                  measured      39318 predicted      39256   -0.2%
    exp 32x32                          measured      29831 predicted      30770   +3.1%
    exp 32x32, scalar                  measured     156774 predicted     157024   +0.2%
    log 16x16                          measured      25975 predicted      25948   -0.1%
    log 16x16, scalar                  measured     107686 predicted     107631   -0.1%
    log 32x32                          measured     103687 predicted     103793   +0.1%
    log 32x32, scalar                  measured     430297 predicted     430522   +0.1%
    sin 16x16                          measured      18151 predicted      18124   -0.1%
    sin 16x16, scalar                  measured      70624 predicted      70568   -0.1%
    sin 32x32                          measured      72391 predicted      72497   +0.1%
    sin 32x32, scalar                  measured     282044 predicted     282272   +0.1%
    sqrt 16x16                         measured       1219 predicted       1193   -2.1%
    sqrt 16x16, scalar                 measured       6970 predicted       6910   -0.9%
    sqrt 32x32                         measured       4675 predicted       4771   +2.1%
    sqrt 32x32, scalar                 measured      27404 predicted      27640   +0.9%
    add 16x64                          measured       2628 predicted       2865   +9.0%
    add 16x64, scalar                  measured      14553 predicted      14061   -3.4%
    add 32x128                         measured      16452 predicted      17917   +8.9%
    add 32x128, scalar                 measured      74025 predicted      80642   +8.9%
    div 16x64                          measured       4968 predicted       4595   -7.5%
    div 16x64, scalar                  measured      26724 predicted      25800   -3.5%
    div 32x128                         measured      20694 predicted      20782   +0.4%
    div 32x128, scalar                 measured     122721 predicted     127599   +4.0%
    mul 16x64                          measured       2628 predicted       2865   +9.0%
    mul 16x64, scalar                  measured      14553 predicted      14061   -3.4%
    mul 32x128                         measured      16452 predicted      17917   +8.9%
    mul 32x128, scalar                 measured      74025 predicted      80642   +8.9%
    x*2 16x64                          measured       1862 predicted       2000   +7.4%
    x*2 16x64, scalar                  measured      11462 predicted       9904  -13.6%
    x*2 32x128                         measured      11334 predicted      11591   +2.3%
    x*2 32x128, scalar                 measured      53510 predicted      57188   +6.9%
    x*x+x 16x64                        measured       4489 predicted       4824   +7.5%
    x*x+x 16x64, scalar                measured      26031 predicted      23965   -7.9%
    x*x+x 32x128                       measured      27785 predicted      29467   +6.1%
    x*x+x 32x128, scalar               measured     127567 predicted     137830   +8.0%
    x+y+z 16x64                        measured       5256 predicted       5729   +9.0%
    x+y+z 16x64, scalar                measured      29106 predicted      28121   -3.4%
    x+y+z 32x128                       measured      32904 predicted      35834   +8.9%
    x+y+z 32x128, scalar               measured     148050 predicted     161284   +8.9%
    add 16x64, in RAM                  measured       4676 predicted       5165  +10.5%
    add 32x128, in RAM                 measured      18500 predicted      20662  +11.7%
    div 16x64, in RAM                  measured       5735 predicted       5882   +2.6%
    div 32x128, in RAM                 measured      22741 predicted      23526   +3.5%
    exp 32x32, in RAM                  measured      30981 predicted      30424   -1.8%
    add 16x64, scalar, in RAM          measured      20665 predicted      21868   +5.8%
    softmax over C 16x16               measured      22482 predicted      22178   -1.4%
    softmax over C 32x32               measured      88280 predicted      84359   -4.4%
    sum over C 16x64                   measured       1635 predicted       1887  +15.4%
    sum over C 32x128                  measured       6266 predicted       7368  +17.6%
    sum over W 16x64                   measured       1193 predicted       1313  +10.1%
    transpose 32x32                    measured       2793 predicted       2566   -8.1%
    transpose 64x64                    measured      14729 predicted      13978   -5.1%
    transpose 32x32, in RAM            measured       4329 predicted       4085   -5.6%
    head split 16x64, 2 heads          measured      75501 predicted      76962   +1.9%
    head split 32x128, 4 heads         measured     329197 predicted     328956   -0.1%
    head split 49x64, 2 heads          measured     257726 predicted     251977   -2.2%
    linear 9x32 k64                    measured       4760 predicted       4759   +0.0%
    linear 16x64 k64                   measured      13759 predicted      13753   +0.0%
    linear 64x64 k64                   measured      56644 predicted      56590   -0.1%
    linear 16x128 k32                  measured      18139 predicted      18141   +0.0%
    linear 32x32 k128                  measured      22990 predicted      22998   +0.0%
    linear 48x80 k32                   measured      33912 predicted      33921   +0.0%
    linear bf16 9x32 k64               measured       4113 predicted       4291   +4.3%
    linear bf16 16x64 k64              measured      10249 predicted       9400   -8.3%
    linear bf16 64x64 k64              measured      27570 predicted      28066   +1.8%
    linear bf16 32x128 k32             measured      23333 predicted      24068   +3.2%
    linear bf16 48x48 k48              measured      16015 predicted      15995   -0.1%
    sdpa bf16 32x32 d32                measured      87679 predicted      81063   -7.5%
    sdpa bf16 64x64 d64                measured     373849 predicted     374429   +0.2%
    sdpa bf16 16x48 d32                measured      66192 predicted      69881   +5.6%
    sdpa bf16 16x16 d32 bk16           measured      25118 predicted      25857   +2.9%
    sdpa bf16 32x64 d64 bk16           measured     202789 predicted     204131   +0.7%
    sdpa bf16 64x32 d32                measured     175341 predicted     171095   -2.4%
    linear 9x32 k64, in RAM            measured       5760 predicted       5757   +0.0%
    linear 32x32 k64, in RAM           measured      14798 predicted      14793   +0.0%
    linear bf16 16x256 k64             measured      52499 predicted      52494   +0.0%
    linear bf16 32x128 k128            measured      95525 predicted      95513   +0.0%
    linear bf16 49x512 k64             measured     391020 predicted     390990   +0.0%
    linear bf16 16x256 k64, in RAM     measured      58643 predicted      58649   +0.0%
    linear bf16 16x64 k64, in RAM      measured      10441 predicted       9654   -7.5%
    linear bf16 64x64 k64, in RAM      measured      27698 predicted      29082   +5.0%
    sdpa bf16 32x32 d32, in RAM        measured      88127 predicted      86393   -2.0%
    sdpa bf16 16x16 d32 bk16, in RAM   measured      25278 predicted      25548   +1.1%
    sdpa bf16 64x64 d64, in RAM        measured     373849 predicted     374429   +0.2%
    sdpa bf16 9x29 d64 masked          measured      44625 predicted      45016   +0.9%
    layer, bare 16x32                  measured     109642 predicted     113133   +3.2%
    layer, bare 32x64                  measured     533645 predicted     512955   -3.9%
    depthwise 3x3 8x8x32, in RAM       measured      82740 predicted      71517  -13.6%
    depthwise 3x3 8x8x32, staged       measured      78002 predicted      65858  -15.6%
    depthwise 7x7 8x8x32, in RAM       measured     280141 predicted     260856   -6.9%
    depthwise 7x7 8x8x32, staged       measured     266618 predicted     242936   -8.9%
    depthwise 3x3 8x8x32, in DTCM      measured      67652 predicted      54846  -18.9%
    depthwise 7x7 8x8x32, in DTCM      measured     228621 predicted     201802  -11.7%
    avg pool 3x3 10x10x32, in DTCM     measured      49039 predicted      47528   -3.1%
    avg pool 3x3 10x10x32, in RAM      measured      55891 predicted      60147   +7.6%
    avg pool 7x7 8x8x32, in DTCM       measured      93104 predicted      90228   -3.1%
    avg pool 7x7 8x8x32, in RAM        measured     106996 predicted     123245  +15.2%
    exp 64x64                          measured     123207 predicted     122522   -0.6%
    softmax over C 64x64               measured     350040 predicted     328173   -6.2%
    softmax over W 16x16               measured      54663 predicted      50167   -8.2%
    layer norm over C 16x64            measured      19796 predicted      30417  +53.7%
    rms norm over C 16x64              measured      10715 predicted      15966  +49.0%
    linear 32x96 k48                   measured      32144 predicted      32356   +0.7%
    sdpa bf16 41x61 d32                measured     241297 predicted     216368  -10.3%
    layer, bare                        measured     229883 predicted     222084   -3.4%
    layer, all flags                   measured     260924 predicted     248021   -4.9%
    layer, pre layer norm, rope        measured     351846 predicted     321918   -8.5%
    layer, post rms                    measured     300800 predicted     282267   -6.2%
    layer decomposed, bare             measured    1175220 predicted     866264  -26.3%
    depthwise 3x3 14x14x32, in RAM     measured     268824 predicted     234234  -12.9%
    depthwise 3x3 14x14x32, staged     measured     246185 predicted     206258  -16.2%
    depthwise 7x7 10x10x32, in RAM     measured     476932 predicted     451574   -5.3%
    depthwise 7x7 10x10x32, staged     measured     440270 predicted     407321   -7.5%
    depthwise 3x3 28x28x48, in RAM     measured    1707591 predicted    1461959  -14.4%
    depthwise 3x3 28x28x48, staged     measured    1546442 predicted    1268809  -18.0%
    view pointwise 3 stages, 16 rows, block 2, looped measured       3983 predicted       3917   -1.7%
    view pointwise 3 stages, 12 rows, block 1, looped measured       3668 predicted       3943   +7.5%
    view pointwise 3 stages, 32 rows, block 1, looped measured      11478 predicted      10786   -6.0%
    view pointwise 2 stages, 32 rows, block 4, looped measured      10326 predicted      11180   +8.3%
    view pointwise 2 stages, 16 rows, block 2, looped measured       8542 predicted       7834   -8.3%
    view pointwise 1 stage, 24 rows, block 2, looped measured       6532 predicted       6568   +0.6%
    view window 1 stage, 3x3, 16 rows, block 2, looped measured      15971 predicted      14663   -8.2%
    view window 1 stage, 3x3, 24 rows, block 1, looped measured      19491 predicted      20455   +4.9%
    view window 1 stage, 3x3, 20 rows, block 4, looped measured      30871 predicted      27016  -12.5%
    view window 1 stage, 3x3, 16 rows, block 2, wide measured      16545 predicted      18134   +9.6%
    view chain pointwise then 3x3, 16 rows, block 2, proven measured      14380 predicted      13671   -4.9%
    view chain pointwise then 3x3, 32 rows, block 4, proven measured      30412 predicted      28900   -5.0%
    view chain 3x3 then pointwise, 16 rows, block 2 measured      15557 predicted      14211   -8.7%
    view pointwise 3 stages, 20 rows, block 2, wide measured       8147 predicted       7642   -6.2%
    view window 1 stage, 3x3, 18 rows, block 2, wide measured      27741 predicted      26573   -4.2% |}]

(* The committed rates are this fit: a change of the calibration data shows
   here first. *)
let%test_unit "the committed rates are the fit" =
  let committed = Coral_estimate.Coral_rates.vme in
  let names =
    List.sort_uniq compare (List.map fst committed @ List.map fst rates)
  in
  let get l k = Option.value (List.assoc_opt k l) ~default:0. in
  let off =
    List.filter
      (fun k ->
        let a = get committed k and b = get rates k in
        Float.abs (a -. b) > 1e-3 *. Float.max 1. (Float.abs b))
      names
  in
  if off <> [] then
    Fmt.failwith "committed rates differ from the fit: %a"
      Fmt.(list ~sep:(any "; ") string)
      (List.map
         (fun k ->
           Fmt.str "%s: committed %.3f, fit %.3f" k (get committed k)
             (get rates k))
         off)

(* Shapes no calibration case has, predicted from the committed rates: the
   first record of the case in another suite's golden (the VME core's run). *)
let%expect_test "predicted where measured elsewhere" =
  List.iter
    (fun ((c : Cases.t), path) ->
      match List.assoc_opt c.Cases.name (measured_in path) with
      | None -> Fmt.pr "%s: not in %s@." c.Cases.name path
      | Some runs ->
          let m = List.fold_left (fun a (y, _) -> a +. y) 0. runs in
          let p =
            List.fold_left ( +. ) 0.
              (List.map
                 (CM.Rates.predict Coral_estimate.Coral_rates.vme)
                 (features ~rates:Coral_estimate.Coral_rates.vme c))
          in
          Fmt.pr "%s: measured %.0f predicted %.0f %+.1f%%@." c.Cases.name m p
            (percent ~predicted:p ~measured:m))
    Cases.elsewhere;
  [%expect
    {| fastvit 49 x 512, 16 x 32: measured 40109063 predicted 18914781 -52.8% |}]
