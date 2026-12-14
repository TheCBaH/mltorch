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
    attend.dwork.dtcm                 0.027
    attend.dwork.ram                  0.081
    attend.kblocks.ram             2111.301
    attend.out.ram                   20.676
    attend.qblocks.dtcm            5042.291
    attend.scores                    17.648
    attend.stage_kv.dtcm              0.218
    attend.stage_kv.ram               0.650
    attend.stage_q.dtcm               3.217
    attend.stage_q.ram                5.907
    class.bf16_round                  9.834
    class.check_index                22.355
    class.f32_cos                   270.326
    class.f32_div                    11.480
    class.f32_exp                   143.690
    class.f32_log                   410.778
    class.f32_sin                   266.002
    class.f32_sqrt                   17.338
    class.int_div                    17.250
    class.int_op                      1.667
    class.load_dtcm                   4.063
    class.load_ram                    5.722
    class.local                       4.000
    class.scalar_iteration            2.503
    class.store_dtcm                  3.086
    class.store_ram                   7.383
    class.vec_cos                   270.277
    class.vec_exp                   111.766
    class.vec_f32_div                 7.181
    class.vec_load_dtcm               3.607
    class.vec_load_ram                6.191
    class.vec_load_strided_dtcm       5.866
    class.vec_load_strided_ram        8.111
    class.vec_log                   398.027
    class.vec_other                  11.619
    class.vec_sin                   275.777
    class.vec_sqrt                   11.222
    class.vec_store_dtcm              3.808
    class.vec_store_ram               7.461
    class.vec_store_strided_dtcm      6.997
    class.vec_sum_step                0.672
    class.vec_sum_term                5.455
    overlap                           0.515
    zvt.bf16.cols_k.ram               1.357
    zvt.bf16.packed.call           3136.138
    zvt.bf16.packed.rows_k.dtcm       0.487
    zvt.bf16.packed.rows_k.ram        0.550
    zvt.bf16.packed.tiles.ram       169.130
    zvt.bf16.rows_k.dtcm              1.040
    zvt.bf16.rows_k.ram               1.187
    zvt.bf16.tiles.ram              169.693
    zvt.f32.cols_k.dtcm               1.437
    zvt.f32.cols_k.ram                1.542
    zvt.f32.rows_k.dtcm               0.839
    zvt.f32.rows_k.ram                0.989
    zvt.f32.tiles.dtcm              127.568
    zvt.f32.tiles.ram               209.053
    zvt.f32.view.cols_k.dtcm          3.033
    zvt.f32.view.rows_k.dtcm          0.235
    zvt.f32.view.tiles.dtcm         102.886 |}]

let%expect_test "committed predictions on fit and check sets" =
  List.iter report Cases.all;
  List.iter report_view Cases.View.all;
  [%expect
    {|
    cos 16x16                          measured      17799 predicted      17777   -0.1%
    cos 16x16, scalar                  measured      71730 predicted      71670   -0.1%
    cos 32x32                          measured      70983 predicted      71106   +0.2%
    cos 32x32, scalar                  measured     286475 predicted     286679   +0.1%
    exp 16x16                          measured       7511 predicted       7628   +1.6%
    exp 16x16, scalar                  measured      39318 predicted      39251   -0.2%
    exp 32x32                          measured      29831 predicted      30510   +2.3%
    exp 32x32, scalar                  measured     156774 predicted     157004   +0.1%
    log 16x16                          measured      25975 predicted      25953   -0.1%
    log 16x16, scalar                  measured     107686 predicted     107625   -0.1%
    log 32x32                          measured     103687 predicted     103810   +0.1%
    log 32x32, scalar                  measured     430297 predicted     430502   +0.0%
    sin 16x16                          measured      18151 predicted      18129   -0.1%
    sin 16x16, scalar                  measured      70624 predicted      70563   -0.1%
    sin 32x32                          measured      72391 predicted      72514   +0.2%
    sin 32x32, scalar                  measured     282044 predicted     282251   +0.1%
    sqrt 16x16                         measured       1219 predicted       1193   -2.2%
    sqrt 16x16, scalar                 measured       6970 predicted       6909   -0.9%
    sqrt 32x32                         measured       4675 predicted       4771   +2.1%
    sqrt 32x32, scalar                 measured      27404 predicted      27638   +0.9%
    add 16x64                          measured       2628 predicted       2875   +9.4%
    add 16x64, scalar                  measured      14553 predicted      14044   -3.5%
    add 32x128                         measured      16452 predicted      17887   +8.7%
    add 32x128, scalar                 measured      74025 predicted      80593   +8.9%
    div 16x64                          measured       4968 predicted       4660   -6.2%
    div 16x64, scalar                  measured      26724 predicted      25800   -3.5%
    div 32x128                         measured      20694 predicted      21240   +2.6%
    div 32x128, scalar                 measured     122721 predicted     127615   +4.0%
    mul 16x64                          measured       2628 predicted       2875   +9.4%
    mul 16x64, scalar                  measured      14553 predicted      14044   -3.5%
    mul 32x128                         measured      16452 predicted      17887   +8.7%
    mul 32x128, scalar                 measured      74025 predicted      80593   +8.9%
    x*2 16x64                          measured       1862 predicted       1998   +7.3%
    x*2 16x64, scalar                  measured      11462 predicted       9884  -13.8%
    x*2 32x128                         measured      11334 predicted      11593   +2.3%
    x*2 32x128, scalar                 measured      53510 predicted      57139   +6.8%
    x*x+x 16x64                        measured       4489 predicted       4827   +7.5%
    x*x+x 16x64, scalar                measured      26031 predicted      23928   -8.1%
    x*x+x 32x128                       measured      27785 predicted      29434   +5.9%
    x*x+x 32x128, scalar               measured     127567 predicted     137732   +8.0%
    x+y+z 16x64                        measured       5256 predicted       5750   +9.4%
    x+y+z 16x64, scalar                measured      29106 predicted      28088   -3.5%
    x+y+z 32x128                       measured      32904 predicted      35773   +8.7%
    x+y+z 32x128, scalar               measured     148050 predicted     161186   +8.9%
    add 16x64, in RAM                  measured       4676 predicted       5133   +9.8%
    add 32x128, in RAM                 measured      18500 predicted      20533  +11.0%
    div 16x64, in RAM                  measured       5735 predicted       5971   +4.1%
    div 32x128, in RAM                 measured      22741 predicted      23886   +5.0%
    exp 32x32, in RAM                  measured      30981 predicted      30307   -2.2%
    add 16x64, scalar, in RAM          measured      20665 predicted      21851   +5.7%
    softmax over C 16x16               measured      22482 predicted      22603   +0.5%
    softmax over C 32x32               measured      88280 predicted      85565   -3.1%
    sum over C 16x64                   measured       1635 predicted       1748   +6.9%
    sum over C 32x128                  measured       6266 predicted       6797   +8.5%
    sum over W 16x64                   measured       1193 predicted       1203   +0.8%
    transpose 32x32                    measured       2793 predicted       2530   -9.4%
    transpose 64x64                    measured      14729 predicted      13860   -5.9%
    transpose 32x32, in RAM            measured       4329 predicted       4040   -6.7%
    head split 16x64, 2 heads          measured      75501 predicted      76941   +1.9%
    head split 32x128, 4 heads         measured     329197 predicted     328989   -0.1%
    head split 49x64, 2 heads          measured     257726 predicted     251965   -2.2%
    linear 9x32 k64                    measured       4760 predicted       4760   +0.0%
    linear 16x64 k64                   measured      13759 predicted      13753   +0.0%
    linear 64x64 k64                   measured      56644 predicted      56595   -0.1%
    linear 16x128 k32                  measured      18139 predicted      18138   +0.0%
    linear 32x32 k128                  measured      22990 predicted      23001   +0.0%
    linear 48x80 k32                   measured      33912 predicted      33928   +0.0%
    linear bf16 9x32 k64               measured       4113 predicted       4293   +4.4%
    linear bf16 16x64 k64              measured      10249 predicted       9402   -8.3%
    linear bf16 64x64 k64              measured      27570 predicted      28061   +1.8%
    linear bf16 32x128 k32             measured      23333 predicted      24071   +3.2%
    linear bf16 48x48 k48              measured      16015 predicted      16015   +0.0%
    sdpa bf16 32x32 d32                measured      34585 predicted      33228   -3.9%
    sdpa bf16 64x64 d64                measured     161371 predicted     161198   -0.1%
    sdpa bf16 16x48 d32                measured      25978 predicted      26539   +2.2%
    sdpa bf16 16x16 d32 bk16           measured      11468 predicted      11652   +1.6%
    sdpa bf16 32x64 d64 bk16           measured      93351 predicted      93619   +0.3%
    sdpa bf16 64x32 d32                measured      69119 predicted      69103   +0.0%
    linear 9x32 k64, in RAM            measured       5760 predicted       5760   +0.0%
    linear 32x32 k64, in RAM           measured      14798 predicted      14798   +0.0%
    linear bf16 16x256 k64             measured      52499 predicted      52486   +0.0%
    linear bf16 32x128 k128            measured      95525 predicted      95499   +0.0%
    linear bf16 49x512 k64             measured     391020 predicted     390930   +0.0%
    linear bf16 16x256 k64, in RAM     measured      58643 predicted      58635   +0.0%
    linear bf16 16x64 k64, in RAM      measured      10441 predicted       9660   -7.5%
    linear bf16 64x64 k64, in RAM      measured      27698 predicted      29093   +5.0%
    sdpa bf16 32x32 d32, in RAM        measured      35033 predicted      34983   -0.1%
    sdpa bf16 16x16 d32 bk16, in RAM   measured      11628 predicted      11644   +0.1%
    sdpa bf16 64x64 d64, in RAM        measured     161371 predicted     161198   -0.1%
    sdpa bf16 9x29 d64 masked          measured      20510 predicted      20473   -0.2%
    layer, bare 16x32                  measured      95992 predicted      98525   +2.6%
    layer, bare 32x64                  measured     424207 predicted     411936   -2.9%
    depthwise 3x3 8x8x32, in RAM       measured      82740 predicted      76362   -7.7%
    depthwise 3x3 8x8x32, staged       measured      78002 predicted      70928   -9.1%
    depthwise 7x7 8x8x32, in RAM       measured     280141 predicted     283386   +1.2%
    depthwise 7x7 8x8x32, staged       measured     266618 predicted     266357   -0.1%
    depthwise 3x3 8x8x32, in DTCM      measured      67652 predicted      67350   -0.4%
    depthwise 7x7 8x8x32, in DTCM      measured     228621 predicted     254933  +11.5%
    avg pool 3x3 10x10x32, in DTCM     measured      49039 predicted      42909  -12.5%
    avg pool 3x3 10x10x32, in RAM      measured      55891 predicted      56945   +1.9%
    avg pool 7x7 8x8x32, in DTCM       measured      93104 predicted      79807  -14.3%
    avg pool 7x7 8x8x32, in RAM        measured     106996 predicted     116339   +8.7%
    exp 64x64                          measured     123207 predicted     121847   -1.1%
    softmax over C 64x64               measured     350040 predicted     332373   -5.0%
    softmax over W 16x16               measured      54663 predicted      50257   -8.1%
    layer norm over C 16x64            measured      19796 predicted      33194  +67.7%
    rms norm over C 16x64              measured      10715 predicted      17298  +61.4%
    linear 32x96 k48                   measured      32144 predicted      32338   +0.6%
    sdpa bf16 41x61 d32                measured      89192 predicted      81601   -8.5%
    layer, bare                        measured     202549 predicted     192918   -4.8%
    layer, all flags                   measured     233590 predicted     218896   -6.3%
    layer, pre layer norm, rope        measured     324512 predicted     289220  -10.9%
    layer, post rms                    measured     273466 predicted     251556   -8.0%
    layer decomposed, bare             measured    1175220 predicted     859819  -26.8%
    depthwise 3x3 14x14x32, in RAM     measured     268824 predicted     250504   -6.8%
    depthwise 3x3 14x14x32, staged     measured     246185 predicted     223363   -9.3%
    depthwise 7x7 10x10x32, in RAM     measured     476932 predicted     490976   +2.9%
    depthwise 7x7 10x10x32, staged     measured     440270 predicted     448301   +1.8%
    depthwise 3x3 28x28x48, in RAM     measured    1707591 predicted    1567493   -8.2%
    depthwise 3x3 28x28x48, staged     measured    1546442 predicted    1379625  -10.8%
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
    view chain pointwise then 3x3, 16 rows, block 2, proven measured      14380 predicted      13494   -6.2%
    view chain pointwise then 3x3, 32 rows, block 4, proven measured      30412 predicted      28545   -6.1%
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
    {| fastvit 49 x 512, 16 x 32: measured 40109063 predicted 15920319 -60.3% |}]
