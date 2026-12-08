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
    attend.dwork.ram                  0.367
    attend.kblocks.ram              876.365
    attend.out.ram                   70.548
    attend.qblocks.dtcm           11225.695
    attend.qblocks.ram             4750.753
    attend.scores                    57.216
    class.bf16_round                  8.504
    class.check_index                21.681
    class.f32_cos                   271.475
    class.f32_div                    11.610
    class.f32_exp                   144.812
    class.f32_log                   411.929
    class.f32_sin                   267.153
    class.f32_sqrt                   18.489
    class.int_div                    10.768
    class.int_op                      4.585
    class.load_dtcm                   4.109
    class.load_ram                    5.673
    class.local                       4.000
    class.scalar_iteration            5.408
    class.store_dtcm                  3.107
    class.store_ram                   7.232
    class.vec_cos                   270.813
    class.vec_exp                   112.448
    class.vec_f32_div                 6.928
    class.vec_load_dtcm               3.529
    class.vec_load_ram                6.157
    class.vec_load_strided_dtcm       5.900
    class.vec_load_strided_ram        8.203
    class.vec_log                   398.563
    class.vec_other                  11.452
    class.vec_sin                   276.313
    class.vec_sqrt                   11.519
    class.vec_store_dtcm              3.831
    class.vec_store_ram               7.528
    class.vec_store_strided_dtcm      6.994
    class.vec_sum_step                2.041
    overlap                           0.509
    zvt.bf16.cols_k.ram               1.347
    zvt.bf16.packed.call           3129.975
    zvt.bf16.packed.cols_k.dtcm       0.014
    zvt.bf16.packed.rows_k.dtcm       0.531
    zvt.bf16.packed.rows_k.ram        0.592
    zvt.bf16.packed.tiles.ram       141.724
    zvt.bf16.rows_k.dtcm              1.056
    zvt.bf16.rows_k.ram               1.198
    zvt.bf16.tiles.ram              153.887
    zvt.f32.cols_k.dtcm               1.453
    zvt.f32.cols_k.ram                1.562
    zvt.f32.rows_k.dtcm               0.858
    zvt.f32.rows_k.ram                1.039
    zvt.f32.tiles.dtcm              135.757
    zvt.f32.tiles.ram               192.502
    zvt.f32.view.cols_k.dtcm          3.036
    zvt.f32.view.rows_k.dtcm          0.213
    zvt.f32.view.tiles.dtcm         105.377 |}]

let%expect_test "committed predictions on fit and check sets" =
  List.iter report Cases.all;
  List.iter report_view Cases.View.all;
  [%expect
    {|
    cos 16x16                          measured      17829 predicted      17806   -0.1%
    cos 16x16, scalar                  measured      72794 predicted      72729   -0.1%
    cos 32x32                          measured      71109 predicted      71226   +0.2%
    cos 32x32, scalar                  measured     290659 predicted     290916   +0.1%
    exp 16x16                          measured       7541 predicted       7668   +1.7%
    exp 16x16, scalar                  measured      40374 predicted      40303   -0.2%
    exp 32x32                          measured      29957 predicted      30671   +2.4%
    exp 32x32, scalar                  measured     160934 predicted     161213   +0.2%
    log 16x16                          measured      26005 predicted      25982   -0.1%
    log 16x16, scalar                  measured     108751 predicted     108686   -0.1%
    log 32x32                          measured     103813 predicted     103930   +0.1%
    log 32x32, scalar                  measured     434482 predicted     434742   +0.1%
    sin 16x16                          measured      18181 predicted      18158   -0.1%
    sin 16x16, scalar                  measured      71689 predicted      71623   -0.1%
    sin 32x32                          measured      72517 predicted      72634   +0.2%
    sin 32x32, scalar                  measured     286229 predicted     286492   +0.1%
    sqrt 16x16                         measured       1234 predicted       1208   -2.1%
    sqrt 16x16, scalar                 measured       8035 predicted       7965   -0.9%
    sqrt 32x32                         measured       4738 predicted       4833   +2.0%
    sqrt 32x32, scalar                 measured      31589 predicted      31860   +0.9%
    add 16x64                          measured       2628 predicted       2934  +11.7%
    add 16x64, scalar                  measured      18690 predicted      17136   -8.3%
    add 32x128                         measured      16452 predicted      18214  +10.7%
    add 32x128, scalar                 measured      82402 predicted      91841  +11.5%
    div 16x64                          measured       4972 predicted       4561   -8.3%
    div 16x64, scalar                  measured      30861 predicted      29023   -6.0%
    div 32x128                         measured      20694 predicted      21110   +2.0%
    div 32x128, scalar                 measured     131098 predicted     139391   +6.3%
    mul 16x64                          measured       2628 predicted       2934  +11.7%
    mul 16x64, scalar                  measured      18690 predicted      17136   -8.3%
    mul 32x128                         measured      16452 predicted      18214  +10.7%
    mul 32x128, scalar                 measured      82402 predicted      91841  +11.5%
    x*2 16x64                          measured       1926 predicted       2077   +7.8%
    x*2 16x64, scalar                  measured      15592 predicted      12928  -17.1%
    x*2 32x128                         measured      11463 predicted      11955   +4.3%
    x*2 32x128, scalar                 measured      61833 predicted      68604  +11.0%
    x*x+x 16x64                        measured       4520 predicted       4965   +9.8%
    x*x+x 16x64, scalar                measured      34274 predicted      30064  -12.3%
    x*x+x 32x128                       measured      27785 predicted      30123   +8.4%
    x*x+x 32x128, scalar               measured     144227 predicted     160444  +11.2%
    x+y+z 16x64                        measured       5256 predicted       5869  +11.7%
    x+y+z 16x64, scalar                measured      37380 predicted      34271   -8.3%
    x+y+z 32x128                       measured      32904 predicted      36428  +10.7%
    x+y+z 32x128, scalar               measured     164804 predicted     183681  +11.5%
    add 16x64, in RAM                  measured       4676 predicted       5226  +11.8%
    add 32x128, in RAM                 measured      18500 predicted      20905  +13.0%
    div 16x64, in RAM                  measured       5735 predicted       5950   +3.8%
    div 32x128, in RAM                 measured      22741 predicted      23801   +4.7%
    exp 32x32, in RAM                  measured      30981 predicted      30507   -1.5%
    add 16x64, scalar, in RAM          measured      22802 predicted      24562   +7.7%
    softmax over C 16x16               measured      23624 predicted      23567   -0.2%
    softmax over C 32x32               measured      92694 predicted      89232   -3.7%
    sum over C 16x64                   measured       1828 predicted       2107  +15.2%
    sum over C 32x128                  measured       7040 predicted       8233  +17.0%
    sum over W 16x64                   measured       1516 predicted       1533   +1.1%
    transpose 32x32                    measured       3172 predicted       2638  -16.8%
    transpose 64x64                    measured      15492 predicted      14337   -7.5%
    transpose 32x32, in RAM            measured       4708 predicted       4174  -11.3%
    head split 16x64, 2 heads          measured      80119 predicted      81357   +1.5%
    head split 32x128, 4 heads         measured     347645 predicted     345772   -0.5%
    head split 49x64, 2 heads          measured     271936 predicted     264960   -2.6%
    linear 9x32 k64                    measured       4853 predicted       4855   +0.0%
    linear 16x64 k64                   measured      13922 predicted      13936   +0.1%
    linear 64x64 k64                   measured      57284 predicted      57392   +0.2%
    linear 16x128 k32                  measured      18302 predicted      18356   +0.3%
    linear 32x32 k128                  measured      23373 predicted      23352   -0.1%
    linear 48x80 k32                   measured      34392 predicted      34267   -0.4%
    linear bf16 9x32 k64               measured       4205 predicted       4387   +4.3%
    linear bf16 16x64 k64              measured      10411 predicted       9625   -7.5%
    linear bf16 64x64 k64              measured      28211 predicted      28744   +1.9%
    linear bf16 32x128 k32             measured      23655 predicted      24508   +3.6%
    linear bf16 48x48 k48              measured      16503 predicted      16321   -1.1%
    sdpa bf16 32x32 d32                measured      87679 predicted      81041   -7.6%
    sdpa bf16 64x64 d64                measured     373849 predicted     374638   +0.2%
    sdpa bf16 16x48 d32                measured      66192 predicted      69815   +5.5%
    sdpa bf16 16x16 d32 bk16           measured      25118 predicted      25873   +3.0%
    sdpa bf16 32x64 d64 bk16           measured     202789 predicted     203774   +0.5%
    sdpa bf16 64x32 d32                measured     175341 predicted     171111   -2.4%
    linear 9x32 k64, in RAM            measured       5853 predicted       5855   +0.0%
    linear 32x32 k64, in RAM           measured      15119 predicted      15124   +0.0%
    linear bf16 16x256 k64             measured      52692 predicted      52693   +0.0%
    linear bf16 32x128 k128            measured      95847 predicted      95850   +0.0%
    linear bf16 49x512 k64             measured     391688 predicted     391696   +0.0%
    linear bf16 16x256 k64, in RAM     measured      58806 predicted      58806   +0.0%
    linear bf16 16x64 k64, in RAM      measured      10603 predicted       9822   -7.4%
    linear bf16 64x64 k64, in RAM      measured      28339 predicted      29759   +5.0%
    sdpa bf16 32x32 d32, in RAM        measured      88127 predicted      86384   -2.0%
    sdpa bf16 16x16 d32 bk16, in RAM   measured      25278 predicted      25538   +1.0%
    sdpa bf16 64x64 d64, in RAM        measured     373849 predicted     374638   +0.2%
    sdpa bf16 9x29 d64 masked          measured      44625 predicted      45035   +0.9%
    layer, bare 16x32                  measured     117527 predicted     120740   +2.7%
    layer, bare 32x64                  measured     560746 predicted     542512   -3.3%
    depthwise 3x3 8x8x32, in RAM       measured      91357 predicted      80186  -12.2%
    depthwise 3x3 8x8x32, staged       measured      88262 predicted      75355  -14.6%
    depthwise 7x7 8x8x32, in RAM       measured     295564 predicted     288075   -2.5%
    depthwise 7x7 8x8x32, staged       measured     290727 predicted     274655   -5.5%
    depthwise 3x3 8x8x32, in DTCM      measured      76093 predicted      66572  -12.5%
    depthwise 7x7 8x8x32, in DTCM      measured     244044 predicted     241318   -1.1%
    avg pool 3x3 10x10x32, in DTCM     measured      62870 predicted      58320   -7.2%
    avg pool 3x3 10x10x32, in RAM      measured      67462 predicted      68287   +1.2%
    avg pool 7x7 8x8x32, in DTCM       measured     116715 predicted     113363   -2.9%
    avg pool 7x7 8x8x32, in RAM        measured     124523 predicted     139868  +12.3%
    exp 64x64                          measured     123717 predicted     122545   -0.9%
    softmax over C 64x64               measured     367577 predicted     346716   -5.7%
    softmax over W 16x16               measured      56666 predicted      52196   -7.9%
    layer norm over C 16x64            measured      20647 predicted      34550  +67.3%
    rms norm over C 16x64              measured      11353 predicted      17808  +56.9%
    linear 32x96 k48                   measured      32529 predicted      32779   +0.8%
    sdpa bf16 41x61 d32                measured     241297 predicted     216217  -10.4%
    layer, bare                        measured     243448 predicted     237253   -2.5%
    layer, all flags                   measured     279547 predicted     263276   -5.8%
    layer, pre layer norm, rope        measured     387514 predicted     354498   -8.5%
    layer, post rms                    measured     321446 predicted     307715   -4.3%
    layer decomposed, bare             measured    1350571 predicted     983359  -27.2%
    depthwise 3x3 14x14x32, in RAM     measured     296191 predicted     262215  -11.5%
    depthwise 3x3 14x14x32, staged     measured     272308 predicted     235217  -13.6%
    depthwise 7x7 10x10x32, in RAM     measured     505741 predicted     498277   -1.5%
    depthwise 7x7 10x10x32, staged     measured     477706 predicted     458547   -4.0%
    depthwise 3x3 28x28x48, in RAM     measured    1853465 predicted    1630062  -12.1%
    depthwise 3x3 28x28x48, staged     measured    1696330 predicted    1438687  -15.2%
    view pointwise 3 stages, 16 rows, block 2, looped measured       3931 predicted       3946   +0.4%
    view pointwise 3 stages, 12 rows, block 1, looped measured       3731 predicted       3975   +6.5%
    view pointwise 3 stages, 32 rows, block 1, looped measured      11691 predicted      10845   -7.2%
    view pointwise 2 stages, 32 rows, block 4, looped measured      10313 predicted      11156   +8.2%
    view pointwise 2 stages, 16 rows, block 2, looped measured       8529 predicted       7829   -8.2%
    view pointwise 1 stage, 24 rows, block 2, looped measured       6529 predicted       6561   +0.5%
    view window 1 stage, 3x3, 16 rows, block 2, looped measured      15903 predicted      14618   -8.1%
    view window 1 stage, 3x3, 24 rows, block 1, looped measured      19391 predicted      20398   +5.2%
    view window 1 stage, 3x3, 20 rows, block 4, looped measured      30823 predicted      26940  -12.6%
    view window 1 stage, 3x3, 16 rows, block 2, wide measured      16477 predicted      18054   +9.6%
    view chain pointwise then 3x3, 16 rows, block 2, proven measured      14417 predicted      14282   -0.9%
    view chain pointwise then 3x3, 32 rows, block 4, proven measured      30413 predicted      30132   -0.9%
    view chain 3x3 then pointwise, 16 rows, block 2 measured      15435 predicted      14226   -7.8%
    view pointwise 3 stages, 20 rows, block 2, wide measured       8087 predicted       7646   -5.5%
    view window 1 stage, 3x3, 18 rows, block 2, wide measured      27665 predicted      26432   -4.5% |}]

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
    {| fastvit 49 x 512, 16 x 32: measured 40109063 predicted 19207795 -52.1% |}]
