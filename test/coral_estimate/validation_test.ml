(* Accuracy limits are assertions, independent of the diagnostic snapshots.
   Gaps have names and reasons: adding a case cannot silently enlarge the
   validated domain, and promoting an expect output cannot relax a limit. *)

module Cases = Coral_estimate_cases
module F = Fit_test
module CM = Coral_estimate.Coral_model

(* Cases the calibration core cannot run (none since the binary32 [exp]
   became the fast form: the three softmax cases over C fit its ITCM). *)
let refused : string list = []

let gaps =
  [
    ("layer norm over C 16x64", "ordered lane fold priced as scalar extracts");
    ("rms norm over C 16x64", "ordered lane fold priced as scalar extracts");
    ( "layer decomposed, bare",
      "data-dependent control flow counted heuristically" );
  ]

(* Initial envelopes for the existing held-out data, in percent. They state
   the current validated domain, not a claim that a 30% model is adequate for
   choosing between two kernels separated by a few percent. Widened once, when
   Machine IR's binary32 [exp] became the fast form and the calibration was
   rerun: [exp 64x64] 2 -> 3 and [softmax over W] 5 -> 6 (the fast form's
   cost, -2.0% and -5.3%); the two layers 12 -> 15 and 3 -> 9 because a
   bfloat16 store's canonical-NaN select costs about 7% of their cycles and
   the census does not price it (-14.3%, -8.4%). Widened again when the
   calibration golden's last case per block got its placement back (the
   block's closing delimiter had hidden it, so "layer, bare 32x64" was fitted
   as all DTCM): [sdpa bf16 41x61 d32] 10 -> 11, from -10.0% to -10.4%.
   And when strided vector loads got waveform priors (8 cycles a register
   group from RAM, 6 from DTCM, where the fit had drifted to 10.1 from RAM):
   [softmax over C 64x64] 2 -> 2.5, from -1.9% to -2.2%, and [softmax over
   W 16x16] 6 -> 6.5, from -5.9% to -6.2%. And when window sums entered the
   fit (a vector ordered sum's accumulate chain, a scalar loop's trips apart
   from a vector loop's): softmax's splats and extracts and its scalar lane
   folds, which only the softmax cases carry, moved (vec_other 13.3 -> 10.0,
   f32_op 1.3 -> 0): [softmax over C 64x64] 2.5 -> 5, from -2.2% to -4.4%,
   and [softmax over W 16x16] 6.5 -> 7, from -6.1% to -6.7%. The held-out
   depthwise convolutions are gated since: a 3 x 3 window is about 10% low
   (its per-pixel bounds), a 7 x 7 one within 5%. The fast exp lost its
   second clamp and truncation (vec_exp 195.6 -> 134.0, f32_exp 176.8 ->
   144.8), and softmax's other operations now carry more of its cost:
   [softmax over W 16x16] 7 -> 8, from -6.7% to -7.9%. RVV forms took
   splatted constants as scalars, so a splat a census counts is often never
   made (vec_exp 134.0 -> 129.6): [softmax over C 64x64] 5 -> 5.5, from -4.4%
   to -5.3%. A compare read only by one select became one sequence, which
   the census still prices as a compare and a select (vec_exp 129.6 ->
   112.3): [softmax over C 64x64] 5.5 -> 6, from -5.3% to -5.6%. A repeated
   vector load became the earlier one's value in the planned program, where
   the census counts it; the Machine IR had already merged the depthwise
   windows' repeats, so their kernels did not change but their predictions
   fell: [depthwise 3x3 14x14x32, in RAM] 11 -> 11.5, from -10.1% to -11.0%,
   and [depthwise 3x3 28x28x48, in RAM] 11 -> 12, from -10.9% to -11.8%.
   When a result carried along a loop's back edge took its parameter's
   register, the 3x3 windows ran 2% faster (28x28x48 in RAM 1,897,007 ->
   1,853,465 cycles), but the refit, its fit set rid of more moves, lowered
   the rates they are priced at by more (the integer rate 5.10 -> 4.59):
   14x14x32 in RAM 11.5 -> 12 (-11.5%), 28x28x48 in RAM 12 -> 12.5 (-12.1%)
   and staged 15 -> 15.5 (-15.2%). Loops whose bounds prove a trip came to
   test at the bottom, one taken branch a trip instead of two; the refit put
   that in a scalar loop trip (5.41 -> 2.53) and the integer rate (4.59 ->
   2.40), more than the held-out windows gained: depthwise 3x3 14x14x32 in
   RAM 12 -> 13 (-12.8%) and staged 14 -> 16.5 (-16.0%), 7x7 in RAM 2 -> 5.5
   (-5.1%) and staged 5 -> 8 (-7.7%), 3x3 28x28x48 in RAM 12.5 -> 14.5
   (-14.3%) and staged 15.5 -> 18 (-17.9%); softmax over C 6 -> 6.5 (-6.4%)
   and over W 8 -> 8.5 (-8.1%). Then a window sum's term operations (its
   multiply, waiting on the load) got their own class apart from the
   accumulate, which the faster reductions had pulled down for both (2.04 ->
   1.19); the term fits at 5.46, the accumulate at 0.67, and the depthwise
   limits tighten: 3x3 14x14x32 in RAM 13 -> 8 (-6.8%) and staged 16.5 -> 10.5
   (-9.3%), 7x7 in RAM 5.5 -> 4 (+2.9%) and staged 8 -> 3 (+1.8%), 3x3
   28x28x48 in RAM 14.5 -> 9.5 (-8.2%) and staged 18 -> 12 (-10.8%). *)
let limits =
  [
    ("exp 64x64", 3.);
    ("softmax over C 64x64", 6.5);
    ("softmax over W 16x16", 8.5);
    ("linear 32x96 k48", 2.);
    ("sdpa bf16 41x61 d32", 11.);
    ("layer, bare", 15.);
    ("layer, all flags", 9.);
    ("layer, pre layer norm, rope", 30.);
    ("layer, post rms", 10.);
    ("depthwise 3x3 14x14x32, in RAM", 8.);
    ("depthwise 3x3 14x14x32, staged", 10.5);
    ("depthwise 7x7 10x10x32, in RAM", 4.);
    ("depthwise 7x7 10x10x32, staged", 3.);
    ("depthwise 3x3 28x28x48, in RAM", 9.5);
    ("depthwise 3x3 28x28x48, staged", 12.);
  ]

let case name = List.find (fun (c : Cases.t) -> c.name = name) Cases.all

let error rates (c : Cases.t) =
  match F.cycles c.name with
  | None -> Fmt.failwith "%s: missing measurement" c.name
  | Some ys ->
      let measured = List.fold_left ( +. ) 0. ys in
      let predicted =
        List.fold_left ( +. ) 0.
          (List.map (CM.Rates.predict rates) (F.features ~rates c))
      in
      if not (Float.is_finite predicted && predicted > 0. && measured > 0.) then
        Fmt.failwith "%s: invalid prediction or measurement" c.name;
      100. *. (predicted -. measured) /. measured

let check rates =
  List.iter
    (fun (name, limit) ->
      let c = case name in
      if c.role <> Cases.Role.Check then
        Fmt.failwith "%s: accuracy gate must be held out of fitting" name;
      if
        List.exists
          (fun (x : Coral_estimate.Coral_census.t) -> x.unknown > 0)
          (F.censuses c)
      then Fmt.failwith "%s: accuracy gate requires known control flow" name;
      let miss = error rates c in
      if Float.abs miss > limit then
        Fmt.failwith "%s: error %+.2f%% exceeds %.1f%%" name miss limit)
    limits

let rounded_error rates c = (Float.round (10. *. error rates c) /. 10.) +. 0.

let%test_unit "every case has measurements or an explicit RTL refusal" =
  let lines =
    In_channel.with_open_bin "../coral_estimate_rtl/calibrate_test.ml"
      In_channel.input_all
    |> String.split_on_char '\n' |> List.map String.trim
  in
  List.iter
    (fun (c : Cases.t) ->
      match (F.cycles c.name, List.mem c.name refused) with
      | Some ys, false ->
          if
            ys = []
            || List.exists (fun y -> not (Float.is_finite y && y > 0.)) ys
          then Fmt.failwith "%s: empty or invalid measurements" c.name;
          let prefix = c.name ^ " (" in
          let header = List.find (String.starts_with ~prefix) lines in
          let declared =
            Scanf.sscanf
              (String.sub header (String.length c.name)
                 (String.length header - String.length c.name))
              " (%d invocations)" Fun.id
          in
          if
            List.length ys <> declared || List.length (F.censuses c) <> declared
          then Fmt.failwith "%s: incomplete invocation measurements" c.name
      | None, true ->
          let refusal =
            c.name
            ^ ": refused: invocation 0 (n0): itcm: 11352 bytes needed, 8192 \
               available"
          in
          if not (List.mem refusal lines) then
            Fmt.failwith "%s: expected refusal changed or disappeared" c.name
      | Some _, true -> Fmt.failwith "%s: remove resolved refusal" c.name
      | None, false -> Fmt.failwith "%s: missing calibration data" c.name)
    Cases.all

let%test_unit "every held-out case has an explicit validation status" =
  let expected =
    List.map fst limits @ List.map fst gaps
    @ List.filter (fun n -> (case n).role = Cases.Role.Check) refused
  in
  let actual = List.map (fun (c : Cases.t) -> c.name) Cases.check in
  assert (List.sort compare expected = List.sort compare actual)

let%test_unit "committed rates satisfy held-out accuracy limits" =
  check Coral_estimate.Coral_rates.vme

let%test_unit "the held-out gate rejects a lost transcendental cost" =
  let rates =
    List.remove_assoc "class.vec_exp" Coral_estimate.Coral_rates.vme
  in
  let rejected =
    try
      check rates;
      false
    with Failure _ -> true
  in
  assert rejected

let%expect_test "held-out accuracy domain and known gaps" =
  let rates = Coral_estimate.Coral_rates.vme in
  List.iter
    (fun (name, limit) ->
      Fmt.pr "%s: %+.1f%%, limit %.1f%%@." name
        (rounded_error rates (case name))
        limit)
    limits;
  List.iter
    (fun (name, reason) ->
      Fmt.pr "%s: outside accuracy gate (%s), error %+.1f%%@." name reason
        (rounded_error rates (case name)))
    gaps;
  List.iter
    (fun name -> Fmt.pr "%s: RTL refused (ITCM capacity)@." name)
    refused;
  [%expect
    {|
    exp 64x64: -1.1%, limit 3.0%
    softmax over C 64x64: -5.0%, limit 6.5%
    softmax over W 16x16: -8.1%, limit 8.5%
    linear 32x96 k48: +0.6%, limit 2.0%
    sdpa bf16 41x61 d32: -10.3%, limit 11.0%
    layer, bare: -3.4%, limit 15.0%
    layer, all flags: -4.9%, limit 9.0%
    layer, pre layer norm, rope: -9.5%, limit 30.0%
    layer, post rms: -6.6%, limit 10.0%
    depthwise 3x3 14x14x32, in RAM: -6.8%, limit 8.0%
    depthwise 3x3 14x14x32, staged: -9.3%, limit 10.5%
    depthwise 7x7 10x10x32, in RAM: +2.9%, limit 4.0%
    depthwise 7x7 10x10x32, staged: +1.8%, limit 3.0%
    depthwise 3x3 28x28x48, in RAM: -8.2%, limit 9.5%
    depthwise 3x3 28x28x48, staged: -10.8%, limit 12.0%
    layer norm over C 16x64: outside accuracy gate (ordered lane fold priced as scalar extracts), error +67.7%
    rms norm over C 16x64: outside accuracy gate (ordered lane fold priced as scalar extracts), error +61.4%
    layer decomposed, bare: outside accuracy gate (data-dependent control flow counted heuristically), error -26.8% |}]

(* The band-driven view-call kernels held out of the fit: a pointwise chain, a
   single-stage 3x3 window and a window-then-pointwise chain (the other order
   does not fit the ITCM, so it has no measurement). *)
let view_limits =
  [
    ("view chain pointwise then 3x3, 16 rows, block 2, proven", 10.);
    ("view chain pointwise then 3x3, 32 rows, block 4, proven", 10.);
    ("view chain 3x3 then pointwise, 16 rows, block 2", 10.);
    ("view pointwise 3 stages, 20 rows, block 2, wide", 10.);
    ("view window 1 stage, 3x3, 18 rows, block 2, wide", 10.);
  ]

let view_error rates (v : Cases.View.t) =
  match F.cycles v.Cases.View.name with
  | None -> Fmt.failwith "%s: missing measurement" v.Cases.View.name
  | Some ys ->
      let measured = List.fold_left ( +. ) 0. ys in
      let predicted =
        List.fold_left ( +. ) 0.
          (List.map (CM.Rates.predict rates) (F.view_features ~rates v))
      in
      100. *. (predicted -. measured) /. measured

let check_views rates =
  List.iter
    (fun (name, limit) ->
      let v =
        List.find
          (fun (v : Cases.View.t) -> v.Cases.View.name = name)
          Cases.View.all
      in
      if v.Cases.View.role <> Cases.Role.Check then
        Fmt.failwith "%s: accuracy gate must be held out of fitting" name;
      let miss = view_error rates v in
      if not (Float.abs miss <= limit) then
        Fmt.failwith "%s: error %+.2f%% exceeds %.1f%%" name miss limit)
    view_limits

let%test_unit "every held-out view-call case has a limit" =
  assert (
    List.sort compare (List.map fst view_limits)
    = List.sort compare
        (List.map
           (fun (v : Cases.View.t) -> v.Cases.View.name)
           Cases.View.check))

let%test_unit "committed rates satisfy the view-call accuracy limits" =
  check_views Coral_estimate.Coral_rates.vme

let%test_unit "the view-call gate rejects a lost view-call cost" =
  let rates =
    List.remove_assoc "zvt.f32.view.tiles.dtcm" Coral_estimate.Coral_rates.vme
  in
  let rejected =
    try
      check_views rates;
      false
    with Failure _ -> true
  in
  assert rejected

let%expect_test "held-out view-call accuracy" =
  let rates = Coral_estimate.Coral_rates.vme in
  List.iter
    (fun (name, limit) ->
      let v =
        List.find
          (fun (v : Cases.View.t) -> v.Cases.View.name = name)
          Cases.View.all
      in
      Fmt.pr "%s: %+.1f%%, limit %.1f%%@." name
        ((Float.round (10. *. view_error rates v) /. 10.) +. 0.)
        limit)
    view_limits;
  [%expect
    {|
      view chain pointwise then 3x3, 16 rows, block 2, proven: -6.2%, limit 10.0%
      view chain pointwise then 3x3, 32 rows, block 4, proven: -6.1%, limit 10.0%
      view chain 3x3 then pointwise, 16 rows, block 2: -8.7%, limit 10.0%
      view pointwise 3 stages, 20 rows, block 2, wide: -6.2%, limit 10.0%
      view window 1 stage, 3x3, 18 rows, block 2, wide: -4.2%, limit 10.0% |}]
