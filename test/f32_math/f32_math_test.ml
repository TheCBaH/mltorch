(* The binary32 transcendentals against the correctly rounded binary64 libm
   result, in ulps, over a stratified sample (every 4093rd bit pattern) of the
   binary32 line. The bounds are frozen: a change that loosens one fails here.
   The full 2^32 sweeps are [accuracy.exe], recorded in the design record. *)

let ordered x =
  let b = Int32.to_int (Int32.bits_of_float x) land 0xFFFFFFFF in
  if b land 0x80000000 <> 0 then -(b land 0x7FFFFFFF) else b

let sweep ?(lo = neg_infinity) ?(hi = infinity) ~stride f g =
  let worst = ref 0 and n = ref 0 and bits = ref 0 in
  while !bits < 0x1_0000_0000 do
    let x = Int32.float_of_bits (Int32.of_int !bits) in
    if Float.is_finite x && x >= lo && x <= hi then (
      incr n;
      let want = F32_math.round32 (g x) and got = f x in
      let d =
        if Float.is_nan want && Float.is_nan got then 0
        else if Float.is_nan want || Float.is_nan got then max_int
        else abs (ordered want - ordered got)
      in
      worst := max !worst d);
    bits := !bits + stride
  done;
  (!n, !worst)

let%expect_test "accuracy, frozen" =
  let show name (n, w) = Fmt.pr "%-22s %7d inputs, max %d ulp@." name n w in
  show "exp" (sweep ~stride:4093 F32_math.Value.exp Stdlib.exp);
  show "log" (sweep ~stride:4093 F32_math.Value.log Stdlib.log);
  show "sin |x| <= 100"
    (sweep ~lo:(-100.) ~hi:100. ~stride:997 F32_math.Value.sin Stdlib.sin);
  show "cos |x| <= 100"
    (sweep ~lo:(-100.) ~hi:100. ~stride:997 F32_math.Value.cos Stdlib.cos);
  show "sin |x| <= 8192"
    (sweep ~lo:(-8192.) ~hi:8192. ~stride:4093 F32_math.Value.sin Stdlib.sin);
  show "cos |x| <= 8192"
    (sweep ~lo:(-8192.) ~hi:8192. ~stride:4093 F32_math.Value.cos Stdlib.cos);
  [%expect
    {|
    exp                    1045246 inputs, max 1 ulp
    log                    1045246 inputs, max 1 ulp
    sin |x| <= 100         2247550 inputs, max 1 ulp
    cos |x| <= 100         2247550 inputs, max 1 ulp
    sin |x| <= 8192         573861 inputs, max 8 ulp
    cos |x| <= 8192         573861 inputs, max 1 ulp |}]

(* Special values: what the C library gives, in the places a binary32 function
   defines one. A NaN prints without its sign, which is the host's: 0/0 is
   negative on x86-64 and positive on AArch64. *)
let%expect_test "special values" =
  let show name f xs =
    Fmt.pr "%s:" name;
    List.iter
      (fun x ->
        let y = f x in
        if Float.is_nan y then Fmt.pr " nan" else Fmt.pr " %h" y)
      xs;
    Fmt.pr "@."
  in
  let xs = [ 0.; -0.; 1.; -1.; infinity; neg_infinity; nan; 1e-45; 3e38 ] in
  show "exp" F32_math.Value.exp xs;
  show "log" F32_math.Value.log xs;
  show "sin" F32_math.Value.sin [ 0.; -0.; 1.; nan ];
  show "cos" F32_math.Value.cos [ 0.; -0.; 1.; nan ];
  show "erf" F32_math.Value.erf [ 0.; -0.; 1.; -1.; 3.; nan ];
  [%expect
    {|
    exp: 0x1p+0 0x1p+0 0x1.5bf0a8p+1 0x1.78b564p-2 infinity 0x0p+0 nan 0x1p+0 infinity
    log: -infinity -infinity 0x0p+0 nan infinity nan nan -0x1.9d1dap+6 0x1.62632cp+6
    sin: 0x0p+0 0x0p+0 0x1.aed548p-1 nan
    cos: 0x1p+0 0x1p+0 0x1.14a28p-1 nan
    erf: 0x0p+0 0x0p+0 0x1.af7678p-1 -0x1.af7678p-1 0x1.fffd1ap-1 nan |}]

(* ---- the fast pieces ---------------------------------------------------------- *)

let bits32 x = Int32.bits_of_float x

(* [pow2_int32] is the power it claims for every integer of its contract. *)
let%expect_test "pow2_int32 over its whole contract" =
  let wrong = ref [] in
  for n = -126 to 126 do
    let got = F32_math.pow2_int32 (float_of_int n) in
    if not (Int32.equal (bits32 got) (bits32 (Float.ldexp 1. n))) then
      wrong := n :: !wrong
  done;
  Fmt.pr "253 integers, wrong at: [%a]@."
    Fmt.(list ~sep:(any " ") int)
    (List.rev !wrong);
  [%expect {| 253 integers, wrong at: [] |}]

(* ---- the approximate tanh ------------------------------------------------------ *)

(* [tanh_approx] over every 4093rd bit pattern, every binary32 in a window at
   the clamp and in one where its rounding wobbles most: the checks the full
   sweep ([tanh_approx_c.exe]) makes, and its error and largest decrease,
   which must stay within the frozen bounds that sweep enforces. *)
type tanh_stats = {
  inputs : int;
  not_odd : int;
  over_one : int;
  unsaturated : int;
  nan_not_one : int;
  abs : float;
  drop : float;
}

let tanh_stats ?(f = F32_math.Value.tanh_approx)
    ?(clamp = F32_math.tanh_approx_clamp) ?(top = 1.) bits =
  let step (s, prev) b =
    let x = Int32.float_of_bits b in
    let r = f x in
    let bad c = if c then 1 else 0 in
    let s =
      if Float.is_nan x then
        {
          s with
          inputs = s.inputs + 1;
          nan_not_one = s.nan_not_one + bad (r <> 1.);
        }
      else
        {
          s with
          inputs = s.inputs + 1;
          not_odd =
            s.not_odd
            + bad
                (not
                   (Int32.equal
                      (Int32.bits_of_float (f (-.x)))
                      (Int32.logxor (Int32.bits_of_float r) Int32.min_int)));
          over_one = s.over_one + bad (not (Float.abs r <= top));
          unsaturated =
            s.unsaturated + bad (Float.abs x >= clamp && Float.abs r <> 1.);
          abs = Float.max s.abs (Float.abs (r -. Stdlib.tanh x));
          drop =
            (match prev with
            | Some p when x >= 0. && r < p -> Float.max s.drop (p -. r)
            | _ -> s.drop);
        }
    in
    (s, if x >= 0. then Some r else None)
  in
  fst
    (Seq.fold_left step
       ( {
           inputs = 0;
           not_odd = 0;
           over_one = 0;
           unsaturated = 0;
           nan_not_one = 0;
           abs = 0.;
           drop = 0.;
         },
         None )
       bits)

let pattern_range lo hi =
  Seq.map Int32.of_int (Seq.init (hi - lo + 1) (fun i -> lo + i))

let around x n =
  let b = Int32.to_int (Int32.bits_of_float x) in
  pattern_range (b - n) (b + n)

let%expect_test "tanh_approx: sampled checks within the frozen bounds" =
  let show name s =
    Fmt.pr
      "%-18s %8d inputs; not odd %d, |r| > 1 %d, unsaturated %d, NaN not 1 %d; \
       max abs error %.4g, largest decrease %.4g@."
      name s.inputs s.not_odd s.over_one s.unsaturated s.nan_not_one s.abs
      s.drop
  in
  show "every 4093rd"
    (tanh_stats
       (Seq.map
          (fun i -> Int32.of_int (i * 4093))
          (Seq.init ((0x1_0000_0000 / 4093) + 1) Fun.id)));
  show "at the clamp" (tanh_stats (around F32_math.tanh_approx_clamp 200_000));
  show "near 2.74" (tanh_stats (around 0x1.5e3cc4p+1 200_000));
  [%expect
    {|
    every 4093rd        1049345 inputs; not odd 0, |r| > 1 0, unsaturated 0, NaN not 1 0; max abs error 7.403e-05, largest decrease 0
    at the clamp         400001 inputs; not odd 0, |r| > 1 0, unsaturated 0, NaN not 1 0; max abs error 5.827e-05, largest decrease 3.576e-07
    near 2.74            400001 inputs; not odd 0, |r| > 1 0, unsaturated 0, NaN not 1 0; max abs error 1.482e-05, largest decrease 4.172e-07 |}]

let%expect_test "tanh_approx: special values" =
  let clamp = F32_math.tanh_approx_clamp in
  List.iter
    (fun x ->
      let y = F32_math.Value.tanh_approx x in
      Fmt.pr "%h -> %s@." x
        (if Float.is_nan y then "nan" else Printf.sprintf "%h" y))
    [
      0.;
      -0.;
      Int32.float_of_bits 1l;
      0.5;
      -1.;
      Int32.float_of_bits (Int32.pred (Int32.bits_of_float clamp));
      clamp;
      -.clamp;
      9.;
      3e38;
      infinity;
      neg_infinity;
      nan;
    ];
  [%expect
    {|
    0x0p+0 -> 0x0p+0
    -0x0p+0 -> -0x0p+0
    0x1p-149 -> 0x1p-149
    0x1p-1 -> 0x1.d93b4cp-2
    -0x1p+0 -> -0x1.85f62ap-1
    0x1.4e316ep+2 -> 0x1.fffffep-1
    0x1.4e317p+2 -> 0x1p+0
    -0x1.4e317p+2 -> -0x1p+0
    0x1.2p+3 -> 0x1p+0
    0x1.c363cbf21f28ap+127 -> 0x1p+0
    infinity -> 0x1p+0
    -infinity -> -0x1p+0
    nan -> 0x1p+0 |}]

(* ---- the coarse tanh ---------------------------------------------------------- *)

(* [tanh_coarse] the same way: its error and decrease within the bounds the
   full sweep enforces, and nothing above one unit past 1 *)
let%expect_test "tanh_coarse: sampled checks within the frozen bounds" =
  let stats =
    tanh_stats ~f:F32_math.Value.tanh_coarse ~clamp:F32_math.tanh_coarse_clamp
      ~top:0x1.000002p+0
  in
  let show name s =
    Fmt.pr
      "%-18s %8d inputs; not odd %d, |r| > 1 + 2^-23 %d, unsaturated %d, NaN \
       not 1 %d; max abs error %.4g, largest decrease %.4g@."
      name s.inputs s.not_odd s.over_one s.unsaturated s.nan_not_one s.abs
      s.drop
  in
  show "every 4093rd"
    (stats
       (Seq.map
          (fun i -> Int32.of_int (i * 4093))
          (Seq.init ((0x1_0000_0000 / 4093) + 1) Fun.id)));
  show "at the clamp" (stats (around F32_math.tanh_coarse_clamp 200_000));
  show "near 1.566" (stats (around 0x1.90f7bp+0 200_000));
  [%expect
    {|
    every 4093rd        1049345 inputs; not odd 0, |r| > 1 + 2^-23 0, unsaturated 0, NaN not 1 0; max abs error 0.02352, largest decrease 1.788e-07
    at the clamp         400001 inputs; not odd 0, |r| > 1 + 2^-23 0, unsaturated 0, NaN not 1 0; max abs error 0.005438, largest decrease 1.788e-07
    near 1.566           400001 inputs; not odd 0, |r| > 1 + 2^-23 0, unsaturated 0, NaN not 1 0; max abs error 0.02352, largest decrease 1.788e-07 |}]

let%expect_test "tanh_coarse: special values" =
  List.iter
    (fun x ->
      let y = F32_math.Value.tanh_coarse x in
      Fmt.pr "%h -> %s@." x
        (if Float.is_nan y then "nan" else Printf.sprintf "%h" y))
    [
      0.;
      -0.;
      Int32.float_of_bits 1l;
      0.5;
      -1.;
      0x1.fffffep+1;
      3.;
      -3.;
      9.;
      infinity;
      neg_infinity;
      nan;
    ];
  [%expect
    {|
    0x0p+0 -> 0x0p+0
    -0x0p+0 -> -0x0p+0
    0x1p-149 -> 0x1p-149
    0x1p-1 -> 0x1.dcfddp-2
    -0x1p+0 -> -0x1.8e38e4p-1
    0x1.fffffep+1 -> 0x1p+0
    0x1.8p+1 -> 0x1p+0
    -0x1.8p+1 -> -0x1p+0
    0x1.2p+3 -> 0x1p+0
    infinity -> 0x1p+0
    -infinity -> -0x1p+0
    nan -> 0x1p+0 |}]
