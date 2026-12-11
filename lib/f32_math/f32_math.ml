let round32 x = Int32.float_of_bits (Int32.bits_of_float x)

(* The product of two binary32 values is exact in binary64 (48 bits). Its sum
   with [c] is split exactly by TwoSum into [s + e]; rounding [s + e] straight
   to binary32 is correct only if [s] carries a sticky bit, so when [e] is
   nonzero [s] is first replaced by the neighbouring binary64 whose last
   mantissa bit is odd (round to odd): binary64 has more than [2 * 24 + 2]
   bits, so that second rounding never changes the answer. Nonfinite operands
   fall back to ordinary arithmetic, which is already IEEE for them. Only
   [Int64] bit operations, so js_of_ocaml computes the same bits. *)
let fma32 a b c =
  let finite x = Float.is_finite x in
  if not (finite a && finite b && finite c) then round32 ((a *. b) +. c)
  else
    let p = a *. b in
    let s = p +. c in
    let bb = s -. p in
    let e = p -. (s -. bb) +. (c -. bb) in
    if e = 0. then round32 s
    else
      let bits = Int64.bits_of_float s in
      let odd =
        if Int64.logand bits 1L = 1L then s
        else
          let toward_larger_magnitude = e > 0. = (s > 0.) in
          Int64.float_of_bits
            (if toward_larger_magnitude then Int64.succ bits
             else Int64.pred bits)
      in
      round32 odd

(* [x + y] rounded to odd in binary64: the exact sum's neighbour whose last
   mantissa bit is odd when it is not representable, so a further rounding to
   fewer than 51 bits sees the sticky bit. *)
let add_to_odd x y =
  let s = x +. y in
  let bb = s -. x in
  let e = x -. (s -. bb) +. (y -. bb) in
  if e = 0. || not (Float.is_finite s) then s
  else
    let bits = Int64.bits_of_float s in
    if Int64.logand bits 1L = 1L then s
    else
      let toward_larger_magnitude = e > 0. = (s > 0.) in
      Int64.float_of_bits
        (if toward_larger_magnitude then Int64.succ bits else Int64.pred bits)

(* [x] rounded to odd in binary32: itself if a binary32, else the neighbour
   toward zero when its last bit is odd, else the one away. [x] carries the
   sticky bit of an exact sum that binary64 rounded to odd, so it is
   binary32 only when that sum was. *)
let to_odd32 x =
  let r = round32 x in
  if r = x || not (Float.is_finite r) then r
  else
    let toward_zero =
      if Float.abs r > Float.abs x then Int32.pred (Int32.bits_of_float r)
      else Int32.bits_of_float r
    in
    Int32.float_of_bits
      (if Int32.logand toward_zero 1l = 1l then toward_zero
       else Int32.succ toward_zero)

(* [a + b] rounded to odd in binary32; [add_to_odd] keeps the sticky bit of
   the exact sum for that one rounding. *)
let add_odd32 a b =
  if not (Float.is_finite a && Float.is_finite b) then round32 (a +. b)
  else to_odd32 (add_to_odd a b)

let tanh_approx_clamp = 0x1.4e317p+2
let tanh_coarse_clamp = 3.

module type OPS = sig
  type t

  val const : float -> t
  val add : t -> t -> t
  val sub : t -> t -> t
  val mul : t -> t -> t
  val div : t -> t -> t
  val select_lt : t -> t -> t -> t -> t
  val select_eq : t -> t -> t -> t -> t
  val share : t -> t
end

module type FNS = sig
  type t

  val cos : t -> t
  val erf : t -> t
  val exp : t -> t
  val log : t -> t
  val sin : t -> t
  val tanh_approx : t -> t
  val tanh_coarse : t -> t
end

module type FAST = sig
  type t

  val pow2_int : t -> t
  val trunc_small : t -> t
end

(* [fast] replaces the two exact pieces of [exp] (see {!FAST}); [None] is the
   reference sequence, operation for operation. *)
module Make_with
    (O : OPS)
    (Fast : sig
      val fast : (module FAST with type t = O.t) option
    end) =
struct
  open O

  let c = const

  let zero = c 0.
  and one = c 1.
  and two = c 2.
  and half = c 0.5

  let neg x = sub zero x
  let inf () = div one zero
  let nan () = div zero zero
  let abs x = select_lt x zero (neg x) x

  (* Truncation toward zero by add and subtract of 2^23, which round to an
     integer exactly below 2^23 in magnitude: round to nearest, then step back
     one where that went away from zero. A value at or above 2^23 is already an
     integer, a NaN falls through the comparison and stays, and a zero result is
     [+0]. Only operations every target has. *)
  let trunc x =
    let x = share x in
    let m = c 8388608. in
    let rp = share (sub (add x m) m) in
    let tp = share (select_lt x rp (sub rp one) rp) in
    let rn = share (add (sub x m) m) in
    let tn = share (select_lt rn x (add rn one) rn) in
    let t = share (select_lt x zero tn tp) in
    select_lt (abs x) m t x

  (* [horner [c0; c1; ...] x] is (((c0 x + c1) x + c2) ...). *)
  let horner cs x =
    match cs with
    | [] -> invalid_arg "F32_math.horner"
    | c0 :: rest ->
        List.fold_left (fun acc k -> share (add (mul acc x) (c k))) (c c0) rest

  (* [2^n] for an integer-valued [n] of magnitude at most 127, by the bits of
     [|n|] from the top: each set bit multiplies by [2^(2^b)], exact; a negative
     [n] divides one by the result, exact too. *)
  let pow2 n =
    let n = share n in
    let a = share (abs n) in
    let rec go f a = function
      | [] -> f
      | [ b ] ->
          let tb = c b and cb = c (Float.ldexp 1. (int_of_float b)) in
          share (select_lt a tb f (mul f cb))
      | b :: rest ->
          let tb = c b and cb = c (Float.ldexp 1. (int_of_float b)) in
          let f' = share (select_lt a tb f (mul f cb)) in
          let a' = share (select_lt a tb a (sub a tb)) in
          go f' a' rest
    in
    let f = go one a [ 64.; 32.; 16.; 8.; 4.; 2.; 1. ] in
    select_lt n zero (div one f) f

  (* With the fast pieces, for every non-NaN [x], [t] is in [-150.05, 128.4],
     so [|t +- 0.5| < 151 < 2^23] and [k] is an integer in [-150, 128]. [k1]
     is [k / 2] rounded to an integer by adding and subtracting [1.5 * 2^23]
     (to nearest, where [trunc] goes toward zero) and [k2 = k - k1]: both are
     integers in [-75, 64], inside [pow2_int]'s [|n| <= 126], and so is the
     reference's split. [y] is in [0.7, 1.42], so [y * 2^k1] is normal and
     exact under either split, and the last product is the one rounding of
     the same [y * 2^k]. A NaN [x] reaches the result through [xc], [r] and
     [y] whatever the pieces return for its NaN [t] (a NaN times anything is a
     NaN), so no second clamp keeps them in contract. A zero [k] may come back
     as [-0] where [trunc] gives [+0], only for an argument in (-1, 0), so
     [t < 0] and [xc] is nonzero: [xc - (+-0) c] is [xc] either way, and
     [k1], [k2] are zeros of either sign, whose power is 1. So the result has
     the reference's bits for every [x] ([test/f32_math/exhaustive_c.ml] runs
     all 2^32). Rounding [t] to [k] the same way is not: where [t] is an
     integer and a half it picks the even neighbour, the reference the one
     away from zero, and ten inputs differ. *)
  let exp x =
    let x = share x in
    let lo = c (-104.) and hi = c 89. in
    (* a NaN falls through both comparisons and stays *)
    let xc = share (select_lt x lo lo (select_lt hi x hi x)) in
    let k_of trunc xk =
      let t = share (mul xk (c 1.44269504088896341)) in
      share (trunc (add t (select_lt t zero (c (-0.5)) half)))
    in
    let pow2, k =
      match Fast.fast with
      | None -> (pow2, k_of trunc xc)
      | Some (module F) -> (F.pow2_int, k_of F.trunc_small xc)
    in
    let r =
      share (sub (sub xc (mul k (c 0.693359375))) (mul k (c (-2.12194440e-4))))
    in
    let z = share (mul r r) in
    let p =
      horner
        [
          1.9875691500E-4;
          1.3981999507E-3;
          8.3334519073E-3;
          4.1665795894E-2;
          1.6666665459E-1;
          5.0000001201E-1;
        ]
        r
    in
    let y = share (add (add (mul p z) r) one) in
    (* two factors keep each one finite: k reaches 129 and -150 *)
    let k1 =
      match Fast.fast with
      | None -> share (trunc (mul k half))
      | Some _ ->
          let m = c 12582912. in
          share (sub (add (mul k half) m) m)
    in
    let k2 = share (sub k k1) in
    mul (mul y (pow2 k1)) (pow2 k2)

  let log x0 =
    let x0 = share x0 in
    (* anything below 2^-63 is scaled up by 2^96 first, which the 127-bit down
       cascade then brings into range; zero stays zero *)
    let tiny = c (Float.ldexp 1. (-63)) in
    let x = share (select_lt x0 tiny (mul x0 (c (Float.ldexp 1. 96))) x0) in
    let e = share (select_lt x0 tiny (c (-96.)) zero) in
    let down (x, e) b =
      let tb = c b in
      let y = share (mul x (c (Float.ldexp 1. (-int_of_float b)))) in
      (share (select_lt y one x y), share (select_lt y one e (add e tb)))
    in
    let up (x, e) b =
      let tb = c b in
      let y = share (mul x (c (Float.ldexp 1. (int_of_float b)))) in
      (share (select_lt y two y x), share (select_lt y two (sub e tb) e))
    in
    let x, e = List.fold_left down (x, e) [ 64.; 32.; 16.; 8.; 4.; 2.; 1. ] in
    let x, e = List.fold_left up (x, e) [ 32.; 16.; 8.; 4.; 2.; 1. ] in
    (* x in [1, 2): fold the mantissa into [sqrt 1/2, sqrt 2) *)
    let sqrt2 = c 1.41421356237309505 in
    let f = share (select_lt x sqrt2 (sub x one) (sub (mul x half) one)) in
    let e = share (select_lt x sqrt2 e (add e one)) in
    let z = share (mul f f) in
    let p =
      horner
        [
          7.0376836292E-2;
          -1.1514610310E-1;
          1.1676998740E-1;
          -1.2420140846E-1;
          1.4249322787E-1;
          -1.6668057665E-1;
          2.0000714765E-1;
          -2.4999993993E-1;
          3.3333331174E-1;
        ]
        f
    in
    let y = share (mul (mul p f) z) in
    let y = share (add y (mul e (c (-2.12194440e-4)))) in
    let y = share (sub y (mul z half)) in
    let f = share (add f y) in
    let r = add f (mul e (c 0.693359375)) in
    let r = select_eq x0 zero (neg (inf ())) r in
    let r = select_lt x0 zero (nan ()) r in
    select_lt (c 3.40282346638528860e38) x0 (inf ()) r

  (* The shared reduction of sin and cos: the octant [j] made even, the sign
     bookkeeping left to the caller, and the reduced argument and its square. *)
  let reduce x =
    let ax = share (abs x) in
    let j = share (trunc (mul ax (c 1.27323954473516))) in
    let h = share (trunc (mul j half)) in
    let odd = sub j (add h h) in
    let j = share (add j odd) in
    let jm = share (sub j (mul (trunc (mul j (c 0.125))) (c 8.))) in
    let xr =
      share
        (sub
           (sub
              (sub ax (mul j (c 0.78515625)))
              (mul j (c 2.4187564849853515625e-4)))
           (mul j (c 3.77489497744594108e-8)))
    in
    let z = share (mul xr xr) in
    (jm, xr, z)

  let sin_poly xr z =
    let p = horner [ -1.9515295891E-4; 8.3321608736E-3; -1.6666654611E-1 ] z in
    add (mul (mul p z) xr) xr

  let cos_poly z =
    let p =
      horner
        [
          2.443315711809948E-005;
          -1.388731625493765E-003;
          4.166664568298827E-002;
        ]
        z
    in
    add (sub (mul (mul p z) z) (mul z half)) one

  let sin x =
    let x = share x in
    let jm, xr, z = reduce x in
    let sign = share (select_lt x zero (c (-1.)) one) in
    let flip = select_lt jm (c 4.) one (c (-1.)) in
    let sign = share (mul sign flip) in
    let jm = share (select_lt jm (c 4.) jm (sub jm (c 4.))) in
    let y = select_eq jm two (cos_poly z) (sin_poly xr z) in
    mul sign y

  let cos x =
    let jm, xr, z = reduce x in
    let big = select_lt (c 3.) jm (c (-1.)) one in
    let jm = share (select_lt (c 3.) jm (sub jm (c 4.)) jm) in
    let sign = share (select_lt one jm (neg big) big) in
    let y = select_eq jm two (sin_poly xr z) (cos_poly z) in
    mul sign y

  (* Abramowitz-Stegun 7.1.26, with the exponential of the binary32 [exp]. *)
  let erf x =
    let x = share x in
    let sign = select_lt x zero (c (-1.)) one in
    let ax = share (abs x) in
    let t = share (div one (add one (mul (c 0.3275911) ax))) in
    let poly =
      mul t
        (horner
           [ 1.061405429; -1.453152027; 1.421413741; -0.284496736; 0.254829592 ]
           t)
    in
    let e = exp (neg (mul ax ax)) in
    mul sign (sub one (mul poly e))

  (* An odd [5/4] rational in [y^2], fitted for relative error (Lawson-weighted
     least squares, the range chosen by the binary32 sequence's error), its
     coefficients binary32 values. The clamp is the least binary32 [y] at which
     this sequence returns exactly 1, so the result saturates to exactly +-1,
     never exceeds 1 in magnitude, and keeps the sign of a zero. A NaN falls
     through both comparisons. *)
  let tanh_approx y =
    let y = share y in
    let hi = c tanh_approx_clamp and lo = c (-.tanh_approx_clamp) in
    (* minimumNumber then maximumNumber against the bounds, the NaN-quiet
       orientation: a NaN takes the upper bound, so a target's own [fmin]
       and [fmax] against a constant are these selects exactly *)
    let upper = share (select_lt y hi y hi) in
    let yc = share (select_lt lo upper upper lo) in
    let s = share (mul yc yc) in
    let p = horner [ 0x1.573564p-11; 0x1.a1c574p-4; 1. ] s in
    let q = horner [ 0x1.9f4d8cp-7; 0x1.bd7da8p-2; 1. ] s in
    div (mul yc p) q

  let tanh_coarse y =
    let y = share y in
    let hi = c tanh_coarse_clamp and lo = c (-.tanh_coarse_clamp) in
    (* the clamp of [tanh_approx], at [+-3] *)
    let upper = share (select_lt y hi y hi) in
    let yc = share (select_lt lo upper upper lo) in
    let s = share (mul yc yc) in
    div (mul yc (add s (c 27.))) (add (mul s (c 9.)) (c 27.))
end

module Make (O : OPS) =
  Make_with
    (O)
    (struct
      let fast = None
    end)

module Make_fast (O : OPS) (F : FAST with type t = O.t) =
  Make_with
    (O)
    (struct
      let fast = Some (module F : FAST with type t = O.t)
    end)

module Value_ops = struct
  type t = float

  let const x = round32 x
  let add a b = round32 (a +. b)
  let sub a b = round32 (a -. b)
  let mul a b = round32 (a *. b)
  let div a b = round32 (a /. b)
  let select_lt a b c d = if a < b then c else d
  let select_eq a b c d = if a = b then c else d
  let share x = x
end

module Value = struct
  module M = Make (Value_ops)

  let arg f x = f (round32 x)
  let cos = arg M.cos
  let erf = arg M.erf
  let exp = arg M.exp
  let log = arg M.log
  let sin = arg M.sin
  let tanh_approx = arg M.tanh_approx
  let tanh_coarse = arg M.tanh_coarse
end

(* [2^n] built from its bits: [n + 1.5 * 2^23 + 127] is exact and holds
   [n + 127] in its low nine bits, which the shift moves into the exponent
   field. *)
let pow2_int32 n =
  Int32.float_of_bits
    (Int32.shift_left (Int32.bits_of_float (round32 (n +. 12583039.))) 23)

module Value_fast_ops = struct
  type t = float

  let pow2_int = pow2_int32
  let trunc_small = Float.trunc
end

module Value_fast = struct
  module M = Make_fast (Value_ops) (Value_fast_ops)

  let arg f x = f (round32 x)
  let cos = arg M.cos
  let erf = arg M.erf
  let exp = arg M.exp
  let log = arg M.log
  let sin = arg M.sin
  let tanh_approx = arg M.tanh_approx
  let tanh_coarse = arg M.tanh_coarse
end
