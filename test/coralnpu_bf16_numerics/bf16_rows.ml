(* The probe's rows and what each must produce, as integer functions of raw
   bits: no input or result passes through a host float, so a signaling NaN is
   never quieted on the way. Only the finite multiply-add rows use
   [F32_math.fma32], whose operands and result are finite there. *)

module C = Coral_bf16_approval.Probe_class

let w32 x = x land 0xFFFF_FFFF
let hex x = Fmt.str "%#x" x

(* A result word as the kernel stored it: raw bits, never a host float. *)
let word32 out k =
  Int32.to_int (String.get_int32_le out (4 * k)) land 0xFFFF_FFFF

let half16 out k = String.get_uint16_le out (2 * k)

(* {1 Classes of a pattern} *)

let class16 b =
  let e = (b lsr 7) land 0xFF and m = b land 0x7F in
  if e = 0xFF then if m = 0 then C.Infinity else C.Nan
  else if e = 0 then if m = 0 then C.Signed_zero else C.Subnormal
  else C.Normal

let is_nan16 b = b land 0x7FFF > 0x7F80
let is_inf16 b = b land 0x7FFF = 0x7F80
let is_zero16 b = b land 0x7FFF = 0
let is_nan32 b = b land 0x7FFF_FFFF > 0x7F80_0000
let is_inf32 b = b land 0x7FFF_FFFF = 0x7F80_0000
let canonical32 = 0x7FC0_0000
let canonical16 = 0x7FC0

(* {1 Definitions} *)

(* The expanded decode's widening: the bits shifted into the high half, NaN
   sign and payload kept ([0x7fc1 -> 0x7fc10000]). *)
let widen b = w32 (b lsl 16)

(* [Encode.Bf16_round]: to nearest even on the high half of the binary32's
   bits, any NaN the canonical [0x7FC0], sign dropped. *)
let narrow_ours b =
  if b land 0x7FFF_FFFF > 0x7F80_0000 then canonical16
  else ((b + 0x7FFF + ((b lsr 16) land 1)) lsr 16) land 0xFFFF

(* The RISC-V rounding modes [frm] selects, in its encoding order. *)
module Mode = struct
  type t = Rne | Rtz | Rdn | Rup | Rmm

  (* Encoding order: the value written to [frm]. *)
  let all = [ Rne; Rtz; Rdn; Rup; Rmm ]

  let to_string = function
    | Rne -> "rne"
    | Rtz -> "rtz"
    | Rdn -> "rdn"
    | Rup -> "rup"
    | Rmm -> "rmm"
end

(* The IEEE conversion under [mode], any NaN the RISC-V canonical [0x7FC0]. *)
let narrow_mode (mode : Mode.t) b =
  let sign = (b lsr 31) land 1 and m = b land 0x7FFF_FFFF in
  if m > 0x7F80_0000 then canonical16
  else
    let hi = m lsr 16 and lo = m land 0xFFFF in
    let up =
      lo <> 0
      &&
      match mode with
      | Rne -> lo > 0x8000 || (lo = 0x8000 && hi land 1 = 1)
      | Rtz -> false
      | Rdn -> sign = 1
      | Rup -> sign = 0
      | Rmm -> lo >= 0x8000
    in
    (sign lsl 15) lor (hi + if up then 1 else 0)

let f32 bits = Int32.float_of_bits (Int32.of_int bits)
let bits32 x = Int32.to_int (Int32.bits_of_float x) land 0xFFFF_FFFF

(* [c + a b] of the widened operands, one rounding. Nonfinite rows follow an
   explicit contract: the canonical NaN for any NaN operand and for an invalid
   [inf x 0] or [inf - inf], otherwise infinity per IEEE. *)
let mac a b c =
  let sign16 x = (x lsr 15) land 1 in
  if is_nan16 a || is_nan16 b || is_nan32 c then canonical32
  else if (is_inf16 a && is_zero16 b) || (is_zero16 a && is_inf16 b) then
    canonical32
  else if is_inf16 a || is_inf16 b then
    let s = sign16 a lxor sign16 b in
    if is_inf32 c && (c lsr 31) land 1 <> s then canonical32
    else (s lsl 31) lor 0x7F80_0000
  else if is_inf32 c then c
  else bits32 (F32_math.fma32 (f32 (widen a)) (f32 (widen b)) (f32 c))

(* {1 Rows} *)

(* Deterministic pseudo-random words. *)
let lcg seed k =
  let h = ((seed * 7919) + (k * 104729)) * 2654435761 land 0x3FFF_FFFF in
  h lxor (h lsr 13)

(* A binary32 power of two and a bfloat16 one, normal exponents only. *)
let p32 e = (e + 127) lsl 23
let p16 e = (e + 127) lsl 7
let neg16 b = b lor 0x8000
let neg32 b = b lor 0x8000_0000

(* binary32 words to narrow, by class. *)
let narrow_rows =
  let both = List.concat_map (fun w -> [ w; neg32 w ]) in
  let tagged cls ws = List.map (fun w -> (cls, w)) ws in
  List.concat
    [
      tagged C.Tie (both [ 0x3F80_8000; 0x3F81_8000; 0x4049_8000; 0x0001_8000 ]);
      tagged C.Tie_neighbour
        (both
           [ 0x3F80_7FFF; 0x3F80_8001; 0x3F81_7FFF; 0x3F81_8001; 0x0001_7FFF ]);
      tagged C.Overflow
        (both [ 0x7F7F_0000; 0x7F7F_7FFF; 0x7F7F_8000; 0x7F7F_FFFF ]);
      tagged C.Subnormal
        (both
           [
             0x0000_0001;
             0x0000_7FFF;
             0x0000_8000;
             0x0000_8001;
             0x0040_0000;
             0x007F_0000;
             0x007F_8000;
             0x007F_FFFF;
           ]);
      tagged C.Signed_zero [ 0x0000_0000; 0x8000_0000 ];
      tagged C.Infinity [ 0x7F80_0000; 0xFF80_0000 ];
      tagged C.Nan
        (both
           [
             0x7FC0_0000;
             0x7FC0_0001;
             0x7FC1_0000;
             0x7FFF_FFFF;
             0x7F80_0001;
             0x7F81_0000;
             0x7FA0_0000;
             0x7FBF_FFFF;
           ]);
      tagged C.Normal
        (List.init 48 (fun k ->
             let r = lcg 11 k in
             let e = 1 + (r mod 254) in
             let s = (r lsr 9) land 1 in
             (s lsl 31) lor (e lsl 23) lor (lcg 12 k land 0x7F_FFFF)));
    ]

(* The multiply-add rows: bfloat16 [a] and [b], binary32 [c]. *)
let mac_rows =
  let one16 = p16 0 and one32 = p32 0 in
  let r cls a b c = (cls, a, b, c) in
  [
    r C.Exact one16 (p16 1) (p32 1 lor 0x40_0000);
    r C.Exact 0x3FC0 0x4040 0x3E80_0000;
    r C.Exact (neg16 0x4110) 0x40A0 0x42C8_0000;
    r C.Exact 0x4300 0x4300 0x0000_0000;
    (* 2^-75 squared is 2^-150, half the least subnormal: fused, 1.5 ulp ties
       to 2 ulp; rounded first, it ties to 0 and the sum is 1 ulp *)
    r C.Double_rounding (p16 (-75)) (p16 (-75)) 0x0000_0001;
    r C.Double_rounding (neg16 (p16 (-75))) (p16 (-75)) 0x8000_0001;
    (* 2^64 squared overflows when rounded alone; with -2^127 it is 2^127 *)
    r C.Double_rounding (p16 64) (p16 64) (neg32 (p32 127));
    (* 1 + 2^-24 ties to 1; 1 + 2^-23 + 2^-24 to 1 + 2^-22; just past *)
    r C.Midpoint (p16 (-12)) (p16 (-12)) one32;
    r C.Midpoint (p16 (-12)) (p16 (-12)) (one32 + 1);
    r C.Midpoint (p16 (-12) + 1) (p16 (-12)) one32;
    r C.Midpoint (neg16 (p16 (-12))) (p16 (-12)) (neg32 one32);
    r C.Midpoint (p16 (-12) + 1) (neg16 (p16 (-12))) one32;
    r C.Underflow (p16 (-70)) (p16 (-70)) 0x0000_0000;
    r C.Underflow (p16 (-80)) (p16 (-80)) 0x0000_0000;
    r C.Underflow (neg16 (p16 (-80))) (p16 (-80)) 0x0000_0000;
    r C.Underflow (p16 (-75)) (p16 (-75)) 0x0000_0000;
    r C.Underflow (p16 (-75) + 0x40) (p16 (-75)) 0x0000_0000;
    r C.Underflow (p16 (-63)) (p16 (-63)) (p32 (-126));
    r C.Overflow (p16 64) (p16 64) 0x0000_0000;
    r C.Overflow 0x7F7F (p16 1) 0x0000_0000;
    r C.Overflow (neg16 0x7F7F) (p16 1) 0x0000_0000;
    r C.Overflow 0x7F7F one16 0x7F7F_FFFF;
    r C.Signed_zero 0x8000 one16 0x8000_0000;
    r C.Signed_zero 0x8000 one16 0x0000_0000;
    r C.Signed_zero 0x0000 one16 0x8000_0000;
    r C.Signed_zero (neg16 one16) one16 one32;
    r C.Infinity 0x7F80 one16 0x0000_0000;
    r C.Infinity 0xFF80 one16 0x0000_0000;
    r C.Infinity 0x7F80 one16 0xFF80_0000;
    r C.Infinity 0x7F80 0x0000 0x0000_0000;
    r C.Infinity 0x8000 0xFF80 one32;
    r C.Infinity one16 one16 0x7F80_0000;
    r C.Infinity 0x7F80 0x7F80 0x7F80_0000;
    r C.Nan 0x7FC1 one16 0x0000_0000;
    r C.Nan 0x7F81 one16 0x0000_0000;
    r C.Nan one16 0xFFC1 0x0000_0000;
    r C.Nan one16 one16 0x7F80_0001;
    r C.Nan one16 one16 0x7FC1_2345;
    r C.Nan 0x7F80 0x0000 0x7FC0_0001;
    r C.Nan 0x7F81 0x7F80 0x7F80_0000;
  ]
  @ List.init 32 (fun k ->
      let e16 seed = 127 - 20 + (lcg seed k mod 41) in
      let s seed = (lcg seed k lsr 20) land 1 in
      let a = (s 21 lsl 15) lor (e16 22 lsl 7) lor (lcg 23 k land 0x7F) in
      let b = (s 24 lsl 15) lor (e16 25 lsl 7) lor (lcg 26 k land 0x7F) in
      let c = (s 27 lsl 31) lor (e16 28 lsl 23) lor (lcg 29 k land 0x7F_FFFF) in
      (C.Normal, a, b, c))

(* A [.vf] scalar not NaN-boxed: Zvfbfwma reads it as the canonical NaN. *)
let unboxed_scalars = [ 0x0000_3F80; 0x7FC0_3F80; 0xFFFE_3F80; 0x3F80_0000 ]

(* bfloat16 operands for [fcvt.s.bf16] not NaN-boxed. *)
let unboxed_widen = [ 0x0000_3F80; 0x7FC0_3F80; 0xFFFE_3F80; 0x3F80_0000 ]

(* binary32 words through the capture path, signaling NaNs among them. *)
let capture_words =
  [
    0x7F80_0001;
    0xFF80_0001;
    0x7FA5_A5A5;
    0x7F81_0000;
    0x7FC0_0001;
    0x3F80_0000;
    0x8000_0000;
    0x0000_0001;
  ]

(* {1 Tallies} *)

module Tally = struct
  type t = {
    cls : C.t;
    rows : int;
    bitwise : int;
    first : (string * int * int) option;
        (** The first row that differs: input, result, expectation. *)
  }
end

(* Per class, in [C.all]'s order: [rows] are (class, input as printed,
   result, want). *)
let tally rows =
  List.filter_map
    (fun cls ->
      let mine = List.filter (fun (c, _, _, _) -> c = cls) rows in
      if mine = [] then None
      else
        Some
          {
            Tally.cls;
            rows = List.length mine;
            bitwise = List.length (List.filter (fun (_, _, g, w) -> g = w) mine);
            first =
              List.find_map
                (fun (_, i, g, w) -> if g <> w then Some (i, g, w) else None)
                mine;
          })
    C.all

let class_lines tallies =
  List.map
    (fun (t : Tally.t) ->
      Fmt.str "  class %s %d/%d%a" (C.to_string t.cls) t.bitwise t.rows
        Fmt.(
          option (fun ppf (i, g, w) -> pf ppf " e.g. %s -> %#x want %#x" i g w))
        t.first)
    tallies

let results tallies =
  List.map (fun (t : Tally.t) -> (t.cls, t.bitwise = t.rows)) tallies
