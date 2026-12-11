(* {!F32_math}'s [tanh_approx] and [tanh_coarse] over every one of the 2^32 binary32 inputs, as
   native C: the sequence is printed as a C function of [const float]
   statements (one rounding each, nothing fused), compiled with the host
   compiler and run. Against binary64 [tanh] it measures the largest absolute
   and relative error, and it checks odd symmetry bit for bit ([-0] for [-0]),
   [|r| <= 1] ([1 + 2^-23] for [tanh_coarse]), exactly [+-1] from the clamp
   on, [1] for a NaN, and the largest decrease between consecutive
   non-negative inputs, for [tanh_approx] and [tanh_coarse] both. The reference
   tanh of tanh GELU, [2 / (1 + exp (-2y)) - 1] in the same binary32 operations
   over the reference [exp], is measured alongside for comparison.

   Exits 1 when any check fails or a figure exceeds its frozen bound: the
   bounds are those {!F32_math.FNS.tanh_approx} and
   {!F32_math.FNS.tanh_coarse} document.

   Usage: tanh_approx_c.exe [--cc CC]. *)

let lit x =
  let x = F32_math.round32 x in
  if Float.is_integer x && Float.abs x < 1e9 then Printf.sprintf "%.1ff" x
  else Printf.sprintf "%hf" x

(* The C text of one function of [x] built over {!F32_math.Make}. *)
let fn ~name
    (f : (module F32_math.FNS with type t = string) -> string -> string) =
  let buf = Buffer.create 4096 in
  (* the text so far is longer after every binding: a fresh name *)
  let bind e =
    let v = Printf.sprintf "t%d" (Buffer.length buf) in
    Buffer.add_string buf (Printf.sprintf "  const float %s = %s;\n" v e);
    v
  in
  let module O = struct
    type t = string

    let const x = lit x
    let add a b = bind (Printf.sprintf "%s + %s" a b)
    let sub a b = bind (Printf.sprintf "%s - %s" a b)
    let mul a b = bind (Printf.sprintf "%s * %s" a b)
    let div a b = bind (Printf.sprintf "%s / %s" a b)
    let select_lt a b c d = bind (Printf.sprintf "%s < %s ? %s : %s" a b c d)
    let select_eq a b c d = bind (Printf.sprintf "%s == %s ? %s : %s" a b c d)
    let share x = x
  end in
  let module M = F32_math.Make (O) in
  let r =
    f
      (module struct
        type t = string

        include M
      end)
      "x"
  in
  Printf.sprintf "static float %s(float x) {\n%s  return %s;\n}\n" name
    (Buffer.contents buf) r

let approx (module M : F32_math.FNS with type t = string) x = M.tanh_approx x
let coarse (module M : F32_math.FNS with type t = string) x = M.tanh_coarse x

(* GELU's reference inner tanh, [2 * (1 / (1 + exp (0 - 2y))) - 1], operation
   for operation as [Pointwise_activation.Gelu] builds it. *)
let reference (module M : F32_math.FNS with type t = string) y =
  let bin op a b = Printf.sprintf "(%s %s %s)" a op b in
  let e = M.exp (bin "-" "0.0f" (bin "*" "2.0f" y)) in
  let sigmoid = bin "/" "1.0f" (bin "+" "1.0f" e) in
  bin "-" (bin "*" "2.0f" sigmoid) "1.0f"

let main =
  {|static uint32_t bits(float f) { uint32_t u; memcpy(&u, &f, sizeof u); return u; }
static float of_bits(uint32_t u) { float f; memcpy(&f, &u, sizeof f); return f; }

/* the largest absolute and relative error against binary64 tanh, and the
   largest decrease between consecutive non-negative inputs */
struct stats { double abs, abs_at, rel, rel_at, drop, drop_at; unsigned long long drops; };

static void measure(float (*f)(float), struct stats *s) {
  float prev = 0.0f;
  memset(s, 0, sizeof *s);
  for (uint32_t u = 0; u < 0x7f800000u; u++) {
    float x = of_bits(u);
    float r = f(x);
    double t = tanh((double)x);
    double ea = fabs((double)r - t);
    if (ea > s->abs) { s->abs = ea; s->abs_at = x; }
    if (t != 0.0 && ea / t > s->rel) { s->rel = ea / t; s->rel_at = x; }
    if (u > 0 && r < prev) {
      s->drops++;
      if ((double)prev - r > s->drop) { s->drop = (double)prev - r; s->drop_at = x; }
    }
    prev = r;
  }
}

/* the properties both approximations promise: odd bit for bit, |r| <= 1,
   exactly +-1 from the clamp on, 1 for a NaN; the count of failures */
static unsigned long long checks(float (*f)(float), float clamp, float top, const char *name) {
  unsigned long long odd = 0, over = 0, saturate = 0, nan_ = 0;
  uint32_t u = 0;
  do {
    float x = of_bits(u);
    float r = f(x);
    if (isnan(x)) { if (r != 1.0f) nan_++; }
    else {
      if (bits(f(-x)) != (bits(r) ^ 0x80000000u)) odd++;
      if (!(fabsf(r) <= top)) over++;
      if (fabsf(x) >= clamp && fabsf(r) != 1.0f) saturate++;
    }
    u++;
  } while (u != 0);
  printf("%s: 2^32 inputs; not odd %llu, |r| > %a %llu, unsaturated past the clamp %llu, NaN not 1 %llu\n",
         name, (double)top, odd, over, saturate, nan_);
  return odd + over + saturate + nan_;
}

int main(void) {
  unsigned long long bad_approx = checks(tanh_approx, clamp_, 1.0f, "tanh_approx");
  unsigned long long bad_coarse = checks(tanh_coarse, coarse_clamp_, COARSE_TOP, "tanh_coarse");
  struct stats a, c, r;
  measure(tanh_approx, &a);
  measure(tanh_coarse, &c);
  measure(tanh_reference, &r);
  printf("tanh_approx: max abs error %.4g (2^%.2f) at %a, max rel error %.4g at %a; %llu decreases, the largest %.4g at %a\n",
         a.abs, log2(a.abs), a.abs_at, a.rel, a.rel_at, a.drops, a.drop, a.drop_at);
  printf("tanh_coarse: max abs error %.4g (2^%.2f) at %a; %llu decreases, the largest %.4g at %a\n",
         c.abs, log2(c.abs), c.abs_at, c.drops, c.drop, c.drop_at);
  printf("reference:   max abs error %.4g (2^%.2f) at %a, max rel error %.4g at %a; %llu decreases, the largest %.4g at %a\n",
         r.abs, log2(r.abs), r.abs_at, r.rel, r.rel_at, r.drops, r.drop, r.drop_at);
  int bad = bad_approx || bad_coarse || a.abs > ABS_BOUND || a.rel > ABS_BOUND
    || a.drop > DROP_BOUND || c.abs > COARSE_BOUND || c.drop > COARSE_DROP_BOUND;
  if (bad) printf("FAILED: a check or a frozen bound (abs %a, drop %a, coarse %a, coarse drop %a)\n",
                  ABS_BOUND, DROP_BOUND, COARSE_BOUND, COARSE_DROP_BOUND);
  return bad;
}
|}

let source =
  String.concat "\n"
    [
      "#include <math.h>\n\
       #include <stdint.h>\n\
       #include <stdio.h>\n\
       #include <string.h>\n";
      fn ~name:"tanh_approx" approx;
      fn ~name:"tanh_coarse" coarse;
      fn ~name:"tanh_reference" reference;
      Printf.sprintf "static const float clamp_ = %s;\n"
        (lit F32_math.tanh_approx_clamp);
      Printf.sprintf "static const float coarse_clamp_ = %s;\n"
        (lit F32_math.tanh_coarse_clamp);
      main;
    ]

(* The frozen bounds, as {!F32_math.FNS.tanh_approx} and
   {!F32_math.FNS.tanh_coarse} document them. *)
let abs_bound = 7.5e-5
let drop_bound = 4.2e-7
let coarse_bound = 0.0236
let coarse_drop_bound = 2.4e-7
let coarse_top = 0x1.000002p+0

let () =
  let cc =
    match Array.to_list Sys.argv with
    | [ _ ] -> "cc"
    | [ _; "--cc"; cc ] -> cc
    | _ ->
        prerr_endline "usage: tanh_approx_c.exe [--cc CC]";
        exit 2
  in
  let c = Filename.temp_file "f32_tanh_approx" ".c" in
  let exe = Filename.remove_extension c in
  Out_channel.with_open_text c (fun oc -> output_string oc source);
  let compile =
    Printf.sprintf
      "%s -O2 -std=c11 -ffp-contract=off -fno-fast-math -DABS_BOUND=%h \
       -DDROP_BOUND=%h -DCOARSE_BOUND=%h -DCOARSE_DROP_BOUND=%h \
       -DCOARSE_TOP=%hf -o %s %s -lm"
      (Filename.quote_command cc [])
      abs_bound drop_bound coarse_bound coarse_drop_bound coarse_top
      (Filename.quote exe) (Filename.quote c)
  in
  if Sys.command compile <> 0 then (
    prerr_endline "tanh_approx_c: the C compiler failed";
    exit 2);
  let t0 = Unix.gettimeofday () in
  let rc = Sys.command (Filename.quote exe) in
  Printf.printf "%.1f s\n" (Unix.gettimeofday () -. t0);
  exit (if rc = 0 then 0 else 1)
