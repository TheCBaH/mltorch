(* {!F32_math}'s [tanh_approx] over every one of the 2^32 binary32 inputs, as
   native C: the sequence is printed as a C function of [const float]
   statements (one rounding each, nothing fused), compiled with the host
   compiler and run. Against binary64 [tanh] it measures the largest absolute
   and relative error, and it checks odd symmetry bit for bit ([-0] for [-0]),
   [|r| <= 1], exactly [+-1] from the clamp on, a NaN for a NaN, and the
   largest decrease between consecutive non-negative inputs. The reference
   tanh of tanh GELU, [2 / (1 + exp (-2y)) - 1] in the same binary32 operations
   over the reference [exp], is measured alongside for comparison.

   Exits 1 when any check fails or a figure exceeds its frozen bound: the
   bounds are those {!F32_math.FNS.tanh_approx} documents.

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

(* GELU's reference inner tanh, [2 * (1 / (1 + exp (0 - 2y))) - 1], operation
   for operation as [Pointwise_activation.Gelu] builds it. *)
let reference (module M : F32_math.FNS with type t = string) y =
  let bin op a b = Printf.sprintf "(%s %s %s)" a op b in
  let e = M.exp (bin "-" "0.0f" (bin "*" "2.0f" y)) in
  let sigmoid = bin "/" "1.0f" (bin "+" "1.0f" e) in
  bin "-" (bin "*" "2.0f" sigmoid) "1.0f"

let source =
  String.concat "\n"
    [
      "#include <math.h>\n\
       #include <stdint.h>\n\
       #include <stdio.h>\n\
       #include <string.h>\n";
      fn ~name:"tanh_approx" approx;
      fn ~name:"tanh_reference" reference;
      Printf.sprintf "static const float clamp_ = %s;\n"
        (lit F32_math.tanh_approx_clamp);
      "static uint32_t bits(float f) { uint32_t u; memcpy(&u, &f, sizeof u); \
       return u; }\n\
       static float of_bits(uint32_t u) { float f; memcpy(&f, &u, sizeof f); \
       return f; }\n\n\
       /* the largest absolute and relative error against binary64 tanh, and \
       the largest decrease between consecutive non-negative inputs */\n\
       struct stats { double abs, abs_at, rel, rel_at, drop, drop_at; unsigned \
       long long drops; };\n\n\
       static void measure(float (*f)(float), struct stats *s) {\n\
      \  float prev = 0.0f;\n\
      \  memset(s, 0, sizeof *s);\n\
      \  for (uint32_t u = 0; u < 0x7f800000u; u++) {\n\
      \    float x = of_bits(u);\n\
      \    float r = f(x);\n\
      \    double t = tanh((double)x);\n\
      \    double ea = fabs((double)r - t);\n\
      \    if (ea > s->abs) { s->abs = ea; s->abs_at = x; }\n\
      \    if (t != 0.0 && ea / t > s->rel) { s->rel = ea / t; s->rel_at = x; }\n\
      \    if (u > 0 && r < prev) {\n\
      \      s->drops++;\n\
      \      if ((double)prev - r > s->drop) { s->drop = (double)prev - r; \
       s->drop_at = x; }\n\
      \    }\n\
      \    prev = r;\n\
      \  }\n\
       }\n\n\
       int main(void) {\n\
      \  unsigned long long odd = 0, over = 0, saturate = 0, nan_ = 0;\n\
      \  uint32_t u = 0;\n\
      \  do {\n\
      \    float x = of_bits(u);\n\
      \    float r = tanh_approx(x);\n\
      \    if (isnan(x)) { if (!isnan(r)) nan_++; }\n\
      \    else {\n\
      \      if (bits(tanh_approx(-x)) != (bits(r) ^ 0x80000000u)) odd++;\n\
      \      if (!(fabsf(r) <= 1.0f)) over++;\n\
      \      if (fabsf(x) >= clamp_ && fabsf(r) != 1.0f) saturate++;\n\
      \    }\n\
      \    u++;\n\
      \  } while (u != 0);\n\
      \  struct stats a, r;\n\
      \  measure(tanh_approx, &a);\n\
      \  measure(tanh_reference, &r);\n\
      \  printf(\"2^32 inputs; not odd %llu, |r| > 1 %llu, unsaturated past \
       the clamp %llu, NaN lost %llu\\n\", odd, over, saturate, nan_);\n\
      \  printf(\"tanh_approx: max abs error %.4g (2^%.2f) at %a, max rel \
       error %.4g at %a; %llu decreases, the largest %.4g at %a\\n\",\n\
      \         a.abs, log2(a.abs), a.abs_at, a.rel, a.rel_at, a.drops, \
       a.drop, a.drop_at);\n\
      \  printf(\"reference:   max abs error %.4g (2^%.2f) at %a, max rel \
       error %.4g at %a; %llu decreases, the largest %.4g at %a\\n\",\n\
      \         r.abs, log2(r.abs), r.abs_at, r.rel, r.rel_at, r.drops, \
       r.drop, r.drop_at);\n\
      \  int bad = odd || over || saturate || nan_ || a.abs > ABS_BOUND || \
       a.rel > ABS_BOUND || a.drop > DROP_BOUND;\n\
      \  if (bad) printf(\"FAILED: a check or a frozen bound (abs %a, drop \
       %a)\\n\", ABS_BOUND, DROP_BOUND);\n\
      \  return bad;\n\
       }\n";
    ]

(* The frozen bounds, as {!F32_math.FNS.tanh_approx} documents them. *)
let abs_bound = 1.6e-6
let drop_bound = 4.8e-7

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
       -DDROP_BOUND=%h -o %s %s -lm"
      (Filename.quote_command cc [])
      abs_bound drop_bound (Filename.quote exe) (Filename.quote c)
  in
  if Sys.command compile <> 0 then (
    prerr_endline "tanh_approx_c: the C compiler failed";
    exit 2);
  let t0 = Unix.gettimeofday () in
  let rc = Sys.command (Filename.quote exe) in
  Printf.printf "%.1f s\n" (Unix.gettimeofday () -. t0);
  exit (if rc = 0 then 0 else 1)
