(* A contraction whose C is bfloat16 through the structured interpreter: its
   raw halfwords, from zero and from C's own cells, against
   [Contraction.eval] narrowed through binary32 (a tie to even, a NaN the
   canonical [0x7FC0]); a view call with one C base per row and sentinel
   halfwords between the rows; its expansion into loops; the verifier's
   format check; and the effects, which list C as read exactly when the seed
   is C's own. *)

open Ssa_ir
module F = Ssa_fixtures
module B = Ssa_builder
module C = Contraction

let i64 = Int64.of_int
let sentinel = 0xDEAD

let desc ?(format = C.Element.F32) ?(seed = C.Seed.Zero)
    ?(numerics = C.Numerics.Ordered) ?c ~m ~k ~n () =
  let c =
    Option.value c ~default:{ C.Output.batch = 0L; row = i64 n; col = 1L }
  in
  Result.get_ok
    (Err.payload
       (Result.bind
          (C.make ~epilogue:C.Epilogue.Identity ~batch:1L ~m:(i64 m) ~n:(i64 n)
             ~k:(i64 k)
             ~a:{ C.Operand.batch = 0L; outer = i64 k; k = 1L }
             ~b:{ C.Operand.batch = 0L; outer = 1L; k = i64 n }
             ~c ~format ~seed ~numerics)
          (C.rebuild ~c_format:C.C_format.Bf16)))

let f32 = Int32.float_of_bits
let p2 e = ldexp 1. e

(* rows of A against B = [1 1; 1 1] (k = 2, n = 2): each row's sum is the
   row's own *)
let rows =
  [
    (* a tie at 1 + 2^-8: to even, 0x3f80 *)
    (1. +. p2 (-8), 0.);
    (* a tie at 1 + 2^-7 + 2^-8: to even, 0x3f82 (truncation gives 0x3f81) *)
    (1. +. p2 (-7), p2 (-8));
    (* 1 + 2^-8 + 2^-25 rounds to binary32 first: 0x3f80 (directly, 0x3f81) *)
    (1. +. p2 (-8), p2 (-25));
    (* a negative NaN with a payload: 0x7fc0 *)
    (f32 0xFFC1_2345l, 1.);
    (-3.25, 0.125);
  ]

let a = Array.of_list (List.concat_map (fun (x, y) -> [ x; y ]) rows)
let b = [| 1.; 1.; 1.; 1. |]
let m = List.length rows

(* the halfwords [eval] leaves in [c0]'s copy *)
let expected d c0 ~a ~b =
  let out = Array.copy c0 in
  C.eval d
    ~a:(fun o -> a.(Int64.to_int o))
    ~b:(fun o -> b.(Int64.to_int o))
    ~c:(fun o -> Ssa_half.bf16_to_float c0.(Int64.to_int o))
    ~write:(fun o x ->
      out.(Int64.to_int o) <-
        Int32.to_int (Int32.shift_right_logical (Int32.bits_of_float x) 16));
  out

let show cells = String.concat " " (List.map (Printf.sprintf "%04x") cells)

let run_contract d ~cells =
  let p =
    F.build
      ~buffers:
        [
          F.buffer 0 ~h:1L
            ~w:(i64 (Array.length a))
            Ssa_format.F32 Ssa_buffer.Input;
          F.buffer 1 ~h:1L
            ~w:(i64 (Array.length b))
            Ssa_format.F32 Ssa_buffer.Input;
          F.buffer 2 ~h:1L ~w:(i64 cells) Ssa_format.Bf16 Ssa_buffer.Output;
        ]
      (fun bld -> B.contract bld d ~a:(F.buf 0) ~b:(F.buf 1) ~c:(F.buf 2))
  in
  (* sentinels, and 3.0 in every cell of C *)
  let c0 = Array.make cells sentinel in
  C.eval d
    ~a:(fun _ -> 0.)
    ~b:(fun _ -> 0.)
    ~c:(fun _ -> 0.)
    ~write:(fun o _ -> c0.(Int64.to_int o) <- 0x4040);
  let run p =
    let c = Array.copy c0 in
    F.run p
      ~memory:
        (F.memory [ (0, F.floats a); (1, F.floats b); (2, Ssa_memory.Ints c) ]);
    c
  in
  let got = run p in
  (* the expansion narrowed to binary32, and as it is: binary64 sums, which
     these rows' sums are exact in, rounded to binary32 before bfloat16 *)
  let wide = Ssa_expand_contract.program p in
  let expanded = run (Ssa_precision.to_f32 ~exact:true wide) in
  let want = expected d c0 ~a ~b in
  let verdict x = if x = want then "bitwise" else "DIFFERS" in
  Fmt.pr "%s %s: %s; expanded %s, binary64 %s@.  %s@." (C.Seed.name d.C.seed)
    (C.Numerics.name d.C.numerics)
    (verdict got) (verdict expanded)
    (verdict (run wide))
    (show (Array.to_list got))

let%expect_test "bfloat16 C through the interpreter and the expansion" =
  (* C's columns two apart: every third cell of the row pair a sentinel *)
  let c = { C.Output.batch = 0L; row = 3L; col = 2L } in
  List.iter
    (fun (seed, numerics) ->
      run_contract (desc ~seed ~numerics ~c ~m ~k:2 ~n:2 ()) ~cells:(3 * m))
    C.
      [
        (Seed.Zero, Numerics.Ordered);
        (Seed.Tensor, Numerics.Ordered);
        (Seed.Zero, Numerics.Fused_sequential);
      ];
  [%expect
    {|
    zero ordered: bitwise; expanded bitwise, binary64 bitwise
      3f80 dead 3f80 3f82 dead 3f82 3f80 dead 3f80 7fc0 dead 7fc0 c048 dead c048
    tensor ordered: bitwise; expanded bitwise, binary64 bitwise
      4080 dead 4080 4080 dead 4080 4080 dead 4080 7fc0 dead 7fc0 be00 dead be00
    zero fused_sequential: bitwise; expanded bitwise, binary64 bitwise
      3f80 dead 3f80 3f82 dead 3f82 3f80 dead 3f80 7fc0 dead 7fc0 c048 dead c048 |}]

(* Two calls over two rows each, C's rows at their own bases (cell 1, 6, 10
   and 15, a row two cells wide): every cell between them a sentinel. *)
let%expect_test "a view call with one C base per row, bfloat16" =
  let d = desc ~m:2 ~k:2 ~n:2 () in
  let cells = 18 in
  let p =
    F.build
      ~buffers:
        [
          F.buffer 0 ~h:1L
            ~w:(i64 (Array.length a))
            Ssa_format.F32 Ssa_buffer.Input;
          F.buffer 1 ~h:1L
            ~w:(i64 (Array.length b))
            Ssa_format.F32 Ssa_buffer.Input;
          F.buffer 2 ~h:1L ~w:(i64 cells) Ssa_format.Bf16 Ssa_buffer.Output;
        ]
      (fun bld ->
        List.iter
          (fun (at, c_rows) ->
            B.view_call bld d
              ~a:(F.buf 0, B.Base (B.index bld at))
              ~b:(F.buf 1, B.Base (B.index bld 0L))
              ~c:(F.buf 2, B.Rows (List.map (B.index bld) c_rows)))
          [ (0L, [ 1L; 6L ]); (4L, [ 10L; 15L ]) ])
  in
  let c = Array.make cells sentinel in
  F.run p
    ~memory:
      (F.memory [ (0, F.floats a); (1, F.floats b); (2, Ssa_memory.Ints c) ]);
  Fmt.pr "%s@." (show (Array.to_list c));
  [%expect
    {| dead 3f80 3f80 dead dead dead 3f82 3f82 dead dead 3f80 3f80 dead dead dead 7fc0 7fc0 dead |}]

let%expect_test "the verifiers check C's format against the descriptor's" =
  let try_ fmt d =
    match
      Err.payload
        (B.program
           ~buffers:
             [
               F.buffer 0 ~h:1L ~w:4L Ssa_format.F32 Ssa_buffer.Input;
               F.buffer 1 ~h:1L ~w:4L Ssa_format.F32 Ssa_buffer.Input;
               F.buffer 2 ~h:1L ~w:4L fmt Ssa_buffer.Output;
             ]
           (fun bld -> B.contract bld d ~a:(F.buf 0) ~b:(F.buf 1) ~c:(F.buf 2)))
    with
    | Ok _ -> Fmt.pr "accepted@."
    | Error e -> Fmt.pr "%a@." Ssa_verify.pp_error e
  in
  let bf16 = desc ~m:2 ~k:2 ~n:2 () in
  let binary32 =
    Result.get_ok
      (Err.payload (C.rebuild ~c_format:C.C_format.Accumulator bf16))
  in
  try_ Ssa_format.Bf16 bf16;
  try_ Ssa_format.F32 bf16;
  try_ Ssa_format.F32 binary32;
  try_ Ssa_format.Bf16 binary32;
  [%expect
    {|
    accepted
    r0, stmt0: b2 is declared f32 but accessed as bf16
    accepted
    r0, stmt0: b2 is declared bf16 but accessed as f32 |}]

let%expect_test "a seeded contraction reads C" =
  let effects op =
    let e = Ssa_effects.of_op op in
    Fmt.pr "reads %s; writes %s@."
      (String.concat ","
         (List.map
            (fun b -> string_of_int (Ssa_id.Buffer.to_int b))
            (Ssa_id.Buffer.Set.elements e.Ssa_effects.reads)))
      (String.concat ","
         (List.map
            (fun b -> string_of_int (Ssa_id.Buffer.to_int b))
            (Ssa_id.Buffer.Set.elements e.Ssa_effects.writes)))
  in
  let zero =
    {
      Ssa_value.id = Ssa_id.Value.of_int 0;
      ty = Ssa_type.Scalar Ssa_type.Index;
    }
  in
  List.iter
    (fun seed ->
      List.iter
        (fun c_format ->
          let d =
            Result.get_ok
              (Err.payload (C.rebuild ~c_format (desc ~seed ~m:2 ~k:2 ~n:2 ())))
          in
          Fmt.pr "%s, %s C: " (C.Seed.name seed) (C.C_format.name c_format);
          effects
            (Ssa_op.Contract
               {
                 desc = d;
                 engine = None;
                 a = F.buf 0;
                 b = F.buf 1;
                 c = F.buf 2;
                 bias = None;
               });
          Fmt.pr "  view call: ";
          effects
            (Ssa_op.View_call
               {
                 Ssa_view_call.desc = d;
                 a =
                   {
                     Ssa_view_call.View.buffer = F.buf 0;
                     at = Ssa_view_call.At.Base zero;
                   };
                 b =
                   {
                     Ssa_view_call.View.buffer = F.buf 1;
                     at = Ssa_view_call.At.Base zero;
                   };
                 c =
                   {
                     Ssa_view_call.View.buffer = F.buf 2;
                     at = Ssa_view_call.At.Base zero;
                   };
               }))
        [ C.C_format.Accumulator; C.C_format.Bf16 ])
    [ C.Seed.Zero; C.Seed.Tensor ];
  [%expect
    {|
    zero, accumulator C: reads 0,1; writes 2
      view call: reads 0,1; writes 2
    zero, bf16 C: reads 0,1; writes 2
      view call: reads 0,1; writes 2
    tensor, accumulator C: reads 0,1,2; writes 2
      view call: reads 0,1,2; writes 2
    tensor, bf16 C: reads 0,1,2; writes 2
      view call: reads 0,1,2; writes 2 |}]
