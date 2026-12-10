(* Contractions whose C is bfloat16 as generated RVV functions under qemu:
   binary32 and bfloat16 operands, fused and ordered, from zero and from C's
   own halfwords, with C's rows padded, its columns two elements apart, in
   batches, with a bias, and over one-row pairs of column tiles. C's buffer is
   filled with sentinel halfwords outside its cells, which must survive; every
   output is bitwise [Contraction.eval]'s, a NaN the canonical [0x7FC0]. *)

module H = Machine_rivet_riscv32.Rv32_harness
module K = Coralnpu_kernels.Rvv_contraction
module C = Contraction
module P = Pair_test

let cpu =
  "rv32,d=false,zve32f=true,vlen=128,elen=32,rvv_ta_all_1s=true,rvv_ma_all_1s=true"

let sentinel = 0xDEAD

(* the last cell an operand's strides reach, plus one *)
let cells ~batch ~outer ~inner (s : C.Operand.t) =
  let last n x = Int64.to_int (Int64.mul (Int64.pred n) x) in
  1
  + last batch s.C.Operand.batch
  + last outer s.C.Operand.outer
  + last (Int64.max 1L inner) s.C.Operand.k

let c_cells (d : C.t) =
  let last n x = Int64.to_int (Int64.mul (Int64.pred n) x) in
  1
  + last d.C.batch d.C.c.C.Output.batch
  + last d.C.m d.C.c.C.Output.row
  + last d.C.n d.C.c.C.Output.col

(* [nan] puts a negative NaN with a payload in A's sixth cell *)
let operand ~nan (d : C.t) seed count =
  match d.C.format with
  | C.Element.F32 ->
      let b = Bytes.create (4 * count) in
      for e = 0 to count - 1 do
        Bytes.set_int32_le b (4 * e)
          (if nan && e = 5 then 0xFFC1_2345l else P.f32_bits seed e)
      done;
      Bytes.to_string b
  | C.Element.Bf16 ->
      let b = Bytes.create (2 * count) in
      for e = 0 to count - 1 do
        Bytes.set_uint16_le b (2 * e)
          (if nan && e = 5 then 0xFFC1 else P.bf16_bits seed e)
      done;
      Bytes.to_string b
  | C.Element.I8 _ -> invalid_arg "an integer product"

let read (d : C.t) s off =
  let off = Int64.to_int off in
  match d.C.format with
  | C.Element.F32 -> Int32.float_of_bits (String.get_int32_le s (4 * off))
  | C.Element.Bf16 | C.Element.I8 _ ->
      Int32.float_of_bits
        (Int32.shift_left (Int32.of_int (String.get_uint16_le s (2 * off))) 16)

let half s off =
  Int32.float_of_bits
    (Int32.shift_left
       (Int32.of_int (Bytes.get_uint16_le s (2 * Int64.to_int off)))
       16)

(* C's buffer: sentinels, and a seed in every cell, the first a negative NaN
   with a payload *)
let c_initial (d : C.t) =
  let b = Bytes.create (2 * (c_cells d + 3)) in
  for e = 0 to (Bytes.length b / 2) - 1 do
    Bytes.set_uint16_le b (2 * e) sentinel
  done;
  C.eval d
    ~a:(fun _ -> 0.)
    ~b:(fun _ -> 0.)
    ~c:(fun _ -> 0.)
    ~bias:(fun _ -> 0.)
    ~write:(fun off _ ->
      let o = Int64.to_int off in
      Bytes.set_uint16_le b (2 * o) (if o = 0 then 0xFFC1 else P.bf16_bits 7 o));
  b

let descriptor ?(format = C.Element.F32) ?(seed = C.Seed.Zero)
    ?(epilogue = C.Epilogue.Identity) ?(batch = 1L) ?c ?a_batch ?b_batch
    numerics ~m ~n ~k =
  let c =
    Option.value c
      ~default:{ C.Output.batch = Int64.mul m n; row = n; col = 1L }
  in
  Result.get_ok
    (Err.payload
       (Result.bind
          (C.make ~epilogue ~batch ~m ~n ~k
             ~a:
               {
                 C.Operand.batch = Option.value a_batch ~default:0L;
                 outer = k;
                 k = 1L;
               }
             ~b:
               {
                 C.Operand.batch = Option.value b_batch ~default:0L;
                 outer = 1L;
                 k = n;
               }
             ~c ~format ~seed ~numerics)
          (C.rebuild ~c_format:C.C_format.Bf16)))

(* C's bytes after the function, and after the reference *)
let run ?mutation ?(nan = false) (d : C.t) =
  let ( let* ) = Result.bind in
  let a =
    operand ~nan d 1 (cells ~batch:d.C.batch ~outer:d.C.m ~inner:d.C.k d.C.a)
  and b =
    operand ~nan:false d 2
      (cells ~batch:d.C.batch ~outer:d.C.n ~inner:d.C.k d.C.b)
  in
  let bias_cells = 1 + (2 * Int64.to_int (Int64.max d.C.m d.C.n)) in
  let bias =
    let bb = Bytes.create (4 * bias_cells) in
    for e = 0 to bias_cells - 1 do
      Bytes.set_int32_le bb (4 * e) (P.f32_bits 3 e)
    done;
    Bytes.to_string bb
  in
  let c0 = c_initial d in
  let expected = Bytes.copy c0 in
  C.eval d ~a:(read d a) ~b:(read d b) ~c:(half c0)
    ~bias:(fun off ->
      Int32.float_of_bits (String.get_int32_le bias (4 * Int64.to_int off)))
    ~write:(fun off x ->
      Bytes.set_uint16_le expected
        (2 * Int64.to_int off)
        (Int32.to_int (Int32.shift_right_logical (Int32.bits_of_float x) 16)));
  let* helper =
    Result.map_error Coralnpu_kernels.Kernel_refusal.to_string
      (K.module_ ?mutation d)
  in
  let* call = P.caller d in
  let slot ?(placement = H.Placement.In) bytes =
    Machine_rivet_riscv32_test.Harness_slot.make ~size:bytes ~align:16 placement
  in
  let c0 = Bytes.to_string c0 in
  let* prepared =
    H.prepare ~profile:Machine_rivet_riscv32.Rv32_profile.Rv32imf_zve32f_ilp32f
      ~entry:P.entry ~kernel:[ call; helper ]
      [
        slot (String.length a);
        slot (String.length b);
        slot ~placement:H.Placement.Out (String.length c0);
        slot (String.length bias);
      ]
  in
  let* o =
    H.run ~cpu prepared ~bound:(fun slot_ ->
        match (slot_ : Core.Table_slot.t :> int) with
        | 0 -> Some a
        | 1 -> Some b
        | 2 -> Some c0
        | _ -> Some bias)
  in
  Ok
    (List.assoc (Core.Table_slot.of_int 2) o.H.outputs, Bytes.to_string expected)

let show name r =
  match r with
  | Error e -> Fmt.pr "%s: %s@." name e
  | Ok (got, expected) ->
      if got = expected then Fmt.pr "%s: bitwise@." name
      else
        let first =
          List.find
            (fun e ->
              String.get_uint16_le got e <> String.get_uint16_le expected e)
            (List.init (String.length got / 2) (fun e -> 2 * e))
        in
        Fmt.pr "%s: DIFFERS at halfword %d: %04x, expected %04x@." name
          (first / 2)
          (String.get_uint16_le got first)
          (String.get_uint16_le expected first)

let fused = C.Numerics.Fused_sequential
and ordered = C.Numerics.Ordered

let cases =
  [
    ("f32 ordered 7x29 k63", descriptor ordered ~m:7L ~n:29L ~k:63L, true);
    ("f32 fused 7x29 k63", descriptor fused ~m:7L ~n:29L ~k:63L, true);
    ( "bf16 fused seeded 9x32 k64",
      descriptor ~format:C.Element.Bf16 ~seed:C.Seed.Tensor fused ~m:9L ~n:32L
        ~k:64L,
      false );
    ( "bf16 ordered seeded 7x29 k63",
      descriptor ~format:C.Element.Bf16 ~seed:C.Seed.Tensor ordered ~m:7L ~n:29L
        ~k:63L,
      true );
    ( "f32 fused rows padded 5x40 k7 (row 45)",
      descriptor
        ~c:{ C.Output.batch = 0L; row = 45L; col = 1L }
        fused ~m:5L ~n:40L ~k:7L,
      false );
    ( "f32 ordered seeded columns at 2, 4x33 k5",
      descriptor ~seed:C.Seed.Tensor
        ~c:{ C.Output.batch = 0L; row = 67L; col = 2L }
        ordered ~m:4L ~n:33L ~k:5L,
      false );
    ( "f32 fused batched 3x(4x33) k6 (C batch 140)",
      descriptor ~batch:3L ~a_batch:24L ~b_batch:198L
        ~c:{ C.Output.batch = 140L; row = 33L; col = 1L }
        fused ~m:4L ~n:33L ~k:6L,
      false );
    ( "f32 ordered bias by column 5x96 k7",
      descriptor
        ~epilogue:(C.Epilogue.Bias_col { C.Bias.batch = 0L; stride = 1L })
        ordered ~m:5L ~n:96L ~k:7L,
      false );
    ( "f32 fused bias by row 7x40 k5",
      descriptor
        ~epilogue:(C.Epilogue.Bias_row { C.Bias.batch = 0L; stride = 2L })
        fused ~m:7L ~n:40L ~k:5L,
      false );
    ("f32 fused one row 1x70 k9", descriptor fused ~m:1L ~n:70L ~k:9L, false);
    ( "bf16 ordered seeded pairs 4x96 k8",
      descriptor ~format:C.Element.Bf16 ~seed:C.Seed.Tensor ordered ~m:4L ~n:96L
        ~k:8L,
      false );
    ( "f32 ordered seeded k0 3x5",
      descriptor ~seed:C.Seed.Tensor ordered ~m:3L ~n:5L ~k:0L,
      false );
  ]

let%expect_test "bfloat16 C under qemu" =
  List.iter (fun (name, d, nan) -> show name (run ~nan d)) cases;
  [%expect
    {|
    f32 ordered 7x29 k63: bitwise
    f32 fused 7x29 k63: bitwise
    bf16 fused seeded 9x32 k64: bitwise
    bf16 ordered seeded 7x29 k63: bitwise
    f32 fused rows padded 5x40 k7 (row 45): bitwise
    f32 ordered seeded columns at 2, 4x33 k5: bitwise
    f32 fused batched 3x(4x33) k6 (C batch 140): bitwise
    f32 ordered bias by column 5x96 k7: bitwise
    f32 fused bias by row 7x40 k5: bitwise
    f32 fused one row 1x70 k9: bitwise
    bf16 ordered seeded pairs 4x96 k8: bitwise
    f32 ordered seeded k0 3x5: bitwise |}]

let%expect_test "the matrix engine stores no bfloat16 C" =
  let d = descriptor C.Numerics.Ordered ~m:16L ~n:16L ~k:4L in
  Fmt.pr "zvt supports: %b@."
    (C.Select.supports
       { C.Select.Capabilities.matrix = true; vector = true }
       d C.Select.Engine.Zvt);
  [%expect {| zvt supports: false |}]

(* Linear and bmm products narrowed to bfloat16 as whole bundles: the folded
   copy makes C bfloat16, written in place by the generated function. *)
let%expect_test "bfloat16 products in place under qemu" =
  let module T = Machine_model_test.Model_test in
  let module R = Machine_rivet_riscv32_mir.Rv32_mir_route in
  List.iter
    (fun (numerics, oracle) ->
      List.iter
        (fun (name, g) ->
          T.check ~route:(R.route ~cpu ()) ~contractions:true
            ~pipeline:
              (Ssa_backends.Pipeline.Planned
                 { numerics; target = Ssa_ir.Ssa_target.zve32f128 })
            ~oracle ~input:T.adversarial_input
            ~constant:(fun sg -> T.adversarial ~salt:3 sg)
            ~calls:1
            (Fmt.str "%s, %s" name (Ssa_ir.Ssa_numerics.name numerics))
            g)
        Machine_model_test.Contraction_bf16_out_test.fixtures)
    [
      (Ssa_ir.Ssa_numerics.Fp32_ordered, T.Fp32);
      (Ssa_ir.Ssa_numerics.Fp32_contracted, T.Fp32_contracted);
    ];
  [%expect
    {|
    linear 9x32 k64 bias ->bf16, fp32_ordered (1 invocations): bitwise
    linear bf16 7x29 k63 bias ->bf16, fp32_ordered (1 invocations): bitwise
    bmm bf16 3x7x29 k63 ->bf16, fp32_ordered (1 invocations): bitwise
    linear 9x32 k64 bias ->bf16, fp32_contracted (1 invocations): bitwise
    linear bf16 7x29 k63 bias ->bf16, fp32_contracted (1 invocations): bitwise
    bmm bf16 3x7x29 k63 ->bf16, fp32_contracted (1 invocations): bitwise |}]
