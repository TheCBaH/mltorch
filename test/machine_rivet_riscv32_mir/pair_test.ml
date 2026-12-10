(* One-row products as generated RVV functions under qemu, where the function
   runs two whole column tiles side by side: a GEMV and a one-row M tail,
   binary32 and bfloat16, fused and ordered, seeded and with a bias, at VLEN
   128 and 1024. C is followed by a pad of sentinel words, which must survive;
   every output is bitwise [Contraction.eval]'s. Then the two pairing defects,
   each caught: the second tile's B one column on, and the tail paired as a
   whole tile, which writes into the pad. *)

module H = Machine_rivet_riscv32.Rv32_harness
module K = Coralnpu_kernels.Rvv_contraction
module C = Contraction

let entry = "pair_entry"

let caller d =
  let module A = Machine_rivet_riscv32.Rv32_asm in
  A.module_ "pair_caller" (fun () ->
      let i = A.insn and r = A.reg in
      [
        A.text;
        A.align 4;
        A.global entry;
        A.label entry;
        i "addi" [ r "sp"; r "sp"; A.imm (-16) ];
        i "sw" [ r "ra"; A.mem "sp" 12 ];
        i "mv" [ r "t0"; r "a0" ];
        i "lw" [ r "a0"; A.mem "t0" 0 ];
        i "lw" [ r "a1"; A.mem "t0" 4 ];
        i "lw" [ r "a2"; A.mem "t0" 8 ];
        i "lw" [ r "a3"; A.mem "t0" 12 ];
        i "call" [ A.sym (C.symbol d) ];
        i "lw" [ r "ra"; A.mem "sp" 12 ];
        i "addi" [ r "sp"; r "sp"; A.imm 16 ];
        i "li" [ r "a0"; A.imm 0 ];
        i "ret" [];
      ])

let hash seed e = ((seed * 7919) + (e * 104729)) * 2654435761 land 0x3fffffff

(* a binary32 in [1, 2) of either sign, any mantissa: sums round *)
let f32_bits seed e =
  let h = hash seed e in
  Int32.logor
    (Int32.of_int (0x3F80_0000 lor (h land 0x7F_FFFF)))
    (if h land 0x80_0000 = 0 then 0l else Int32.min_int)

(* a bfloat16 near one, any sign *)
let bf16_bits seed e =
  let h = hash seed e in
  ((h land 1) lsl 15)
  lor ((120 + ((h lsr 8) mod 16)) lsl 7)
  lor ((h lsr 1) land 0x7F)

let sentinel = 0x7FC0_DEADl
let pad = 32

let descriptor ?(format = C.Element.F32) ?(seed = C.Seed.Zero)
    ?(epilogue = C.Epilogue.Identity) ?(batch = 1L) numerics ~m ~n ~k =
  Result.get_ok
    (Err.payload
       (C.make ~epilogue ~batch ~m ~n ~k
          ~a:{ C.Operand.batch = Int64.mul m k; outer = k; k = 1L }
          ~b:{ C.Operand.batch = Int64.mul k n; outer = 1L; k = n }
          ~c:{ C.Output.batch = Int64.mul m n; row = n; col = 1L }
          ~format ~seed ~numerics))

let f32_operand seed count =
  let b = Bytes.create (4 * count) in
  for e = 0 to count - 1 do
    Bytes.set_int32_le b (4 * e) (f32_bits seed e)
  done;
  (Bytes.to_string b, fun off -> Int32.float_of_bits (f32_bits seed off))

let operand d seed count =
  match d.C.format with
  | C.Element.Bf16 ->
      let b = Bytes.create (2 * count) in
      for e = 0 to count - 1 do
        Bytes.set_uint16_le b (2 * e) (bf16_bits seed e)
      done;
      ( Bytes.to_string b,
        fun off ->
          Int32.float_of_bits
            (Int32.shift_left (Int32.of_int (bf16_bits seed off)) 16) )
  | C.Element.F32 | C.Element.I8 _ -> f32_operand seed count

let bias_cells d =
  let at (b : C.Bias.t) extent =
    1
    + (Int64.to_int (Int64.pred d.C.batch) * Int64.to_int b.C.Bias.batch)
    + ((extent - 1) * Int64.to_int b.C.Bias.stride)
  in
  match d.C.epilogue with
  | C.Epilogue.Identity -> 1
  | C.Epilogue.Bias_col b -> at b (Int64.to_int d.C.n)
  | C.Epilogue.Bias_row b -> at b (Int64.to_int d.C.m)

type verdict = Bitwise | Differs_in_c | Differs_in_pad

let run ?mutation ?(vlen = 128) d =
  let batch = Int64.to_int d.C.batch in
  let m = Int64.to_int d.C.m and n = Int64.to_int d.C.n in
  let k = Int64.to_int d.C.k in
  let cells = batch * m * n in
  let a, read_a = operand d 1 (batch * m * k)
  and b, read_b = operand d 2 (batch * k * n)
  and bias, read_bias = f32_operand 4 (bias_cells d) in
  (* C's seed (when it is one) and then the pad *)
  let filled = Bytes.create (4 * (cells + pad)) in
  for e = 0 to cells + pad - 1 do
    Bytes.set_int32_le filled (4 * e)
      (if e < cells then f32_bits 3 e else sentinel)
  done;
  let expected = Bytes.copy filled in
  C.eval d
    ~bias:(fun off -> read_bias (Int64.to_int off))
    ~a:(fun off -> read_a (Int64.to_int off))
    ~b:(fun off -> read_b (Int64.to_int off))
    ~c:(fun off -> Int32.float_of_bits (f32_bits 3 (Int64.to_int off)))
    ~write:(fun off x ->
      Bytes.set_int32_le expected (4 * Int64.to_int off) (Int32.bits_of_float x));
  let ( let* ) = Result.bind in
  let* helper =
    Result.map_error Coralnpu_kernels.Kernel_refusal.to_string
      (K.module_ ?mutation d)
  in
  let* call = caller d in
  let slot ?(placement = H.Placement.In) bytes =
    Machine_rivet_riscv32_test.Harness_slot.make ~size:bytes ~align:16 placement
  in
  let* prepared =
    H.prepare ~profile:Machine_rivet_riscv32.Rv32_profile.Rv32imf_zve32f_ilp32f
      ~entry ~kernel:[ call; helper ]
      [
        slot (String.length a);
        slot (String.length b);
        slot ~placement:H.Placement.Out (Bytes.length filled);
        slot (String.length bias);
      ]
  in
  let* o =
    H.run
      ~cpu:
        (Fmt.str
           "rv32,d=false,zve32f=true,vlen=%d,elen=32,rvv_ta_all_1s=true,rvv_ma_all_1s=true"
           vlen) prepared ~bound:(fun slot_ ->
        match (slot_ : Core.Table_slot.t :> int) with
        | 0 -> Some a
        | 1 -> Some b
        | 2 -> Some (Bytes.to_string filled)
        | _ -> Some bias)
  in
  let got = List.assoc (Core.Table_slot.of_int 2) o.H.outputs in
  let want = Bytes.to_string expected in
  Ok
    (if got = want then Bitwise
     else if String.sub got 0 (4 * cells) = String.sub want 0 (4 * cells) then
       Differs_in_pad
     else Differs_in_c)

let show name = function
  | Ok Bitwise -> Fmt.pr "%s: bitwise@." name
  | Ok Differs_in_c -> Fmt.pr "%s: DIFFERS in C@." name
  | Ok Differs_in_pad -> Fmt.pr "%s: DIFFERS in the pad@." name
  | Error e -> Fmt.pr "%s: %s@." name e

let name d =
  Fmt.str "%Ldx%Ld k%Ld %s %s" d.C.m d.C.n d.C.k
    (C.Element.name d.C.format)
    (C.Numerics.name d.C.numerics)

(* Under [Fused_sequential] (three-row groups) M = 1, 4 (a one-row tail) and
   5 (a two-row tail, unpaired) at every N around the tile and every K; under
   [Ordered] (two-row groups) M = 1 and 3; bfloat16 operands under both. *)
let fixtures =
  let grid numerics ms ns =
    List.concat_map
      (fun m ->
        List.concat_map
          (fun n ->
            List.map (fun k -> descriptor numerics ~m ~n ~k) [ 1L; 64L; 640L ])
          ns)
      ms
  in
  grid C.Numerics.Fused_sequential [ 1L; 4L; 5L ]
    [ 31L; 32L; 33L; 63L; 64L; 65L; 96L ]
  @ grid C.Numerics.Ordered [ 1L; 3L ] [ 33L; 64L; 65L ]
  @ List.map
      (fun numerics ->
        descriptor ~format:C.Element.Bf16 numerics ~m:1L ~n:65L ~k:64L)
      C.Numerics.[ Fused_sequential; Ordered ]

let%expect_test "one-row fixtures under qemu" =
  List.iter
    (fun vlen ->
      let results = List.map (fun d -> (d, run ~vlen d)) fixtures in
      Fmt.pr "vlen %d: %d of %d bitwise@." vlen
        (List.length
           (List.filter (function _, Ok Bitwise -> true | _ -> false) results))
        (List.length results);
      List.iter
        (function
          | _, Ok Bitwise -> () | d, r -> show (Fmt.str "  %s" (name d)) r)
        results)
    [ 128; 1024 ];
  [%expect {|
    vlen 128: 83 of 83 bitwise
    vlen 1024: 83 of 83 bitwise |}]

(* The paired group's other paths: C's words as the seed, a bias by column
   (two tiles' worth from the frame) and by row, per batch. *)
let%expect_test "seeded and biased one-row products under qemu" =
  let col batch stride = C.Epilogue.Bias_col { C.Bias.batch; stride }
  and row batch stride = C.Epilogue.Bias_row { C.Bias.batch; stride } in
  List.iter
    (fun (label, d) -> show label (run d))
    [
      ( "seeded bf16 1x65 k64",
        descriptor ~format:C.Element.Bf16 ~seed:C.Seed.Tensor
          C.Numerics.Fused_sequential ~m:1L ~n:65L ~k:64L );
      ( "seeded f32 ordered 3x96 k7",
        descriptor ~seed:C.Seed.Tensor C.Numerics.Ordered ~m:3L ~n:96L ~k:7L );
      ( "by column 1x96 k7",
        descriptor ~epilogue:(col 0L 1L) C.Numerics.Fused_sequential ~m:1L
          ~n:96L ~k:7L );
      ( "by column at stride 2, 4x65 k5",
        descriptor ~epilogue:(col 0L 2L) C.Numerics.Fused_sequential ~m:4L
          ~n:65L ~k:5L );
      ( "by column per batch, 2x(1x129) k6",
        descriptor ~batch:2L ~epilogue:(col 129L 1L) C.Numerics.Ordered ~m:1L
          ~n:129L ~k:6L );
      ( "by row, 4x96 k5",
        descriptor ~epilogue:(row 0L 1L) C.Numerics.Fused_sequential ~m:4L
          ~n:96L ~k:5L );
      ( "by row at stride 3 per batch, 2x(3x64) k4",
        descriptor ~batch:2L ~epilogue:(row 9L 3L) C.Numerics.Ordered ~m:3L
          ~n:64L ~k:4L );
    ];
  [%expect
    {|
    seeded bf16 1x65 k64: bitwise
    seeded f32 ordered 3x96 k7: bitwise
    by column 1x96 k7: bitwise
    by column at stride 2, 4x65 k5: bitwise
    by column per batch, 2x(1x129) k6: bitwise
    by row, 4x96 k5: bitwise
    by row at stride 3 per batch, 2x(3x64) k4: bitwise |}]

let%expect_test "pairing defects are caught under qemu" =
  List.iter
    (fun (label, mutation, d) -> show label (run ~mutation d))
    K.Mutation.
      [
        ( "B skewed, fused 1x64 k64",
          Pair_skew,
          descriptor C.Numerics.Fused_sequential ~m:1L ~n:64L ~k:64L );
        ( "B skewed, ordered 3x65 k64",
          Pair_skew,
          descriptor C.Numerics.Ordered ~m:3L ~n:65L ~k:64L );
        ( "B skewed, bf16 1x65 k64",
          Pair_skew,
          descriptor ~format:C.Element.Bf16 C.Numerics.Fused_sequential ~m:1L
            ~n:65L ~k:64L );
        ( "tail paired, fused 1x65 k64",
          Pair_tail,
          descriptor C.Numerics.Fused_sequential ~m:1L ~n:65L ~k:64L );
      ];
  [%expect
    {|
    B skewed, fused 1x64 k64: DIFFERS in C
    B skewed, ordered 3x65 k64: DIFFERS in C
    B skewed, bf16 1x65 k64: DIFFERS in C
    tail paired, fused 1x65 k64: DIFFERS in the pad |}]
