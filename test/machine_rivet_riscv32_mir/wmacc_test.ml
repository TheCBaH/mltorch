(* Zvfbfwma's multiply-add in the RVV contraction under qemu: which products
   take it, then a grid of bfloat16 products (row tails, column tails, a
   one-row pair, B by rows and by columns, seeded and biased) at VLEN 128 and
   1024, each bitwise [Contraction.eval]'s and the same bytes as the widened
   function's. A NaN payload in A and an [inf x 0] store the canonical
   0x7FC00000 under both, compared as raw words; a seeded product of no k
   steps moves C's words bit for bit. An A scalar not NaN-boxed reads as the
   canonical NaN, and is caught. *)

module H = Machine_rivet_riscv32.Rv32_harness
module K = Coralnpu_kernels.Rvv_contraction
module C = Contraction
module P = Pair_test

let cpu vlen =
  Fmt.str
    "rv32,d=false,zve32f=true,vlen=%d,elen=32,zfbfmin=true,zvfbfmin=true,zvfbfwma=true,rvv_ta_all_1s=true,rvv_ma_all_1s=true"
    vlen

let halves cells =
  let b = Bytes.create (2 * Array.length cells) in
  Array.iteri (fun e h -> Bytes.set_uint16_le b (2 * e) h) cells;
  Bytes.to_string b

let words cells =
  let b = Bytes.create (4 * Array.length cells) in
  Array.iteri (fun e w -> Bytes.set_int32_le b (4 * e) w) cells;
  Bytes.to_string b

(* The bytes the function leaves in C, A and B given as bfloat16 halves, C's
   initial words and the bias's. *)
let run ?mutation ?(vlen = 128) ~mac d ~a ~b ~c ~bias =
  let ( let* ) = Result.bind in
  let* helper =
    Result.map_error Coralnpu_kernels.Kernel_refusal.to_string
      (K.module_ ?mutation ~mac d)
  in
  let* call = P.caller d in
  let slot ?(placement = H.Placement.In) bytes =
    Machine_rivet_riscv32_test.Harness_slot.make ~size:bytes ~align:16 placement
  in
  let a = halves a and b = halves b and c = words c and bias = words bias in
  let* prepared =
    H.prepare
      ~profile:Machine_rivet_riscv32.Rv32_profile.Rv32imf_zve32f_zvfbfwma_ilp32f
      ~entry:P.entry ~kernel:[ call; helper ]
      [
        slot (String.length a);
        slot (String.length b);
        slot ~placement:H.Placement.Out (String.length c);
        slot (String.length bias);
      ]
  in
  let* o =
    H.run ~cpu:(cpu vlen) prepared ~bound:(fun slot_ ->
        match (slot_ : Core.Table_slot.t :> int) with
        | 0 -> Some a
        | 1 -> Some b
        | 2 -> Some c
        | _ -> Some bias)
  in
  Ok (List.assoc (Core.Table_slot.of_int 2) o.H.outputs)

let bf16_float h = Int32.float_of_bits (Int32.shift_left (Int32.of_int h) 16)

(* [Contraction.eval]'s bytes over the same cells, C's pad kept *)
let expected d ~a ~b ~c ~bias =
  let out = Bytes.of_string (words c) in
  C.eval d
    ~bias:(fun off -> Int32.float_of_bits bias.(Int64.to_int off))
    ~a:(fun off -> bf16_float a.(Int64.to_int off))
    ~b:(fun off -> bf16_float b.(Int64.to_int off))
    ~c:(fun off -> Int32.float_of_bits c.(Int64.to_int off))
    ~write:(fun off x ->
      Bytes.set_int32_le out (4 * Int64.to_int off) (Int32.bits_of_float x));
  Bytes.to_string out

let descriptor ?(seed = C.Seed.Zero) ?(epilogue = C.Epilogue.Identity)
    ?(batch = 1L) ?(b_by_columns = false)
    ?(numerics = C.Numerics.Fused_sequential) ~m ~n ~k () =
  Result.get_ok
    (Err.payload
       (C.make ~epilogue ~batch ~m ~n ~k
          ~a:{ C.Operand.batch = Int64.mul m k; outer = k; k = 1L }
          ~b:
            (if b_by_columns then
               { C.Operand.batch = Int64.mul k n; outer = k; k = 1L }
             else { C.Operand.batch = Int64.mul k n; outer = 1L; k = n })
          ~c:{ C.Output.batch = Int64.mul m n; row = n; col = 1L }
          ~format:C.Element.Bf16 ~seed ~numerics))

(* A's, B's, C's and the bias's cells for [d], C followed by the pad *)
let cells d =
  let i = Int64.to_int in
  let batch = i d.C.batch and m = i d.C.m and n = i d.C.n and k = i d.C.k in
  let out = batch * m * n in
  ( Array.init (batch * m * k) (P.bf16_bits 1),
    Array.init (batch * k * n) (P.bf16_bits 2),
    Array.init (out + P.pad) (fun e ->
        if e < out then P.f32_bits 3 e else P.sentinel),
    Array.init (P.bias_cells d) (P.f32_bits 4) )

let verdict ?mutation ?vlen ~mac d =
  let a, b, c, bias = cells d in
  match run ?mutation ?vlen ~mac d ~a ~b ~c ~bias with
  | Error e -> Error e
  | Ok got -> Ok (got, String.equal got (expected d ~a ~b ~c ~bias))

let name d =
  Fmt.str "%Ldx%Ldx%Ld k%Ld%s" d.C.batch d.C.m d.C.n d.C.k
    (if d.C.b.C.Operand.outer = 1L then "" else " B by columns")

let%expect_test "which products take Zvfbfwma's multiply-add" =
  List.iter
    (fun (label, wmacc, flh, d) ->
      Fmt.pr "%s: %s@." label (K.Mac.name (K.mac ~wmacc ~flh d)))
    [
      ("bf16 fused, approved", true, false, descriptor ~m:3L ~n:32L ~k:8L ());
      ( "bf16 fused, approved with flh",
        true,
        true,
        descriptor ~m:3L ~n:32L ~k:8L () );
      ("bf16 fused, not approved", false, true, descriptor ~m:3L ~n:32L ~k:8L ());
      ( "bf16 ordered, approved",
        true,
        true,
        descriptor ~numerics:C.Numerics.Ordered ~m:3L ~n:32L ~k:8L () );
      ( "f32 fused, approved",
        true,
        true,
        P.descriptor C.Numerics.Fused_sequential ~m:3L ~n:32L ~k:8L );
    ];
  [%expect
    {|
    bf16 fused, approved: wmacc_vf
    bf16 fused, approved with flh: wmacc_vf_flh
    bf16 fused, not approved: widened
    bf16 ordered, approved: widened
    f32 fused, approved: widened |}]

let macs = K.Mac.[ Widened; Wmacc_vf; Wmacc_vf_flh ]

let%expect_test "bfloat16 products under qemu, both multiply-adds" =
  let grid =
    List.concat_map
      (fun m ->
        List.concat_map
          (fun n ->
            List.map (fun k -> descriptor ~m ~n ~k ()) [ 1L; 2L; 3L; 64L ])
          [ 31L; 32L; 33L; 64L; 65L ])
      [ 1L; 2L; 3L; 4L; 5L ]
    @ [
        descriptor ~m:7L ~n:96L ~k:640L ();
        descriptor ~m:1L ~n:640L ~k:65L ();
        descriptor ~b_by_columns:true ~m:4L ~n:33L ~k:17L ();
        descriptor ~b_by_columns:true ~m:1L ~n:65L ~k:16L ();
        descriptor ~batch:2L ~m:3L ~n:40L ~k:9L ();
        descriptor ~seed:C.Seed.Tensor ~m:4L ~n:65L ~k:7L ();
        descriptor
          ~epilogue:(C.Epilogue.Bias_col { C.Bias.batch = 0L; stride = 1L })
          ~m:1L ~n:96L ~k:7L ();
        descriptor
          ~epilogue:(C.Epilogue.Bias_row { C.Bias.batch = 0L; stride = 2L })
          ~m:5L ~n:40L ~k:5L ();
      ]
  in
  List.iter
    (fun vlen ->
      let failures =
        List.filter_map
          (fun d ->
            match List.map (fun mac -> (mac, verdict ~vlen ~mac d)) macs with
            | (_, Ok (w, true)) :: rest
              when List.for_all
                     (function
                       | _, Ok (v, true) -> String.equal w v | _ -> false)
                     rest ->
                None
            | runs ->
                Some
                  (Fmt.str "  %s:%s" (name d)
                     (String.concat ""
                        (List.map
                           (fun (mac, r) ->
                             Fmt.str " %s %s" (K.Mac.name mac)
                               (match r with
                               | Ok (_, ok) -> string_of_bool ok
                               | Error e -> e))
                           runs))))
          grid
      in
      Fmt.pr "vlen %d: %d of %d bitwise, the three equal@." vlen
        (List.length grid - List.length failures)
        (List.length grid);
      List.iter print_endline failures)
    [ 128; 1024 ];
  [%expect
    {|
    vlen 128: 108 of 108 bitwise, the three equal
    vlen 1024: 108 of 108 bitwise, the three equal |}]

(* Raw words: row 0's first A element a NaN with a payload (0x7fc1), row 1's
   an infinity against B's zero row 0; every NaN stored is 0x7FC00000 *)
let%expect_test "NaN rows are canonical under both multiply-adds" =
  let d = descriptor ~m:2L ~n:33L ~k:4L () in
  let a, b, c, bias = cells d in
  a.(0) <- 0x7fc1;
  a.(4) <- 0x7f80;
  Array.fill b 0 33 0;
  List.iter
    (fun mac ->
      match run ~mac d ~a ~b ~c ~bias with
      | Error e -> Fmt.pr "%s: %s@." (K.Mac.name mac) e
      | Ok got ->
          let word e = Bytes.get_int32_le (Bytes.of_string got) (4 * e) in
          Fmt.pr "%s: row 0 %08lx %08lx, row 1 %08lx %08lx@." (K.Mac.name mac)
            (word 0) (word 32) (word 33) (word 65))
    macs;
  [%expect
    {|
    widened: row 0 7fc00000 7fc00000, row 1 7fc00000 7fc00000
    wmacc_vf: row 0 7fc00000 7fc00000, row 1 7fc00000 7fc00000
    wmacc_vf_flh: row 0 7fc00000 7fc00000, row 1 7fc00000 7fc00000 |}]

(* No k steps from C's own words: a quiet NaN with a payload, a signaling
   NaN, -0 and a finite value come back as they were *)
let%expect_test "a seeded product of no k steps moves C's words" =
  let d = descriptor ~seed:C.Seed.Tensor ~m:1L ~n:4L ~k:0L () in
  let c = [| 0x7fc10000l; 0x7f810000l; 0x80000000l; 0x3fc00000l |] in
  List.iter
    (fun mac ->
      match run ~mac d ~a:[||] ~b:[||] ~c ~bias:[| 0l |] with
      | Error e -> Fmt.pr "%s: %s@." (K.Mac.name mac) e
      | Ok got ->
          Fmt.pr "%s:%s@." (K.Mac.name mac)
            (String.concat ""
               (List.init 4 (fun e ->
                    Fmt.str " %08lx"
                      (Bytes.get_int32_le (Bytes.of_string got) (4 * e))))))
    macs;
  [%expect
    {|
    widened: 7fc10000 7f810000 80000000 3fc00000
    wmacc_vf: 7fc10000 7f810000 80000000 3fc00000
    wmacc_vf_flh: 7fc10000 7f810000 80000000 3fc00000 |}]

let%expect_test "an A scalar not NaN-boxed is caught" =
  let d = descriptor ~m:3L ~n:32L ~k:8L () in
  (match verdict ~mutation:K.Mutation.Unboxed_scalar ~mac:K.Mac.Wmacc_vf d with
  | Ok (_, ok) -> Fmt.pr "bitwise: %b@." ok
  | Error e -> Fmt.pr "%s@." e);
  [%expect {| bitwise: false |}]
