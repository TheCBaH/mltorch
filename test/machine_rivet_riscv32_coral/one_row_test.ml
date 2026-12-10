(* One-row products of the RVV function on Coral, called directly: a GEMV and
   a one-row M tail, where the function runs two column tiles side by side.
   C is followed by a pad of sentinel words, which must survive. Every fixture
   on MPACT (mpact-m3) and on the RTL vector core (rvv-core-mini-highmem-axi),
   bitwise against the descriptor's reference; then the one-row shapes on the
   RTL with operands in DTCM and in RAM, with their cycles. *)

module A = Machine_rivet_riscv32.Rv32_asm
module C = Contraction
module L = Coral_layout

let dir = Sys.getenv "CORALNPU_DATA"
let entry = "one_row_entry"

let caller d =
  A.module_ "one_row_caller" (fun () ->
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

let descriptor ?(format = C.Element.F32) numerics ~m ~n ~k =
  Result.get_ok
    (Err.payload
       (C.make ~epilogue:C.Epilogue.Identity ~batch:1L ~m ~n ~k
          ~a:{ C.Operand.batch = 0L; outer = k; k = 1L }
          ~b:{ C.Operand.batch = 0L; outer = 1L; k = n }
          ~c:{ C.Output.batch = 0L; row = n; col = 1L }
          ~format ~seed:C.Seed.Zero ~numerics))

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
  | C.Element.F32 | C.Element.I8 _ ->
      let b = Bytes.create (4 * count) in
      for e = 0 to count - 1 do
        Bytes.set_int32_le b (4 * e) (f32_bits seed e)
      done;
      (Bytes.to_string b, fun off -> Int32.float_of_bits (f32_bits seed off))

(* [Ok (bitwise, cycles)] for C and its pad against the reference *)
let run ~configuration ?(home = L.Home.Any) d =
  let m = Int64.to_int d.C.m and n = Int64.to_int d.C.n in
  let k = Int64.to_int d.C.k in
  let size = C.Element.bytes d.C.format |> Int64.to_int in
  let a, read_a = operand d 1 (m * k) and b, read_b = operand d 2 (n * k) in
  let filled = Bytes.create (4 * ((m * n) + pad)) in
  for e = 0 to (m * n) + pad - 1 do
    Bytes.set_int32_le filled (4 * e) sentinel
  done;
  let expected = Bytes.copy filled in
  C.eval d
    ~a:(fun off -> read_a (Int64.to_int off))
    ~b:(fun off -> read_b (Int64.to_int off))
    ~c:(fun _ -> 0.)
    ~write:(fun off x ->
      Bytes.set_int32_le expected (4 * Int64.to_int off) (Int32.bits_of_float x));
  let ( let* ) = Result.bind in
  let* profile =
    Result.map_error
      (Fmt.str "%a" Coral_profile.pp_error)
      (Err.payload (Coral_profile.load ~dir configuration))
  in
  let* helper =
    Result.map_error Coralnpu_kernels.Kernel_refusal.to_string
      (Coralnpu_kernels.Rvv_contraction.module_ d)
  in
  let* call = caller d in
  let slot placement bytes =
    { L.Slot.align = 16L; home; placement; size = Int64.of_int bytes }
  in
  let* image =
    Result.map_error
      (Fmt.str "%a" Coral_image.pp_error)
      (Err.payload
         (Coral_image.build
            ~rv32_profile:
              Machine_rivet_riscv32.Rv32_profile.Rv32imf_zve32f_ilp32f profile
            ~entry ~kernel:[ call; helper ]
            [
              slot L.Placement.In (size * m * k);
              slot L.Placement.In (size * n * k);
              slot L.Placement.In_out (Bytes.length filled);
            ]))
  in
  let* o =
    Result.map_error
      (Fmt.str "%a" Coral_run.Run_error.pp)
      (Err.payload
         (Coral_run.run ~deadline:Deadline.seconds
            ~flags:
              (* MPACT has no cycle limit to raise *)
              (if String.starts_with ~prefix:"mpact" configuration then []
               else [ "--cycles=50000000" ])
            ~dir image
            ~bound:(fun slot_ ->
              match (slot_ : Core.Table_slot.t :> int) with
              | 0 -> Some a
              | 1 -> Some b
              | _ -> Some (Bytes.to_string filled))))
  in
  Ok
    ( List.assoc (Core.Table_slot.of_int 2) o.Coral_run.outputs
      = Bytes.to_string expected,
      o.Coral_run.mcycle )

let name d =
  Fmt.str "%Ldx%Ld k%Ld %s %s" d.C.m d.C.n d.C.k
    (C.Element.name d.C.format)
    (C.Numerics.name d.C.numerics)

(* The fixtures: under [Fused_sequential] (three-row groups) M = 1, 4 (a
   one-row tail) and 5 (a two-row tail, which runs unpaired) at every N
   around the tile and every K; under [Ordered] (two-row groups) M = 1 and 3;
   bfloat16 operands under both. *)
let fixtures =
  List.concat_map
    (fun m ->
      List.concat_map
        (fun n ->
          List.map
            (fun k -> descriptor C.Numerics.Fused_sequential ~m ~n ~k)
            [ 1L; 64L; 640L ])
        [ 31L; 32L; 33L; 63L; 64L; 65L; 96L ])
    [ 1L; 4L; 5L ]
  @ List.concat_map
      (fun m ->
        List.concat_map
          (fun n ->
            List.map
              (fun k -> descriptor C.Numerics.Ordered ~m ~n ~k)
              [ 1L; 64L; 640L ])
          [ 33L; 64L; 65L ])
      [ 1L; 3L ]
  @ List.map
      (fun numerics ->
        descriptor ~format:C.Element.Bf16 numerics ~m:1L ~n:65L ~k:64L)
      C.Numerics.[ Fused_sequential; Ordered ]

let%expect_test "one-row fixtures on MPACT and the RTL" =
  List.iter
    (fun configuration ->
      let results = List.map (fun d -> (d, run ~configuration d)) fixtures in
      let bitwise =
        List.filter (function _, Ok (true, _) -> true | _ -> false) results
      in
      Fmt.pr "%s: %d of %d bitwise@." configuration (List.length bitwise)
        (List.length results);
      List.iter
        (function
          | _, Ok (true, _) -> ()
          | d, Ok (false, _) -> Fmt.pr "  %s: DIFFERS@." (name d)
          | d, Error e -> Fmt.pr "  %s: %s@." (name d) e)
        results)
    [ "mpact-m3"; "rvv-core-mini-highmem-axi" ];
  [%expect
    {|
    mpact-m3: 83 of 83 bitwise
    rvv-core-mini-highmem-axi: 83 of 83 bitwise |}]

(* The one-row shapes measured: GEMVs at and between whole tile pairs, and a
   one-row tail under a three-row group, each in DTCM and in RAM. *)
let%expect_test "one-row products on the RTL" =
  List.iter
    (fun d ->
      List.iter
        (fun (where, home) ->
          match run ~configuration:"rvv-core-mini-highmem-axi" ~home d with
          | Ok (exact, cycles) ->
              Fmt.pr "%s, %s: %s" (name d) where
                (if exact then "bitwise" else "DIFFERS");
              Cycle_report.pr ", %Ld cycles" cycles;
              Fmt.pr "@."
          | Error e -> Fmt.pr "%s, %s: %s@." (name d) where e)
        [ ("dtcm", L.Home.Dtcm); ("ram", L.Home.Ram) ])
    [
      descriptor C.Numerics.Fused_sequential ~m:1L ~n:64L ~k:640L;
      descriptor C.Numerics.Fused_sequential ~m:1L ~n:65L ~k:640L;
      descriptor C.Numerics.Fused_sequential ~m:1L ~n:96L ~k:640L;
      descriptor C.Numerics.Fused_sequential ~m:1L ~n:256L ~k:256L;
      descriptor C.Numerics.Fused_sequential ~m:4L ~n:96L ~k:640L;
      descriptor C.Numerics.Ordered ~m:1L ~n:64L ~k:640L;
      descriptor C.Numerics.Ordered ~m:3L ~n:96L ~k:640L;
      descriptor ~format:C.Element.Bf16 C.Numerics.Fused_sequential ~m:1L
        ~n:256L ~k:256L;
    ];
  [%expect
    {|
    1x64 k640 f32 fused_sequential, dtcm: bitwise, 14827 cycles
    1x64 k640 f32 fused_sequential, ram: bitwise, 18689 cycles
    1x65 k640 f32 fused_sequential, dtcm: bitwise, 20282 cycles
    1x65 k640 f32 fused_sequential, ram: bitwise, 26068 cycles
    1x96 k640 f32 fused_sequential, dtcm: bitwise, 23160 cycles
    1x96 k640 f32 fused_sequential, ram: bitwise, 29593 cycles
    1x256 k256 f32 fused_sequential, dtcm: bitwise, 23731 cycles
    1x256 k256 f32 fused_sequential, ram: bitwise, 29963 cycles
    4x96 k640 f32 fused_sequential, dtcm: bitwise, 59806 cycles
    4x96 k640 f32 fused_sequential, ram: bitwise, 81692 cycles
    1x64 k640 f32 ordered, dtcm: bitwise, 15476 cycles
    1x64 k640 f32 ordered, ram: bitwise, 18698 cycles
    3x96 k640 f32 ordered, dtcm: bitwise, 72596 cycles
    3x96 k640 f32 ordered, ram: bitwise, 77845 cycles
    1x256 k256 bf16 fused_sequential, dtcm: bitwise, 24812 cycles
    1x256 k256 bf16 fused_sequential, ram: bitwise, 25952 cycles |}]
