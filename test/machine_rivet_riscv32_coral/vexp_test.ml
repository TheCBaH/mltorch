(* [F32_math.exp] emitted over vector registers ({!Vexpr}): one function that
   loads, evaluates and stores a vector at a time, against [F32_math.Value.exp]
   bit for bit over the cases that tell the staged comparisons apart, with the
   registers the emission needs and the cycles an element takes at each
   register grouping. *)

module R = Machine_rivet_riscv32
module Item = R.Rv32_kernel_item
module Insn = R.Rv32_kernel_insn
module Imm = R.Rv32_kernel_imm
module Vtype = R.Rv32_kernel_vtype
module Label = R.Rv32_kernel_label
module Gpr = R.Rv32_kernel_reg.Gpr
module Vreg = R.Rv32_kernel_reg.Vreg
module Z = Coralnpu_kernels_zvt
module M = F32_math.Make (Z.Vexpr.Ops)
module Fast = F32_math.Make_fast (Z.Vexpr.Ops) (Z.Vexpr.Fast)
module H = Kernel_harness

let insn i = Item.insn i
let name = "vexp"
let imm12 = Imm.Imm12.of_int
let vreg i = Result.get_ok (Vreg.of_index i)

let lmul_of = function
  | 1 -> Vtype.Lmul.M1
  | 2 -> Vtype.Lmul.M2
  | 4 -> Vtype.Lmul.M4
  | _ -> Vtype.Lmul.M8

(* x in a0, the results in a1, the element count in a2 (a multiple of the
   vector length, 4 [lmul]) *)
(* the caller-saved binary32 registers, for constants *)
let temporaries =
  R.Rv32_kernel_reg.Fpr.
    [
      ft0;
      ft1;
      ft2;
      ft3;
      ft4;
      ft5;
      ft6;
      ft7;
      ft8;
      ft9;
      ft10;
      ft11;
      fa0;
      fa1;
      fa2;
      fa3;
      fa4;
      fa5;
      fa6;
      fa7;
    ]

let items ?(exp = M.exp) ?scalars ~lmul () =
  let loop = Label.named "loop" in
  let vl = 4 * lmul in
  let x = Z.Vexpr.input (Z.Vexpr.Input.of_int 0) in
  let input = vreg lmul in
  let free =
    List.filter_map
      (fun i ->
        if i mod lmul = 0 && i <> 0 && i <> lmul then Some (vreg i) else None)
      (List.init 32 Fun.id)
  in
  match
    Z.Vexpr.emit ~lmul:(lmul_of lmul) ~scratch:Gpr.t0 ?scalars ~free
      ~inputs:[| (input, `Consumed) |]
      (exp x)
  with
  | Error e -> Error e
  | Ok plan ->
      let eew = Vtype.Sew.E32 in
      Ok
        ( plan,
          [ Item.text; Item.align 4; Item.export ~name (Label.named name) ]
          @ [ Item.label (Label.named name) ]
          @ plan.Z.Vexpr.Plan.setup
          @ [
              insn (Insn.Li { dst = Gpr.t3; imm = Imm.Li.of_int vl });
              insn
                (Insn.Vsetvli
                   {
                     avl = Vtype.Avl.Reg Gpr.t3;
                     vtype =
                       {
                         Vtype.sew = eew;
                         lmul = lmul_of lmul;
                         tail = Vtype.Policy.Agnostic;
                         mask = Vtype.Policy.Agnostic;
                       };
                   });
              Item.label loop;
              insn (Insn.Vle { eew; dst = input; base = Gpr.a0 });
            ]
          @ plan.Z.Vexpr.Plan.items
          @ [
              insn
                (Insn.Vse { eew; src = plan.Z.Vexpr.Plan.result; base = Gpr.a1 });
              insn
                (Insn.Addi { dst = Gpr.a0; src = Gpr.a0; imm = imm12 (4 * vl) });
              insn
                (Insn.Addi { dst = Gpr.a1; src = Gpr.a1; imm = imm12 (4 * vl) });
              insn (Insn.Addi { dst = Gpr.a2; src = Gpr.a2; imm = imm12 (-vl) });
              insn (Insn.Bnez { src = Gpr.a2; target = loop });
              insn Insn.Ret;
            ] )

let samples =
  let specials =
    [
      neg_infinity;
      -104.;
      -103.99;
      -100.;
      -90.;
      -87.5;
      -87.3;
      -87.;
      -20.;
      -1.;
      -0.5;
      -1e-10;
      -0.;
      0.;
      1e-10;
      0.5;
      1.;
      10.;
      20.;
      87.;
      88.;
      88.7;
      88.72;
      88.73;
      89.;
      89.5;
      100.;
      infinity;
      nan;
      1e-40;
      -1e-40;
      3.4e38;
      -3.4e38;
    ]
  in
  let random =
    List.init
      (1024 - List.length specials)
      (fun i ->
        let h = (i + 1) * 2654435761 land 0x3fffffff in
        (float_of_int (h mod 4001) -. 2200.) /. 20.)
  in
  Array.of_list (List.map F32_math.round32 (specials @ random))

(* [samples] through [exp] on the core at one grouping: the emission and the
   output, or what refused *)
let run ?exp ?scalars ~lmul samples =
  let n = Array.length samples in
  match items ?exp ?scalars ~lmul () with
  | Error e -> Error e
  | Ok (plan, items) -> (
      match Z.Kernel_module.of_items ~zvt:false ~name items with
      | Error e -> Error (Fmt.str "%a" Coralnpu_kernels.Kernel_refusal.pp e)
      | Ok m -> (
          match
            H.run ~symbol:name ~modules:[ m ]
              ~args:[ `Slot 0; `Slot 1; `Imm n ]
              ~inputs:[ H.f32_bytes samples ]
              ~outputs:[ 4 * n ]
              ()
          with
          | Error e -> Error e
          | Ok { outputs = out :: _; cycles; retired; _ } ->
              Ok (plan, H.f32_array out, cycles, retired)
          | Ok _ -> assert false))

(* instructions, peak registers, inputs whose result differs from
   [F32_math.Value.exp] (NaNs alike), cycles *)
let measure ?exp ?scalars ?(samples = samples) lmuls =
  let n = Array.length samples in
  List.iter
    (fun lmul ->
      match run ?exp ?scalars ~lmul samples with
      | Error e -> Fmt.pr "lmul %d: %s@." lmul e
      | Ok (plan, got, cycles, retired) ->
          let wrong =
            Array.fold_left ( + ) 0
              (Array.mapi
                 (fun i x ->
                   if H.same_f32 got.(i) (F32_math.Value.exp x) then 0 else 1)
                 samples)
          in
          Fmt.pr "lmul %d: %d instructions, %d registers at most, %s" lmul
            (List.length plan.Z.Vexpr.Plan.items)
            plan.Z.Vexpr.Plan.peak
            (if wrong = 0 then "all equal" else Fmt.str "%d DIFFER" wrong);
          Cycle_report.pr ", %Ld cycles (%.1f per element)" cycles
            (Int64.to_float cycles /. float_of_int n);
          Fmt.pr ", %Ld retired@." retired)
    lmuls

let%expect_test "exp over vector registers on the core" =
  Fmt.pr "%d inputs@." (Array.length samples);
  measure [ 1; 2; 4 ];
  [%expect
    {|
    1024 inputs
    lmul 1: 352 instructions, 7 registers at most, all equal, 193339 cycles (188.8 per element), 91684 retired
    lmul 2: 352 instructions, 7 registers at most, all equal, 109627 cycles (107.1 per element), 45860 retired
    lmul 4: 352 instructions, 7 registers at most, all equal, 67387 cycles (65.8 per element), 22948 retired |}]

(* The fast pieces ({!Z.Vexpr.Fast}): the same loads, stores and grouping,
   the same samples. *)
let%expect_test "exp with the fast pieces on the core" =
  measure ~exp:Fast.exp [ 1; 2; 4 ];
  [%expect
    {|
    lmul 1: 90 instructions, 6 registers at most, all equal, 62267 cycles (60.8 per element), 24612 retired
    lmul 2: 90 instructions, 6 registers at most, all equal, 32187 cycles (31.4 per element), 12324 retired
    lmul 4: 90 instructions, 6 registers at most, all equal, 17019 cycles (16.6 per element), 6180 retired |}]

(* Where the pieces could part from the sequences: each side of every
   rounding boundary of [t = x log2 e] (k + 1/2 for k in [-151, 129]), the
   clamps, results in the subnormal range, zeros, infinities and NaNs of both
   signs with payloads. Both expressions run on the core and are compared bit
   for bit, NaNs included, and each with [F32_math.Value.exp]. *)
let%expect_test "the fast pieces at their boundaries, bit for bit" =
  let bits = Int32.bits_of_float and of_bits = Int32.float_of_bits in
  let around x =
    let b = bits (F32_math.round32 x) in
    List.map (fun d -> of_bits (Int32.add b (Int32.of_int d))) [ -1; 0; 1 ]
  in
  let halves =
    List.concat_map
      (fun k ->
        around ((float_of_int k +. 0.5) /. 1.44269504088896341)
        @ around ((float_of_int k -. 0.5) /. 1.44269504088896341))
      (List.init 281 (fun i -> i - 151))
  in
  let subnormal =
    List.init 128 (fun i -> -87.3 -. (16.7 *. float_of_int i /. 127.))
  in
  let specials =
    around (-104.) @ around 89. @ around 0x1p-23 @ around (-0x1p-23)
    @ [
        0.;
        -0.;
        infinity;
        neg_infinity;
        nan;
        of_bits 0x7FC00001l;
        of_bits 0xFFC00000l;
        of_bits 0x7F800001l;
        of_bits 0x00000001l;
        of_bits 0x80000001l;
        Float.max_float;
        -.Float.max_float;
      ]
  in
  let xs = List.map F32_math.round32 (halves @ subnormal @ specials) in
  (* a whole number of vectors at every grouping; the count is an [addi]
     immediate, so under 2048 *)
  let pad = (16 - (List.length xs mod 16)) mod 16 in
  let samples = Array.of_list (xs @ List.init pad (fun _ -> 1.)) in
  Fmt.pr "%d inputs@." (Array.length samples);
  List.iter
    (fun lmul ->
      match
        ( run ~lmul samples,
          run ~exp:Fast.exp ~lmul samples,
          run ~exp:Fast.exp ~scalars:temporaries ~lmul samples )
      with
      | Error e, _, _ | _, Error e, _ | _, _, Error e ->
          Fmt.pr "lmul %d: %s@." lmul e
      | Ok (_, reference, _, _), Ok (_, fast, _, _), Ok (_, scalar, _, _) ->
          let count p =
            Array.fold_left ( + ) 0
              (Array.mapi (fun i x -> if p i x then 1 else 0) samples)
          in
          Fmt.pr
            "lmul %d: %d bits differ from the sequences (%d with scalar \
             constants), %d from Value.exp@."
            lmul
            (count (fun i _ -> bits fast.(i) <> bits reference.(i)))
            (count (fun i _ -> bits scalar.(i) <> bits reference.(i)))
            (count (fun i x -> not (H.same_f32 fast.(i) (F32_math.Value.exp x)))))
    [ 1; 4 ];
  [%expect
    {|
    1840 inputs
    lmul 1: 0 bits differ from the sequences (0 with scalar constants), 0 from Value.exp
    lmul 4: 0 bits differ from the sequences (0 with scalar constants), 0 from Value.exp |}]

(* The constants as [.vf] scalars, placed once before the loop, against
   building each at every use (above): both expressions. *)
let%expect_test "exp with its constants in scalar registers" =
  Fmt.pr "sequences:@.";
  measure ~scalars:temporaries [ 4 ];
  Fmt.pr "fast pieces:@.";
  measure ~exp:Fast.exp ~scalars:temporaries [ 1; 2; 4 ];
  [%expect
    {|
    sequences:
    lmul 4: 209 instructions, 7 registers at most, all equal, 58983 cycles (57.6 per element), 13842 retired
    fast pieces:
    lmul 1: 39 instructions, 4 registers at most, all equal, 58464 cycles (57.1 per element), 11595 retired
    lmul 2: 39 instructions, 4 registers at most, all equal, 30176 cycles (29.5 per element), 5835 retired
    lmul 4: 39 instructions, 4 registers at most, all equal, 15968 cycles (15.6 per element), 2955 retired |}]
