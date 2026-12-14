open Machine_rivet_riscv32
module K = Rv32_kernel
module Item = Rv32_kernel_item
module Insn = Rv32_kernel_insn
module Imm = Rv32_kernel_imm
module Label = Rv32_kernel_label
module Lower = Rv32_kernel_lower
module Vtype = Rv32_kernel_vtype
open Rv32_kernel_reg

let finalize ~name items =
  match Err.payload (K.finalize ~name items) with
  | Ok k -> k
  | Error e -> Fmt.failwith "%a" K.pp_error e

let imm12 = Imm.Imm12.of_int

let vtype sew lmul =
  {
    Vtype.sew;
    lmul;
    tail = Vtype.Policy.Agnostic;
    mask = Vtype.Policy.Agnostic;
  }

(* One sample of each variant beside the form [Rv32_asm] makes for it. *)
let samples =
  let open Rv32_asm in
  let loop = Label.named "loop" in
  [
    ( Insn.Add { dst = Gpr.a0; lhs = Gpr.a1; rhs = Gpr.t3 },
      insn "add" [ reg "a0"; reg "a1"; reg "t3" ] );
    ( Addi { dst = Gpr.a1; src = Gpr.a1; imm = imm12 (-1) },
      insn "addi" [ reg "a1"; reg "a1"; imm (-1) ] );
    ( Andi { dst = Gpr.t1; src = Gpr.t0; imm = imm12 2 },
      insn "andi" [ reg "t1"; reg "t0"; imm 2 ] );
    ( Beqz { src = Gpr.t1; target = loop },
      insn "beqz" [ reg "t1"; sym ".Lk_loop" ] );
    ( Bnez { src = Gpr.a1; target = loop },
      insn "bnez" [ reg "a1"; sym ".Lk_loop" ] );
    (Call { target = loop }, insn "jal" [ reg "ra"; sym ".Lk_loop" ]);
    ( Csrr { dst = Gpr.t2; csr = Insn.Csr.Mcycle },
      insn "csrr" [ reg "t2"; imm 0xB00 ] );
    ( Csrw { csr = Insn.Csr.Frm; src = Gpr.t1 },
      insn "csrw" [ imm 0x002; reg "t1" ] );
    ( Fcvt_bf16_s { dst = Fpr.fa1; src = Fpr.fa0 },
      insn "fcvt.bf16.s" [ reg "fa1"; reg "fa0" ] );
    ( Fcvt_s_bf16 { dst = Fpr.fa2; src = Fpr.fa1 },
      insn "fcvt.s.bf16" [ reg "fa2"; reg "fa1" ] );
    (Fence, insn "fence" [ sym "rw"; sym "rw" ]);
    (Fence_i, insn "fence.i" []);
    (J { target = loop }, insn "j" [ sym ".Lk_loop" ]);
    (Jalr { base = Gpr.t4 }, insn "jalr" [ reg "ra"; mem "t4" 0 ]);
    (La { dst = Gpr.s8; target = loop }, insn "la" [ reg "s8"; sym ".Lk_loop" ]);
    ( Flh { dst = Fpr.fa0; base = Gpr.a1; offset = imm12 2 },
      insn "flh" [ reg "fa0"; mem "a1" 2 ] );
    ( Flw { dst = Fpr.fa4; base = Gpr.a1; offset = imm12 8 },
      insn "flw" [ reg "fa4"; mem "a1" 8 ] );
    ( Fmv_x_w { dst = Gpr.a3; src = Fpr.fa2 },
      insn "fmv.x.w" [ reg "a3"; reg "fa2" ] );
    (Li { dst = Gpr.a0; imm = Imm.Li.of_int 7 }, insn "li" [ reg "a0"; imm 7 ]);
    ( Lui { dst = Gpr.t3; imm = Imm.U20.of_int 1 },
      insn "lui" [ reg "t3"; imm 1 ] );
    ( Lw { dst = Gpr.s1; base = Gpr.a0; offset = imm12 4 },
      insn "lw" [ reg "s1"; mem "a0" 4 ] );
    (Mv { dst = Gpr.a2; src = Gpr.s1 }, insn "mv" [ reg "a2"; reg "s1" ]);
    (Ret, insn "ret" []);
    ( Srli { dst = Gpr.t3; src = Gpr.a4; shamt = Imm.Shamt.of_int 8 },
      insn "srli" [ reg "t3"; reg "a4"; imm 8 ] );
    ( Sub { dst = Gpr.t3; lhs = Gpr.t3; rhs = Gpr.t2 },
      insn "sub" [ reg "t3"; reg "t3"; reg "t2" ] );
    ( Sw { src = Gpr.s0; base = Gpr.sp; offset = imm12 0 },
      insn "sw" [ reg "s0"; mem "sp" 0 ] );
    ( Valu { op = Insn.Alu_op.Vfdiv; dst = Vreg.v4; a = Vreg.v8; b = Vreg.v12 },
      insn "vfdiv.vv" [ reg "v4"; reg "v8"; reg "v12" ] );
    ( Valu { op = Insn.Alu_op.Vfmax; dst = Vreg.v4; a = Vreg.v8; b = Vreg.v12 },
      insn "vfmax.vv" [ reg "v4"; reg "v8"; reg "v12" ] );
    ( Valu { op = Insn.Alu_op.Vfsub; dst = Vreg.v4; a = Vreg.v8; b = Vreg.v12 },
      insn "vfsub.vv" [ reg "v4"; reg "v8"; reg "v12" ] );
    ( Vand_vi { dst = Vreg.v4; src = Vreg.v8; imm = Imm.Simm5.of_int 1 },
      insn "vand.vi" [ reg "v4"; reg "v8"; imm 1 ] );
    ( Vf { op = Insn.Vf_op.Vfrsub; dst = Vreg.v4; a = Vreg.v8; scalar = Fpr.ft3 },
      insn "vfrsub.vf" [ reg "v4"; reg "v8"; reg "ft3" ] );
    ( Vfmerge_vfm { dst = Vreg.v4; otherwise = Vreg.v8; scalar = Fpr.ft1 },
      insn "vfmerge.vfm" [ reg "v4"; reg "v8"; reg "ft1"; reg "v0" ] );
    ( Vfmv_v_f { dst = Vreg.v12; src = Fpr.fa2 },
      insn "vfmv.v.f" [ reg "v12"; reg "fa2" ] );
    ( Vmcmp_vf
        { cmp = Insn.Cmp_vf.Fgt; dst = Vreg.v0; a = Vreg.v8; scalar = Fpr.ft2 },
      insn "vmfgt.vf" [ reg "v0"; reg "v8"; reg "ft2" ] );
    ( Fmv_w_x { dst = Fpr.ft0; src = Gpr.t0 },
      insn "fmv.w.x" [ reg "ft0"; reg "t0" ] );
    ( Vfcvt { op = Insn.Cvt_op.F_x; dst = Vreg.v4; src = Vreg.v8 },
      insn "vfcvt.f.x.v" [ reg "v4"; reg "v8" ] );
    ( Vfcvt { op = Insn.Cvt_op.Rtz_x_f; dst = Vreg.v8; src = Vreg.v8 },
      insn "vfcvt.rtz.x.f.v" [ reg "v8"; reg "v8" ] );
    ( Vfmacc_vf { acc = Vreg.v8; scalar = Fpr.fa4; src = Vreg.v0 },
      insn "vfmacc.vf" [ reg "v8"; reg "fa4"; reg "v0" ] );
    ( Vfncvtbf16 { dst = Vreg.v4; src = Vreg.v8 },
      insn "vfncvtbf16.f.f.w" [ reg "v4"; reg "v8" ] );
    ( Vfwcvtbf16 { dst = Vreg.v8; src = Vreg.v4 },
      insn "vfwcvtbf16.f.f.v" [ reg "v8"; reg "v4" ] );
    ( Vfwmaccbf16_vf { acc = Vreg.v8; scalar = Fpr.fa0; src = Vreg.v0 },
      insn "vfwmaccbf16.vf" [ reg "v8"; reg "fa0"; reg "v0" ] );
    ( Vle { eew = Vtype.Sew.E16; dst = Vreg.v4; base = Gpr.a3 },
      insn "vle16.v" [ reg "v4"; mem "a3" 0 ] );
    ( Vmacc_vx { acc = Vreg.v8; scalar = Gpr.a4; src = Vreg.v0 },
      insn "vmacc.vx" [ reg "v8"; reg "a4"; reg "v0" ] );
    ( Vmcmp { cmp = Insn.Cmp.Feq; dst = Vreg.v0; a = Vreg.v8; b = Vreg.v12 },
      insn "vmfeq.vv" [ reg "v0"; reg "v8"; reg "v12" ] );
    ( Vmcmp { cmp = Insn.Cmp.Flt; dst = Vreg.v0; a = Vreg.v8; b = Vreg.v12 },
      insn "vmflt.vv" [ reg "v0"; reg "v8"; reg "v12" ] );
    ( Vmerge_vvm { dst = Vreg.v4; otherwise = Vreg.v8; chosen = Vreg.v12 },
      insn "vmerge.vvm" [ reg "v4"; reg "v8"; reg "v12"; reg "v0" ] );
    ( Vmv_v_i { dst = Vreg.v16; imm = Imm.Simm5.zero },
      insn "vmv.v.i" [ reg "v16"; imm 0 ] );
    ( Vmv_v_x { dst = Vreg.v8; src = Gpr.t1 },
      insn "vmv.v.x" [ reg "v8"; reg "t1" ] );
    ( Vnsrl_wi { dst = Vreg.v4; src = Vreg.v8; shamt = Imm.Shamt.of_int 16 },
      insn "vnsrl.wi" [ reg "v4"; reg "v8"; imm 16 ] );
    ( Vse { eew = Vtype.Sew.E32; src = Vreg.v16; base = Gpr.a7 },
      insn "vse32.v" [ reg "v16"; mem "a7" 0 ] );
    ( Vsetvli
        {
          avl = Vtype.Avl.Reg Gpr.t6;
          vtype = vtype Vtype.Sew.E16 Vtype.Lmul.M4;
        },
      insn "vsetvli"
        [ reg "zero"; reg "t6"; sym "e16"; sym "m4"; sym "ta"; sym "ma" ] );
    ( Vsetvli
        {
          avl = Vtype.Avl.Vlmax { vl = Gpr.t0 };
          vtype = vtype Vtype.Sew.E8 Vtype.Lmul.M2;
        },
      insn "vsetvli"
        [ reg "t0"; reg "zero"; sym "e8"; sym "m2"; sym "ta"; sym "ma" ] );
    ( Vsll_vi { dst = Vreg.v4; src = Vreg.v8; shamt = Imm.Shamt.of_int 23 },
      insn "vsll.vi" [ reg "v4"; reg "v8"; imm 23 ] );
    ( Vsse { eew = Vtype.Sew.E8; src = Vreg.v0; base = Gpr.a5; stride = Gpr.t6 },
      insn "vsse8.v" [ reg "v0"; mem "a5" 0; reg "t6" ] );
    ( Vsrl_vi { dst = Vreg.v4; src = Vreg.v8; shamt = Imm.Shamt.of_int 16 },
      insn "vsrl.vi" [ reg "v4"; reg "v8"; imm 16 ] );
    ( Vv { op = Insn.Vv_op.Vadd; dst = Vreg.v16; a = Vreg.v8; b = Vreg.v12 },
      insn "vadd.vv" [ reg "v16"; reg "v8"; reg "v12" ] );
    ( Vwmacc_vx { acc = Vreg.v16; scalar = Gpr.t4; src = Vreg.v4 },
      insn "vwmacc.vx" [ reg "v16"; reg "t4"; reg "v4" ] );
  ]

let rivet_string = function
  | Rivet_asm_core.Normalized_ast.Instruction { insn; _ } ->
      Fmt.str "%a" Rivet_riscv32_encode.Instruction.pp insn
  | _ -> assert false

let lower_profile = Rv32_profile.Rv32imf_zve32f_zvfbfwma_ilp32f

let lower ?(profile = lower_profile) items =
  Err.payload (Lower.module_ ~profile (finalize ~name:"k" items))

(* Variant-level equivalence, independent of the peak kernels. *)
let%expect_test "each variant lowers to the form Rv32_asm makes" =
  List.iter
    (fun (typed, expected) ->
      let items = [ Item.label (Label.named "loop"); Item.insn typed ] in
      match lower items with
      | Error e -> Fmt.pr "REFUSED: %a@." Lower.pp_error e
      | Ok m -> (
          match m.Rivet_asm_core.Normalized_ast.items with
          | [ _; got ] ->
              if rivet_string got <> rivet_string expected then
                Fmt.pr "DIFFERS: %s vs %s@." (rivet_string got)
                  (rivet_string expected)
          | _ -> Fmt.pr "unexpected module shape@."))
    samples;
  Fmt.pr "%d variants compared@." (List.length samples);
  [%expect {| 57 variants compared |}]

let bf16 =
  [
    Item.insn
      (Insn.Vfwmaccbf16_vf { acc = Vreg.v8; scalar = Fpr.fa0; src = Vreg.v0 });
  ]

let%expect_test "a profile refusal is the item's, with Rivet's feature kind" =
  (match
     lower ~profile:Rv32_profile.Rv32imf_zve32f_ilp32f
       (Item.note "bf16 step" :: bf16)
   with
  | Ok _ -> Fmt.pr "lowered@."
  | Error e -> Fmt.pr "%a@." Lower.pp_error e);
  (match lower bf16 with
  | Ok _ -> Fmt.pr "lowered under the BF16 profile@."
  | Error e -> Fmt.pr "%a@." Lower.pp_error e);
  [%expect
    {|
    item 1 (bf16 step): vfwmaccbf16.vf requires feature zvfbfwma, which is not enabled
    lowered under the BF16 profile |}]

let%expect_test "the error's detection origin is Rivet's, not the adapter's" =
  (match
     Lower.module_ ~profile:Rv32_profile.Rv32imf_zve32f_ilp32f
       (finalize ~name:"k" bf16)
   with
  | Ok _ -> Fmt.pr "lowered@."
  | Error e ->
      let origin = Err.Error.origin e in
      let source =
        Option.bind origin Err.Origin.source
        |> Option.map (Fmt.str "%a" Err.Source.pp)
      in
      Fmt.pr "%s@." (Option.value source ~default:"no source"));
  [%expect {| targets/riscv_family/rivet_riscv_family_encode.ml:499:25-32 |}]

let plan items =
  match lower items with
  | Error e -> Fmt.pr "lower: %a@." Lower.pp_error e
  | Ok m -> (
      match
        Err.payload (Rv32_image.plan ~profile:lower_profile ~entry:"e" [ m ])
      with
      | Error e -> Fmt.pr "plan: %a@." Rv32_image.Error.pp e
      | Ok laid -> (
          match Err.payload (Rv32_image.bind ~base:0x10000L laid) with
          | Ok _ -> Fmt.pr "bound@."
          | Error e -> Fmt.pr "bind: %a@." Rv32_image.Error.pp e))

let entry =
  [
    Item.text;
    Item.export ~name:"e" (Label.named "e");
    Item.label (Label.named "e");
  ]

(* Two things only the image planner can see. The encoder does not check a
   vector register group against LMUL (v1 at m4 binds), and a branch distance
   exists only once the layout does. The second fails at bind with Rivet's
   rendered text and its own origin ("synthesized by image"): the item's
   producer origin does not reach it, and no typed wrapper does either. *)
let%expect_test "what only the image planner sees" =
  plan
    (entry
    @ [
        Item.note "misaligned group";
        Item.insn
          (Insn.Vsetvli
             {
               avl = Vtype.Avl.Reg Gpr.t6;
               vtype = vtype Vtype.Sew.E8 Vtype.Lmul.M4;
             });
        Item.insn
          (Insn.Vv
             { op = Insn.Vv_op.Vadd; dst = Vreg.v1; a = Vreg.v2; b = Vreg.v3 });
        Item.insn Insn.Ret;
      ]);
  plan
    (entry
    @ [
        Item.note "far branch";
        Item.insn (Insn.Bnez { src = Gpr.a0; target = Label.named "far" });
        Item.align 8192;
        Item.label (Label.named "far");
        Item.insn Insn.Ret;
      ]);
  [%expect
    {|
    bound
    bind: <synthesized by image>: error[riscv32.fixup]: branch immediate is out of range |}]

(* A data section of the kernel's own: a zero-filled [.bss] panel, and the
   address of its label. *)
let%expect_test "a bss panel and its address lower to directives" =
  let panel = Label.named "panel" in
  (match
     lower
       [
         Item.text;
         Item.insn (La { dst = Gpr.s8; target = panel });
         Item.insn Ret;
         Item.bss;
         Item.align 64;
         Item.label panel;
         Item.zero 4096;
       ]
   with
  | Error e -> Fmt.pr "REFUSED: %a@." Lower.pp_error e
  | Ok m ->
      List.iter
        (function
          | Rivet_asm_core.Normalized_ast.Directive { directive; _ } ->
              Fmt.pr "directive %a@." Rivet_asm_core.Directive.pp directive
          | Label { name; _ } -> Fmt.pr "label %s@." name
          | Instruction _ -> Fmt.pr "instruction@.")
        m.Rivet_asm_core.Normalized_ast.items);
  [%expect
    {|
    directive section .text r-x
    instruction
    instruction
    directive section .bss rw- nobits
    directive align 64
    label .Lk_panel
    directive zero 4096 |}]

(* The words the bfloat16 forms (and the move and the [frm] write that probe
   them) encode to, decoded back: the fixed bits against riscv-opcodes' mask
   and match, then each register field against the operand it was given. *)
let%expect_test "the bfloat16 forms encode and decode back" =
  let word items =
    match lower (entry @ items) with
    | Error e -> Error (Fmt.str "lower: %a" Lower.pp_error e)
    | Ok m -> (
        match
          Err.payload (Rv32_image.plan ~profile:lower_profile ~entry:"e" [ m ])
        with
        | Error e -> Error (Fmt.str "plan: %a" Rv32_image.Error.pp e)
        | Ok laid -> (
            match Err.payload (Rv32_image.bind ~base:0x10000L laid) with
            | Error e -> Error (Fmt.str "bind: %a" Rv32_image.Error.pp e)
            | Ok image -> (
                match
                  List.find_opt
                    (fun (s : Rivet_image.segment) ->
                      String.length s.Rivet_image.bytes = 4)
                    image.Rivet_image.segments
                with
                | Some s ->
                    Ok
                      (Int32.to_int (String.get_int32_le s.Rivet_image.bytes 0)
                      land 0xFFFF_FFFF)
                | None -> Error "no four-byte text segment")))
  in
  let field w lsb = (w lsr lsb) land 0x1F in
  (* name, form, riscv-opcodes' mask and match, then each register field's
     name, low bit and the index it must hold *)
  let cases =
    [
      ( "vfwcvtbf16.f.f.v",
        Insn.Vfwcvtbf16 { dst = Vreg.v8; src = Vreg.v4 },
        0xfc0ff07f,
        0x48069057,
        [ ("vd", 7, 8); ("vs2", 20, 4) ] );
      ( "vfncvtbf16.f.f.w",
        Insn.Vfncvtbf16 { dst = Vreg.v4; src = Vreg.v8 },
        0xfc0ff07f,
        0x480e9057,
        [ ("vd", 7, 4); ("vs2", 20, 8) ] );
      ( "fcvt.s.bf16",
        Insn.Fcvt_s_bf16 { dst = Fpr.fa2; src = Fpr.fa1 },
        0xfff0007f,
        0x40600053,
        [ ("rd", 7, 12); ("rs1", 15, 11) ] );
      ( "fcvt.bf16.s",
        Insn.Fcvt_bf16_s { dst = Fpr.fa1; src = Fpr.fa0 },
        0xfff0007f,
        0x44800053,
        [ ("rd", 7, 11); ("rs1", 15, 10) ] );
      ( "fmv.x.w",
        Insn.Fmv_x_w { dst = Gpr.a3; src = Fpr.fa2 },
        0xfff0707f,
        0xe0000053,
        [ ("rd", 7, 13); ("rs1", 15, 12) ] );
      ( "csrw frm",
        Insn.Csrw { csr = Insn.Csr.Frm; src = Gpr.t1 },
        0xfff07fff,
        0x00201073,
        [ ("rs1", 15, 6) ] );
    ]
  in
  List.iter
    (fun (name, form, mask, match_, fields) ->
      match word [ Item.insn form ] with
      | Error e -> Fmt.pr "%s: %s@." name e
      | Ok w ->
          let bad =
            List.filter_map
              (fun (f, lsb, want) ->
                if field w lsb = want then None
                else Some (Fmt.str "%s=%d" f (field w lsb)))
              fields
          in
          Fmt.pr "%-16s %08x %s%s funct3=%d@." name w
            (if w land mask = match_ then "fixed bits ok" else "FIXED BITS")
            (if bad = [] then "" else " " ^ String.concat " " bad)
            ((w lsr 12) land 7))
    cases;
  [%expect
    {|
    vfwcvtbf16.f.f.v 4a469457 fixed bits ok funct3=1
    vfncvtbf16.f.f.w 4a8e9257 fixed bits ok funct3=1
    fcvt.s.bf16      40658653 fixed bits ok funct3=0
    fcvt.bf16.s      448575d3 fixed bits ok funct3=7
    fmv.x.w          e00606d3 fixed bits ok funct3=0
    csrw frm         00231073 fixed bits ok funct3=1 |}]
