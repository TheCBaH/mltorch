(* The instructions the peak kernels use, as data. Operand fields are named for
   their role and documented in assembly operand order, which differs between
   forms ([vadd.vv vd, vs2, vs1] against [vmacc.vv vd, vs1, vs2]); each
   register class has its own type, so an integer scalar cannot be passed to a
   floating-point instruction. *)

module Gpr = Rv32_kernel_reg.Gpr
module Fpr = Rv32_kernel_reg.Fpr
module Mtreg = Rv32_kernel_reg.Mtreg
module Vreg = Rv32_kernel_reg.Vreg
module Imm = Rv32_kernel_imm

(* Coral NPU's Zvt tile multiplies, [op acc, a, b]: the tile [acc] of [tm] rows
   and [vl] columns accumulates [a]^T [b] over [tk] slices of A and B. [Vtfmm]
   is FP32 (BF16 with the [Vtfmm_alt] form), [Vtmms] signed INT8 A, [Vtmmu]
   unsigned. *)
module Tile_op = struct
  type t = Vtfmm | Vtfmm_alt | Vtmms | Vtmmu

  let all = [ Vtfmm; Vtfmm_alt; Vtmms; Vtmmu ]

  let mnemonic = function
    | Vtfmm -> "vtfmm.tvv"
    | Vtfmm_alt -> "vtfmm.alt.tvv"
    | Vtmms -> "vtmms.tvv"
    | Vtmmu -> "vtmmu.tvv"

  let of_mnemonic m = List.find_opt (fun op -> String.equal (mnemonic op) m) all
end

(* The Rivet vendor feature that holds the Zvt forms. *)
let zvt_feature = "xcoralzvt"

(* Vector-vector operations, [op.vv dst, a, b] with [a] and [b] in assembly
   order. *)
module Vv_op = struct
  type t = Vadd | Vfadd | Vfmacc | Vfmul | Vfwmaccbf16 | Vmacc | Vmul | Vwmacc

  let all = [ Vadd; Vfadd; Vfmacc; Vfmul; Vfwmaccbf16; Vmacc; Vmul; Vwmacc ]

  let mnemonic = function
    | Vadd -> "vadd.vv"
    | Vfadd -> "vfadd.vv"
    | Vfmacc -> "vfmacc.vv"
    | Vfmul -> "vfmul.vv"
    | Vfwmaccbf16 -> "vfwmaccbf16.vv"
    | Vmacc -> "vmacc.vv"
    | Vmul -> "vmul.vv"
    | Vwmacc -> "vwmacc.vv"

  let of_mnemonic m = List.find_opt (fun op -> String.equal (mnemonic op) m) all
end

(* Vector-vector floating-point operations that read both operands and write a
   fresh result: no accumulator, no widening. [op.vv dst, a, b] computes [a op
   b] with [a] the first source in assembly order ([vs2]). Alphabetical. *)
module Alu_op = struct
  type t = Vfdiv | Vfmax | Vfsub

  let all = [ Vfdiv; Vfmax; Vfsub ]

  let mnemonic = function
    | Vfdiv -> "vfdiv.vv"
    | Vfmax -> "vfmax.vv"
    | Vfsub -> "vfsub.vv"
end

(* The comparisons that write a mask: [vmf<cmp>.vv dst, a, b] sets element [i]
   of [dst] when [a[i] <cmp> b[i]], false for a NaN. Alphabetical. *)
(* Single-width conversions between binary32 and int32 lanes: [F_x] is
   [vfcvt.f.x.v] (int32 to binary32 under [frm]), [Rtz_x_f]
   [vfcvt.rtz.x.f.v] (binary32 to int32, toward zero). *)
module Cvt_op = struct
  type t = F_x | Rtz_x_f

  let mnemonic = function F_x -> "vfcvt.f.x.v" | Rtz_x_f -> "vfcvt.rtz.x.f.v"
end

(* A vector and a binary32 scalar, [op dst, a, scalar]: [Vfrdiv] and
   [Vfrsub] take the scalar first ([scalar / a], [scalar - a]). *)
module Vf_op = struct
  type t = Vfadd | Vfdiv | Vfmul | Vfrdiv | Vfrsub | Vfsub

  let mnemonic = function
    | Vfadd -> "vfadd.vf"
    | Vfdiv -> "vfdiv.vf"
    | Vfmul -> "vfmul.vf"
    | Vfrdiv -> "vfrdiv.vf"
    | Vfrsub -> "vfrsub.vf"
    | Vfsub -> "vfsub.vf"
end

(* A vector compared with a binary32 scalar into a mask, [a op scalar]. *)
module Cmp_vf = struct
  type t = Feq | Fgt | Flt

  let mnemonic = function
    | Feq -> "vmfeq.vf"
    | Fgt -> "vmfgt.vf"
    | Flt -> "vmflt.vf"
end

module Cmp = struct
  type t = Feq | Flt

  let all = [ Feq; Flt ]
  let mnemonic = function Feq -> "vmfeq.vv" | Flt -> "vmflt.vv"
end

(* The CSRs a kernel reads or writes. Alphabetical. *)
module Csr = struct
  type t = Frm | Mcycle

  let number = function Frm -> 0x002 | Mcycle -> 0xB00

  let pp ppf = function
    | Frm -> Fmt.string ppf "frm"
    | Mcycle -> Fmt.string ppf "mcycle"
end

module Constant_range = struct
  (* A word that fits neither a signed nor an unsigned 32 bits, as written. *)
  type t = { value : int }

  let pp ppf { value } = Fmt.pf ppf "%d is not a 32-bit constant" value
end

(* A register of any class, as the effects of an instruction name it. A vector
   register stands for the base of its group: the extent depends on the active
   [vtype], which an instruction does not carry. *)
module Reg_ref = struct
  (* Alphabetical. *)
  type t = Fpr of Fpr.t | Gpr of Gpr.t | Mtreg of Mtreg.t | Vreg of Vreg.t

  let equal a b =
    match (a, b) with
    | Fpr a, Fpr b -> Fpr.equal a b
    | Gpr a, Gpr b -> Gpr.equal a b
    | Mtreg a, Mtreg b -> Mtreg.equal a b
    | Vreg a, Vreg b -> Vreg.equal a b
    | (Fpr _ | Gpr _ | Mtreg _ | Vreg _), _ -> false

  let pp ppf = function
    | Fpr r -> Fpr.pp ppf r
    | Gpr r -> Gpr.pp ppf r
    | Mtreg r -> Mtreg.pp ppf r
    | Vreg r -> Vreg.pp ppf r
end

type t =
  | Add of { dst : Gpr.t; lhs : Gpr.t; rhs : Gpr.t }
  | Addi of { dst : Gpr.t; src : Gpr.t; imm : Imm.Imm12.t }
  | Andi of { dst : Gpr.t; src : Gpr.t; imm : Imm.Imm12.t }
  | Beqz of { src : Gpr.t; target : Rv32_kernel_label.t }
  | Bnez of { src : Gpr.t; target : Rv32_kernel_label.t }
  | Call of { target : Rv32_kernel_label.t }
      (** [jal ra]: a call within the module, a reach of 1 MiB. *)
  | Csrr of { dst : Gpr.t; csr : Csr.t }
  | Csrw of { csr : Csr.t; src : Gpr.t }
  | Fcvt_bf16_s of { dst : Fpr.t; src : Fpr.t }
      (** Zfbfmin: binary32 to bfloat16 under the dynamic rounding mode ([frm]),
          the result NaN-boxed in [dst]. *)
  | Fcvt_s_bf16 of { dst : Fpr.t; src : Fpr.t }
      (** Zfbfmin: a NaN-boxed bfloat16 to binary32. *)
  | Fence
      (** [fence rw, rw]: every earlier load and store before any later one,
          device accesses included. *)
  | Fence_i
      (** [fence.i] (Zifencei): later instruction fetches see every earlier
          store, as after code is written into the instruction memory. *)
  | Flh of { dst : Fpr.t; base : Gpr.t; offset : Imm.Imm12.t }
  | Fmv_w_x of { dst : Fpr.t; src : Gpr.t }
      (** The bits of [src] as a binary32, unchanged. *)
  | Fmv_x_w of { dst : Gpr.t; src : Fpr.t }
      (** The bits of [src], unchanged, a NaN's payload included. *)
  | J of { target : Rv32_kernel_label.t }
      (** [jal zero]: a reach of 1 MiB, where a branch has 4 KiB. *)
  | Jalr of { base : Gpr.t }
      (** [jalr ra, 0(base)]: a call through a register, as into code that is
          loaded at run time. *)
  | La of { dst : Gpr.t; target : Rv32_kernel_label.t }
      (** [la]: the address of a label, a data label included. *)
  | Flw of { dst : Fpr.t; base : Gpr.t; offset : Imm.Imm12.t }
  | Li of { dst : Gpr.t; imm : Imm.Li.t }
  | Lui of { dst : Gpr.t; imm : Imm.U20.t }
  | Lw of { dst : Gpr.t; base : Gpr.t; offset : Imm.Imm12.t }
  | Msetmtype of { mtype : Gpr.t; vtype : Gpr.t }
      (** Zvt: [mtype] and, as [vsetvl] would, [vtype] from registers; [vl]
          becomes 0. *)
  | Msettn of { dst : Gpr.t; avl : Gpr.t }
      (** Zvt: [vl], the tile's columns, from [avl], clamped as [vsetvl]. *)
  | Mv of { dst : Gpr.t; src : Gpr.t }
  | Ret
  | Srli of { dst : Gpr.t; src : Gpr.t; shamt : Imm.Shamt.t }
  | Sub of { dst : Gpr.t; lhs : Gpr.t; rhs : Gpr.t }
  | Sw of { src : Gpr.t; base : Gpr.t; offset : Imm.Imm12.t }
  | Valu of { op : Alu_op.t; dst : Vreg.t; a : Vreg.t; b : Vreg.t }
  | Vand_vi of { dst : Vreg.t; src : Vreg.t; imm : Imm.Simm5.t }
  | Vf of { op : Vf_op.t; dst : Vreg.t; a : Vreg.t; scalar : Fpr.t }
  | Vfcvt of { op : Cvt_op.t; dst : Vreg.t; src : Vreg.t }
  | Vfmacc_vf of { acc : Vreg.t; scalar : Fpr.t; src : Vreg.t }
  | Vfmerge_vfm of { dst : Vreg.t; otherwise : Vreg.t; scalar : Fpr.t }
      (** [vfmerge.vfm dst, otherwise, scalar, v0]: [scalar] where bit [i] of
          [v0] is set, else [otherwise[i]]. *)
  | Vfmv_v_f of { dst : Vreg.t; src : Fpr.t }
  | Vfncvtbf16 of { dst : Vreg.t; src : Vreg.t }
      (** Zvfbfmin [vfncvtbf16.f.f.w]: binary32 elements of [src] (2 x SEW) to
          bfloat16 under [frm]. *)
  | Vfwcvtbf16 of { dst : Vreg.t; src : Vreg.t }
      (** Zvfbfmin [vfwcvtbf16.f.f.v]: bfloat16 elements of [src] to binary32 (2
          x SEW) in [dst]. *)
  | Vfwmaccbf16_vf of { acc : Vreg.t; scalar : Fpr.t; src : Vreg.t }
  | Vle of { eew : Rv32_kernel_vtype.Sew.t; dst : Vreg.t; base : Gpr.t }
  | Vlse of {
      eew : Rv32_kernel_vtype.Sew.t;
      dst : Vreg.t;
      base : Gpr.t;
      stride : Gpr.t;
    }  (** [stride] bytes from an element's address to the next *)
  | Vmacc_vx of { acc : Vreg.t; scalar : Gpr.t; src : Vreg.t }
  | Vmcmp of { cmp : Cmp.t; dst : Vreg.t; a : Vreg.t; b : Vreg.t }
  | Vmcmp_vf of { cmp : Cmp_vf.t; dst : Vreg.t; a : Vreg.t; scalar : Fpr.t }
  | Vmerge_vvm of { dst : Vreg.t; otherwise : Vreg.t; chosen : Vreg.t }
      (** [vmerge.vvm dst, otherwise, chosen, v0]: element [i] is [chosen[i]]
          where bit [i] of [v0] is set, else [otherwise[i]]. *)
  | Vmv_v_i of { dst : Vreg.t; imm : Imm.Simm5.t }
  | Vmv_v_x of { dst : Vreg.t; src : Gpr.t }
  | Vnsrl_wi of { dst : Vreg.t; src : Vreg.t; shamt : Imm.Shamt.t }
      (** [vnsrl.wi]: each element of [src], twice as wide as [dst]'s, shifted
          right and its low half kept: 0 for the low halves of pairs, 16 of
          32-bit pairs for the high ones. *)
  | Vse of { eew : Rv32_kernel_vtype.Sew.t; src : Vreg.t; base : Gpr.t }
  | Vsetvli of { avl : Rv32_kernel_vtype.Avl.t; vtype : Rv32_kernel_vtype.t }
  | Vsll_vi of { dst : Vreg.t; src : Vreg.t; shamt : Imm.Shamt.t }
  | Vsse of {
      eew : Rv32_kernel_vtype.Sew.t;
      src : Vreg.t;
      base : Gpr.t;
      stride : Gpr.t;
    }  (** [stride] bytes from an element's address to the next *)
  | Vsrl_vi of { dst : Vreg.t; src : Vreg.t; shamt : Imm.Shamt.t }
  | Vtle of { eew : Rv32_kernel_vtype.Sew.t; slice : Gpr.t; base : Gpr.t }
      (** Zvt: one row or column of a tile, chosen by [slice] as for [vtse],
          loaded from [base]. *)
  | Vtmm of { op : Tile_op.t; acc : Mtreg.t; a : Vreg.t; b : Vreg.t }
  | Vtse of { eew : Rv32_kernel_vtype.Sew.t; slice : Gpr.t; base : Gpr.t }
      (** Zvt: one row or column of a tile, chosen by [slice] (tile, direction
          and index), stored at [base]. *)
  | Vtzero of { dst : Mtreg.t }
  | Vv of { op : Vv_op.t; dst : Vreg.t; a : Vreg.t; b : Vreg.t }
  | Vwmacc_vx of { acc : Vreg.t; scalar : Gpr.t; src : Vreg.t }

(* The Rivet vendor feature [i] needs beyond the standard ones, if any. *)
let extension = function
  | Msetmtype _ | Msettn _ | Vtle _ | Vtmm _ | Vtse _ | Vtzero _ ->
      Some zvt_feature
  | Add _ | Addi _ | Andi _ | Beqz _ | Bnez _ | Call _ | Csrr _ | Csrw _
  | Fcvt_bf16_s _ | Fcvt_s_bf16 _ | Fence | Fence_i | Flh _ | Flw _ | Fmv_w_x _
  | Fmv_x_w _ | J _ | Jalr _ | La _ | Li _ | Lui _ | Lw _ | Mv _ | Ret | Srli _
  | Sub _ | Sw _ | Valu _ | Vand_vi _ | Vf _ | Vfcvt _ | Vfmacc_vf _
  | Vfmerge_vfm _ | Vfmv_v_f _ | Vfncvtbf16 _ | Vfwcvtbf16 _ | Vfwmaccbf16_vf _
  | Vle _ | Vlse _ | Vmacc_vx _ | Vmcmp _ | Vmcmp_vf _ | Vmerge_vvm _
  | Vmv_v_i _ | Vmv_v_x _ | Vnsrl_wi _ | Vse _ | Vsetvli _ | Vsll_vi _
  | Vsrl_vi _ | Vsse _ | Vv _ | Vwmacc_vx _ ->
      None

(* The one exhaustive spelling of each mnemonic; the printer and the lowering
   both read it. *)
let mnemonic = function
  | Add _ -> "add"
  | Addi _ -> "addi"
  | Andi _ -> "andi"
  | Beqz _ -> "beqz"
  | Bnez _ -> "bnez"
  | Call _ -> "jal"
  | Csrr _ -> "csrr"
  | Csrw _ -> "csrw"
  | Fcvt_bf16_s _ -> "fcvt.bf16.s"
  | Fcvt_s_bf16 _ -> "fcvt.s.bf16"
  | Fence -> "fence"
  | Fence_i -> "fence.i"
  | Flh _ -> "flh"
  | Flw _ -> "flw"
  | Fmv_w_x _ -> "fmv.w.x"
  | Fmv_x_w _ -> "fmv.x.w"
  | J _ -> "j"
  | Jalr _ -> "jalr"
  | La _ -> "la"
  | Li _ -> "li"
  | Lui _ -> "lui"
  | Lw _ -> "lw"
  | Msetmtype _ -> "msetmtype"
  | Msettn _ -> "msettn"
  | Mv _ -> "mv"
  | Ret -> "ret"
  | Srli _ -> "srli"
  | Sub _ -> "sub"
  | Sw _ -> "sw"
  | Valu { op; _ } -> Alu_op.mnemonic op
  | Vand_vi _ -> "vand.vi"
  | Vf { op; _ } -> Vf_op.mnemonic op
  | Vfcvt { op; _ } -> Cvt_op.mnemonic op
  | Vfmacc_vf _ -> "vfmacc.vf"
  | Vfmerge_vfm _ -> "vfmerge.vfm"
  | Vfmv_v_f _ -> "vfmv.v.f"
  | Vfncvtbf16 _ -> "vfncvtbf16.f.f.w"
  | Vfwcvtbf16 _ -> "vfwcvtbf16.f.f.v"
  | Vfwmaccbf16_vf _ -> "vfwmaccbf16.vf"
  | Vle { eew; _ } -> Fmt.str "vle%a.v" Rv32_kernel_vtype.Sew.pp_bits eew
  | Vlse { eew; _ } -> Fmt.str "vlse%a.v" Rv32_kernel_vtype.Sew.pp_bits eew
  | Vmacc_vx _ -> "vmacc.vx"
  | Vmcmp { cmp; _ } -> Cmp.mnemonic cmp
  | Vmcmp_vf { cmp; _ } -> Cmp_vf.mnemonic cmp
  | Vmerge_vvm _ -> "vmerge.vvm"
  | Vmv_v_i _ -> "vmv.v.i"
  | Vmv_v_x _ -> "vmv.v.x"
  | Vnsrl_wi _ -> "vnsrl.wi"
  | Vse { eew; _ } -> Fmt.str "vse%a.v" Rv32_kernel_vtype.Sew.pp_bits eew
  | Vsetvli _ -> "vsetvli"
  | Vsll_vi _ -> "vsll.vi"
  | Vsrl_vi _ -> "vsrl.vi"
  | Vsse { eew; _ } -> Fmt.str "vsse%a.v" Rv32_kernel_vtype.Sew.pp_bits eew
  | Vtmm { op; _ } -> Tile_op.mnemonic op
  | Vtle { eew; _ } -> Fmt.str "vtle%a" Rv32_kernel_vtype.Sew.pp_bits eew
  | Vtse { eew; _ } -> Fmt.str "vtse%a" Rv32_kernel_vtype.Sew.pp_bits eew
  | Vtzero _ -> "vtzero"
  | Vv { op; _ } -> Vv_op.mnemonic op
  | Vwmacc_vx _ -> "vwmacc.vx"

let pp ppf i =
  let m = mnemonic i in
  let pp_mem ppf (offset, base) =
    Fmt.pf ppf "%a(%a)" Imm.Imm12.pp offset Gpr.pp base
  in
  match i with
  | Add { dst; lhs; rhs } | Sub { dst; lhs; rhs } ->
      Fmt.pf ppf "%s %a, %a, %a" m Gpr.pp dst Gpr.pp lhs Gpr.pp rhs
  | Addi { dst; src; imm } | Andi { dst; src; imm } ->
      Fmt.pf ppf "%s %a, %a, %a" m Gpr.pp dst Gpr.pp src Imm.Imm12.pp imm
  | Beqz { src; target } | Bnez { src; target } ->
      Fmt.pf ppf "%s %a, %a" m Gpr.pp src Rv32_kernel_label.pp target
  | Call { target } -> Fmt.pf ppf "%s ra, %a" m Rv32_kernel_label.pp target
  | Csrr { dst; csr } -> Fmt.pf ppf "%s %a, %a" m Gpr.pp dst Csr.pp csr
  | Csrw { csr; src } -> Fmt.pf ppf "%s %a, %a" m Csr.pp csr Gpr.pp src
  | Fcvt_bf16_s { dst; src } | Fcvt_s_bf16 { dst; src } ->
      Fmt.pf ppf "%s %a, %a" m Fpr.pp dst Fpr.pp src
  | Fmv_w_x { dst; src } -> Fmt.pf ppf "%s %a, %a" m Fpr.pp dst Gpr.pp src
  | Fmv_x_w { dst; src } -> Fmt.pf ppf "%s %a, %a" m Gpr.pp dst Fpr.pp src
  | J { target } -> Fmt.pf ppf "%s %a" m Rv32_kernel_label.pp target
  | Jalr { base } -> Fmt.pf ppf "%s ra, 0(%a)" m Gpr.pp base
  | La { dst; target } ->
      Fmt.pf ppf "%s %a, %a" m Gpr.pp dst Rv32_kernel_label.pp target
  | Fence -> Fmt.pf ppf "%s rw, rw" m
  | Fence_i -> Fmt.string ppf m
  | Flh { dst; base; offset } | Flw { dst; base; offset } ->
      Fmt.pf ppf "%s %a, %a" m Fpr.pp dst pp_mem (offset, base)
  | Li { dst; imm } -> Fmt.pf ppf "%s %a, %a" m Gpr.pp dst Imm.Li.pp imm
  | Lui { dst; imm } -> Fmt.pf ppf "%s %a, %a" m Gpr.pp dst Imm.U20.pp imm
  | Lw { dst; base; offset } ->
      Fmt.pf ppf "%s %a, %a" m Gpr.pp dst pp_mem (offset, base)
  | Msetmtype { mtype; vtype } ->
      Fmt.pf ppf "%s %a, %a" m Gpr.pp mtype Gpr.pp vtype
  | Msettn { dst; avl } -> Fmt.pf ppf "%s %a, %a" m Gpr.pp dst Gpr.pp avl
  | Mv { dst; src } -> Fmt.pf ppf "%s %a, %a" m Gpr.pp dst Gpr.pp src
  | Ret -> Fmt.string ppf m
  | Srli { dst; src; shamt } ->
      Fmt.pf ppf "%s %a, %a, %a" m Gpr.pp dst Gpr.pp src Imm.Shamt.pp shamt
  | Sw { src; base; offset } ->
      Fmt.pf ppf "%s %a, %a" m Gpr.pp src pp_mem (offset, base)
  | Valu { dst; a; b; _ } | Vmcmp { dst; a; b; _ } ->
      Fmt.pf ppf "%s %a, %a, %a" m Vreg.pp dst Vreg.pp a Vreg.pp b
  | Vand_vi { dst; src; imm } ->
      Fmt.pf ppf "%s %a, %a, %a" m Vreg.pp dst Vreg.pp src Imm.Simm5.pp imm
  | Vf { dst; a; scalar; _ } | Vmcmp_vf { dst; a; scalar; _ } ->
      Fmt.pf ppf "%s %a, %a, %a" m Vreg.pp dst Vreg.pp a Fpr.pp scalar
  | Vfmerge_vfm { dst; otherwise; scalar } ->
      Fmt.pf ppf "%s %a, %a, %a, v0" m Vreg.pp dst Vreg.pp otherwise Fpr.pp
        scalar
  | Vfmv_v_f { dst; src } -> Fmt.pf ppf "%s %a, %a" m Vreg.pp dst Fpr.pp src
  | Vfmacc_vf { acc; scalar; src } | Vfwmaccbf16_vf { acc; scalar; src } ->
      Fmt.pf ppf "%s %a, %a, %a" m Vreg.pp acc Fpr.pp scalar Vreg.pp src
  | Vfcvt { dst; src; _ } | Vfncvtbf16 { dst; src } | Vfwcvtbf16 { dst; src } ->
      Fmt.pf ppf "%s %a, %a" m Vreg.pp dst Vreg.pp src
  | Vle { dst; base; _ } -> Fmt.pf ppf "%s %a, (%a)" m Vreg.pp dst Gpr.pp base
  | Vlse { dst; base; stride; _ } ->
      Fmt.pf ppf "%s %a, (%a), %a" m Vreg.pp dst Gpr.pp base Gpr.pp stride
  | Vmacc_vx { acc; scalar; src } | Vwmacc_vx { acc; scalar; src } ->
      Fmt.pf ppf "%s %a, %a, %a" m Vreg.pp acc Gpr.pp scalar Vreg.pp src
  | Vmerge_vvm { dst; otherwise; chosen } ->
      Fmt.pf ppf "%s %a, %a, %a, v0" m Vreg.pp dst Vreg.pp otherwise Vreg.pp
        chosen
  | Vmv_v_i { dst; imm } ->
      Fmt.pf ppf "%s %a, %a" m Vreg.pp dst Imm.Simm5.pp imm
  | Vmv_v_x { dst; src } -> Fmt.pf ppf "%s %a, %a" m Vreg.pp dst Gpr.pp src
  | Vnsrl_wi { dst; src; shamt }
  | Vsll_vi { dst; src; shamt }
  | Vsrl_vi { dst; src; shamt } ->
      Fmt.pf ppf "%s %a, %a, %a" m Vreg.pp dst Vreg.pp src Imm.Shamt.pp shamt
  | Vse { src; base; _ } -> Fmt.pf ppf "%s %a, (%a)" m Vreg.pp src Gpr.pp base
  | Vsse { src; base; stride; _ } ->
      Fmt.pf ppf "%s %a, (%a), %a" m Vreg.pp src Gpr.pp base Gpr.pp stride
  | Vsetvli { avl; vtype } ->
      let rd, rs1 =
        match avl with Reg r -> (Gpr.zero, r) | Vlmax { vl } -> (vl, Gpr.zero)
      in
      Fmt.pf ppf "%s %a, %a, %a" m Gpr.pp rd Gpr.pp rs1 Rv32_kernel_vtype.pp
        vtype
  | Vtmm { acc; a; b; _ } ->
      Fmt.pf ppf "%s %a, %a, %a" m Mtreg.pp acc Vreg.pp a Vreg.pp b
  | Vtle { slice; base; _ } | Vtse { slice; base; _ } ->
      Fmt.pf ppf "%s %a, (%a)" m Gpr.pp slice Gpr.pp base
  | Vtzero { dst } -> Fmt.pf ppf "%s %a" m Mtreg.pp dst
  | Vv { dst; a; b; _ } ->
      Fmt.pf ppf "%s %a, %a, %a" m Vreg.pp dst Vreg.pp a Vreg.pp b

(* [dst = value] for a signed 32-bit [value] or an unsigned 32-bit bit pattern
   (-0x8000_0000 to 0xFFFF_FFFF on the host), in the split [Rv32_asm.load_imm]
   uses, so the bytes are the same: [li] for a signed 12-bit value, else [lui] of
   the high part adjusted for the low part's sign, then [addi]. The range is
   checked here: a masked value could no longer be told from a valid one. *)
let load_imm dst value =
  (* Compared as [int64]: under js_of_ocaml [0xFFFF_FFFF] is [-1]. *)
  let wide = Int64.of_int value in
  if
    Int64.compare wide (-0x8000_0000L) < 0
    || Int64.compare wide 0xFFFF_FFFFL > 0
  then Err.fail (`Constant_range { Constant_range.value })
  else if value >= -2048 && value < 2048 then
    Ok [ Li { dst; imm = Imm.Li.of_int value } ]
  else
    let lo = (value land 0xFFF lxor 0x800) - 0x800 in
    let hi = ((value - lo) asr 12) land 0xFFFFF in
    Ok
      (Lui { dst; imm = Imm.U20.of_int hi }
      ::
      (if lo = 0 then []
       else [ Addi { dst; src = dst; imm = Imm.Imm12.of_int lo } ]))

(* The immediates of [i] that fall outside their domain, in operand order. *)
let out_of_range i =
  let check (type a) (module M : Imm.S with type t = a) (x : a) =
    if M.in_range x then [] else [ M.range x ]
  in
  match i with
  | Addi { imm; _ } | Andi { imm; _ } -> check (module Imm.Imm12) imm
  | Flh { offset; _ } | Flw { offset; _ } | Lw { offset; _ } | Sw { offset; _ }
    ->
      check (module Imm.Imm12) offset
  | Li { imm; _ } -> check (module Imm.Li) imm
  | Lui { imm; _ } -> check (module Imm.U20) imm
  | Srli { shamt; _ }
  | Vnsrl_wi { shamt; _ }
  | Vsll_vi { shamt; _ }
  | Vsrl_vi { shamt; _ } ->
      check (module Imm.Shamt) shamt
  | Vand_vi { imm; _ } | Vmv_v_i { imm; _ } -> check (module Imm.Simm5) imm
  | Add _ | Beqz _ | Bnez _ | Call _ | Csrr _ | Csrw _ | Fcvt_bf16_s _
  | Fcvt_s_bf16 _ | Fence | Fence_i | Fmv_w_x _ | Fmv_x_w _ | J _ | Jalr _
  | La _ | Msetmtype _ | Msettn _ | Mv _ | Ret | Sub _ | Valu _ | Vf _ | Vfcvt _
  | Vfmacc_vf _ | Vfmerge_vfm _ | Vfmv_v_f _ | Vfncvtbf16 _ | Vfwcvtbf16 _
  | Vfwmaccbf16_vf _ | Vle _ | Vlse _ | Vmacc_vx _ | Vmcmp _ | Vmcmp_vf _
  | Vmerge_vvm _ | Vmv_v_x _ | Vse _ | Vsetvli _ | Vsse _ | Vtle _ | Vtmm _
  | Vtse _ | Vtzero _ | Vv _ | Vwmacc_vx _ ->
      []

(* The labels [i] branches to. *)
let targets = function
  | Beqz { target; _ }
  | Bnez { target; _ }
  | Call { target }
  | J { target }
  | La { target; _ } ->
      [ target ]
  | Add _ | Addi _ | Andi _ | Csrr _ | Csrw _ | Fcvt_bf16_s _ | Fcvt_s_bf16 _
  | Fence | Fence_i | Flh _ | Flw _ | Fmv_w_x _ | Fmv_x_w _ | Jalr _ | Li _
  | Lui _ | Lw _ | Msetmtype _ | Msettn _ | Mv _ | Ret | Srli _ | Sub _ | Sw _
  | Valu _ | Vand_vi _ | Vf _ | Vfcvt _ | Vfmacc_vf _ | Vfmerge_vfm _
  | Vfmv_v_f _ | Vfncvtbf16 _ | Vfwcvtbf16 _ | Vfwmaccbf16_vf _ | Vle _ | Vlse _
  | Vmacc_vx _ | Vmcmp _ | Vmcmp_vf _ | Vmerge_vvm _ | Vmv_v_i _ | Vmv_v_x _
  | Vnsrl_wi _ | Vse _ | Vsetvli _ | Vsll_vi _ | Vsrl_vi _ | Vsse _ | Vtle _
  | Vtmm _ | Vtse _ | Vtzero _ | Vv _ | Vwmacc_vx _ ->
      []

(* The registers [i] reads, in operand order. [zero] is a constant, not a
   dependency, so it is left out. An accumulating instruction reads its
   accumulator. *)
let reads i =
  let gprs rs =
    List.filter_map
      (fun r -> if Gpr.equal r Gpr.zero then None else Some (Reg_ref.Gpr r))
      rs
  in
  let vregs rs = List.map (fun r -> Reg_ref.Vreg r) rs in
  match i with
  | Add { lhs; rhs; _ } | Sub { lhs; rhs; _ } -> gprs [ lhs; rhs ]
  | Addi { src; _ } | Andi { src; _ } | Mv { src; _ } | Srli { src; _ } ->
      gprs [ src ]
  | Beqz { src; _ } | Bnez { src; _ } -> gprs [ src ]
  | Call _ | Csrr _ | Fence | Fence_i | J _ | La _ -> []
  | Csrw { src; _ } | Fmv_w_x { src; _ } -> gprs [ src ]
  | Fcvt_bf16_s { src; _ } | Fcvt_s_bf16 { src; _ } | Fmv_x_w { src; _ } ->
      [ Reg_ref.Fpr src ]
  | Jalr { base } -> gprs [ base ]
  | Flh { base; _ } | Flw { base; _ } | Lw { base; _ } | Vle { base; _ } ->
      gprs [ base ]
  | Li _ | Lui _ | Ret | Vmv_v_i _ | Vtzero _ -> []
  | Msetmtype { mtype; vtype } -> gprs [ mtype; vtype ]
  | Msettn { avl; _ } -> gprs [ avl ]
  | Sw { src; base; _ } -> gprs [ src; base ]
  | Vfmacc_vf { acc; scalar; src } | Vfwmaccbf16_vf { acc; scalar; src } ->
      vregs [ acc ] @ [ Reg_ref.Fpr scalar ] @ vregs [ src ]
  | Vmacc_vx { acc; scalar; src } | Vwmacc_vx { acc; scalar; src } ->
      vregs [ acc ] @ gprs [ scalar ] @ vregs [ src ]
  | Valu { a; b; _ } | Vmcmp { a; b; _ } -> vregs [ a; b ]
  | Vf { a; scalar; _ } | Vmcmp_vf { a; scalar; _ } ->
      vregs [ a ] @ [ Reg_ref.Fpr scalar ]
  | Vfmerge_vfm { otherwise; scalar; _ } ->
      vregs [ otherwise ] @ [ Reg_ref.Fpr scalar ] @ vregs [ Vreg.v0 ]
  | Vfmv_v_f { src; _ } -> [ Reg_ref.Fpr src ]
  | Vand_vi { src; _ }
  | Vfcvt { src; _ }
  | Vfncvtbf16 { src; _ }
  | Vfwcvtbf16 { src; _ }
  | Vsll_vi { src; _ }
  | Vsrl_vi { src; _ } ->
      vregs [ src ]
  | Vmerge_vvm { otherwise; chosen; _ } -> vregs [ otherwise; chosen; Vreg.v0 ]
  | Vmv_v_x { src; _ } -> gprs [ src ]
  | Vnsrl_wi { src; _ } -> vregs [ src ]
  | Vse { src; base; _ } -> vregs [ src ] @ gprs [ base ]
  | Vsse { src; base; stride; _ } -> vregs [ src ] @ gprs [ base; stride ]
  | Vlse { base; stride; _ } -> gprs [ base; stride ]
  | Vsetvli { avl = Reg r; _ } -> gprs [ r ]
  | Vsetvli { avl = Vlmax _; _ } -> []
  | Vtmm { acc; a; b; _ } -> [ Reg_ref.Mtreg acc ] @ vregs [ a; b ]
  | Vtle { slice; base; _ } | Vtse { slice; base; _ } -> gprs [ slice; base ]
  | Vv { op; dst; a; b } -> (
      match op with
      | Vfmacc | Vfwmaccbf16 | Vmacc | Vwmacc -> vregs [ dst; a; b ]
      | Vadd | Vfadd | Vfmul | Vmul -> vregs [ a; b ])

(* The registers [i] writes. [zero] is never written. [vsetvli] sets [vl], which
   is not a register, and writes a register only for a VLMAX request. *)
let writes i =
  let gpr r = if Gpr.equal r Gpr.zero then [] else [ Reg_ref.Gpr r ] in
  match i with
  | Add { dst; _ }
  | Addi { dst; _ }
  | Andi { dst; _ }
  | Csrr { dst; _ }
  | La { dst; _ }
  | Li { dst; _ }
  | Lui { dst; _ }
  | Fmv_x_w { dst; _ }
  | Lw { dst; _ }
  | Msettn { dst; _ }
  | Mv { dst; _ }
  | Srli { dst; _ }
  | Sub { dst; _ } ->
      gpr dst
  | Call _ | Jalr _ -> gpr Gpr.ra
  | Fcvt_bf16_s { dst; _ }
  | Fcvt_s_bf16 { dst; _ }
  | Fmv_w_x { dst; _ }
  | Flh { dst; _ }
  | Flw { dst; _ } ->
      [ Reg_ref.Fpr dst ]
  (* The tile [vtle] writes is chosen at run time, by [slice]. *)
  | Beqz _ | Bnez _ | Csrw _ | Fence | Fence_i | J _ | Msetmtype _ | Ret | Sw _
  | Vse _ | Vsse _ | Vtle _ | Vtse _ ->
      []
  | Vtmm { acc = dst; _ } | Vtzero { dst } -> [ Reg_ref.Mtreg dst ]
  | Vfmacc_vf { acc; _ }
  | Vfwmaccbf16_vf { acc; _ }
  | Vmacc_vx { acc; _ }
  | Vwmacc_vx { acc; _ } ->
      [ Reg_ref.Vreg acc ]
  | Valu { dst; _ }
  | Vand_vi { dst; _ }
  | Vf { dst; _ }
  | Vfcvt { dst; _ }
  | Vfmerge_vfm { dst; _ }
  | Vfmv_v_f { dst; _ }
  | Vfncvtbf16 { dst; _ }
  | Vfwcvtbf16 { dst; _ }
  | Vle { dst; _ }
  | Vlse { dst; _ }
  | Vmcmp { dst; _ }
  | Vmcmp_vf { dst; _ }
  | Vmerge_vvm { dst; _ }
  | Vmv_v_i { dst; _ }
  | Vmv_v_x { dst; _ }
  | Vnsrl_wi { dst; _ }
  | Vsll_vi { dst; _ }
  | Vsrl_vi { dst; _ }
  | Vv { dst; _ } ->
      [ Reg_ref.Vreg dst ]
  | Vsetvli { avl = Reg _; _ } -> []
  | Vsetvli { avl = Vlmax { vl }; _ } -> gpr vl
