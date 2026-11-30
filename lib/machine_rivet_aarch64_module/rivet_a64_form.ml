(* One physical AArch64 instruction as the Rivet instructions that encode it.
   The selected form says the operation and its immediates; the locations the
   allocator chose say the registers, by operand position. A form Rivet cannot
   encode is a refusal naming it, never an approximation. *)

open Machine_ir
open Machine_target_aarch64
module Loc = Mir_phys.Loc
module R = Rivet_a64_refusal
module A = A64_op
module I = Rivet_aarch64_encode.Instruction
module O = Rivet_aarch64_encode.Operand
module Op = Rivet_aarch64_encode.Opcode

(* Fault injection for the evidence suite: each is one deliberate mapping
   defect a native comparison must detect. No consumer passes one. *)
module Mutation = struct
  type t =
    | Branch_sense  (** a fall-through branch tested with the taken sense *)
    | Commuted_sub  (** a subtraction's operands swapped *)
    | Contraction_fused  (** a contraction's product and sum fused into one *)
    | Contraction_seed_dropped
        (** a contraction accumulating from zero, not from C *)
    | Dropped_lo12  (** a symbol's low twelve bits left out of its address *)
    | Narrow_spill  (** a 64-bit spill or reload moved as 32 bits *)
    | Wrong_lane  (** a lane access on the neighbouring lane *)
end

type env = {
  mutation : Mutation.t option;
  esc : R.t Err.Escape.t;
  reference : Mir_target.Reference.t -> (string * int64) option;
      (** the symbol and addend the artifact records for this reference *)
  table_slot : string -> Core.Table_slot.t option;
      (** the slot of the caller's table a region symbol is addressed through;
          [None]: the symbol is resident in the image *)
}

let refuse env r = Err.Escape.throw env.esc r

let origin =
  Rivet_foundation.Origin.synthesized ~pass:"machine_rivet_aarch64" ()

let ins op ops = { I.op; ops }
let imm n = O.Imm (Rivet_foundation.Bigint.of_int64 n)
let imm_int n = imm (Int64.of_int n)
let sym name = O.Sym (Rivet_asm_core.Expr.Symbol name)

(* The constructor name of a selected form: the unit of the coverage report. *)
let form_name : A.t -> string = function
  | A.Add _ -> "Add"
  | A.Add_imm _ -> "Add_imm"
  | A.Add_lo12 _ -> "Add_lo12"
  | A.Adrp _ -> "Adrp"
  | A.Bl _ -> "Bl"
  | A.Cmp _ -> "Cmp"
  | A.Cmp_imm _ -> "Cmp_imm"
  | A.Csel _ -> "Csel"
  | A.Cset _ -> "Cset"
  | A.Dup_elem _ -> "Dup_elem"
  | A.Dup_half _ -> "Dup_half"
  | A.Dup_mask _ -> "Dup_mask"
  | A.Dup_lane _ -> "Dup_lane"
  | A.Dup_w _ -> "Dup_w"
  | A.Ext _ -> "Ext"
  | A.Fbin _ -> "Fbin"
  | A.Fcmp _ -> "Fcmp"
  | A.Fcsel _ -> "Fcsel"
  | A.Fcvt _ -> "Fcvt"
  | A.Fcvtl _ -> "Fcvtl"
  | A.Fcvtn _ -> "Fcvtn"
  | A.Fcvtzs _ -> "Fcvtzs"
  | A.Fmadd _ -> "Fmadd"
  | A.Fmov _ -> "Fmov"
  | A.Fmov_from_gpr _ -> "Fmov_from_gpr"
  | A.Fmov_to_gpr _ -> "Fmov_to_gpr"
  | A.Funary _ -> "Funary"
  | A.Ins_half _ -> "Ins_half"
  | A.Ins_lane _ -> "Ins_lane"
  | A.Ld1_lane _ -> "Ld1_lane"
  | A.Ld1r _ -> "Ld1r"
  | A.Ldr _ -> "Ldr"
  | A.Ldr_idx _ -> "Ldr_idx"
  | A.Ldr_ivec _ -> "Ldr_ivec"
  | A.Ldr_vec _ -> "Ldr_vec"
  | A.Logic _ -> "Logic"
  | A.Logic_imm _ -> "Logic_imm"
  | A.Mov _ -> "Mov"
  | A.Movk _ -> "Movk"
  | A.Movn _ -> "Movn"
  | A.Movz _ -> "Movz"
  | A.Mrs_fpcr _ -> "Mrs_fpcr"
  | A.Msr_fpcr _ -> "Msr_fpcr"
  | A.Msub _ -> "Msub"
  | A.Mul _ -> "Mul"
  | A.Scvtf _ -> "Scvtf"
  | A.Scvtf_vec _ -> "Scvtf_vec"
  | A.Sdiv _ -> "Sdiv"
  | A.Shift_imm _ -> "Shift_imm"
  | A.St1_lane _ -> "St1_lane"
  | A.Str _ -> "Str"
  | A.Str_idx _ -> "Str_idx"
  | A.Str_ivec _ -> "Str_ivec"
  | A.Str_vec _ -> "Str_vec"
  | A.Sub _ -> "Sub"
  | A.Sub_imm _ -> "Sub_imm"
  | A.Sxtw _ -> "Sxtw"
  | A.Trunc _ -> "Trunc"
  | A.Uxtw _ -> "Uxtw"
  | A.Uzp1_h _ -> "Uzp1_h"
  | A.Vadd_w _ -> "Vadd_w"
  | A.Vbit _ -> "Vbit"
  | A.Vcast _ -> "Vcast"
  | A.Vfbin _ -> "Vfbin"
  | A.Vfcmp _ -> "Vfcmp"
  | A.Vfmla _ -> "Vfmla"
  | A.Vfunary _ -> "Vfunary"
  | A.Vlogic _ -> "Vlogic"
  | A.Vmov _ -> "Vmov"
  | A.Vnot _ -> "Vnot"
  | A.Vshift _ -> "Vshift"
  | A.Vwiden _ -> "Vwiden"
  | A.Wtrunc _ -> "Wtrunc"
  | A.Xtl_w _ -> "Xtl_w"

(* {1 Registers} *)

let sp_unit = A64_reg.sp.Mir_target.View.unit
let w32 = Mir_target.Bits.of_int 32
let w64 = Mir_target.Bits.of_int 64
let width_bits = function A.Sz.W -> w32 | A.Sz.X -> w64

(* A general register view as a register of [width] bits. The stack pointer's
   unit is register 31 with the stack-pointer meaning; no other view is 31. *)
let gpr env ~(width : Mir_target.Bits.t) (v : Mir_target.View.t) =
  let unit = v.Mir_target.View.unit in
  (* AArch64 has no register groups *)
  if v.Mir_target.View.span <> Mir_target.Span.One then
    refuse env (R.Register v.Mir_target.View.name);
  match v.Mir_target.View.bank with
  | Mir_target.Bank.Gpr when Mir_id.Unit.equal unit sp_unit ->
      { Rivet_aarch64_encode.Reg.num = 31; width :> int; is_sp = true }
  | Mir_target.Bank.Gpr when (unit :> int) >= 0 && (unit :> int) <= 30 ->
      {
        Rivet_aarch64_encode.Reg.num = (unit :> int);
        width :> int;
        is_sp = false;
      }
  | _ -> refuse env (R.Register v.Mir_target.View.name)

let fpr env ~double (v : Mir_target.View.t) =
  let unit = Mir_id.Unit.to_int v.Mir_target.View.unit in
  if v.Mir_target.View.span <> Mir_target.Span.One then
    refuse env (R.Register v.Mir_target.View.name);
  match v.Mir_target.View.bank with
  | Mir_target.Bank.Fpr when unit >= 32 && unit <= 63 ->
      { Rivet_aarch64_encode.Freg.num = unit - 32; double }
  | _ -> refuse env (R.Register v.Mir_target.View.name)

let loc_view env = function
  | Loc.Reg v -> v
  | Loc.Slot _ -> refuse env (R.Location "a frame slot")
  | Loc.Mem _ -> refuse env (R.Location "memory")

let g env sz l = O.Reg (gpr env ~width:(width_bits sz) (loc_view env l))
let f env fsz l = O.Freg (fpr env ~double:(fsz = A.Fsz.D) (loc_view env l))
let dbl = function A.Fsz.D -> true | A.Fsz.S -> false

(* {1 Vectors} *)

let varr : A.Arr.t -> Rivet_aarch64_encode.Varr.t = function
  | A.Arr.D2 -> Rivet_aarch64_encode.Varr.D2
  | A.Arr.S2 -> Rivet_aarch64_encode.Varr.S2
  | A.Arr.S4 -> Rivet_aarch64_encode.Varr.S4

let lane : A.Fsz.t -> Rivet_aarch64_encode.Lane.t = function
  | A.Fsz.D -> Rivet_aarch64_encode.Lane.D
  | A.Fsz.S -> Rivet_aarch64_encode.Lane.S

(* The number of the SIMD&FP register a location is. *)
let vnum env l =
  (fpr env ~double:true (loc_view env l)).Rivet_aarch64_encode.Freg.num

let vec env arr l = O.Vec (vnum env l, varr arr)
let qreg env l = O.Qreg (vnum env l)

(* The nth use or definition. *)
let nth env what l k =
  match List.nth_opt l k with
  | Some x -> x
  | None -> refuse env (R.Location (Fmt.str "a missing %s %d" what k))

let cond_name (c : A.Cond.t) = A.Cond.name c

(* {1 Memory} *)

let mem env ~base ~offset =
  O.Mem
    {
      Rivet_aarch64_encode.Mem.base = gpr env ~width:w64 (loc_view env base);
      offset = Rivet_aarch64_encode.Disp.Const offset;
      writeback = false;
      pre = true;
    }

(* A load or store of the access size [m] against [base, #offset]. *)
let access ?index env ~load (m : A.Msz.t) ~rt ~base ~offset =
  let mem =
    match index with
    | None -> mem env ~base ~offset
    | Some index ->
        (* [base, Wm, sxtw #log2 size]; a byte access has no scale to name *)
        let amount =
          match m with
          | A.Msz.B -> None
          | A.Msz.H -> Some 1
          | A.Msz.S | A.Msz.W -> Some 2
          | A.Msz.D | A.Msz.X -> Some 3
        in
        O.Mem
          {
            Rivet_aarch64_encode.Mem.base =
              gpr env ~width:w64 (loc_view env base);
            offset =
              Rivet_aarch64_encode.Disp.Reg
                {
                  index = gpr env ~width:w32 (loc_view env index);
                  extend = Rivet_aarch64_encode.Extend.Sxtw;
                  amount;
                };
            writeback = false;
            pre = true;
          }
  in
  let gp ~width = O.Reg (gpr env ~width (loc_view env rt)) in
  let fp ~double = O.Freg (fpr env ~double (loc_view env rt)) in
  let op, reg =
    match (m, load) with
    | A.Msz.B, true -> (Op.Ldrb, gp ~width:w32)
    | A.Msz.B, false -> (Op.Strb, gp ~width:w32)
    | A.Msz.H, true -> (Op.Ldrh, gp ~width:w32)
    | A.Msz.H, false -> (Op.Strh, gp ~width:w32)
    | A.Msz.W, true -> (Op.Ldr, gp ~width:w32)
    | A.Msz.W, false -> (Op.Str, gp ~width:w32)
    | A.Msz.X, true -> (Op.Ldr, gp ~width:w64)
    | A.Msz.X, false -> (Op.Str, gp ~width:w64)
    | A.Msz.S, true -> (Op.Ldr, fp ~double:false)
    | A.Msz.S, false -> (Op.Str, fp ~double:false)
    | A.Msz.D, true -> (Op.Ldr, fp ~double:true)
    | A.Msz.D, false -> (Op.Str, fp ~double:true)
  in
  ins op [ reg; mem ]

(* A whole vector register to or from memory: a Q register for four lanes of
   binary32 or two of binary64, a D register for two of binary32. *)
let vector_access env ~load (arr : A.Arr.t) ~rt ~base ~offset =
  match arr with
  | A.Arr.S2 -> access env ~load A.Msz.D ~rt ~base ~offset
  | A.Arr.S4 | A.Arr.D2 ->
      let m =
        Rivet_aarch64_encode.Mem.
          {
            base = gpr env ~width:w64 (loc_view env base);
            offset = Rivet_aarch64_encode.Disp.Const offset;
            writeback = false;
            pre = true;
          }
      in
      ins (if load then Op.Ldr else Op.Str) [ qreg env rt; O.Mem m ]

(* {1 Selected forms} *)

let address env reference =
  match env.reference reference with
  | Some (symbol, addend) ->
      let s = Rivet_asm_core.Expr.Symbol symbol in
      if Int64.equal addend 0L then s
      else
        Rivet_asm_core.Expr.Binary
          ( Rivet_asm_core.Expr.Add,
            s,
            Rivet_asm_core.Expr.Const (Rivet_foundation.Bigint.of_int64 addend)
          )
  | None -> refuse env (R.Form "an unrecorded reference")

let bitfield ~signed ~rd ~rn ~lsb ~width =
  ins
    (if signed then Op.Sbfx else Op.Ubfx)
    [ rd; rn; imm_int lsb; imm_int width ]

(* x18, which the table binding's entry sets to the caller's table. *)
let table_base =
  { Rivet_aarch64_encode.Reg.num = 18; width = 64; is_sp = false }

(* [value] in [reg] by a move and as many keeps as it has nonzero halfwords. *)
let materialize reg value =
  let quarter k =
    Int64.logand (Int64.shift_right_logical value (16 * k)) 0xFFFFL
  in
  let shift k =
    O.Shift { Rivet_aarch64_encode.Shift.kind = Lsl; amount = 16 * k }
  in
  ins Op.Movz [ O.Reg reg; imm (quarter 0) ]
  :: List.filter_map
       (fun k ->
         if Int64.equal (quarter k) 0L then None
         else Some (ins Op.Movk [ O.Reg reg; imm (quarter k); shift k ]))
       [ 1; 2; 3 ]

let ( ++ ) = List.append

let instructions env (op : A.t) ~(uses : Loc.t list) ~(defs : Loc.t list) :
    I.t list =
  let u = nth env "use" uses and d = nth env "def" defs in
  let binary opcode sz =
    [ ins opcode [ g env sz (d 0); g env sz (u 0); g env sz (u 1) ] ]
  in
  let mutated m = env.mutation = Some m in
  match op with
  | A.Add (sz, _, _) -> binary Op.Add sz
  | A.Add_imm (sz, _, k) ->
      [ ins Op.Add [ g env sz (d 0); g env sz (u 0); imm k ] ]
  | A.Add_lo12 (_, _) when mutated Mutation.Dropped_lo12 ->
      [ ins Op.Add [ g env A.Sz.X (d 0); g env A.Sz.X (u 0); imm 0L ] ]
  | A.Add_lo12 (_, view)
    when match
           env.reference
             (Mir_target.Reference.View
                (view, Mir_target.Reference.Form.Page_offset))
         with
         | Some (symbol, _) -> Option.is_some (env.table_slot symbol)
         | None -> false ->
      (* a table-bound region: its base is already in the register, so the
         low twelve bits of the view's offset are all that remain *)
      let _, addend =
        Option.get
          (env.reference
             (Mir_target.Reference.View
                (view, Mir_target.Reference.Form.Page_offset)))
      in
      [
        ins Op.Add
          [
            g env A.Sz.X (d 0);
            g env A.Sz.X (u 0);
            imm (Int64.logand addend 0xFFFL);
          ];
      ]
  | A.Add_lo12 (_, view) ->
      let target =
        address env
          (Mir_target.Reference.View
             (view, Mir_target.Reference.Form.Page_offset))
      in
      [
        ins Op.Add
          [
            g env A.Sz.X (d 0);
            g env A.Sz.X (u 0);
            O.Sym (Rivet_asm_core.Expr.Modifier ("lo12", target));
          ];
      ]
  | A.Adrp view
    when match
           env.reference
             (Mir_target.Reference.View (view, Mir_target.Reference.Form.Page))
         with
         | Some (symbol, _) -> Option.is_some (env.table_slot symbol)
         | None -> false ->
      (* a table-bound region: the base from the caller's table, then the
         whole pages of the view's offset *)
      let symbol, addend =
        Option.get
          (env.reference
             (Mir_target.Reference.View (view, Mir_target.Reference.Form.Page)))
      in
      let slot = (Option.get (env.table_slot symbol) :> int) in
      let rd = gpr env ~width:w64 (loc_view env (d 0)) in
      let page = Int64.logand addend (Int64.lognot 0xFFFL) in
      ins Op.Ldr
        [
          O.Reg rd;
          O.Mem
            {
              Rivet_aarch64_encode.Mem.base = table_base;
              offset = Rivet_aarch64_encode.Disp.Const (Int64.of_int (8 * slot));
              writeback = false;
              pre = true;
            };
        ]
      ::
      (if Int64.equal page 0L then []
       else if Int64.compare page 0xFFF000L <= 0 then
         [ ins Op.Add [ O.Reg rd; O.Reg rd; imm page ] ]
       else
         let scratch =
           { Rivet_aarch64_encode.Reg.num = 16; width = 64; is_sp = false }
         in
         materialize scratch page
         @ [ ins Op.Add [ O.Reg rd; O.Reg rd; O.Reg scratch ] ])
  | A.Adrp view ->
      let target =
        address env
          (Mir_target.Reference.View (view, Mir_target.Reference.Form.Page))
      in
      [ ins Op.Adrp [ g env A.Sz.X (d 0); O.Sym target ] ]
  | A.Bl { callee; _ } ->
      let target = address env (Mir_target.Reference.Call callee) in
      [ ins Op.Bl [ O.Sym target ] ]
  | A.Cmp (sz, _, _) -> [ ins Op.Cmp [ g env sz (u 0); g env sz (u 1) ] ]
  | A.Cmp_imm (sz, _, k) -> [ ins Op.Cmp [ g env sz (u 0); imm k ] ]
  | A.Csel (sz, c, _, _, _) ->
      [
        ins Op.Csel
          [ g env sz (d 0); g env sz (u 1); g env sz (u 2); sym (cond_name c) ];
      ]
  | A.Cset (c, _) -> [ ins Op.Cset [ g env A.Sz.W (d 0); sym (cond_name c) ] ]
  | A.Ext { signed; from; _ } ->
      [
        bitfield ~signed
          ~rd:(g env A.Sz.W (d 0))
          ~rn:(g env A.Sz.W (u 0))
          ~lsb:0
          ~width:(Mir_width.bits from :> int);
      ]
  | A.Fbin (o, fsz, _, _) -> (
      let fr l = f env fsz l in
      match o with
      | A.Fop.Add -> [ ins Op.Fadd [ fr (d 0); fr (u 0); fr (u 1) ] ]
      | A.Fop.Div -> [ ins Op.Fdiv [ fr (d 0); fr (u 0); fr (u 1) ] ]
      | A.Fop.Mul -> [ ins Op.Fmul [ fr (d 0); fr (u 0); fr (u 1) ] ]
      | A.Fop.Sub when mutated Mutation.Commuted_sub ->
          [ ins Op.Fsub [ fr (d 0); fr (u 1); fr (u 0) ] ]
      | A.Fop.Sub -> [ ins Op.Fsub [ fr (d 0); fr (u 0); fr (u 1) ] ]
      | A.Fop.Max -> [ ins Op.Fmax [ fr (d 0); fr (u 0); fr (u 1) ] ])
  | A.Fcmp (fsz, _, _) -> [ ins Op.Fcmp [ f env fsz (u 0); f env fsz (u 1) ] ]
  | A.Fcsel (fsz, c, _, _, _) ->
      [
        ins Op.Fcsel
          [
            f env fsz (d 0); f env fsz (u 1); f env fsz (u 2); sym (cond_name c);
          ];
      ]
  | A.Fcvt (to_, _) ->
      let from = match to_ with A.Fsz.D -> A.Fsz.S | A.Fsz.S -> A.Fsz.D in
      [ ins Op.Fcvt [ f env to_ (d 0); f env from (u 0) ] ]
  | A.Fcvtzs (fsz, _) ->
      [ ins Op.Fcvtzs [ g env A.Sz.X (d 0); f env fsz (u 0) ] ]
  | A.Fmov (fsz, _) -> [ ins Op.Fmov [ f env fsz (d 0); f env fsz (u 0) ] ]
  | A.Fmov_from_gpr (fsz, _) ->
      let sz = match fsz with A.Fsz.D -> A.Sz.X | A.Fsz.S -> A.Sz.W in
      [ ins Op.Fmov [ f env fsz (d 0); g env sz (u 0) ] ]
  | A.Fmadd (fsz, _, _, _) ->
      [
        ins Op.Fmadd
          [ f env fsz (d 0); f env fsz (u 0); f env fsz (u 1); f env fsz (u 2) ];
      ]
  | A.Fmov_to_gpr (fsz, _) ->
      let sz = match fsz with A.Fsz.D -> A.Sz.X | A.Fsz.S -> A.Sz.W in
      [ ins Op.Fmov [ g env sz (d 0); f env fsz (u 0) ] ]
  | A.Funary (u_, fsz, _) ->
      let opcode =
        match u_ with
        | A.Funary.Fneg -> Op.Fneg
        | A.Funary.Frintz -> Op.Frintz
        | A.Funary.Fsqrt -> Op.Fsqrt
      in
      [ ins opcode [ f env fsz (d 0); f env fsz (u 0) ] ]
  | A.Ldr (m, _, k) ->
      [ access env ~load:true m ~rt:(d 0) ~base:(u 0) ~offset:k ]
  | A.Ldr_idx (m, _, _) ->
      [ access env ~index:(u 1) ~load:true m ~rt:(d 0) ~base:(u 0) ~offset:0L ]
  | A.Logic (o, sz, _, _) ->
      binary
        (match o with
        | A.Logic.And -> Op.And
        | A.Logic.Eor -> Op.Eor
        | A.Logic.Orr -> Op.Orr)
        sz
  | A.Logic_imm (o, sz, _, k) ->
      [
        ins
          (match o with
          | A.Logic.And -> Op.And
          | A.Logic.Eor -> Op.Eor
          | A.Logic.Orr -> Op.Orr)
          [ g env sz (d 0); g env sz (u 0); imm k ];
      ]
  | A.Mov (sz, _) -> [ ins Op.Mov [ g env sz (d 0); g env sz (u 0) ] ]
  | A.Movk (sz, _, v, sh) ->
      [
        ins Op.Movk
          [
            g env sz (d 0);
            imm_int v;
            O.Shift { Rivet_aarch64_encode.Shift.kind = Lsl; amount = sh };
          ];
      ]
  | A.Movn (sz, v, sh) ->
      [
        ins Op.Movn
          [
            g env sz (d 0);
            imm_int v;
            O.Shift { Rivet_aarch64_encode.Shift.kind = Lsl; amount = sh };
          ];
      ]
  | A.Movz (ty, v, sh) ->
      let sz =
        match ty with
        | Mir_type.Int Mir_width.W64 | Mir_type.Ptr -> A.Sz.X
        | _ -> A.Sz.W
      in
      [
        ins Op.Movz
          [
            g env sz (d 0);
            imm_int v;
            O.Shift { Rivet_aarch64_encode.Shift.kind = Lsl; amount = sh };
          ];
      ]
  | A.Mrs_fpcr _ -> [ ins Op.Mrs [ g env A.Sz.X (d 0); sym "fpcr" ] ]
  | A.Msr_fpcr _ -> [ ins Op.Msr [ sym "fpcr"; g env A.Sz.X (u 0) ] ]
  | A.Msub (sz, _, _, _) ->
      [
        ins Op.Msub
          [ g env sz (d 0); g env sz (u 0); g env sz (u 1); g env sz (u 2) ];
      ]
  | A.Mul (sz, _, _) -> binary Op.Mul sz
  | A.Scvtf (fsz, _) -> [ ins Op.Scvtf [ f env fsz (d 0); g env A.Sz.X (u 0) ] ]
  | A.Scvtf_vec _ | A.Uzp1_h _ | A.Vadd_w _ | A.Vshift _ | A.Xtl_w _ ->
      (* encoded words: see [items] *)
      refuse env (R.Location (form_name op ^ " is an encoded-word form"))
  | A.Sdiv (sz, _, _) -> binary Op.Sdiv sz
  | A.Shift_imm (o, sz, _, k) ->
      let bits = (width_bits sz :> int) in
      let rd = g env sz (d 0) and rn = g env sz (u 0) in
      [
        (match o with
        | A.Shift.Lsl -> ins Op.Ubfiz [ rd; rn; imm_int k; imm_int (bits - k) ]
        | A.Shift.Lsr -> ins Op.Ubfx [ rd; rn; imm_int k; imm_int (bits - k) ]
        | A.Shift.Asr -> ins Op.Sbfx [ rd; rn; imm_int k; imm_int (bits - k) ]);
      ]
  | A.Str (m, _, k, _) ->
      [ access env ~load:false m ~rt:(u 1) ~base:(u 0) ~offset:k ]
  | A.Str_idx (m, _, _, _) ->
      [ access env ~index:(u 1) ~load:false m ~rt:(u 2) ~base:(u 0) ~offset:0L ]
  | A.Sub (sz, _, _) when mutated Mutation.Commuted_sub ->
      [ ins Op.Sub [ g env sz (d 0); g env sz (u 1); g env sz (u 0) ] ]
  | A.Sub (sz, _, _) -> binary Op.Sub sz
  | A.Sub_imm (sz, _, k) ->
      [ ins Op.Sub [ g env sz (d 0); g env sz (u 0); imm k ] ]
  | A.Sxtw _ -> [ ins Op.Sxtw [ g env A.Sz.X (d 0); g env A.Sz.W (u 0) ] ]
  | A.Trunc (w, _) ->
      [
        bitfield ~signed:false
          ~rd:(g env A.Sz.W (d 0))
          ~rn:(g env A.Sz.W (u 0))
          ~lsb:0
          ~width:(Mir_width.bits w :> int);
      ]
  | A.Uxtw _ | A.Wtrunc _ ->
      [ ins Op.Mov [ g env A.Sz.W (d 0); g env A.Sz.W (u 0) ] ]
  | A.Dup_elem (arr, _) ->
      [
        ins Op.Dup
          [
            vec env arr (d 0); O.Vlane (vnum env (u 0), lane (A.Arr.fsz arr), 0);
          ];
      ]
  | A.Dup_w _ -> [ ins Op.Dup [ vec env A.Arr.S4 (d 0); g env A.Sz.W (u 0) ] ]
  | A.Dup_mask (arr, _) ->
      let sz =
        match arr with A.Arr.D2 -> A.Sz.X | A.Arr.S2 | A.Arr.S4 -> A.Sz.W
      in
      [ ins Op.Dup [ vec env arr (d 0); g env sz (u 0) ] ]
  | A.Dup_half (first, _) ->
      let k = Mir_type.Lane.to_int first / 2 in
      let k = if mutated Mutation.Wrong_lane then 1 - k else k in
      [
        ins Op.Dup
          [
            f env A.Fsz.D (d 0);
            O.Vlane (vnum env (u 0), Rivet_aarch64_encode.Lane.D, k);
          ];
      ]
  | A.Dup_lane (fsz, k, _) ->
      let k = Mir_type.Lane.to_int k in
      let k = if mutated Mutation.Wrong_lane then k lxor 1 else k in
      [ ins Op.Dup [ f env fsz (d 0); O.Vlane (vnum env (u 0), lane fsz, k) ] ]
  | A.Fcvtl _ ->
      [
        ins Op.Fcvtl
          [
            O.Vec (vnum env (d 0), Rivet_aarch64_encode.Varr.D2);
            O.Vec (vnum env (u 0), Rivet_aarch64_encode.Varr.S2);
          ];
      ]
  | A.Fcvtn _ ->
      [
        ins Op.Fcvtn
          [
            O.Vec (vnum env (d 0), Rivet_aarch64_encode.Varr.S2);
            O.Vec (vnum env (u 0), Rivet_aarch64_encode.Varr.D2);
          ];
      ]
  | A.Ins_half _ ->
      (* the 2s vector as the upper half, the tied 4s vector in place *)
      [
        ins Op.Ins
          [
            O.Vlane (vnum env (d 0), Rivet_aarch64_encode.Lane.D, 1);
            O.Vlane (vnum env (u 1), Rivet_aarch64_encode.Lane.D, 0);
          ];
      ]
  | A.Ins_lane (fsz, k, _, _) ->
      let k = Mir_type.Lane.to_int k in
      let k = if mutated Mutation.Wrong_lane then k lxor 1 else k in
      [
        ins Op.Ins
          [
            O.Vlane (vnum env (d 0), lane fsz, k);
            O.Vlane (vnum env (u 1), lane fsz, 0);
          ];
      ]
  | A.Ld1_lane (fsz, k, _, _) ->
      let k = Mir_type.Lane.to_int k in
      let k = if mutated Mutation.Wrong_lane then k lxor 1 else k in
      [
        ins Op.Ld1
          [
            O.Vlist_lane (vnum env (d 0), lane fsz, k);
            mem env ~base:(u 1) ~offset:0L;
          ];
      ]
  | A.Ld1r (arr, _) ->
      [
        ins Op.Ld1r
          [ O.Vlist (vnum env (d 0), varr arr); mem env ~base:(u 0) ~offset:0L ];
      ]
  | A.St1_lane (fsz, k, _, _) ->
      let k = Mir_type.Lane.to_int k in
      let k = if mutated Mutation.Wrong_lane then k lxor 1 else k in
      [
        ins Op.St1
          [
            O.Vlist_lane (vnum env (u 0), lane fsz, k);
            mem env ~base:(u 1) ~offset:0L;
          ];
      ]
  | A.Ldr_ivec (_, _, k) ->
      [ vector_access env ~load:true A.Arr.S4 ~rt:(d 0) ~base:(u 0) ~offset:k ]
  | A.Ldr_vec (arr, _, k) ->
      [ vector_access env ~load:true arr ~rt:(d 0) ~base:(u 0) ~offset:k ]
  | A.Str_ivec (_, _, k, _) ->
      [ vector_access env ~load:false A.Arr.S4 ~rt:(u 1) ~base:(u 0) ~offset:k ]
  | A.Str_vec (arr, _, k, _) ->
      [ vector_access env ~load:false arr ~rt:(u 1) ~base:(u 0) ~offset:k ]
  | A.Vfbin (o, arr, _, _) ->
      let opcode =
        match o with
        | A.Fop.Add -> Op.Fadd
        | A.Fop.Div -> Op.Fdiv
        | A.Fop.Max -> Op.Fmax
        | A.Fop.Mul -> Op.Fmul
        | A.Fop.Sub -> Op.Fsub
      in
      [ ins opcode [ vec env arr (d 0); vec env arr (u 0); vec env arr (u 1) ] ]
  | A.Vfmla (arr, _, _, _) ->
      (* the accumulator is tied to the result *)
      [
        ins Op.Fmla [ vec env arr (d 0); vec env arr (u 1); vec env arr (u 2) ];
      ]
  | A.Vfunary (u_, arr, _) ->
      let opcode =
        match u_ with
        | A.Funary.Fneg -> Op.Fneg
        | A.Funary.Frintz -> Op.Frintz
        | A.Funary.Fsqrt -> Op.Fsqrt
      in
      [ ins opcode [ vec env arr (d 0); vec env arr (u 0) ] ]
  | A.Vbit _ ->
      (* the else value's register is the result's *)
      let b16 = Rivet_aarch64_encode.Varr.B16 in
      [
        ins Op.Bit
          [
            O.Vec (vnum env (d 0), b16);
            O.Vec (vnum env (u 1), b16);
            O.Vec (vnum env (u 2), b16);
          ];
      ]
  | A.Vfcmp (c, arr, _, _) ->
      let opcode =
        match c with
        | A.Vcmp.Eq -> Op.Fcmeq
        | A.Vcmp.Ge -> Op.Fcmge
        | A.Vcmp.Gt -> Op.Fcmgt
      in
      [ ins opcode [ vec env arr (d 0); vec env arr (u 0); vec env arr (u 1) ] ]
  | A.Vlogic (o, _, _) ->
      let b16 = Rivet_aarch64_encode.Varr.B16 in
      let opcode =
        match o with
        | A.Logic.And -> Op.And
        | A.Logic.Eor -> Op.Eor
        | A.Logic.Orr -> Op.Orr
      in
      [
        ins opcode
          [
            O.Vec (vnum env (d 0), b16);
            O.Vec (vnum env (u 0), b16);
            O.Vec (vnum env (u 1), b16);
          ];
      ]
  | A.Vnot _ ->
      let b16 = Rivet_aarch64_encode.Varr.B16 in
      [
        ins Op.Not [ O.Vec (vnum env (d 0), b16); O.Vec (vnum env (u 0), b16) ];
      ]
  | A.Vcast _ ->
      let b16 = Rivet_aarch64_encode.Varr.B16 in
      [
        ins Op.Mov [ O.Vec (vnum env (d 0), b16); O.Vec (vnum env (u 0), b16) ];
      ]
  | A.Vmov (arr, _) ->
      let a =
        match arr with
        | A.Arr.S2 -> Rivet_aarch64_encode.Varr.B8
        | A.Arr.S4 | A.Arr.D2 -> Rivet_aarch64_encode.Varr.B16
      in
      [ ins Op.Mov [ O.Vec (vnum env (d 0), a); O.Vec (vnum env (u 0), a) ] ]
  | A.Vwiden _ -> [ ins Op.Fmov [ f env A.Fsz.D (d 0); f env A.Fsz.D (u 0) ] ]

(* {1 Allocation-added forms} *)

(* A register-to-register or frame transfer. *)
let transfer ?mutation ?(save = false) env ~(dst : Loc.t) ~(src : Loc.t) :
    I.t list =
  match (dst, src) with
  | Loc.Reg d, Loc.Reg s -> (
      match (d.Mir_target.View.bank, s.Mir_target.View.bank) with
      | Mir_target.Bank.Gpr, Mir_target.Bank.Gpr ->
          let width =
            Mir_target.Bits.of_int
              (min
                 (d.Mir_target.View.bits :> int)
                 (s.Mir_target.View.bits :> int))
          in
          [ ins Op.Mov [ O.Reg (gpr env ~width d); O.Reg (gpr env ~width s) ] ]
      | Mir_target.Bank.Fpr, Mir_target.Bank.Fpr
        when d.Mir_target.View.bits = Machine_ir.Mir_target.Bits.of_int 128
             && s.Mir_target.View.bits = Machine_ir.Mir_target.Bits.of_int 128
        ->
          let num v = (fpr env ~double:true v).Rivet_aarch64_encode.Freg.num in
          [
            ins Op.Mov
              [
                O.Vec (num d, Rivet_aarch64_encode.Varr.B16);
                O.Vec (num s, Rivet_aarch64_encode.Varr.B16);
              ];
          ]
      | Mir_target.Bank.Fpr, Mir_target.Bank.Fpr
        when d.Mir_target.View.bits <= Machine_ir.Mir_target.Bits.of_int 64
             && s.Mir_target.View.bits <= Machine_ir.Mir_target.Bits.of_int 64
        ->
          let double =
            d.Mir_target.View.bits = Machine_ir.Mir_target.Bits.of_int 64
          in
          [
            ins Op.Fmov
              [ O.Freg (fpr env ~double d); O.Freg (fpr env ~double s) ];
          ]
      | bank, _ ->
          refuse env
            (R.Frame_access
               { bytes = Int64.of_int (d.Mir_target.View.bits :> int); bank }))
  | Loc.Mem { base; offset; bytes }, Loc.Reg r
  | Loc.Reg r, Loc.Mem { base; offset; bytes } -> (
      let load = match dst with Loc.Reg _ -> true | _ -> false in
      let m =
        match (r.Mir_target.View.bank, bytes) with
        | Mir_target.Bank.Fpr, 16L -> None
        | Mir_target.Bank.Gpr, 8L ->
            Some
              (if mutation = Some Mutation.Narrow_spill && not save then A.Msz.W
               else A.Msz.X)
        | Mir_target.Bank.Gpr, 4L -> Some A.Msz.W
        | Mir_target.Bank.Fpr, 8L -> Some A.Msz.D
        | Mir_target.Bank.Fpr, 4L -> Some A.Msz.S
        | _ -> None
      in
      match (m, r.Mir_target.View.bank, bytes) with
      | Some m, _, _ ->
          [ access env ~load m ~rt:(Loc.Reg r) ~base:(Loc.Reg base) ~offset ]
      | None, Mir_target.Bank.Fpr, 16L ->
          let mem =
            O.Mem
              {
                Rivet_aarch64_encode.Mem.base = gpr env ~width:w64 base;
                offset = Rivet_aarch64_encode.Disp.Const offset;
                writeback = false;
                pre = true;
              }
          in
          [
            ins (if load then Op.Ldr else Op.Str) [ qreg env (Loc.Reg r); mem ];
          ]
      | None, _, _ ->
          refuse env (R.Frame_access { bytes; bank = r.Mir_target.View.bank }))
  | Loc.Slot _, _ | _, Loc.Slot _ -> refuse env (R.Location "a frame slot")
  | Loc.Mem _, Loc.Mem _ -> refuse env (R.Location "memory to memory")

(* The stack pointer moved by [delta] bytes. *)
let stack_step env delta : I.t list =
  let sp =
    O.Reg { Rivet_aarch64_encode.Reg.num = 31; width = 64; is_sp = true }
  in
  ignore env;
  if Int64.compare delta 0L < 0 then
    [ ins Op.Sub [ sp; sp; imm (Int64.neg delta) ] ]
  else [ ins Op.Add [ sp; sp; imm delta ] ]

(* {1 Terminators} *)

let invert (c : A.Cond.t) : A.Cond.t =
  match c with
  | A.Cond.Eq -> A.Cond.Ne
  | A.Cond.Ne -> A.Cond.Eq
  | A.Cond.Ge -> A.Cond.Lt
  | A.Cond.Lt -> A.Cond.Ge
  | A.Cond.Gt -> A.Cond.Le
  | A.Cond.Le -> A.Cond.Gt
  | A.Cond.Hi -> A.Cond.Ls
  | A.Cond.Ls -> A.Cond.Hi
  | A.Cond.Hs -> A.Cond.Lo
  | A.Cond.Lo -> A.Cond.Hs
  | A.Cond.Mi -> A.Cond.Pl
  | A.Cond.Pl -> A.Cond.Mi
  | A.Cond.Vc -> A.Cond.Vs
  | A.Cond.Vs -> A.Cond.Vc

let rivet_cond (c : A.Cond.t) =
  match Rivet_aarch64_encode.Cond.of_name (A.Cond.name c) with
  | Some c -> c
  | None -> invalid_arg "Rivet_a64_form.rivet_cond"

(* The conditional branch to [label] taken when [test] holds, optionally
   inverted. *)
let branch env (test : A.test) ~(uses : Loc.t list) ~label ~inverted : I.t =
  match test with
  | A.B_cond (c, _) ->
      let c = if inverted then invert c else c in
      ins (Op.Bcond (rivet_cond c)) [ sym label ]
  | A.Cbz (sz, _) ->
      ins
        (if inverted then Op.Cbnz else Op.Cbz)
        [ g env sz (nth env "use" uses 0); sym label ]
  | A.Cbnz (sz, _) ->
      ins
        (if inverted then Op.Cbz else Op.Cbnz)
        [ g env sz (nth env "use" uses 0); sym label ]

let jump label = ins Op.B [ sym label ]
let ret = ins Op.Ret []

(* A baseline Advanced SIMD form the Rivet encoder does not spell, as its
   encoded words (DDI 0487: SSHLL or USHLL with a zero shift is SXTL or UXTL;
   SCVTF (vector, integer); SHL, USHR and SSHR (immediate)), in place of typed
   instructions. The conformance suite runs each
   on the CPU against [A64_sem]. *)
type item = Insn of I.t | Word of int32

(* SXTL or UXTL Vd.Ta, Vn.Tb: [u] zero-extending, [q] the upper half of the
   source (SXTL2), [immhb] the source element size (8: bytes to halfwords, 16:
   halfwords to words). *)
let xtl ~u ~q ~immhb ~rn ~rd =
  Int32.of_int
    ((q lsl 30) lor (u lsl 29) lor (0b011110 lsl 23) lor (immhb lsl 16)
   lor (0b101001 lsl 10) lor (rn lsl 5) lor rd)

let words env (op : A.t) ~(uses : Loc.t list) ~(defs : Loc.t list) =
  let u k = vnum env (nth env "use" uses k)
  and d k = vnum env (nth env "def" defs k) in
  match op with
  | A.Scvtf_vec _ ->
      (* SCVTF Vd.4S, Vn.4S *)
      Some [ Int32.of_int (0x4E21D800 lor (u 0 lsl 5) lor d 0) ]
  | A.Uzp1_h _ ->
      (* UZP1 Vd.8H, Vn.8H, Vm.8H *)
      Some
        [ Int32.of_int (0x4E401800 lor (u 1 lsl 16) lor (u 0 lsl 5) lor d 0) ]
  | A.Vadd_w _ ->
      (* ADD Vd.4S, Vn.4S, Vm.4S *)
      Some
        [ Int32.of_int (0x4EA08400 lor (u 1 lsl 16) lor (u 0 lsl 5) lor d 0) ]
  | A.Vshift (o, k, _) ->
      (* Q = 1, .4s: immh:immb is 32 + k for SHL, 64 - k for a right shift *)
      let base, immhb =
        match o with
        | A.Shift.Lsl -> (0x4F005400, 32 + k)
        | A.Shift.Lsr -> (0x6F000400, 64 - k)
        | A.Shift.Asr -> (0x4F000400, 64 - k)
      in
      Some [ Int32.of_int (base lor (immhb lsl 16) lor (u 0 lsl 5) lor d 0) ]
  | A.Xtl_w { signed; from = Mir_width.W8; first; _ } ->
      let first = Mir_type.Lane.to_int first in
      (* bytes to halfwords (the half holding the four lanes), then the
         halfwords' half to words, in the destination *)
      let u' = if signed then 0 else 1 in
      Some
        [
          xtl ~u:u' ~q:(first / 8) ~immhb:8 ~rn:(u 0) ~rd:(d 0);
          xtl ~u:u' ~q:(first / 4 mod 2) ~immhb:16 ~rn:(d 0) ~rd:(d 0);
        ]
  | A.Xtl_w { signed; from = Mir_width.W16; first; _ } ->
      let first = Mir_type.Lane.to_int first in
      Some
        [
          xtl
            ~u:(if signed then 0 else 1)
            ~q:(first / 4) ~immhb:16 ~rn:(u 0) ~rd:(d 0);
        ]
  | A.Xtl_w _ -> refuse env (R.Location "XTL from a width with no form")
  | _ -> None

let items env (op : A.t) ~uses ~defs =
  match words env op ~uses ~defs with
  | Some ws -> List.map (fun w -> Word w) ws
  | None -> List.map (fun i -> Insn i) (instructions env op ~uses ~defs)
