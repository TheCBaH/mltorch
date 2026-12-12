(* One physical RV32 instruction as the Rivet instructions that encode it. The
   selected form says the operation and its immediates; the locations the
   allocator chose say the registers, by operand position. Every instruction
   is four bytes (no compressed extension is enabled) except [la] and [call],
   which are [auipc] and one more; a form's sequence spells out its
   instructions with the labels it branches to. A form Rivet cannot encode is
   a refusal naming it, never an approximation. *)

open Machine_ir
open Machine_target_riscv32
module Loc = Mir_phys.Loc
module A = Machine_rivet_riscv32_module.Rv32_asm
module O = Rv32_op

(* Fault injection for the evidence suite: each is one deliberate mapping
   defect a run under qemu must detect. No consumer passes one. *)
module Mutation = struct
  type t =
    | Bf16_short_vl
        (** a thirty-two-lane bfloat16 store narrowed and stored at VL 31: its
            last lane is never written *)
    | Bf16_stale_sew
        (** a bfloat16 conversion run without its own [vsetvli]: at the binary32
            group's SEW and LMUL rather than half of each *)
    | Branch_sense  (** a fall-through branch tested with the taken sense *)
    | Commuted_sub  (** a binary32 subtraction's operands swapped *)
    | Group_copy_first
        (** a register group's copy moving its first register alone *)
    | Halves_first
        (** a lane pair sum's slides by half the lanes, then a quarter, ...:
            lanes [i] and [i + n/2] first, another tree *)
    | Partial_full_vl
        (** a partial vector's configuration at VL 32 rather than its lanes: its
            store writes past its last lane *)
    | Shifted_slot  (** a region's base read from the next slot of the table *)
    | Select_arms  (** a select's two arms exchanged *)
    | Stale_vtype
        (** a block's vector configuration set once, before its first vector
            item, and never changed: a later form of the other width runs under
            it *)
    | Unset_vtype
        (** no [vsetivli] before the vector forms: they run under whatever
            configuration the process starts with *)
end

module Refusal = struct
  type t =
    | External of string  (** a helper this route cannot link *)
    | Location of string  (** an operand where the form needs a register *)
    | No_reference of string  (** a reference the artifact does not record *)
    | Unencodable of string  (** a mnemonic Rivet does not take *)

  let pp fmt = function
    | External n -> Fmt.pf fmt "helper %s has no RV32 implementation" n
    | Location w -> Fmt.pf fmt "%s is not in a register" w
    | No_reference w -> Fmt.pf fmt "no relocation for %s" w
    | Unencodable m -> Fmt.pf fmt "rivet has no RV32 form for %s" m
end

(* What one emitted item is. A conditional branch stays symbolic until the
   function is laid out: one instruction when its target is within reach,
   else the inverted branch over a [jal]. *)
module Item = struct
  type t =
    | Branch of { mnemonic : string; regs : string list; label : string }
    | Insn of { mnemonic : string; ops : A.E.Operand.t list }
    | Label of string

  (* A length or position in the emitted code, in bytes. *)
  module Size =
    Core.Tagged_int.Make
      (struct
        let prefix = "B"
      end)
      ()

  module Size_math = struct
    let zero = Size.of_int 0
    let add a b = Size.of_int (Size.to_int a + Size.to_int b)
    let sub a b = Size.of_int (Size.to_int a - Size.to_int b)
    let min a b = if Size.compare a b <= 0 then a else b
    let distance a b = Size.of_int (abs (Size.to_int a - Size.to_int b))
    let scale n a = Size.of_int (n * Size.to_int a)
    let total = List.fold_left add zero
  end

  let bytes = function
    | Branch _ -> Size.of_int 4
    | Insn { mnemonic = "la" | "call"; _ } -> Size.of_int 8
    | Insn _ -> Size.of_int 4
    | Label _ -> Size_math.zero
end

type env = {
  mutation : Mutation.t option;
  esc : Refusal.t Err.Escape.t;
  reference : Mir_target.Reference.t -> (string * int64) option;
      (** the symbol and addend the artifact records for this reference *)
  table_slot : string -> Core.Table_slot.t option;
      (** the slot of the caller's table a region symbol is addressed through;
          [None]: the symbol is resident in the image *)
  fresh_label : unit -> string;
}

let refuse env r = Err.Escape.throw env.esc r
let mutated env m = env.mutation = Some m
let i mnemonic ops = Item.Insn { mnemonic; ops }
let imm k = A.imm (Int64.to_int k)
let table = Rv32_reg.table.Mir_target.View.name
let scratch = Rv32_reg.scratch.Mir_target.View.name

let name env what (l : Loc.t) =
  match l with
  | Loc.Reg v -> v.Mir_target.View.name
  | Loc.Slot _ | Loc.Mem _ -> refuse env (Refusal.Location what)

let r env what l = A.reg (name env what l)

let nth env what ls k =
  match List.nth_opt ls k with
  | Some l -> l
  | None -> refuse env (Refusal.Location (Fmt.str "%s %d" what k))

let imm12 k = Int64.compare k (-2048L) >= 0 && Int64.compare k 2047L <= 0

(* [k] as the [lui] and [addi] immediates that sum to it modulo 2^32. *)
let split k =
  let low = Int64.sub (Int64.logxor (Int64.logand k 0xFFFL) 0x800L) 0x800L in
  (Int64.logand (Int64.shift_right (Int64.sub k low) 12) 0xFFFFFL, low)

(* [rd = k] for any 32-bit [k]. *)
let load_imm rd k =
  if imm12 k then [ i "li" [ A.reg rd; imm k ] ]
  else
    let high, low = split k in
    i "lui" [ A.reg rd; imm high ]
    ::
    (if Int64.equal low 0L then []
     else [ i "addi" [ A.reg rd; A.reg rd; imm low ] ])

let address env reference what =
  match env.reference reference with
  | Some x -> x
  | None -> refuse env (Refusal.No_reference what)

(* A memory operand [k(base)] for any [k] up to 4094: above 2047 the reserved
   scratch first holds [base + 2047]. *)
let mem_at base k =
  if imm12 k then ([], A.mem base (Int64.to_int k))
  else
    ( [ i "addi" [ A.reg scratch; A.reg base; imm 2047L ] ],
      A.mem scratch (Int64.to_int (Int64.sub k 2047L)) )

(* A select as branches around moves: [p] is read before [rd] is written, so
   any register sharing is sound. *)
let select env ~move ~rd ~p ~a ~b =
  let a, b = if mutated env Mutation.Select_arms then (b, a) else (a, b) in
  let l1 = env.fresh_label () in
  if String.equal rd a then
    [ Item.Branch { mnemonic = "bnez"; regs = [ p ]; label = l1 } ]
    @ move rd b @ [ Item.Label l1 ]
  else if String.equal rd b then
    [ Item.Branch { mnemonic = "beqz"; regs = [ p ]; label = l1 } ]
    @ move rd a @ [ Item.Label l1 ]
  else
    let l2 = env.fresh_label () in
    [ Item.Branch { mnemonic = "bnez"; regs = [ p ]; label = l1 } ]
    @ move rd b
    @ [ i "j" [ A.sym l2 ]; Item.Label l1 ]
    @ move rd a @ [ Item.Label l2 ]

let gmove rd s =
  if String.equal rd s then [] else [ i "mv" [ A.reg rd; A.reg s ] ]

let fmove rd s =
  if String.equal rd s then []
  else [ i "fsgnj.s" [ A.reg rd; A.reg s; A.reg s ] ]

(* {1 Vectors}

   A vector form runs under SEW 32, tail and mask agnostic, with LMUL 1 and vl
   4 for four lanes or LMUL 4 and vl 16 for sixteen ({!Vconfig}): the module
   writer establishes the configuration ({!vsetivli}) where an item needs one
   that is not known to hold. A form needing another configuration on its way
   (the tail-undisturbed slide of a lane insert) restores LMUL 1. *)

module Vconfig = struct
  type t =
    | M1  (** LMUL 1, vl 4 *)
    | M4  (** LMUL 4, vl 16 *)
    | M8  (** LMUL 8, vl 32: past [vsetivli]'s immediate *)
    | M8_part of Mir_type.Lanes.t
        (** LMUL 8 at a partial vector's lanes, below thirty-two *)
end

let vsetivli ?(config = Vconfig.M1) ?vl ?(tail = "ta") () =
  let vl, lmul =
    match config with
    | Vconfig.M1 -> (Option.value vl ~default:(Mir_type.Lanes.of_int 4), "m1")
    | Vconfig.M4 -> (Option.value vl ~default:(Mir_type.Lanes.of_int 16), "m4")
    | Vconfig.M8 -> (Option.value vl ~default:(Mir_type.Lanes.of_int 32), "m8")
    | Vconfig.M8_part n -> (Option.value vl ~default:n, "m8")
  in
  i "vsetivli"
    [
      A.reg "zero";
      A.imm (Mir_type.Lanes.to_int vl);
      A.sym "e32";
      A.sym lmul;
      A.sym tail;
      A.sym "ma";
    ]

(* A configuration's items: [vsetivli], or for vl 32 the count in the
   reserved scratch and [vsetvli]. *)
let vconfig (c : Vconfig.t) =
  match c with
  | Vconfig.M8 ->
      let s = Rv32_reg.scratch.Mir_target.View.name in
      [
        i "addi" [ A.reg s; A.reg "zero"; A.imm 32 ];
        i "vsetvli"
          [
            A.reg "zero";
            A.reg s;
            A.sym "e32";
            A.sym "m8";
            A.sym "ta";
            A.sym "ma";
          ];
      ]
  | Vconfig.M1 | Vconfig.M4 | Vconfig.M8_part _ -> [ vsetivli ~config:c () ]

(* The configuration a vector form runs under: LMUL 8 at a partial vector's
   lanes when one of its vector values is partial, LMUL 8 when one has
   thirty-two lanes, LMUL 4 when one has sixteen. *)
let form_config (op : Rv32_vop.t) =
  let has k (t : Mir_type.t) =
    match Rv32_vop.lanes_of t with
    | Some n -> Mir_type.Lanes.to_int n = k
    | None -> false
  in
  let sixteen = has 16
  and thirty_two t = has 32 t || Mir_type.equal t Rv32_vop.i16x32
  and partial t =
    match Rv32_vop.lanes_of t with
    | Some n when Rv32_vop.partial n -> Some n
    | _ when Rv32_vop.half_group t -> (
        match t with
        | Mir_type.Vec (_, n) when Rv32_vop.partial n -> Some n
        | _ -> None)
    | _ -> None
  in
  let tys =
    List.map (fun (v : Mir_value.t) -> v.Mir_value.ty) (Rv32_vop.uses op)
    @ match Rv32_vop.typing op with Ok ts -> ts | Error _ -> []
  in
  match List.find_map partial tys with
  | Some n -> Vconfig.M8_part n
  | None ->
      if List.exists thirty_two tys then Vconfig.M8
      else if List.exists sixteen tys then Vconfig.M4
      else Vconfig.M1

let v0 = Rv32_reg.vector_scratch.Mir_target.View.name

(* the grouped choice's group copy scratch (v24-v27), free between moves *)
let group_scratch =
  (Machine_target_riscv32.Rv32_regs.Grouped.copy_scratch Mir_target.Bank.Vector
     ~bits:(Mir_target.Bits.of_int 512))
    .Mir_target.View.name

(* the grouped choice's group cycle scratch (v28-v31) *)
let group_cycle_scratch =
  (Machine_target_riscv32.Rv32_regs.Grouped.cycle_scratch Mir_target.Bank.Vector
     ~bits:(Mir_target.Bits.of_int 512))
    .Mir_target.View.name

(* a single register's copy scratch (v5), which no choice allocates *)
let single_copy_scratch =
  (Machine_target_riscv32.Rv32_regs.copy_scratch Mir_target.Bank.Vector
     ~bits:(Mir_target.Bits.of_int 128))
    .Mir_target.View.name

let vmove rd s =
  if String.equal rd s then [] else [ i "vmv.v.v" [ A.reg rd; A.reg s ] ]

(* an eight-register group's copy: whole registers, under any configuration *)
let gmove8 rd s =
  if String.equal rd s then [] else [ i "vmv8r.v" [ A.reg rd; A.reg s ] ]

(* a group's copy: whole registers, under any configuration *)
let gmove4 env rd s =
  if String.equal rd s then []
  else if mutated env Mutation.Group_copy_first then
    [ i "vmv1r.v" [ A.reg rd; A.reg s ] ]
  else [ i "vmv4r.v" [ A.reg rd; A.reg s ] ]

(* The bfloat16 conversions' narrow group ({!Rv32_op.bf16_scratch}), and the
   half and whole LMUL of [n] lanes: m2 and m4 for sixteen, m4 and m8 for
   thirty-two or a partial vector (whose length VL keeps). *)
let bf16_narrow = "v24"

let bf16_lmuls n =
  if Mir_type.Lanes.to_int n = 16 then ("m2", "m4") else ("m4", "m8")

(* [vsetvli] keeping VL, at another SEW and LMUL of the same ratio *)
let keep_vl ~sew ~lmul =
  [
    i "vsetvli"
      [
        A.reg "zero";
        A.reg "zero";
        A.sym (Printf.sprintf "e%d" (Mir_width.bits sew :> int));
        A.sym lmul;
        A.sym "ta";
        A.sym "ma";
      ];
  ]

let bf16_sew env ~sew ~lmul =
  if mutated env Mutation.Bf16_stale_sew then [] else keep_vl ~sew ~lmul

(* A form on thirty-two 16-bit lanes runs under LMUL 8's configuration (VL
   32, past [vsetivli]'s immediate) at SEW 16 and LMUL 4, keeping VL, then
   restores it. *)
let at_e16m4 body =
  keep_vl ~sew:Mir_width.W16 ~lmul:"m4"
  @ body
  @ keep_vl ~sew:Mir_width.W32 ~lmul:"m8"

let vitems env (op : Rv32_vop.t) ~(uses : Loc.t list) ~(defs : Loc.t list) :
    Item.t list =
  let u k = name env "use" (nth env "use" uses k)
  and d k = name env "def" (nth env "def" defs k) in
  let ru k = A.reg (u k) and rd k = A.reg (d k) in
  let module V = Rv32_vop in
  (* a binary32 scalar operand of a vector form, every lane's *)
  let scalar (v : Mir_value.t) = Mir_type.equal v.Mir_value.ty Mir_type.F32 in
  (* [vsetivli] at a narrow element width *)
  let narrow ~vl ~sew ~lmul ?(tail = "ta") () =
    i "vsetivli"
      [
        A.reg "zero";
        A.imm vl;
        A.sym (Printf.sprintf "e%d" sew);
        A.sym lmul;
        A.sym tail;
        A.sym "ma";
      ]
  in
  match op with
  | V.Vadd _ -> [ i "vadd.vv" [ rd 0; ru 0; ru 1 ] ]
  | V.Vcast _ | V.Vmv _ -> (
      match nth env "def" defs 0 with
      | Loc.Reg { Mir_target.View.span = Mir_target.Span.Four; _ } ->
          gmove4 env (d 0) (u 0)
      | Loc.Reg { Mir_target.View.span = Mir_target.Span.Eight; _ } ->
          gmove8 (d 0) (u 0)
      | _ -> vmove (d 0) (u 0))
  | V.Vext { signed; from; first; _ } ->
      let first = Mir_type.Lane.to_int first in
      let ext =
        Printf.sprintf "v%cext.vf%d"
          (if signed then 's' else 'z')
          (32 / (Mir_width.bits from :> int))
      in
      let sew = Printf.sprintf "e%d" (Mir_width.bits from :> int) in
      if first = 0 then [ i ext [ rd 0; ru 0 ] ]
      else
        [
          i "vsetivli"
            [
              A.reg "zero";
              A.imm (128 / (Mir_width.bits from :> int));
              A.sym sew;
              A.sym "m1";
              A.sym "ta";
              A.sym "ma";
            ];
          i "vslidedown.vi" [ A.reg v0; ru 0; A.imm first ];
          vsetivli ();
          i ext [ rd 0; A.reg v0 ];
        ]
  | V.Vle_bf16 (_, n, _) ->
      let half, whole = bf16_lmuls n in
      bf16_sew env ~sew:Mir_width.W16 ~lmul:half
      @ [
          i "vle16.v" [ A.reg bf16_narrow; A.mem (u 0) 0 ];
          i "vfwcvtbf16.f.f.v" [ rd 0; A.reg bf16_narrow ];
        ]
      @ bf16_sew env ~sew:Mir_width.W32 ~lmul:whole
  | V.Vle_int (w, n, _) when Mir_type.Lanes.to_int n = 32 || Rv32_vop.partial n
    ->
      (* half a group of eight at LMUL 4, at the form's length *)
      at_e16m4
        [
          i
            (Fmt.str "vle%d.v" (Mir_width.bits w :> int))
            [ rd 0; A.mem (u 0) 0 ];
        ]
  | V.Vle_int (w, n, _) ->
      let n = Mir_type.Lanes.to_int n in
      (* a register, or half a group at LMUL 2 *)
      let b = (Mir_width.bits w :> int) in
      [
        i "vsetivli"
          [
            A.reg "zero";
            A.imm n;
            A.sym (Printf.sprintf "e%d" b);
            A.sym (if n * b > 128 then "m2" else "m1");
            A.sym "ta";
            A.sym "ma";
          ];
        i (Printf.sprintf "vle%d.v" b) [ rd 0; A.mem (u 0) 0 ];
        vsetivli ();
      ]
  | V.Vshift (o, k, _) -> [ i (Rv32_kind.Shift.name o) [ rd 0; ru 0; A.imm k ] ]
  | V.Vfbin (Rv32_kind.Fop.Sub, a, b) when mutated env Mutation.Commuted_sub ->
      if scalar b then [ i "vfrsub.vf" [ rd 0; ru 0; ru 1 ] ]
      else if scalar a then [ i "vfsub.vf" [ rd 0; ru 1; ru 0 ] ]
      else [ i "vfsub.vv" [ rd 0; ru 1; ru 0 ] ]
  | V.Vfbin (o, a, b) ->
      if scalar b then [ i (Rv32_kind.Fop.vfname o) [ rd 0; ru 0; ru 1 ] ]
      else if scalar a then
        [ i (Rv32_kind.Fop.vfname_rev o) [ rd 0; ru 1; ru 0 ] ]
      else [ i (Rv32_kind.Fop.vname o) [ rd 0; ru 0; ru 1 ] ]
  | V.Vfcmp (o, a, b) ->
      [
        (if scalar b then i (Rv32_kind.Fcmp.vfname o) [ A.reg v0; ru 0; ru 1 ]
         else if scalar a then
           i (Rv32_kind.Fcmp.vfname_rev o) [ A.reg v0; ru 1; ru 0 ]
         else i (Rv32_kind.Fcmp.vname o) [ A.reg v0; ru 0; ru 1 ]);
        i "vmv.v.i" [ rd 0; A.imm 0 ];
        i "vmerge.vim" [ rd 0; rd 0; A.imm (-1); A.reg v0 ];
      ]
  | V.Vfcmp_merge { cmp; a; b; chosen; _ } ->
      let o, t =
        if mutated env Mutation.Select_arms && not (scalar chosen) then
          (ru 3, ru 2)
        else (ru 2, ru 3)
      in
      [
        (if scalar b then i (Rv32_kind.Fcmp.vfname cmp) [ A.reg v0; ru 0; ru 1 ]
         else if scalar a then
           i (Rv32_kind.Fcmp.vfname_rev cmp) [ A.reg v0; ru 1; ru 0 ]
         else i (Rv32_kind.Fcmp.vname cmp) [ A.reg v0; ru 0; ru 1 ]);
        i
          (if scalar chosen then "vfmerge.vfm" else "vmerge.vvm")
          [ rd 0; o; t; A.reg v0 ];
      ]
  | V.Vfcvt_f_x _ -> [ i "vfcvt.f.x.v" [ rd 0; ru 0 ] ]
  | V.Vfcvt_x_f _ -> [ i "vfcvt.rtz.x.f.v" [ rd 0; ru 0 ] ]
  | V.Vfmacc (acc, a, b) ->
      (* a scalar accumulator's splat made in the result, which no
         multiplicand shares *)
      (if scalar acc then [ i "vfmv.v.f" [ rd 0; ru 0 ] ] else [])
      @
      if scalar a then [ i "vfmacc.vf" [ rd 0; ru 1; ru 2 ] ]
      else if scalar b then [ i "vfmacc.vf" [ rd 0; ru 2; ru 1 ] ]
      else [ i "vfmacc.vv" [ rd 0; ru 1; ru 2 ] ]
  | V.Vfredosum _ ->
      [
        i "vfmv.s.f" [ A.reg v0; ru 0 ];
        (* ordered by contract: qemu and Coral's RVV core reduce the
           unordered form in element order too, so no executor here tells the
           two apart *)
        i "vfredosum.vs" [ A.reg v0; ru 1; A.reg v0 ];
        i "vfmv.f.s" [ rd 0; A.reg v0 ];
      ]
  | V.Vfmv_f_s (k, _) when Mir_type.Lane.to_int k = 0 ->
      [ i "vfmv.f.s" [ rd 0; ru 0 ] ]
  | V.Vfmv_f_s (k, a) ->
      let k = Mir_type.Lane.to_int k in
      (* a register's lane slides into v0; a group's, at LMUL 4 and whatever
         VLEN, into the group copy scratch, where nothing is allocated *)
      let scratch =
        match Rv32_vop.lanes_of a.Mir_value.ty with
        | Some n when Mir_type.Lanes.to_int n >= 16 -> group_scratch
        | _ -> v0
      in
      [
        i "vslidedown.vi" [ A.reg scratch; ru 0; A.imm k ];
        i "vfmv.f.s" [ rd 0; A.reg scratch ];
      ]
  | V.Vfmv_v_f _ -> [ i "vfmv.v.f" [ rd 0; ru 0 ] ]
  | V.Vfsqrt _ -> [ i "vfsqrt.v" [ rd 0; ru 0 ] ]
  | V.Vfsum_pairs a ->
      let n =
        Option.fold ~none:0 ~some:Mir_type.Lanes.to_int
          (Rv32_vop.lanes_of a.Mir_value.ty)
      in
      (* two scratch vectors of the operand's width that nothing is
         allocated to: a register's v0 and its copy scratch, a group of
         four's copy and cycle scratch (v24, v28), a group of eight's copy
         and cycle scratch (v24, v0) *)
      let slid, sum =
        if n >= 32 then (group_scratch, v0)
        else if n >= 16 then (group_scratch, group_cycle_scratch)
        else (v0, single_copy_scratch)
      in
      let rec offsets k = if k >= n then [] else k :: offsets (2 * k) in
      let offsets =
        if mutated env Mutation.Halves_first then List.rev (offsets 1)
        else offsets 1
      in
      List.concat
        (List.mapi
           (fun r k ->
             let src = if r = 0 then u 0 else sum in
             [
               i "vslidedown.vi" [ A.reg slid; A.reg src; A.imm k ];
               i "vfadd.vv" [ A.reg sum; A.reg src; A.reg slid ];
             ])
           offsets)
      @ [ i "vfmv.f.s" [ rd 0; A.reg sum ] ]
  | V.Vinsert (k, _, _) ->
      let k = Mir_type.Lane.to_int k in
      (* the scalar to v0's first lane, then slid up to lane [k] with only
         lanes [0, k] active and the rest undisturbed *)
      vmove (d 0) (u 0)
      @ [
          i "vfmv.s.f" [ A.reg v0; ru 1 ];
          vsetivli ~vl:(Mir_type.Lanes.of_int (k + 1)) ~tail:"tu" ();
          i "vslideup.vi" [ rd 0; A.reg v0; A.imm k ];
          vsetivli ();
        ]
  | V.Vle32 _ -> [ i "vle32.v" [ rd 0; A.mem (u 0) 0 ] ]
  | V.Vlogic (o, _, _) -> [ i (Rv32_kind.Logic.name o) [ rd 0; ru 0; ru 1 ] ]
  | V.Vlse32 _ -> [ i "vlse32.v" [ rd 0; A.mem (u 0) 0; ru 1 ] ]
  | V.Vmerge (_, a, _) when scalar a ->
      [
        i "vmsne.vi" [ A.reg v0; ru 2; A.imm 0 ];
        i "vfmerge.vfm" [ rd 0; ru 0; ru 1; A.reg v0 ];
      ]
  | V.Vmerge _ ->
      let o, t =
        if mutated env Mutation.Select_arms then (ru 1, ru 0) else (ru 0, ru 1)
      in
      [
        i "vmsne.vi" [ A.reg v0; ru 2; A.imm 0 ];
        i "vmerge.vvm" [ rd 0; o; t; A.reg v0 ];
      ]
  | V.Vmv_v_x _ -> [ i "vmv.v.x" [ rd 0; ru 0 ] ]
  | V.Vnot _ -> [ i "vxor.vi" [ rd 0; ru 0; A.imm (-1) ] ]
  | V.Vnsrl16 a
    when Mir_type.equal a.Mir_value.ty (Rv32_vop.widened Rv32_vop.i16x32)
         || Option.fold ~none:false ~some:Rv32_vop.partial
              (Rv32_vop.lanes_of a.Mir_value.ty) ->
      (* a group of eight's int32 lanes to half of it, 16-bit, at the form's
         length *)
      at_e16m4 [ i "vnsrl.wi" [ rd 0; ru 0; A.imm 0 ] ]
  | V.Vnsrl16 _ ->
      (* a group's int32 lanes to half a group of 16-bit ones *)
      [
        narrow ~vl:16 ~sew:16 ~lmul:"m2" ();
        i "vnsrl.wi" [ rd 0; ru 0; A.imm 0 ];
        vsetivli ~config:Vconfig.M4 ();
      ]
  | V.Vnsrl16_pair _ ->
      (* each register's four lanes to 16 bits, the second's slid up above
         the first's *)
      [
        narrow ~vl:4 ~sew:16 ~lmul:"mf2" ();
        i "vnsrl.wi" [ rd 0; ru 0; A.imm 0 ];
        i "vnsrl.wi" [ A.reg v0; ru 1; A.imm 0 ];
        narrow ~vl:8 ~sew:16 ~lmul:"m1" ~tail:"tu" ();
        i "vslideup.vi" [ rd 0; A.reg v0; A.imm 4 ];
        vsetivli ();
      ]
  | V.Vse32 _ -> [ i "vse32.v" [ ru 1; A.mem (u 0) 0 ] ]
  | V.Vse_bf16 { fixup; x; _ } ->
      (* VL is the group's, which the form's configuration set; the narrowing
         keeps it at half the LMUL, the SEW/LMUL ratio unchanged. A NaN is
         classified on the binary32 source: at e16 a binary16 compare would
         read the bfloat16 infinity as one. *)
      let lanes = Option.get (Rv32_vop.lanes_of x.Mir_value.ty) in
      let half, whole = bf16_lmuls lanes in
      let short =
        mutated env Mutation.Bf16_short_vl && Mir_type.Lanes.to_int lanes = 32
      in
      (if fixup then [ i "vmfne.vv" [ A.reg v0; ru 1; ru 1 ] ] else [])
      @ (if short then
           [
             i "vsetivli"
               [
                 A.reg "zero";
                 A.imm 31;
                 A.sym "e16";
                 A.sym half;
                 A.sym "ta";
                 A.sym "ma";
               ];
           ]
         else bf16_sew env ~sew:Mir_width.W16 ~lmul:half)
      @ [ i "vfncvtbf16.f.f.w" [ A.reg bf16_narrow; ru 1 ] ]
      @ (if fixup then
           let t = Rv32_reg.scratch.Mir_target.View.name in
           [
             i "lui" [ A.reg t; A.imm 8 ];
             i "addi" [ A.reg t; A.reg t; A.imm (-64) ];
             i "vmerge.vxm"
               [ A.reg bf16_narrow; A.reg bf16_narrow; A.reg t; A.reg v0 ];
           ]
         else [])
      @ [ i "vse16.v" [ A.reg bf16_narrow; A.mem (u 0) 0 ] ]
      @
      if short then vconfig Vconfig.M8
      else bf16_sew env ~sew:Mir_width.W32 ~lmul:whole
  | V.Vse_int (w, n, _, _)
    when Mir_type.Lanes.to_int n = 32 || Rv32_vop.partial n ->
      at_e16m4
        [
          i
            (Fmt.str "vse%d.v" (Mir_width.bits w :> int))
            [ ru 1; A.mem (u 0) 0 ];
        ]
  | V.Vse_int (w, n, _, _) ->
      let n = Mir_type.Lanes.to_int n in
      (* a register, or half a group at LMUL 2 *)
      let b = (Mir_width.bits w :> int) in
      [
        narrow ~vl:n ~sew:b ~lmul:(if n * b > 128 then "m2" else "m1") ();
        i (Printf.sprintf "vse%d.v" b) [ ru 1; A.mem (u 0) 0 ];
        vsetivli ();
      ]
  | V.Vsgnj (o, _, _) -> [ i (Rv32_kind.Sgnj.vname o) [ rd 0; ru 0; ru 1 ] ]
  | V.Vsse32 _ -> [ i "vsse32.v" [ ru 2; A.mem (u 0) 0; ru 1 ] ]

let items env (op : O.t) ~(uses : Loc.t list) ~(defs : Loc.t list) : Item.t list
    =
  let u k = name env "use" (nth env "use" uses k)
  and d k = name env "def" (nth env "def" defs k) in
  let ru k = A.reg (u k) and rd k = A.reg (d k) in
  match op with
  | O.Add_wide (_, k) ->
      let high, low = split k in
      if Int64.equal high 0L then [ i "addi" [ rd 0; ru 0; imm low ] ]
      else
        i "lui" [ rd 0; imm high ]
        ::
        (if Int64.equal low 0L then [] else [ i "addi" [ rd 0; rd 0; imm low ] ])
        @ [ i "add" [ rd 0; ru 0; rd 0 ] ]
  | O.Addi (_, k) -> [ i "addi" [ rd 0; ru 0; imm k ] ]
  | O.Alu (o, _, _) -> [ i (O.Alu.name o) [ rd 0; ru 0; ru 1 ] ]
  | O.Alui (o, _, k) -> [ i (O.Alui.name o) [ rd 0; ru 0; imm k ] ]
  | O.Call { callee; _ } ->
      let symbol, _ =
        address env (Mir_target.Reference.Call callee) "a call's target"
      in
      [ i "call" [ A.sym symbol ] ]
  | O.Fbin (O.Fop.Sub, _, _) when mutated env Mutation.Commuted_sub ->
      [ i "fsub.s" [ rd 0; ru 1; ru 0 ] ]
  | O.Fbin (o, _, _) -> [ i (O.Fop.name o) [ rd 0; ru 0; ru 1 ] ]
  | O.Fcmp (o, _, _) -> [ i (O.Fcmp.name o) [ rd 0; ru 0; ru 1 ] ]
  | O.Fcvt_s_w _ -> [ i "fcvt.s.w" [ rd 0; ru 0 ] ]
  | O.Fcvt_s_wu _ -> [ i "fcvt.s.wu" [ rd 0; ru 0 ] ]
  | O.Fcvt_w_s _ -> [ i "fcvt.w.s" [ rd 0; ru 0; A.sym "rtz" ] ]
  | O.Flw (_, k) -> [ i "flw" [ rd 0; A.mem (u 0) (Int64.to_int k) ] ]
  | O.Fmadd _ -> [ i "fmadd.s" [ rd 0; ru 0; ru 1; ru 2 ] ]
  | O.Fmv_w_x _ -> [ i "fmv.w.x" [ rd 0; ru 0 ] ]
  | O.Fmv_x_w _ -> [ i "fmv.x.w" [ rd 0; ru 0 ] ]
  | O.Fsel _ -> select env ~move:fmove ~rd:(d 0) ~p:(u 0) ~a:(u 1) ~b:(u 2)
  | O.Fsgnj (o, _, _) -> [ i (O.Sgnj.name o) [ rd 0; ru 0; ru 1 ] ]
  | O.Fsqrt _ -> [ i "fsqrt.s" [ rd 0; ru 0 ] ]
  | O.Fsw (_, k, _) -> [ i "fsw" [ ru 1; A.mem (u 0) (Int64.to_int k) ] ]
  | O.La view -> (
      let reference =
        Mir_target.Reference.View (view, Mir_target.Reference.Form.Pc_relative)
      in
      let symbol, addend = address env reference "a view's address" in
      match env.table_slot symbol with
      | Some slot ->
          (* a table-bound region: its base from the caller's table, then
             the view's offset in it *)
          let slot = (slot :> int) in
          let slot =
            if mutated env Mutation.Shifted_slot then slot + 1 else slot
          in
          i "lw" [ rd 0; A.mem table (4 * slot) ]
          ::
          (if Int64.equal addend 0L then []
           else if imm12 addend then [ i "addi" [ rd 0; rd 0; imm addend ] ]
           else
             load_imm scratch addend @ [ i "add" [ rd 0; rd 0; A.reg scratch ] ])
      | None -> [ i "la" [ rd 0; A.sym_at symbol (Int64.to_int addend) ] ])
  | O.Li (_, k) -> [ i "li" [ rd 0; imm k ] ]
  | O.Load (m, _, k) ->
      [ i (O.Msz.load m) [ rd 0; A.mem (u 0) (Int64.to_int k) ] ]
  | O.Lui k -> [ i "lui" [ rd 0; imm k ] ]
  | O.Mv _ | O.Zext _ -> gmove (d 0) (u 0)
  | O.Sel _ -> select env ~move:gmove ~rd:(d 0) ~p:(u 0) ~a:(u 1) ~b:(u 2)
  | O.Sext (w, _) ->
      let k = Int64.of_int (32 - (Mir_width.bits w :> int)) in
      [ i "slli" [ rd 0; ru 0; imm k ]; i "srai" [ rd 0; rd 0; imm k ] ]
  | O.Store (m, _, k, _) ->
      [ i (O.Msz.store m) [ ru 1; A.mem (u 0) (Int64.to_int k) ] ]
  | O.Sw_pair (_, k, _, _) ->
      [
        i "sw" [ ru 1; A.mem (u 0) (Int64.to_int k) ];
        i "sw" [ ru 2; A.mem (u 0) (Int64.to_int (Int64.add k 4L)) ];
      ]
  | O.Trunc (Mir_width.W8, _) -> [ i "andi" [ rd 0; ru 0; imm 255L ] ]
  | O.Trunc (_, _) ->
      [ i "slli" [ rd 0; ru 0; imm 16L ]; i "srli" [ rd 0; rd 0; imm 16L ] ]
  | O.Vec x -> vitems env x ~uses ~defs

(* A transfer between locations: a register copy in its bank, or a word
   between a register and frame memory. *)
(* [scratch = base + offset], the address a vector access takes whole. A frame
   offset is at most 4094, so two additions reach it, and the base may be the
   scratch itself. *)
let address ~(base : Mir_target.View.t) offset =
  let b = A.reg base.Mir_target.View.name in
  if imm12 offset then [ i "addi" [ A.reg scratch; b; imm offset ] ]
  else
    [
      i "addi" [ A.reg scratch; b; imm 2047L ];
      i "addi" [ A.reg scratch; A.reg scratch; imm (Int64.sub offset 2047L) ];
    ]

let transfer env ~(dst : Loc.t) ~(src : Loc.t) : Item.t list =
  let fp (v : Mir_target.View.t) =
    v.Mir_target.View.bank = Mir_target.Bank.Fpr
  in
  match (dst, src) with
  | Loc.Reg d, Loc.Reg s
    when d.Mir_target.View.bank = Mir_target.Bank.Vector
         && d.Mir_target.View.span = Mir_target.Span.Four ->
      gmove4 env d.Mir_target.View.name s.Mir_target.View.name
  | Loc.Reg d, Loc.Reg s
    when d.Mir_target.View.bank = Mir_target.Bank.Vector
         && d.Mir_target.View.span = Mir_target.Span.Eight ->
      gmove8 d.Mir_target.View.name s.Mir_target.View.name
  | Loc.Reg d, Loc.Mem { base; offset; bytes = 128L } ->
      (* an eight-group's thirty-two lanes, under LMUL 8 *)
      address ~base offset
      @ [ i "vle32.v" [ A.reg d.Mir_target.View.name; A.mem scratch 0 ] ]
  | Loc.Mem { base; offset; bytes = 128L }, Loc.Reg s ->
      address ~base offset
      @ [ i "vse32.v" [ A.reg s.Mir_target.View.name; A.mem scratch 0 ] ]
  | Loc.Reg d, Loc.Reg s when d.Mir_target.View.bank = Mir_target.Bank.Vector ->
      vmove d.Mir_target.View.name s.Mir_target.View.name
  | Loc.Reg d, Loc.Mem { base; offset; bytes = 64L } ->
      (* a group's sixteen lanes, under LMUL 4 *)
      address ~base offset
      @ [ i "vle32.v" [ A.reg d.Mir_target.View.name; A.mem scratch 0 ] ]
  | Loc.Mem { base; offset; bytes = 64L }, Loc.Reg s ->
      address ~base offset
      @ [ i "vse32.v" [ A.reg s.Mir_target.View.name; A.mem scratch 0 ] ]
  | Loc.Reg d, Loc.Reg s ->
      if fp d then fmove d.Mir_target.View.name s.Mir_target.View.name
      else gmove d.Mir_target.View.name s.Mir_target.View.name
  | Loc.Reg d, Loc.Mem { base; offset; bytes = 16L } ->
      (* sixteen bytes, whatever VLEN: a whole-register load would read
         VLEN/8 *)
      address ~base offset
      @ [ i "vle32.v" [ A.reg d.Mir_target.View.name; A.mem scratch 0 ] ]
  | Loc.Mem { base; offset; bytes = 16L }, Loc.Reg s ->
      address ~base offset
      @ [ i "vse32.v" [ A.reg s.Mir_target.View.name; A.mem scratch 0 ] ]
  | Loc.Reg d, Loc.Mem { base; offset; bytes = 4L } ->
      let pre, m = mem_at base.Mir_target.View.name offset in
      pre
      @ [ i (if fp d then "flw" else "lw") [ A.reg d.Mir_target.View.name; m ] ]
  | Loc.Mem { base; offset; bytes = 4L }, Loc.Reg s ->
      let pre, m = mem_at base.Mir_target.View.name offset in
      pre
      @ [ i (if fp s then "fsw" else "sw") [ A.reg s.Mir_target.View.name; m ] ]
  | _ -> refuse env (Refusal.Location "a transfer's operand")

let stack_step delta = [ i "addi" [ A.reg "sp"; A.reg "sp"; imm delta ] ]

(* A conditional branch to [label], or its inverse. *)
let branch env (test : O.test) ~(uses : Loc.t list) ~label ~inverted =
  let u k = name env "branch operand" (nth env "use" uses k) in
  let inverted =
    if mutated env Mutation.Branch_sense then not inverted else inverted
  in
  match test with
  | O.Bcmp (c, _, _) ->
      let c = if inverted then O.Bcond.invert c else c in
      Item.Branch { mnemonic = O.Bcond.name c; regs = [ u 0; u 1 ]; label }
  | O.Beqz _ ->
      Item.Branch
        {
          mnemonic = (if inverted then "bnez" else "beqz");
          regs = [ u 0 ];
          label;
        }
  | O.Bnez _ ->
      Item.Branch
        {
          mnemonic = (if inverted then "beqz" else "bnez");
          regs = [ u 0 ];
          label;
        }

let invert_mnemonic = function
  | "beq" -> "bne"
  | "bne" -> "beq"
  | "blt" -> "bge"
  | "bge" -> "blt"
  | "bltu" -> "bgeu"
  | "bgeu" -> "bltu"
  | "beqz" -> "bnez"
  | "bnez" -> "beqz"
  | m -> invalid_arg ("Rv32_mir_form.invert_mnemonic: " ^ m)

(* The vector configuration an instruction needs: its form's, a copy's or a
   spill's by its width ([None]: none, or no vector at all). A group's
   register copy is whole registers and needs none. *)
let requirement (instr : Rv32_op.t Mir_phys.Instr.t) =
  let vreg (l : Loc.t) =
    match l with
    | Loc.Reg v -> v.Mir_target.View.bank = Mir_target.Bank.Vector
    | _ -> false
  in
  let span (l : Loc.t) =
    match l with
    | Loc.Reg v when v.Mir_target.View.bank = Mir_target.Bank.Vector ->
        Some v.Mir_target.View.span
    | _ -> None
  in
  let group l =
    match span l with
    | Some (Mir_target.Span.Four | Mir_target.Span.Eight) -> true
    | _ -> false
  in
  let config_of l =
    match span l with
    | Some Mir_target.Span.Eight -> Vconfig.M8
    | _ -> Vconfig.M4
  in
  match instr with
  | Mir_phys.Instr.Exec
      { instr = { Mir_instr.op = Mir_sel.Op.Machine (O.Vec x); _ }; _ }
  | Mir_phys.Instr.Remat
      { instr = { Mir_instr.op = Mir_sel.Op.Machine (O.Vec x); _ }; _ }
  | Mir_phys.Instr.Late { op = O.Vec x; _ } -> (
      match x with
      | (Rv32_vop.Vcast _ | Rv32_vop.Vmv _)
        when form_config x = Vconfig.M4 || form_config x = Vconfig.M8 ->
          None
      | _ -> Some (form_config x))
  | Mir_phys.Instr.Move { dst; src; _ } | Mir_phys.Instr.Save { dst; src } ->
      if group dst && group src then None
      else if group dst then Some (config_of dst)
      else if group src then Some (config_of src)
      else if vreg dst || vreg src then Some Vconfig.M1
      else None
  | _ -> None
