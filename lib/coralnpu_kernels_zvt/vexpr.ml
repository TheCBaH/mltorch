module R = Machine_rivet_riscv32_module
module Item = R.Rv32_kernel_item
module Insn = R.Rv32_kernel_insn
module Imm = R.Rv32_kernel_imm
module Gpr = R.Rv32_kernel_reg.Gpr
module Fpr = R.Rv32_kernel_reg.Fpr
module Vreg = R.Rv32_kernel_reg.Vreg

module Input =
  Core.Tagged_int.Make
    (struct
      let prefix = "in"
    end)
    ()

type bin = Add | Div | Mul | Sub
type cmp = Eq | Lt

(* One lane to one lane in the same register shape. A binary32 and an int32
   lane share the register, so reinterpreting one as the other is no
   instruction. *)
type unary =
  | Float_of_int  (** [vfcvt.f.x.v]: an int32 lane to binary32, under [frm] *)
  | Shift_left_23  (** [vsll.vi 23]: a lane's bits moved up 23 *)
  | Trunc_to_int  (** [vfcvt.rtz.x.f.v]: binary32 to int32, toward zero *)

type t = { id : int; desc : desc }

and desc =
  | Const of float
  | Bin of bin * t * t
  | Input of Input.t
  | Select of cmp * t * t * t * t
  | Unary of unary * t

(* Node ids come from a process-wide counter, not domain-safe: expressions are
   built on one domain, and an id only distinguishes nodes within a build. *)
let counter = ref 0

let node desc =
  incr counter;
  { id = !counter; desc }

let input k = node (Input k)

module Ops = struct
  type nonrec t = t

  let const x = node (Const x)
  let add a b = node (Bin (Add, a, b))
  let sub a b = node (Bin (Sub, a, b))
  let mul a b = node (Bin (Mul, a, b))
  let div a b = node (Bin (Div, a, b))
  let select_lt a b c d = node (Select (Lt, a, b, c, d))
  let select_eq a b c d = node (Select (Eq, a, b, c, d))
  let share x = x
end

(* [2^n] as [(bits (n + 1.5 * 2^23 + 127)) << 23] ({!F32_math.pow2_int32}),
   and truncation as two conversions: toward zero to int32, exact for
   [|x| < 2^23], and back, exact too, a zero result [+0]. *)
module Fast = struct
  type nonrec t = t

  let pow2_int n = node (Unary (Shift_left_23, Ops.add n (Ops.const 12583039.)))

  let trunc_small x =
    node (Unary (Float_of_int, node (Unary (Trunc_to_int, x))))
end

module Plan = struct
  type nonrec t = {
    setup : Item.t list;
    items : Item.t list;
    result : Vreg.t;
    peak : int;
  }
end

module Int_map = Map.Make (Int)

let children n =
  match n.desc with
  | Const _ | Input _ -> []
  | Bin (_, a, b) -> [ a; b ]
  | Select (_, a, b, c, d) -> [ a; b; c; d ]
  | Unary (_, a) -> [ a ]

let is_const n = match n.desc with Const _ -> true | _ -> false

(* How many operand slots read each non-constant node. *)
let use_counts root =
  let seen = Hashtbl.create 64 and uses = Hashtbl.create 64 in
  let rec go n =
    if not (Hashtbl.mem seen n.id) then (
      Hashtbl.add seen n.id ();
      List.iter
        (fun c ->
          if not (is_const c) then
            Hashtbl.replace uses c.id
              (1 + Option.value (Hashtbl.find_opt uses c.id) ~default:0);
          go c)
        (children n))
  in
  go root;
  uses

(* Registers a subtree needs, evaluating the larger child first (Sethi-Ullman,
   counting a shared node each time: an estimate that orders the emission). *)
let need_table () =
  let memo = Hashtbl.create 64 in
  let rec go n =
    match Hashtbl.find_opt memo n.id with
    | Some v -> v
    | None ->
        let v =
          match n.desc with
          | Const _ | Input _ -> 1
          | Bin (_, a, b) ->
              let na = go a and nb = go b in
              if na = nb then na + 1 else max na nb
          | Select (_, a, b, c, d) ->
              1 + List.fold_left (fun m n -> max m (go n)) 0 [ a; b; c; d ]
          | Unary (_, a) -> go a
        in
        Hashtbl.add memo n.id v;
        v
  in
  go

let ok = function
  | Ok x -> x
  | Error _ -> invalid_arg "Vexpr: a register or immediate"

let li ~scratch bits =
  match Err.payload (Insn.load_imm scratch bits) with
  | Ok is -> List.map Item.insn is
  | Error _ -> invalid_arg "Vexpr: a constant"

let emit ~(lmul : Machine_rivet_riscv32_module.Rv32_kernel_vtype.Lmul.t)
    ~scratch ?(scalars = []) ~free ~inputs root =
  try
    match
      Err.payload
        ( Err.Escape.with_escape @@ fun esc ->
          let uses = use_counts root in
          let need_of = need_table () in
          let free = ref (List.sort compare (List.map Vreg.index free)) in
          let live = ref (Array.length inputs) in
          let peak = ref !live in
          List.iter
            (fun i ->
              if
                i = 0
                || not
                     (Machine_rivet_riscv32_module.Rv32_kernel_vtype.Lmul
                      .aligned lmul
                        (ok (Vreg.of_index i)))
              then
                invalid_arg
                  (Printf.sprintf "Vexpr: v%d is not a usable register group" i))
            !free;
          let alloc what =
            match !free with
            | [] -> Err.Escape.throw esc ~pp_error:Fmt.string what
            | r :: rest ->
                free := rest;
                incr live;
                peak := max !peak !live;
                ok (Vreg.of_index r)
          in
          let release r =
            decr live;
            free := List.sort compare (Vreg.index r :: !free)
          in
          let items = ref [] in
          let emit_item i = items := i :: !items in
          let emit_insn i = emit_item (Item.insn i) in
          let kept = Hashtbl.create 8 in
          Array.iter
            (fun (r, mode) ->
              match mode with
              | `Kept -> Hashtbl.replace kept (Vreg.index r) ()
              | `Consumed -> ())
            inputs;
          let reg_of = Hashtbl.create 64 in
          let remaining = Hashtbl.copy uses in
          let v0 = ok (Vreg.of_index 0) in
          (* nodes in the order the sequence built them: a value is used soon
             after it is made, which keeps fewer registers live than a
             depth-first walk *)
          let reachable =
            let seen = Hashtbl.create 64 and acc = ref [] in
            let rec go n =
              if not (Hashtbl.mem seen n.id) then (
                Hashtbl.add seen n.id ();
                List.iter go (children n);
                acc := n :: !acc)
            in
            go root;
            List.sort (fun a b -> compare a.id b.id) !acc
          in
          (* the distinct constants by their bits, in the order first built,
             each given a scalar register while [scalars] last *)
          let fprs =
            let distinct =
              List.fold_left
                (fun acc n ->
                  match n.desc with
                  | Const x ->
                      let b = Int32.bits_of_float x in
                      if List.mem b acc then acc else b :: acc
                  | _ -> acc)
                [] reachable
            in
            let rec zip = function
              | b :: bs, f :: fs -> (b, f) :: zip (bs, fs)
              | _ -> []
            in
            zip (List.rev distinct, scalars)
          in
          let setup =
            List.concat_map
              (fun (b, f) ->
                let bits = Int32.to_int b land 0xFFFF_FFFF in
                if bits = 0 then
                  [ Item.insn (Insn.Fmv_w_x { dst = f; src = Gpr.zero }) ]
                else
                  li ~scratch bits
                  @ [ Item.insn (Insn.Fmv_w_x { dst = f; src = scratch }) ])
              fprs
          in
          let scalar_of n =
            match n.desc with
            | Const x -> List.assoc_opt (Int32.bits_of_float x) fprs
            | _ -> None
          in
          let constant x =
            let r = alloc "a constant" in
            let bits = Int32.to_int (Int32.bits_of_float x) land 0xFFFF_FFFF in
            (match List.assoc_opt (Int32.bits_of_float x) fprs with
            | Some f -> emit_insn (Insn.Vfmv_v_f { dst = r; src = f })
            | None ->
                if bits = 0 then
                  emit_insn (Insn.Vmv_v_x { dst = r; src = Gpr.zero })
                else (
                  List.iter emit_item (li ~scratch bits);
                  emit_insn (Insn.Vmv_v_x { dst = r; src = scratch })));
            r
          in
          let rec eval n =
            match Hashtbl.find_opt reg_of n.id with
            | Some r -> r
            | None ->
                let r =
                  match n.desc with
                  | Input k -> fst inputs.((k :> int))
                  | Const _ -> assert false
                  | Bin (op, a, b) -> (
                      (* a scalar constant as the operand of a [.vf] form: the
                         second, or the first of a commutative or reversed
                         one *)
                      let vf v f vop =
                        match operands [ v ] with
                        | [ rv ] ->
                            let dst = finish [ (v, rv) ] "a result" in
                            emit_insn
                              (Insn.Vf { op = vop; dst; a = rv; scalar = f });
                            release_constants [ (v, rv) ];
                            dst
                        | _ -> assert false
                      in
                      match (scalar_of a, scalar_of b) with
                      | _, Some f ->
                          vf a f
                            (match op with
                            | Add -> Insn.Vf_op.Vfadd
                            | Div -> Insn.Vf_op.Vfdiv
                            | Mul -> Insn.Vf_op.Vfmul
                            | Sub -> Insn.Vf_op.Vfsub)
                      | Some f, None ->
                          vf b f
                            (match op with
                            | Add -> Insn.Vf_op.Vfadd
                            | Div -> Insn.Vf_op.Vfrdiv
                            | Mul -> Insn.Vf_op.Vfmul
                            | Sub -> Insn.Vf_op.Vfrsub)
                      | None, None -> (
                          match operands [ a; b ] with
                          | [ ra; rb ] ->
                              let dst =
                                finish [ (a, ra); (b, rb) ] "a result"
                              in
                              (match op with
                              | Add ->
                                  emit_insn
                                    (Insn.Vv
                                       {
                                         op = Insn.Vv_op.Vfadd;
                                         dst;
                                         a = ra;
                                         b = rb;
                                       })
                              | Mul ->
                                  emit_insn
                                    (Insn.Vv
                                       {
                                         op = Insn.Vv_op.Vfmul;
                                         dst;
                                         a = ra;
                                         b = rb;
                                       })
                              | Sub ->
                                  emit_insn
                                    (Insn.Valu
                                       {
                                         op = Insn.Alu_op.Vfsub;
                                         dst;
                                         a = ra;
                                         b = rb;
                                       })
                              | Div ->
                                  emit_insn
                                    (Insn.Valu
                                       {
                                         op = Insn.Alu_op.Vfdiv;
                                         dst;
                                         a = ra;
                                         b = rb;
                                       }));
                              release_constants [ (a, ra); (b, rb) ];
                              dst
                          | _ -> assert false))
                  | Select (cmp, a, b, c, d) ->
                      (* a scalar constant compared ([.vf], its side swapped
                         by [vmfgt] for [Lt]) or chosen ([vfmerge.vfm]) *)
                      let mask =
                        match (scalar_of a, scalar_of b) with
                        | _, Some f -> `Second f
                        | Some f, None -> `First f
                        | None, None -> `Neither
                      in
                      let chosen = scalar_of c in
                      let slots =
                        [
                          (a, match mask with `First _ -> false | _ -> true);
                          (b, match mask with `Second _ -> false | _ -> true);
                          (c, Option.is_none chosen);
                          (d, true);
                        ]
                      in
                      (* every operand is evaluated before the compare writes
                         v0, which an operand's own selection writes too *)
                      let regs =
                        operands (List.map fst (List.filter snd slots))
                      in
                      let placed =
                        snd
                          (List.fold_left_map
                             (fun regs (n, needed) ->
                               match (needed, regs) with
                               | true, r :: rest -> (rest, (n, Some r))
                               | true, [] -> assert false
                               | false, _ -> (regs, (n, None)))
                             regs slots)
                      in
                      let reg k =
                        match List.nth placed k with
                        | _, Some r -> r
                        | _, None -> assert false
                      in
                      emit_insn
                        (match mask with
                        | `Second f ->
                            Insn.Vmcmp_vf
                              {
                                cmp =
                                  (match cmp with
                                  | Eq -> Insn.Cmp_vf.Feq
                                  | Lt -> Insn.Cmp_vf.Flt);
                                dst = v0;
                                a = reg 0;
                                scalar = f;
                              }
                        | `First f ->
                            Insn.Vmcmp_vf
                              {
                                cmp =
                                  (match cmp with
                                  | Eq -> Insn.Cmp_vf.Feq
                                  | Lt -> Insn.Cmp_vf.Fgt);
                                dst = v0;
                                a = reg 1;
                                scalar = f;
                              }
                        | `Neither ->
                            Insn.Vmcmp
                              {
                                cmp =
                                  (match cmp with
                                  | Eq -> Insn.Cmp.Feq
                                  | Lt -> Insn.Cmp.Flt);
                                dst = v0;
                                a = reg 0;
                                b = reg 1;
                              });
                      let used =
                        List.filter_map
                          (fun (n, r) -> Option.map (fun r -> (n, r)) r)
                          placed
                      in
                      (* the compare has read a and b: their registers may be
                         dst *)
                      let dst = finish used "a selection" in
                      emit_insn
                        (match chosen with
                        | Some f ->
                            Insn.Vfmerge_vfm
                              { dst; otherwise = reg 3; scalar = f }
                        | None ->
                            Insn.Vmerge_vvm
                              { dst; otherwise = reg 3; chosen = reg 2 });
                      release_constants used;
                      dst
                  | Unary (op, a) -> (
                      match operands [ a ] with
                      | [ ra ] ->
                          let dst = finish [ (a, ra) ] "a result" in
                          emit_insn
                            (match op with
                            | Float_of_int ->
                                Insn.Vfcvt
                                  { op = Insn.Cvt_op.F_x; dst; src = ra }
                            | Shift_left_23 ->
                                Insn.Vsll_vi
                                  { dst; src = ra; shamt = Imm.Shamt.of_int 23 }
                            | Trunc_to_int ->
                                Insn.Vfcvt
                                  { op = Insn.Cvt_op.Rtz_x_f; dst; src = ra });
                          release_constants [ (a, ra) ];
                          dst
                      | _ -> assert false)
                in
                Hashtbl.add reg_of n.id r;
                r
          (* the registers of [ns] in order: the larger subtrees first, a constant
       built last, so that it is live for the shortest time *)
          and operands ns =
            let indexed = List.mapi (fun i n -> (i, n)) ns in
            let computed, constants =
              List.partition (fun (_, n) -> not (is_const n)) indexed
            in
            let computed =
              List.stable_sort
                (fun (_, x) (_, y) -> compare (need_of y) (need_of x))
                computed
            in
            let regs =
              List.map (fun (i, n) -> (i, eval n)) computed
              @ List.map
                  (fun (i, n) ->
                    ( i,
                      match n.desc with
                      | Const x -> constant x
                      | _ -> assert false ))
                  constants
            in
            List.map (fun (i, _) -> List.assoc i regs) indexed
          (* count the operands' reads and free the registers read for the last
       time, then allocate the destination: it may be one of them *)
          and finish operands what =
            let dying = ref [] in
            List.iter
              (fun (n, r) ->
                if not (is_const n) then (
                  let left = Hashtbl.find remaining n.id - 1 in
                  Hashtbl.replace remaining n.id left;
                  if
                    left = 0
                    && (not (Hashtbl.mem kept (Vreg.index r)))
                    && not (List.exists (Vreg.equal r) !dying)
                  then dying := r :: !dying))
              operands;
            List.iter release !dying;
            alloc what
          and release_constants operands =
            List.iter (fun (n, r) -> if is_const n then release r) operands
          in
          List.iter
            (fun n ->
              match n.desc with
              | Const _ | Input _ -> ()
              | Bin _ | Select _ | Unary _ -> ignore (eval n))
            reachable;
          let result = eval root in
          { Plan.setup; items = List.rev !items; result; peak = !peak } )
    with
    | Ok plan -> Ok plan
    | Error what -> Error ("out of vector registers for " ^ what)
  with Invalid_argument m -> Error m
