(* The state selection threads through a function, and the naming of every
   i64 value's halves before any block is selected. *)

open Machine_ir

module Refusal = struct
  type t =
    | Fallible_with_results of Mir_op.Callee.t
    | Invalid_selection of Mir_diagnostic.t
    | Missing_site of Mir_failure.t
    | Operation of string
    | Vector of Mir_vsplit.Refusal.t
    | Width of Mir_type.t

  let pp fmt = function
    | Fallible_with_results c ->
        Fmt.pf fmt
          "a call to %a that may fail, from or with results this slice cannot \
           leave undefined"
          Mir_op.Callee.pp c
    | Invalid_selection d ->
        Fmt.pf fmt "selection defect: %a" Mir_diagnostic.pp d
    | Missing_site f -> Fmt.pf fmt "no site-table entry for %a" Mir_failure.pp f
    | Operation o -> Fmt.pf fmt "%s is not selected for riscv32" o
    | Vector r -> Mir_vsplit.Refusal.pp fmt r
    | Width t ->
        Fmt.pf fmt "type %a has no riscv32 register in this slice" Mir_type.pp t
end

module Mutation = struct
  type t =
    | Contract
    | Dropped_carry
    | Missing_failure_word
    | Nan_clamp
        (** a clamp of the NaN-propagating orientation taken as [vfmin] or
            [vfmax] too *)
    | Number_max
    | Pruned_live
    | Signed_compare
    | Unguarded_trunc
end

(* An i64 as two words: its low and high halves, and whether it is known to
   be the sign extension of its low half. *)
type pair = { lo : Mir_value.t; hi : Mir_value.t; sext : bool }

type st = {
  b : (Rv32.op, Rv32.test) Mir_select.t;
  esc : Refusal.t Err.Escape.t;
  mutation : Mutation.t option;
  bf16 : Mir_bf16.Forms.t;
      (** the approved bfloat16 forms: a narrowing store's NaN fixup *)
  sites : Mir_failure.Site_entry.t array;
  unlisted : Mir_failure.Unlisted.t;
  fallible : Mir_op.Callee.t -> bool;
  pairs : (Mir_id.Value.t, pair) Hashtbl.t;
      (** every generic i64 value's halves *)
  subst : (Mir_id.Value.t, Mir_value.t) Hashtbl.t;
      (** a generic value that is another one's half: its uses read that *)
  float_loads : (Mir_id.Value.t, Mir_value.t) Hashtbl.t;
      (** a load read only by one bitcast to binary32: the float it defines *)
  int_slices : (Mir_id.Value.t, Mir_type.Lane.t * Mir_value.t) Hashtbl.t;
      (** four lanes of an integer register read only by extensions to int32:
          the first lane and the register *)
  shift_counts : (Mir_id.Value.t, int64) Hashtbl.t;
      (** an integer splat read only as a lane shift count: the count *)
  fused_compares :
    (Mir_id.Value.t, Rv32_kind.Fcmp.t * Mir_value.t * Mir_value.t) Hashtbl.t;
      (** an ordered vector compare read only as the mask of one select in its
          block: its relation and operands, made by the select
          ({!fused_compares}) *)
  number_clamps :
    (Mir_id.Value.t, Rv32_kind.Fop.t * Mir_value.t * Mir_value.t) Hashtbl.t;
      (** a select that is minimumNumber or maximumNumber of a vector and a
          splat of a binary32 constant: the operation, the vector and the splat
          ({!number_clamps}) *)
  scalar_splats : (Mir_id.Value.t, Mir_value.t) Hashtbl.t;
      (** a binary32 splat read only where a vector form takes a scalar: the
          scalar ({!scalar_splats}) *)
  narrowing_halves : (Mir_id.Value.t, Mir_value.t) Hashtbl.t;
      (** an [i16x4] truncation read only by a join into an [i16x8]: its
          [int32x4] source ({!Mir_vsplit.narrowing_halves}) *)
  reductions :
    (Mir_id.Value.t, Mir_value.t * Mir_value.t * Mir_origin.Mark.t) Hashtbl.t;
      (** the last add of a chain [acc + lane k] over every lane of one vector
          in lane order: its seed, the vector and its mark, one [vfredosum.vs]
      *)
  reduced : (Mir_id.Value.t, Mir_origin.Mark.t) Hashtbl.t;
      (** the chains' other adds and their extracts, made by the reduction, with
          their chain's mark *)
  pair_roots : (Mir_id.Value.t, Mir_value.t * Mir_origin.Mark.t) Hashtbl.t;
      (** the last add of an adjacent-pair lane tree ({!pair_trees}): its vector
          and mark *)
  pair_members : (Mir_id.Value.t, Mir_origin.Mark.t) Hashtbl.t;
      (** the trees' other adds and their extracts, with their tree's mark *)
}

(* The ordered lane chains of [f]: [acc = acc + vextract(k, v)] for k = 0 ..
   n - 1 of one binary32 vector, each step's sum and extract read only by the
   next step. A chain's last add, keyed by its result, gives the seed and the
   vector; every other step and extract is listed as made by it. Each chain
   has a mark, its rank in [f]'s instruction order after the pair trees
   [after] ({!pair_trees}), whose marks come first, so the two never share
   one. *)
let ordered_chains ~after (f : (Mir_op.t, Mir_terminator.t) Mir_func.t) =
  let key (v : Mir_value.t) = v.Mir_value.id in
  let readers = Hashtbl.create 64 and defs = Hashtbl.create 64 in
  let read v =
    Hashtbl.replace readers (key v)
      (1 + Option.value ~default:0 (Hashtbl.find_opt readers (key v)))
  in
  List.iter
    (fun (b : (Mir_op.t, Mir_terminator.t) Mir_block.t) ->
      List.iter
        (fun (i : Mir_op.t Mir_instr.t) ->
          List.iter read (Mir_op.operands i.Mir_instr.op);
          match i.Mir_instr.results with
          | [ r ] -> Hashtbl.replace defs (key r) i.Mir_instr.op
          | _ -> ())
        b.Mir_block.body;
      List.iter read (Mir_terminator.operands b.Mir_block.terminator))
    f.Mir_func.blocks;
  let once v = Hashtbl.find_opt readers (key v) = Some 1 in
  let lanes (v : Mir_value.t) =
    match v.Mir_value.ty with
    | Mir_type.Vec (Mir_type.Elem.F32, n) -> Mir_type.Lanes.to_int n
    | _ -> 0
  in
  let step (acc : Mir_value.t) =
    match Hashtbl.find_opt defs (key acc) with
    | Some (Mir_op.Fbinary (Mir_op.Fbinary.Add, a, x)) -> (
        match Hashtbl.find_opt defs (key x) with
        | Some (Mir_op.Vextract (lane, v)) when once x ->
            Some (a, x, Mir_type.Lane.to_int lane, v)
        | _ -> None)
    | _ -> None
  in
  let finals = Hashtbl.create 8 and made = Hashtbl.create 32 in
  Hashtbl.iter
    (fun r _ ->
      let r_value =
        (* the result as a value: its key is all a lookup needs *)
        { Mir_value.id = r; ty = Mir_type.F32 }
      in
      match step r_value with
      | Some (_, _, k, v) when k = lanes v - 1 && k > 0 -> (
          (* walk back to lane 0 *)
          let rec back acc k inner =
            match step acc with
            | Some (a, x, k', v') when k' = k && Mir_value.equal v' v ->
                if k = 0 then Some (a, acc :: x :: inner)
                else if once a then back a (k - 1) (acc :: x :: inner)
                else None
            | _ -> None
          in
          match back r_value k [] with
          | Some (seed, parts) ->
              Hashtbl.replace finals r (seed, v);
              List.iter
                (fun (p : Mir_value.t) ->
                  if key p <> r then Hashtbl.replace made (key p) r)
                parts
          | None -> ())
      | _ -> ())
    defs;
  (* each chain's mark: its last add's rank among the chains, in order *)
  let marks = Hashtbl.create 8 in
  let _ =
    List.fold_left
      (fun rank (b : (Mir_op.t, Mir_terminator.t) Mir_block.t) ->
        List.fold_left
          (fun rank (i : Mir_op.t Mir_instr.t) ->
            match i.Mir_instr.results with
            | [ r ] when Hashtbl.mem finals (key r) ->
                Hashtbl.replace marks (key r) (Mir_origin.Mark.of_int rank);
                rank + 1
            | _ -> rank)
          rank b.Mir_block.body)
      (Hashtbl.length after) f.Mir_func.blocks
  in
  let mark r = Hashtbl.find marks r in
  ( Hashtbl.of_seq
      (Seq.map
         (fun (r, (seed, v)) -> (r, (seed, v, mark r)))
         (Hashtbl.to_seq finals)),
    Hashtbl.of_seq (Seq.map (fun (p, r) -> (p, mark r)) (Hashtbl.to_seq made))
  )

(* The adjacent-pair lane trees of [f]: binary32 adds over [vextract(k, v)]
   for k = 0 .. n - 1 of one vector of n lanes, n a power of two, neighbours
   added first (lanes 2i and 2i + 1, then those sums pairwise, ...): the
   horizontal combine of a relaxed sum. Every extract and every add but the
   last is read once, by the next add up. Each tree, keyed by its last add's
   result, gives its vector and its mark, the tree's rank in [f]'s
   instruction order; every other add and extract is listed with that
   mark. *)
let pair_trees (f : (Mir_op.t, Mir_terminator.t) Mir_func.t) =
  let key (v : Mir_value.t) = v.Mir_value.id in
  let readers = Hashtbl.create 64 and defs = Hashtbl.create 64 in
  let read v =
    Hashtbl.replace readers (key v)
      (1 + Option.value ~default:0 (Hashtbl.find_opt readers (key v)))
  in
  let instrs =
    List.concat_map
      (fun (b : (Mir_op.t, Mir_terminator.t) Mir_block.t) ->
        List.iter
          (fun (i : Mir_op.t Mir_instr.t) ->
            List.iter read (Mir_op.operands i.Mir_instr.op);
            match i.Mir_instr.results with
            | [ r ] -> Hashtbl.replace defs (key r) i.Mir_instr.op
            | _ -> ())
          b.Mir_block.body;
        List.iter read (Mir_terminator.operands b.Mir_block.terminator);
        b.Mir_block.body)
      f.Mir_func.blocks
  in
  let once v = Hashtbl.find_opt readers (key v) = Some 1 in
  (* the members of the subtree at [x] over lanes [lo, lo + size) of [v],
     [x] itself included, if it is one *)
  let rec subtree v ~lo ~size (x : Mir_value.t) =
    match Hashtbl.find_opt defs (key x) with
    | Some (Mir_op.Vextract (lane, w))
      when size = 1 && Mir_type.Lane.to_int lane = lo && Mir_value.equal w v ->
        Some [ x ]
    | Some (Mir_op.Fbinary (Mir_op.Fbinary.Add, a, b)) when size > 1 ->
        let half = size / 2 in
        if once a && once b then
          match
            (subtree v ~lo ~size:half a, subtree v ~lo:(lo + half) ~size:half b)
          with
          | Some l, Some r -> Some ((x :: l) @ r)
          | _ -> None
        else None
    | _ -> None
  in
  (* the vector a tree rooted at [x] would combine: its leftmost leaf's *)
  let rec leftmost (x : Mir_value.t) =
    match Hashtbl.find_opt defs (key x) with
    | Some (Mir_op.Vextract (_, v)) -> Some v
    | Some (Mir_op.Fbinary (Mir_op.Fbinary.Add, a, _)) -> leftmost a
    | _ -> None
  in
  let roots = Hashtbl.create 4 and members = Hashtbl.create 64 in
  let _ =
    List.fold_left
      (fun rank (i : Mir_op.t Mir_instr.t) ->
        match (i.Mir_instr.op, i.Mir_instr.results) with
        | Mir_op.Fbinary (Mir_op.Fbinary.Add, _, _), [ r ]
          when Mir_type.equal r.Mir_value.ty Mir_type.F32 -> (
            match leftmost r with
            | Some v -> (
                match v.Mir_value.ty with
                | Mir_type.Vec (Mir_type.Elem.F32, n) -> (
                    let n = Mir_type.Lanes.to_int n in
                    match
                      if n >= 2 && n land (n - 1) = 0 then
                        subtree v ~lo:0 ~size:n r
                      else None
                    with
                    | Some parts ->
                        let mark = Mir_origin.Mark.of_int rank in
                        Hashtbl.replace roots (key r) (v, mark);
                        List.iter
                          (fun (p : Mir_value.t) ->
                            if key p <> key r then
                              Hashtbl.replace members (key p) mark)
                          parts;
                        rank + 1
                    | None -> rank)
                | _ -> rank)
            | None -> rank)
        | _ -> rank)
      0 instrs
  in
  (roots, members)

let key (v : Mir_value.t) = v.Mir_value.id
let refuse st r = Err.Escape.throw st.esc r
let mutated st m = st.mutation = Some m
let fresh st ty = Mir_select.fresh st.b ty
let push st ?order results op = Mir_select.push st.b ?order results op
let emit st ?result ty op = Mir_select.emit st.b ?result ty op
let ord st v = Mir_select.ord st.b v
let const_of st v = Mir_select.const_of st.b v
let ty (v : Mir_value.t) = v.Mir_value.ty
let is_i64 v = Mir_type.equal (ty v) Mir_type.i64

(* The value a generic operand reads. *)
let rec u st (v : Mir_value.t) =
  match Hashtbl.find_opt st.subst (key v) with Some w -> u st w | None -> v

let pair st (v : Mir_value.t) =
  match Hashtbl.find_opt st.pairs (key v) with
  | Some p -> { p with lo = u st p.lo; hi = u st p.hi }
  | None -> refuse st (Refusal.Width (ty v))

let lo st v = (pair st v).lo

(* The loads whose one reader is a bitcast to binary32: the load becomes
   [flw] defining the bitcast's value, sparing the move between files. *)
let float_loads (f : (Mir_op.t, Mir_terminator.t) Mir_func.t) =
  let uses = Hashtbl.create 256 and defs = Hashtbl.create 256 in
  let use v =
    Hashtbl.replace uses (key v)
      (1 + Option.value ~default:0 (Hashtbl.find_opt uses (key v)))
  in
  List.iter
    (fun (b : (Mir_op.t, Mir_terminator.t) Mir_block.t) ->
      List.iter
        (fun (i : Mir_op.t Mir_instr.t) ->
          List.iter use (Mir_op.operands i.Mir_instr.op);
          List.iter
            (fun v -> Hashtbl.replace defs (key v) i.Mir_instr.op)
            i.Mir_instr.results)
        b.Mir_block.body;
      List.iter use (Mir_terminator.operands b.Mir_block.terminator))
    f.Mir_func.blocks;
  let fused = Hashtbl.create 64 in
  List.iter
    (fun (b : (Mir_op.t, Mir_terminator.t) Mir_block.t) ->
      List.iter
        (fun (i : Mir_op.t Mir_instr.t) ->
          match (i.Mir_instr.op, i.Mir_instr.results) with
          | Mir_op.Bitcast (Mir_type.F32, a), [ r ]
            when Hashtbl.find_opt uses (key a) = Some 1 -> (
              match Hashtbl.find_opt defs (key a) with
              | Some (Mir_op.Load { Mir_op.Access.width = Mir_width.W32; _ }) ->
                  Hashtbl.replace fused (key a) r
              | _ -> ())
          | _ -> ())
        b.Mir_block.body)
    f.Mir_func.blocks;
  fused

(* The selects that clamp a vector against a binary32 constant that is not a
   NaN, read through an ordered compare in the same block that nothing else
   reads: [select (y < c) y c] is minimumNumber (y, c) and [select (c < y) y c]
   maximumNumber (y, c), a NaN [y] taking [c] in both, as [vfmin.vf] and
   [vfmax.vf] do. The other orientation keeps a NaN [y] and is a compare and
   a merge. The key is the select's result. *)
let number_clamps ~mutation (f : (Mir_op.t, Mir_terminator.t) Mir_func.t) =
  let defs = Hashtbl.create 256 and uses = Hashtbl.create 256 in
  List.iter
    (fun (b : (Mir_op.t, Mir_terminator.t) Mir_block.t) ->
      List.iter
        (fun (i : Mir_op.t Mir_instr.t) ->
          (match i.Mir_instr.results with
          | [ r ] -> Hashtbl.replace defs (key r) i.Mir_instr.op
          | _ -> ());
          List.iter
            (fun v ->
              Hashtbl.replace uses (key v)
                (1 + Option.value ~default:0 (Hashtbl.find_opt uses (key v))))
            (Mir_op.operands i.Mir_instr.op))
        b.Mir_block.body;
      List.iter
        (fun v -> Hashtbl.replace uses (key v) 2)
        (Mir_terminator.operands b.Mir_block.terminator))
    f.Mir_func.blocks;
  let constant_splat v =
    match Hashtbl.find_opt defs (key v) with
    | Some (Mir_op.Vsplat (_, s)) -> (
        match Hashtbl.find_opt defs (key s) with
        | Some (Mir_op.Const { Mir_const.ty = Mir_type.F32; bits }) ->
            not
              (Int64.equal (Int64.logand bits 0x7F80_0000L) 0x7F80_0000L
              && not (Int64.equal (Int64.logand bits 0x7F_FFFFL) 0L))
        | _ -> false)
    | _ -> false
  in
  let same a b = Mir_id.Value.equal (key a) (key b) in
  let clamps = Hashtbl.create 16 in
  List.iter
    (fun (b : (Mir_op.t, Mir_terminator.t) Mir_block.t) ->
      let compares = Hashtbl.create 16 in
      List.iter
        (fun (i : Mir_op.t Mir_instr.t) ->
          match (i.Mir_instr.op, i.Mir_instr.results) with
          | ( Mir_op.Fcmp (Mir_op.Fcmp.Lt, x, y),
              [ ({ Mir_value.ty = Mir_type.Mask _; _ } as r) ] ) ->
              Hashtbl.replace compares (key r) (x, y)
          | Mir_op.Select (m, t, e), [ r ]
            when Hashtbl.find_opt uses (key m) = Some 1 -> (
              let clamp o y c = Hashtbl.replace clamps (key r) (o, y, c) in
              match Hashtbl.find_opt compares (key m) with
              | Some (x, y) when constant_splat e && same x t && same y e ->
                  clamp Rv32_kind.Fop.Min t e
              | Some (x, y) when constant_splat e && same x e && same y t ->
                  clamp Rv32_kind.Fop.Max t e
              | Some (x, y)
                when mutation = Some Mutation.Nan_clamp && constant_splat t ->
                  (* [select (y < c) c y] and [select (c < y) c y] *)
                  if same x e && same y t then clamp Rv32_kind.Fop.Max e t
                  else if same x t && same y e then clamp Rv32_kind.Fop.Min e t
              | _ -> ())
          | _ -> ())
        b.Mir_block.body)
    f.Mir_func.blocks;
  clamps

(* The binary32 splats every use of which can read the scalar itself: one
   operand of an add, a division, a multiplication, a subtraction or an
   ordered compare whose other operand is not a splat too, the accumulator
   of a fused multiply-add or one multiplicand whose other is not a splat,
   or the [then] arm of a select, or the constant of a clamp ({!number_clamps}). Their forms take the scalar ([vfadd.vf], [vmflt.vf],
   [vfmerge.vfm], ...), so the splat is never made: a constant takes a
   floating-point register, not a vector group. The key is the splat, the
   value the scalar. *)
let scalar_splats ~clamps (f : (Mir_op.t, Mir_terminator.t) Mir_func.t) =
  let splats = Hashtbl.create 64 and other = Hashtbl.create 256 in
  let body g =
    List.iter
      (fun (b : (Mir_op.t, Mir_terminator.t) Mir_block.t) ->
        List.iter g b.Mir_block.body)
      f.Mir_func.blocks
  in
  body (fun (i : Mir_op.t Mir_instr.t) ->
      match (i.Mir_instr.op, i.Mir_instr.results) with
      | ( Mir_op.Vsplat (_, x),
          [ ({ Mir_value.ty = Mir_type.Vec (Mir_type.Elem.F32, _); _ } as r) ] )
        when Mir_type.equal x.Mir_value.ty Mir_type.F32 ->
          Hashtbl.replace splats (key r) x
      | _ -> ());
  let is_splat v = Hashtbl.mem splats (key v) in
  let bar v = Hashtbl.replace other (key v) () in
  let pair a b =
    if is_splat a && is_splat b then (
      bar a;
      bar b)
  in
  body (fun (i : Mir_op.t Mir_instr.t) ->
      let clamp =
        match i.Mir_instr.results with
        | [ r ] -> Hashtbl.find_opt clamps (key r)
        | _ -> None
      in
      match i.Mir_instr.op with
      | Mir_op.Select (m, _, _) when Option.is_some clamp ->
          (* the vector stays one; the constant is the form's scalar *)
          let _, y, _ = Option.get clamp in
          bar m;
          bar y
      | Mir_op.Fbinary
          ( ( Mir_op.Fbinary.Add | Mir_op.Fbinary.Div | Mir_op.Fbinary.Mul
            | Mir_op.Fbinary.Sub ),
            a,
            b )
      | Mir_op.Fcmp ((Mir_op.Fcmp.Eq | Mir_op.Fcmp.Le | Mir_op.Fcmp.Lt), a, b)
        ->
          pair a b
      | Mir_op.Ffma (a, b, _) ->
          (* a multiplicand's splat is the form's scalar ([vfmacc.vf]), the
             accumulator's is made in the result; not both multiplicands *)
          pair a b
      | Mir_op.Select (m, _, b) ->
          bar m;
          bar b
      | op -> List.iter bar (Mir_op.operands op));
  List.iter
    (fun (b : (Mir_op.t, Mir_terminator.t) Mir_block.t) ->
      List.iter bar (Mir_terminator.operands b.Mir_block.terminator))
    f.Mir_func.blocks;
  Hashtbl.filter_map_inplace
    (fun k x -> if Hashtbl.mem other k then None else Some x)
    splats;
  splats

(* The ordered binary32 vector compares read once, as the mask of a select
   in the same block: the select's sequence compares into v0 itself
   ([vmflt.vv] then [vmerge.vvm]), so the mask is never made as lanes and
   tested again. The key is the compare. *)
let fused_compares (f : (Mir_op.t, Mir_terminator.t) Mir_func.t) =
  let uses = Hashtbl.create 256 in
  let use v =
    Hashtbl.replace uses (key v)
      (1 + Option.value ~default:0 (Hashtbl.find_opt uses (key v)))
  in
  List.iter
    (fun (b : (Mir_op.t, Mir_terminator.t) Mir_block.t) ->
      List.iter
        (fun (i : Mir_op.t Mir_instr.t) ->
          List.iter use (Mir_op.operands i.Mir_instr.op))
        b.Mir_block.body;
      List.iter use (Mir_terminator.operands b.Mir_block.terminator))
    f.Mir_func.blocks;
  let fused = Hashtbl.create 64 in
  List.iter
    (fun (b : (Mir_op.t, Mir_terminator.t) Mir_block.t) ->
      let compares = Hashtbl.create 16 in
      List.iter
        (fun (i : Mir_op.t Mir_instr.t) ->
          match (i.Mir_instr.op, i.Mir_instr.results) with
          | ( Mir_op.Fcmp (c, a, x),
              [ ({ Mir_value.ty = Mir_type.Mask _; _ } as r) ] ) -> (
              match c with
              | Mir_op.Fcmp.Eq ->
                  Hashtbl.replace compares (key r) (Rv32_kind.Fcmp.Eq, a, x)
              | Mir_op.Fcmp.Le ->
                  Hashtbl.replace compares (key r) (Rv32_kind.Fcmp.Le, a, x)
              | Mir_op.Fcmp.Lt ->
                  Hashtbl.replace compares (key r) (Rv32_kind.Fcmp.Lt, a, x)
              | Mir_op.Fcmp.Unordered -> ())
          | Mir_op.Select (m, _, _), _
            when Hashtbl.find_opt uses (key m) = Some 1 -> (
              match Hashtbl.find_opt compares (key m) with
              | Some c -> Hashtbl.replace fused (key m) c
              | None -> ())
          | _ -> ())
        b.Mir_block.body)
    f.Mir_func.blocks;
  fused

(* Every i64 value's halves, named before any block is selected so a use
   finds them whatever the block order: the low half of an extension is its
   operand, a copy shares its operand's halves, and a 32-bit truncation or
   narrowing of an i64 reads its low half directly. *)
let name_pairs st (f : (Mir_op.t, Mir_terminator.t) Mir_func.t) =
  let copies = ref [] in
  let fresh_pair ?lo ~sext () =
    {
      lo = (match lo with Some l -> l | None -> fresh st Mir_type.i32);
      hi = fresh st Mir_type.i32;
      sext;
    }
  in
  let add v p = Hashtbl.replace st.pairs (key v) p in
  List.iter
    (fun (b : (Mir_op.t, Mir_terminator.t) Mir_block.t) ->
      List.iter
        (fun v -> if is_i64 v then add v (fresh_pair ~sext:false ()))
        b.Mir_block.params;
      List.iter
        (fun (i : Mir_op.t Mir_instr.t) ->
          match (i.Mir_instr.op, i.Mir_instr.results) with
          | Mir_op.Iext (k, Mir_width.W64, a), [ r ]
            when Mir_type.equal (ty a) Mir_type.i32 ->
              add r (fresh_pair ~lo:a ~sext:(k = Mir_op.Iext.Sext) ())
          | Mir_op.Copy a, [ r ] when is_i64 r -> copies := (r, a) :: !copies
          | Mir_op.Const c, [ r ] when is_i64 r ->
              let s = c.Mir_const.bits in
              add r
                (fresh_pair
                   ~sext:
                     (Int64.compare s (-0x8000_0000L) >= 0
                     && Int64.compare s 0x7FFF_FFFFL <= 0)
                   ())
          | _, rs ->
              List.iter
                (fun r -> if is_i64 r then add r (fresh_pair ~sext:false ()))
                rs)
        b.Mir_block.body)
    f.Mir_func.blocks;
  (* a copy's halves are its operand's, through chains of copies *)
  let rec resolve (r, a) =
    match Hashtbl.find_opt st.pairs (key a) with
    | Some p -> add r p
    | None -> (
        match List.find_opt (fun (r', _) -> Mir_value.equal r' a) !copies with
        | Some c ->
            resolve c;
            resolve (r, a)
        | None -> ())
  in
  List.iter resolve !copies;
  List.iter
    (fun (b : (Mir_op.t, Mir_terminator.t) Mir_block.t) ->
      List.iter
        (fun (i : Mir_op.t Mir_instr.t) ->
          match (i.Mir_instr.op, i.Mir_instr.results) with
          | ( ( Mir_op.Itrunc (Mir_width.W32, a)
              | Mir_op.Narrow (Mir_width.W32, a) ),
              [ r ] )
            when is_i64 a -> (
              match Hashtbl.find_opt st.pairs (key a) with
              | Some p -> Hashtbl.replace st.subst (key r) p.lo
              | None -> ())
          | _ -> ())
        b.Mir_block.body)
    f.Mir_func.blocks
