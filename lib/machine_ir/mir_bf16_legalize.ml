(* Native bfloat16 memory operations a target cannot take, back to the
   expanded integer sequences ({!Mir_op.Load_bf16}, {!Mir_op.Store_bf16}).
   A target runs it before splitting vectors, with its table of native shapes
   and the forms its executor is approved for: every other operation, a lane
   count, stride or register choice outside the table or a form not approved,
   becomes exactly the sequence [Mir_lower] would have emitted, so splitting
   and selection see only what they already take. A partial vector's
   operation (fewer lanes than planned, filling no whole register) is no
   exception: [Mir_lower] gives it the same sequences. *)

(* A native operation's shape: its lanes and its stride in bytes. *)
module Shape = struct
  type t = { lanes : Mir_type.Lanes.t; stride : int64 }
end

(* The expanded sequences, each a list of (results, op, ordered) made from
   fresh values drawn from [fresh], in program order. *)
module Expand = struct
  type step = { results : Mir_value.t list; op : Mir_op.t; ordered : bool }

  let i32v n = Mir_type.Vec (Mir_type.Elem.Int Mir_width.W32, n)
  let f32v n = Mir_type.Vec (Mir_type.Elem.F32, n)

  (* A splatted i32 constant: two steps, the splat's value. *)
  let splat fresh next n k =
    let c, next = fresh next Mir_type.i32 in
    let s, next = fresh next (i32v n) in
    ( next,
      s,
      [
        {
          results = [ c ];
          op = Mir_op.Const (Mir_const.i32 k);
          ordered = false;
        };
        { results = [ s ]; op = Mir_op.Vsplat (n, c); ordered = false };
      ] )

  (* cells, zero-extended, shifted up 16, as binary32 *)
  let load fresh next (acc : Mir_op.Vaccess.t) (r : Mir_value.t) =
    let n = acc.Mir_op.Vaccess.lanes in
    let h16, next =
      fresh next (Mir_type.Vec (Mir_type.Elem.Int Mir_width.W16, n))
    in
    let h, next = fresh next (i32v n) in
    let next, k16, ks = splat fresh next n 16L in
    let sh, next = fresh next (i32v n) in
    ( next,
      [
        { results = [ h16 ]; op = Mir_op.Vload acc; ordered = true };
        {
          results = [ h ];
          op = Mir_op.Iext (Mir_op.Iext.Zext, Mir_width.W32, h16);
          ordered = false;
        };
      ]
      @ ks
      @ [
          {
            results = [ sh ];
            op = Mir_op.Iarith (Mir_op.Iarith.Shl, h, k16);
            ordered = false;
          };
          { results = [ r ]; op = Mir_op.Bitcast (f32v n, sh); ordered = false };
        ] )

  (* to nearest even on the high half, a NaN the canonical 0x7FC0, the low
     sixteen bits stored; in the order [Mir_lower] emits them, each constant
     just before its use, so an expanded store schedules as one never
     offered natively *)
  let store fresh next (acc : Mir_op.Vaccess.t) (v : Mir_value.t) =
    let n = acc.Mir_op.Vaccess.lanes in
    let ia r o a c =
      { results = [ r ]; op = Mir_op.Iarith (o, a, c); ordered = false }
    in
    let b, next = fresh next (i32v n) in
    let next, one, s1 = splat fresh next n 1L in
    let next, k16, s16 = splat fresh next n 16L in
    let shr, next = fresh next (i32v n) in
    let lsb, next = fresh next (i32v n) in
    let next, bias, s7 = splat fresh next n 0x7FFFL in
    let sum, next = fresh next (i32v n) in
    let rounded, next = fresh next (i32v n) in
    let next, k16', s16' = splat fresh next n 16L in
    let high, next = fresh next (i32v n) in
    let ordered, next = fresh next (Mir_type.Mask n) in
    let next, nan, sn = splat fresh next n 0x7FC0L in
    let cell, next = fresh next (i32v n) in
    let t, next =
      fresh next (Mir_type.Vec (Mir_type.Elem.Int Mir_width.W16, n))
    in
    ( next,
      [ { results = [ b ]; op = Mir_op.Bitcast (i32v n, v); ordered = false } ]
      @ s1 @ s16
      @ [ ia shr Mir_op.Iarith.Shr_u b k16; ia lsb Mir_op.Iarith.And shr one ]
      @ s7
      @ [
          ia sum Mir_op.Iarith.Add b lsb; ia rounded Mir_op.Iarith.Add sum bias;
        ]
      @ s16'
      @ [
          ia high Mir_op.Iarith.Shr_u rounded k16';
          {
            results = [ ordered ];
            op = Mir_op.Fcmp (Mir_op.Fcmp.Eq, v, v);
            ordered = false;
          };
        ]
      @ sn
      @ [
          {
            results = [ cell ];
            op = Mir_op.Select (ordered, high, nan);
            ordered = false;
          };
          {
            results = [ t ];
            op = Mir_op.Itrunc (Mir_width.W16, cell);
            ordered = false;
          };
          { results = []; op = Mir_op.Vstore (acc, t); ordered = true };
        ] )
end

let shape (acc : Mir_op.Vaccess.t) =
  { Shape.lanes = acc.Mir_op.Vaccess.lanes; stride = acc.Mir_op.Vaccess.stride }

let func ~native ~(forms : Mir_bf16.Forms.t)
    (f : (Mir_op.t, Mir_terminator.t) Mir_func.t) =
  let next_value, next_instr = Mir_select.watermarks f in
  let fresh next ty =
    let id, next = Mir_id.Value.Next.alloc next in
    ({ Mir_value.id; ty }, next)
  in
  (* a canonical widening the target cannot run natively is expanded with
     its NaN bits kept, which the policy that permitted it accepts too *)
  let keep_load nan acc =
    Mir_bf16.Forms.mem
      (match nan with
      | Mir_op.Widen_nan.Canonical -> Mir_bf16.Form.Widen_v_nan_canonical
      | Mir_op.Widen_nan.Kept -> Mir_bf16.Form.Widen_v)
      forms
    && native (shape acc)
  and keep_store acc =
    Option.is_some (Mir_bf16.Forms.narrowing forms) && native (shape acc)
  in
  (* the steps as instructions: the one ordered step takes the original's
     order state, the first keeps its id *)
  let place (i : Mir_op.t Mir_instr.t) next_instr steps =
    let next_instr, rev =
      List.fold_left
        (fun (next_instr, acc) (s : Expand.step) ->
          let id, next_instr =
            if acc = [] then (i.Mir_instr.id, next_instr)
            else Mir_id.Instr.Next.alloc next_instr
          in
          ( next_instr,
            {
              Mir_instr.id;
              results = s.Expand.results;
              op = s.Expand.op;
              order = (if s.Expand.ordered then i.Mir_instr.order else None);
              origin = i.Mir_instr.origin;
            }
            :: acc ))
        (next_instr, []) steps
    in
    (next_instr, List.rev rev)
  in
  let instr (next_value, next_instr) (i : Mir_op.t Mir_instr.t) =
    let expanded steps_of =
      let next_value, steps = steps_of next_value in
      let next_instr, is = place i next_instr steps in
      ((next_value, next_instr), is)
    in
    match (i.Mir_instr.op, i.Mir_instr.results) with
    | Mir_op.Load_bf16 (nan, acc), [ r ] when not (keep_load nan acc) ->
        expanded (fun nv -> Expand.load fresh nv acc r)
    | Mir_op.Store_bf16 (acc, v), [] when not (keep_store acc) ->
        expanded (fun nv -> Expand.store fresh nv acc v)
    | _ -> ((next_value, next_instr), [ i ])
  in
  let _, blocks =
    List.fold_left_map
      (fun ids (b : (Mir_op.t, Mir_terminator.t) Mir_block.t) ->
        let ids, body = List.fold_left_map instr ids b.Mir_block.body in
        (ids, { b with Mir_block.body = List.concat body }))
      (next_value, next_instr) f.Mir_func.blocks
  in
  { f with Mir_func.blocks }

let program ~native ~forms (g : Mir_verify.Generic.t) =
  let p = Mir_verify.Generic.program g in
  Mir_verify.generic
    {
      p with
      Mir_program.funcs = List.map (func ~native ~forms) p.Mir_program.funcs;
    }
