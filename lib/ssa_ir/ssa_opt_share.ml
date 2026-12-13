(* Sharing loads. A load that repeats an earlier one (same buffer, same decode,
   same coordinate values) returns what the earlier one did, provided the earlier
   one dominates it and nothing between them may write what it reads. Sharing is
   sound for failure too: a repeat that would fail is preceded by the same load
   having failed already.

   A scratch cell is shared the same way: a read of the cell an earlier write or
   read named (same object, same index value) returns the value written or read,
   at the type the cell was written at, until any write to a scratch object. A
   write cannot be outside its object, so a read it covers cannot fail either.

   The table of available loads is scoped like the program. Entering a loop
   discards what the loop may overwrite, because the first iteration is not the
   only one the body sees; leaving any statement discards what it may have
   written. The removed load's place on the effect chain is closed up, and the
   number of primitive loads falls, which is not a change of logical work. *)

(* What the table keys: a cell by its object and index, or a buffer's load. *)
type key = Cell of string | Memory of Ssa_id.Buffer.t * string

let address operands =
  String.concat ","
    (List.map
       (fun (v : Ssa_value.t) -> string_of_int (v.Ssa_value.id :> int))
       operands)

(* A vector load repeats another with the same lanes and steps: every lane
   reads the same cell, and the verifier proved each in bounds. *)
let key (op : Ssa_op.t) =
  match op with
  | Ssa_op.Load { buffer; decode; _ }
  | Ssa_op.Load_in_bounds { buffer; decode; _ } ->
      Some
        (Memory
           ( buffer,
             Fmt.str "%s %s"
               (Ssa_op.Decode.name decode)
               (address (Ssa_op.operands op)) ))
  | Ssa_op.Local_read { local; at; _ } -> Some (Cell (address [ local; at ]))
  | Ssa_op.Vec_load { buffer; decode; steps; lanes; _ } ->
      Some
        (Memory
           ( buffer,
             Fmt.str "%s x%d [%s] %s"
               (Ssa_op.Decode.name decode)
               (Ssa_type.Lanes.to_int lanes)
               (String.concat ","
                  (List.map Int64.to_string (Expr.Coord.to_list steps)))
               (address (Ssa_op.operands op)) ))
  | _ -> None

(* A cell's value replaces a read only at the type the read gives. *)
let fits (op : Ssa_op.t) (v : Ssa_value.t) =
  match op with
  | Ssa_op.Local_read { cell = Ssa_op.Cell.F32; _ } ->
      v.Ssa_value.ty = Ssa_type.Scalar Ssa_type.F32
  | Ssa_op.Local_read { cell = Ssa_op.Cell.F64; _ } ->
      v.Ssa_value.ty = Ssa_type.Scalar Ssa_type.F64
  | _ -> true

let pass ~alias (p : Ssa_program.t) =
  (* each scope maps a key to the value an earlier load or write produced *)
  let scopes : (key, Ssa_value.t) Hashtbl.t list ref =
    ref [ Hashtbl.create 32 ]
  in
  let table () = List.hd !scopes in
  (* only a scratch operation touches a cell, and a read writes none *)
  let invalidate (summary : Ssa_effects.summary) =
    let t = table () in
    let dead =
      Hashtbl.fold
        (fun k _ acc ->
          match k with
          | Cell _ when summary.Ssa_effects.locals -> k :: acc
          | Memory (b, _) when Ssa_effects.may_write alias summary b -> k :: acc
          | Cell _ | Memory _ -> acc)
        t []
    in
    List.iter (Hashtbl.remove t) dead
  in
  let enter () = scopes := Hashtbl.copy (table ()) :: !scopes in
  let leave () = scopes := List.tl !scopes in
  (* a loop's body repeats: what it writes is not what the first iteration
     saw once the second runs *)
  let enter_stmt (s : Ssa_region.t Ssa_stmt.t) =
    match s with
    | Ssa_stmt.For { body; _ } | Ssa_stmt.Ordered_sum { body; _ } ->
        invalidate (Ssa_effects.of_region body)
    | Ssa_stmt.Instr _ | Ssa_stmt.If _ -> ()
  in
  let rule t (s : Ssa_region.t Ssa_stmt.t) =
    match s with
    | Ssa_stmt.Instr
        ({ Ssa_instr.op = Ssa_op.Local_write { local; at; value }; _ } as i) ->
        invalidate (Ssa_effects.of_op i.Ssa_instr.op);
        Hashtbl.replace (table ()) (Cell (address [ local; at ])) value;
        [ s ]
    | Ssa_stmt.Instr i -> (
        let summary = Ssa_effects.of_op i.Ssa_instr.op in
        match (key i.Ssa_instr.op, i.Ssa_instr.token) with
        | Some k, Some token -> (
            match Hashtbl.find_opt (table ()) k with
            | Some earlier when fits i.Ssa_instr.op earlier ->
                let value = List.hd i.Ssa_instr.results in
                let out =
                  List.nth i.Ssa_instr.results
                    (List.length i.Ssa_instr.results - 1)
                in
                Ssa_rewrite.alias t ~from:value ~to_:earlier;
                Ssa_rewrite.alias t ~from:out ~to_:token;
                []
            | Some _ | None ->
                Hashtbl.replace (table ()) k (List.hd i.Ssa_instr.results);
                [ s ])
        | _ ->
            invalidate summary;
            [ s ])
    | Ssa_stmt.For _ | Ssa_stmt.If _ | Ssa_stmt.Ordered_sum _ ->
        invalidate (Ssa_effects.of_stmt s);
        [ s ]
  in
  Ssa_rewrite.program ~enter ~leave ~enter_stmt rule p
