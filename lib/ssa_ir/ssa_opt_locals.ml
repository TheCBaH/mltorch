(* Dead scratch objects. An object nothing reads (every use of it is a write
   naming it) is never observed, so its writes and its allocation go, their
   places on the effect chain closed up. A write goes only when its index is a
   constant inside the object, so a removal never hides a write outside it,
   which is a defect. Marks stay: what was counted is still counted. Sharing
   ([Ssa_opt_share]) is what leaves such objects, by replacing each read with
   the value written. *)

module Id_map = Map.Make (Int)

let id (v : Ssa_value.t) = (v.Ssa_value.id :> int)

(* Per object: how many writes name it, and whether every one is in bounds. *)
let writes ~in_bounds (p : Ssa_program.t) =
  let rec scan acc (r : Ssa_region.t) =
    List.fold_left
      (fun acc s ->
        match s with
        | Ssa_stmt.Instr
            { Ssa_instr.op = Ssa_op.Local_write { local; at; _ }; _ } ->
            Id_map.update (id local)
              (fun prev ->
                let n, inside = Option.value prev ~default:(0, true) in
                Some (n + 1, inside && in_bounds ~local ~at))
              acc
        | Ssa_stmt.Instr _ -> acc
        | Ssa_stmt.For { body; _ } | Ssa_stmt.Ordered_sum { body; _ } ->
            scan acc body
        | Ssa_stmt.If { then_; else_; _ } -> scan (scan acc then_) else_)
      acc r.Ssa_region.body
  in
  scan Id_map.empty p.Ssa_program.entry

let pass (p : Ssa_program.t) =
  let in_bounds =
    Ssa_opt_hoist.cell_in_bounds (Ssa_opt_hoist.locals_and_indices p)
  in
  let written = writes ~in_bounds p in
  let uses = Ssa_uses.build p in
  let dead (l : Ssa_value.t) =
    match Id_map.find_opt (id l) written with
    | Some (n, true) -> Ssa_uses.use_count uses l = n
    | Some (_, false) -> false
    | None -> Ssa_uses.use_count uses l = 0
  in
  let rule t (s : Ssa_region.t Ssa_stmt.t) =
    match s with
    | Ssa_stmt.Instr
        {
          Ssa_instr.op = Ssa_op.Local_write { local; _ };
          token = Some token;
          results = [ out ];
          _;
        }
      when dead local ->
        Ssa_rewrite.alias t ~from:out ~to_:token;
        []
    | Ssa_stmt.Instr
        {
          Ssa_instr.op = Ssa_op.Local_alloc _;
          token = Some token;
          results = [ l; out ];
          _;
        }
      when dead l ->
        Ssa_rewrite.alias t ~from:out ~to_:token;
        []
    | _ -> [ s ]
  in
  Ssa_rewrite.program rule p
