(* Production allocation: linear scan over SSA live intervals with lifetime
   holes, splitting and spilling (after Wimmer and Franz). Intervals come from
   [Mir_liveness]; every instruction occupies two positions, operands read at
   the even one and results written at the odd one.

   - Pieces. An interval is allocated as pieces, each wholly in one register
     or wholly spilled to the value's slot. A piece is split only at an even
     position: before an instruction, where a transition move runs, or at a
     block start, where edge resolution does.
   - Needs. An instruction's operands and results, and a branch's test, are
     registers: the piece holding a value there must be in one, evicting an
     occupant the instruction does not itself need, and a definition whose
     next use is farther than any occupant's holds it only until the next
     instruction. Only fixed and tied operands, edge arguments and moves
     reach a slot, so allocation keeps no scratch of its own beyond the
     parallel copy's: the slot-to-slot copy and the cycle break.
   - Constraints. A fixed use or result blocks its register for the
     instruction (a fixed interval) and is reached by moves before or after
     it; a call's clobbered views are blocked as it writes, so a value live
     across the call avoids them bit for bit (AArch64's v8-v15 keep their low
     half); a tied or early-clobber result's interval opens at the
     instruction's read, so it shares no register with an operand, and a tied
     operand is copied into the result's register first. Condition values
     live only in the condition register and are never allocated.
   - Decisions. The register free longest wins, preferring the value's
     previous register, or the register of the operand it replaces: a tied
     operand read last, or the block parameter it is passed to on an edge
     and the instruction reads last (a loop's accumulator); with none free, the occupant whose next use is
     farthest, weighted by loop depth (a use ten times deeper in loops counts
     as ten times nearer), is evicted to its slot — or the current piece is
     spilled when its own next use is farther still. An evicted occupant is
     split at the shallowest block start since its last read, if one is
     shallower than here, so a loop that never reads it does not store it.
   - Resolution. Pieces that change location inside a block do so through one
     parallel copy at the split; across an edge, every value live into the
     target (block parameters from the edge's arguments) moves from where the
     source leaves it to where the target expects it, resolved by
     [Mir_parallel_copy], at the end of a block with one successor or in a
     split block of its own.
   - Slots are shared by values whose spilled pieces never overlap, size by
     size, so the frame grows with simultaneous spills, not with values.
   - A value whose instruction reads nothing and is pure, total and
     unconstrained (a constant, an address) is rematerialized: its spilled
     pieces take no slot, a reload runs the instruction again, and a store is
     dropped. *)

open Machine_ir
module Loc = Mir_phys.Loc

module type POOL = Mir_scan.POOL

module Mutation = Mir_scan.Mutation

module Make (T : Mir_sel.TARGET) (R : POOL) = struct
  include Mir_scan.Make (T) (R)

  (* --- emission ----------------------------------------------------------- *)

  (* [cycle_base]: the first slot id a cycle broken through the frame may
     take, one id per size above it. A shape whose cycle scratch register is
     allocatable ([R.cycle_in_frame]) breaks a cycle through its copy scratch
     when no move of the transfer is slot to slot, so that register is free,
     and through the frame slot otherwise. *)
  let transfer_with ~cycle_base (moves : Mir_parallel_copy.move list) =
    let slot_to_slot =
      List.exists
        (fun (m : Mir_parallel_copy.move) ->
          match (m.Mir_parallel_copy.dst, m.Mir_parallel_copy.src) with
          | Loc.Slot _, Loc.Slot _ -> true
          | _ -> false)
        moves
    in
    let scratch (v : Mir_value.t) =
      let bank, bits = shape v in
      if not (R.cycle_in_frame bank ~bits) then
        Loc.Reg (R.cycle_scratch bank ~bits)
      else if not slot_to_slot then Loc.Reg (R.copy_scratch bank ~bits)
      else
        let bytes = Int64.of_int ((bits :> int) / 8) in
        Loc.Slot
          { slot = Mir_id.Slot.of_int (cycle_base + Int64.to_int bytes); bytes }
    in
    List.concat_map
      (fun (m : Mir_parallel_copy.move) ->
        match (m.Mir_parallel_copy.dst, m.Mir_parallel_copy.src) with
        | Loc.Slot _, Loc.Slot _ ->
            let bank, bits = shape m.Mir_parallel_copy.value in
            let tmp = Loc.Reg (R.copy_scratch bank ~bits) in
            [
              Mir_phys.Instr.Move
                {
                  dst = tmp;
                  src = m.Mir_parallel_copy.src;
                  value = m.Mir_parallel_copy.value;
                };
              Mir_phys.Instr.Move
                {
                  dst = m.Mir_parallel_copy.dst;
                  src = tmp;
                  value = m.Mir_parallel_copy.value;
                };
            ]
        | dst, src ->
            [
              Mir_phys.Instr.Move
                { dst; src; value = m.Mir_parallel_copy.value };
            ])
      (Mir_parallel_copy.resolve ~scratch
         (List.filter
            (fun (m : Mir_parallel_copy.move) ->
              not (Loc.equal m.Mir_parallel_copy.dst m.Mir_parallel_copy.src))
            moves))

  let func st (f : func) =
    let block id = Option.get (Mir_func.find_block f id) in
    let spans = Lv.spans f in
    let span_of id =
      snd (List.find (fun (b, _) -> Mir_id.Block.equal b id) spans)
    in
    let order = List.map fst spans in
    (* loop depth by natural-loop membership, not layout: a loop's body may
       be laid out after its exit *)
    let nests =
      Mir_loop.find ~entry:f.Mir_func.entry
        (List.map
           (fun id ->
             ( id,
               List.map
                 (fun (e : Mir_edge.t) -> e.Mir_edge.target)
                 (Mir_sel.Terminator.edges (block id).Mir_block.terminator) ))
           order)
    in
    let block_depth id = List.length (Mir_loop.around nests id) in
    let ends =
      List.fold_left
        (fun m (_, (_, b)) -> Mir_point.max m b)
        Mir_point.zero spans
    in
    let depths = Mir_point.Table.make ~upto:ends 0 in
    List.iter
      (fun (id, (a, b)) ->
        Mir_point.Table.fill depths ~from:a ~to_:b (block_depth id))
      spans;
    let depth = Mir_point.Table.get depths in
    let weight u = 10. ** float_of_int (depth u) in
    (* what a split at [x] costs, as the loop depth its moves run at: a value
       in a register before [x] and in its slot after needs a move on every
       edge the position separates, run as often as the shallower of its
       blocks, and one at [x] itself unless [x] is a block start *)
    let starts = List.map (fun (_, (a, _)) -> a) spans in
    let crossing =
      List.concat_map
        (fun id ->
          let _, b = span_of id in
          List.map
            (fun (e : Mir_edge.t) ->
              let t, _ = span_of e.Mir_edge.target in
              ( Mir_point.pred b,
                t,
                min (block_depth id) (block_depth e.Mir_edge.target) ))
            (Mir_sel.Terminator.edges (block id).Mir_block.terminator))
        order
    in
    (* each loop's stretch of positions, innermost first: contiguous in the
       liveness layout *)
    let loops =
      List.filter_map
        (fun (l : Mir_loop.t) ->
          let ss =
            List.filter_map
              (fun (id, sp) -> if Mir_loop.mem l id then Some sp else None)
              spans
          in
          match ss with
          | [] -> None
          | _ ->
              Some
                ( List.fold_left
                    (fun m (a, _) -> Mir_point.min m a)
                    Mir_point.never ss,
                  List.fold_left
                    (fun m (_, b) -> Mir_point.max m b)
                    Mir_point.zero ss ))
        nests
      |> List.sort (fun (a, b) (c, d) ->
          Float.compare
            (Mir_point.distance ~from:a ~to_:b)
            (Mir_point.distance ~from:c ~to_:d))
    in
    let split_cost x =
      let open Mir_point.Infix in
      List.fold_left
        (fun c (a, t, d) ->
          if not (Bool.equal (a < x) (t < x)) then max c d else c)
        (if List.mem x starts then -1 else depth x)
        crossing
    in
    (* instruction positions and their constraints *)
    let at = Hashtbl.create 64 in
    List.iter
      (fun bid ->
        let from, _ = span_of bid in
        List.iter
          (fun (p, (i : S.Stage.op Mir_instr.t)) -> Hashtbl.replace at p i)
          (Mir_point.reads from (block bid).Mir_block.body))
      order;
    let fixed = ref [] in
    let opens = Hashtbl.create 16 in
    (* where a result's interval opens instead of its definition *)
    Hashtbl.iter
      (fun p (i : S.Stage.op Mir_instr.t) ->
        match i.Mir_instr.op with
        | Mir_sel.Op.Event _ | Mir_sel.Op.Undef _ -> ()
        | Mir_sel.Op.Machine op ->
            let cs = T.constraints op in
            let own = i.Mir_instr.results in
            List.iter
              (function
                | Mir_target.Constraint.Fixed_use { view; _ } ->
                    fixed :=
                      { Fixed.view; lo = p; hi = Mir_point.succ p; own = [] }
                      :: !fixed
                | Mir_target.Constraint.Scratch view ->
                    (* neither a use (at [p]) nor a result (at [p + 1]) *)
                    fixed :=
                      { Fixed.view; lo = p; hi = Mir_point.next p; own = [] }
                      :: !fixed
                | Mir_target.Constraint.Fixed_result { result; view } ->
                    (* only its own result is written there *)
                    fixed :=
                      {
                        Fixed.view;
                        lo = Mir_point.succ p;
                        hi = Mir_point.next p;
                        own = [ Mir_target.Constraint.nth_result own result ];
                      }
                      :: !fixed
                | Mir_target.Constraint.Early_clobber k
                | Mir_target.Constraint.Tied { result = k; _ } ->
                    Hashtbl.replace opens
                      (Mir_id.Value.to_int
                         (Mir_target.Constraint.nth_result own k).Mir_value.id)
                      p)
              cs;
            List.iter
              (fun view ->
                fixed :=
                  {
                    Fixed.view;
                    lo = Mir_point.succ p;
                    hi = Mir_point.next p;
                    own;
                  }
                  :: !fixed)
              (T.clobbers op))
      at;
    (* the instructions a second run recreates *)
    let remat = Hashtbl.create 16 in
    List.iter
      (fun (b : block) ->
        List.iter
          (fun (i : S.Stage.op Mir_instr.t) ->
            if V.rematerializable i then
              Hashtbl.replace remat
                (Mir_id.Value.to_int (List.hd i.Mir_instr.results).Mir_value.id)
                i)
          b.Mir_block.body)
      f.Mir_func.blocks;
    (* where each value must be in a register: an operand neither fixed nor
       tied, a result not fixed, a branch's test *)
    let needs = Hashtbl.create 64 in
    let need (v : Mir_value.t) x =
      if not (is_flags v) then
        let k = Mir_id.Value.to_int v.Mir_value.id in
        Hashtbl.replace needs k
          (x :: Option.value ~default:[] (Hashtbl.find_opt needs k))
    in
    Hashtbl.iter
      (fun p (i : S.Stage.op Mir_instr.t) ->
        match i.Mir_instr.op with
        | Mir_sel.Op.Event _ | Mir_sel.Op.Undef _ -> ()
        | Mir_sel.Op.Machine op ->
            let cs = T.constraints op in
            List.iteri
              (fun k v ->
                if
                  not
                    (List.exists
                       (function
                         | Mir_target.Constraint.Fixed_use { use; _ }
                         | Mir_target.Constraint.Tied { use; _ } ->
                             Mir_target.Constraint.Use_position.equal use
                               (Mir_target.Constraint.Use_position.of_int k)
                         | _ -> false)
                       cs)
                then need v p)
              (T.uses op);
            List.iteri
              (fun k r ->
                if
                  not
                    (List.exists
                       (function
                         | Mir_target.Constraint.Fixed_result { result; _ } ->
                             Mir_target.Constraint.Result_position.equal result
                               (Mir_target.Constraint.Result_position.of_int k)
                         | _ -> false)
                       cs)
                then need r (Mir_point.succ p))
              i.Mir_instr.results)
      at;
    List.iter
      (fun bid ->
        let _, to_ = span_of bid in
        match (block bid).Mir_block.terminator with
        | Mir_sel.Terminator.Branch { test; _ } ->
            List.iter (fun v -> need v (Mir_point.pred to_)) (T.test_uses test)
        | Mir_sel.Terminator.Jump _ | Mir_sel.Terminator.Return _ -> ())
      order;
    let intervals = Lv.intervals f in
    let uses_of =
      let t = Hashtbl.create 64 in
      List.iter
        (fun (iv : Lv.Interval.t) ->
          Hashtbl.replace t
            (Mir_id.Value.to_int iv.Lv.Interval.value.Mir_value.id)
            iv.Lv.Interval.uses)
        intervals;
      fun (v : Mir_value.t) ->
        Option.value ~default:[]
          (Hashtbl.find_opt t (Mir_id.Value.to_int v.Mir_value.id))
    in
    (* a tied operand the instruction reads last, and only once, ends just
       before it, and the result prefers its register: the copy into the
       result is then a move to itself and vanishes. The result still opens at
       the read, so it shares no register with another operand. *)
    let trimmed = Hashtbl.create 16 and prefer = Hashtbl.create 16 in
    let ends = Hashtbl.create 64 in
    List.iter
      (fun (iv : Lv.Interval.t) ->
        Hashtbl.replace ends
          (Mir_id.Value.to_int iv.Lv.Interval.value.Mir_value.id)
          (List.fold_left
             (fun m (_, b) -> Mir_point.max m b)
             Mir_point.zero iv.Lv.Interval.ranges))
      intervals;
    Hashtbl.iter
      (fun p (i : S.Stage.op Mir_instr.t) ->
        match i.Mir_instr.op with
        | Mir_sel.Op.Event _ | Mir_sel.Op.Undef _ -> ()
        | Mir_sel.Op.Machine op ->
            let operands = T.uses op in
            List.iter
              (function
                | Mir_target.Constraint.Tied { result; use } ->
                    let v = Mir_target.Constraint.nth_use operands use in
                    let key = Mir_id.Value.to_int v.Mir_value.id in
                    if
                      (not (is_flags v))
                      && List.length (List.filter (Mir_value.equal v) operands)
                         = 1
                      && (Hashtbl.find_opt ends key = Some (Mir_point.succ p)
                         || mutated st Mutation.Live_tie)
                    then (
                      Hashtbl.replace trimmed key p;
                      Hashtbl.replace prefer
                        (Mir_id.Value.to_int
                           (Mir_target.Constraint.nth_result i.Mir_instr.results
                              result)
                             .Mir_value.id)
                        v)
                | _ -> ())
              (T.constraints op))
      at;
    (* a result passed along an edge to a block parameter that this
       instruction reads for the last time prefers that parameter's register:
       a loop's accumulator, [acc' = acc + x] carried back as [acc], then
       needs no move on the back edge. Untied, the result still opens after
       the read. *)
    let passed = Hashtbl.create 16 in
    List.iter
      (fun bid ->
        List.iter
          (fun (e : Mir_edge.t) ->
            List.iter2
              (fun (pv : Mir_value.t) (a : Mir_value.t) ->
                Hashtbl.add passed (Mir_id.Value.to_int a.Mir_value.id) pv)
              (block e.Mir_edge.target).Mir_block.params e.Mir_edge.args)
          (Mir_sel.Terminator.edges (block bid).Mir_block.terminator))
      order;
    Hashtbl.iter
      (fun p (i : S.Stage.op Mir_instr.t) ->
        match i.Mir_instr.op with
        | Mir_sel.Op.Event _ | Mir_sel.Op.Undef _ -> ()
        | Mir_sel.Op.Machine op ->
            let operands = T.uses op in
            List.iter
              (fun (r : Mir_value.t) ->
                let key = Mir_id.Value.to_int r.Mir_value.id in
                if not (Hashtbl.mem prefer key) then
                  match
                    List.find_opt
                      (fun (pv : Mir_value.t) ->
                        (not (is_flags pv))
                        && List.exists (Mir_value.equal pv) operands
                        && Hashtbl.find_opt ends
                             (Mir_id.Value.to_int pv.Mir_value.id)
                           = Some (Mir_point.succ p))
                      (Hashtbl.find_all passed key)
                  with
                  | Some pv -> Hashtbl.replace prefer key pv
                  | None -> ())
              i.Mir_instr.results)
      at;
    let pieces =
      List.filter_map
        (fun (iv : Lv.Interval.t) ->
          let v = iv.Lv.Interval.value in
          if is_flags v then None
          else
            let ranges =
              match
                ( iv.Lv.Interval.ranges,
                  Hashtbl.find_opt opens (Mir_id.Value.to_int v.Mir_value.id) )
              with
              | (_, b) :: rest, Some o -> (o, b) :: rest
              | rs, _ -> rs
            in
            let ranges =
              match
                Hashtbl.find_opt trimmed (Mir_id.Value.to_int v.Mir_value.id)
              with
              | None -> ranges
              | Some p ->
                  List.filter_map
                    (fun (a, b) ->
                      if b <= p then Some (a, b)
                      else if a < p then Some (a, p)
                      else None)
                    ranges
            in
            if ranges = [] then None
            else
              Some
                {
                  Piece.value = v;
                  ranges;
                  uses = iv.Lv.Interval.uses;
                  needs =
                    List.sort_uniq Mir_point.compare
                      (Option.value ~default:[]
                         (Hashtbl.find_opt needs
                            (Mir_id.Value.to_int v.Mir_value.id)));
                  where = Where.Unassigned;
                })
        intervals
    in
    let bank_of (p : Piece.t) = fst (shape p.Piece.value) in
    let allocated =
      List.concat_map
        (fun bank ->
          scan st ~bank ~fixed:!fixed ~weight ~starts ~split_cost ~loops
            ~uses_of
            ~prefer:(fun (v : Mir_value.t) ->
              Hashtbl.find_opt prefer (Mir_id.Value.to_int v.Mir_value.id))
            (List.filter (fun p -> bank_of p = bank) pieces))
        [ Mir_target.Bank.Fpr; Mir_target.Bank.Gpr; Mir_target.Bank.Vector ]
    in
    (* each value's pieces, by start *)
    let by_value = Hashtbl.create 64 in
    List.iter
      (fun (p : Piece.t) ->
        let k = Mir_id.Value.to_int p.Piece.value.Mir_value.id in
        Hashtbl.replace by_value k
          (p :: Option.value ~default:[] (Hashtbl.find_opt by_value k)))
      allocated;
    Hashtbl.filter_map_inplace
      (fun _ ps ->
        Some (List.sort (fun a b -> compare (Piece.start a) (Piece.start b)) ps))
      by_value;
    (* slots: shared by values whose spilled pieces never overlap *)
    let slots = ref [] and slot_of = Hashtbl.create 16 in
    let spill_bytes bits =
      Int64.of_int
        (if bits > 64 && mutated st Mutation.Half_spill then bits / 16
         else bits / 8)
    in
    let spilled_ranges ps =
      List.concat_map
        (fun (p : Piece.t) ->
          if p.Piece.where = Where.Spilled then p.Piece.ranges else [])
        ps
    in
    let candidates =
      Hashtbl.fold
        (fun k ps acc ->
          match spilled_ranges ps with
          | [] -> acc
          | _ when Hashtbl.mem remat k -> acc
          | rs -> (k, List.hd ps, rs) :: acc)
        by_value []
      |> List.sort (fun (_, _, a) (_, _, b) -> compare (List.hd a) (List.hd b))
    in
    List.iter
      (fun (k, (p : Piece.t), rs) ->
        let _, bits = shape p.Piece.value in
        let bytes = spill_bytes (bits :> int) in
        let disjoint xs ys =
          List.for_all
            (fun (a, b) -> List.for_all (fun (c, d) -> b <= c || d <= a) ys)
            xs
        in
        match
          List.find_opt
            (fun (_, b, used) -> Int64.equal b bytes && disjoint !used rs)
            !slots
        with
        | Some (id, _, used) ->
            used := rs @ !used;
            Hashtbl.replace slot_of k id
        | None ->
            let id = Mir_id.Slot.of_int (List.length !slots) in
            slots := (id, bytes, ref rs) :: !slots;
            Hashtbl.replace slot_of k id)
      candidates;
    (* a rematerialized value's spilled location: a marker, never a frame
       slot, rewritten below into re-runs and dropped stores *)
    let cycle_base = List.length !slots in
    let transfer = transfer_with ~cycle_base in
    (* the frame slots transfers broke a cycle through, each declared once *)
    let cycle_slots blocks =
      List.concat_map
        (fun (b : _ Mir_phys.Block.t) ->
          List.concat_map
            (function
              | Mir_phys.Instr.Move { dst; src; _ } ->
                  List.filter_map
                    (function
                      | Loc.Slot { slot; bytes }
                        when Mir_id.Slot.to_int slot > cycle_base
                             && Mir_id.Slot.to_int slot <= cycle_base + 128 ->
                          Some { Mir_phys.Slot.id = slot; bytes; align = bytes }
                      | _ -> None)
                    [ dst; src ]
              | _ -> [])
            b.Mir_phys.Block.body)
        blocks
      |> List.sort_uniq (fun (a : Mir_phys.Slot.t) b ->
          Mir_id.Slot.compare a.Mir_phys.Slot.id b.Mir_phys.Slot.id)
    in
    let marker_base = 1_000_000 in
    let slot_loc (v : Mir_value.t) =
      let _, bits = shape v in
      let k = Mir_id.Value.to_int v.Mir_value.id in
      Loc.Slot
        {
          slot =
            (if Hashtbl.mem remat k then Mir_id.Slot.of_int (marker_base + k)
             else Hashtbl.find slot_of k);
          bytes = spill_bytes (bits :> int);
        }
    in
    let rematerialize body =
      List.filter_map
        (function
          | Mir_phys.Instr.Move { dst = Loc.Slot { slot; _ }; _ }
            when Mir_id.Slot.to_int slot >= marker_base ->
              None
          | Mir_phys.Instr.Move { dst; src = Loc.Slot { slot; _ }; _ }
            when Mir_id.Slot.to_int slot >= marker_base ->
              Some
                (Mir_phys.Instr.Remat
                   {
                     instr =
                       Hashtbl.find remat (Mir_id.Slot.to_int slot - marker_base);
                     defs = [ dst ];
                   })
          | i -> Some i)
        body
    in
    let loc_of_piece (p : Piece.t) =
      match p.Piece.where with
      | Where.In k ->
          let bank, bits = shape p.Piece.value in
          Loc.Reg (R.view bank ~bits k)
      | Where.Spilled -> slot_loc p.Piece.value
      | Where.Unassigned -> invalid_arg "Mir_linear_scan: an unassigned piece"
    in
    (* where a value is at a position *)
    let loc (v : Mir_value.t) x =
      if is_flags v then Loc.Reg T.flags_view
      else
        match
          Hashtbl.find_opt by_value (Mir_id.Value.to_int v.Mir_value.id)
        with
        | None -> invalid_arg "Mir_linear_scan: a value with no interval"
        | Some ps -> (
            match List.find_opt (fun p -> Piece.covers p x) ps with
            | Some p -> loc_of_piece p
            | None -> (
                (* a definition the interval never reaches: its first piece *)
                match ps with
                | p :: _ -> loc_of_piece p
                | [] -> invalid_arg "Mir_linear_scan: no piece"))
    in
    (* Whether a value is live at an instruction position, by dataflow: an
       interval may also cover positions where it is dead (a loop header's
       live-ins are kept live over the header's whole linear span, which need
       not hold only its loop), and a move must never read such a value. *)
    let live_in, live_out = Lv.sets f in
    let last_use = Hashtbl.create 64 in
    List.iter
      (fun bid ->
        let from, to_ = span_of bid in
        let b = block bid in
        let note x (v : Mir_value.t) =
          let k =
            (Mir_id.Block.to_int bid, Mir_id.Value.to_int v.Mir_value.id)
          in
          match Hashtbl.find_opt last_use k with
          | Some y when y >= x -> ()
          | _ -> Hashtbl.replace last_use k x
        in
        List.iter
          (fun (p, (i : S.Stage.op Mir_instr.t)) ->
            List.iter (note p) (S.Stage.operands i.Mir_instr.op))
          (Mir_point.reads from b.Mir_block.body);
        List.iter
          (note (Mir_point.pred to_))
          (S.Stage.term_values b.Mir_block.terminator))
      order;
    let block_at x =
      List.find (fun (_, (a, b)) -> a <= x && x < b) spans |> fst
    in
    let live_at (v : Mir_value.t) x =
      let bid = block_at x in
      let defined_later =
        match
          Hashtbl.find_opt by_value (Mir_id.Value.to_int v.Mir_value.id)
        with
        | Some (p :: _) ->
            let d = Piece.start p in
            d >= x
            &&
            let a, b = span_of bid in
            a <= d && d < b
        | _ -> false
      in
      (not defined_later)
      && (Mir_id.Value.Set.mem v.Mir_value.id (live_out bid)
         ||
         match
           Hashtbl.find_opt last_use
             (Mir_id.Block.to_int bid, Mir_id.Value.to_int v.Mir_value.id)
         with
         | Some y -> y >= x
         | None -> false)
    in
    (* transitions at an even position inside a block *)
    let transition_moves x =
      if mutated st Mutation.Split_move then []
      else
        Hashtbl.fold
          (fun _ ps acc ->
            match
              List.find_opt
                (fun p ->
                  Piece.start p = x
                  && Piece.covers p x && live_at p.Piece.value x)
                ps
            with
            | Some q -> (
                match
                  List.find_opt (fun p -> Piece.covers p (Mir_point.pred x)) ps
                with
                | Some p when p != q ->
                    {
                      Mir_parallel_copy.dst = loc_of_piece q;
                      src = loc_of_piece p;
                      value = q.Piece.value;
                    }
                    :: acc
                | _ -> acc)
            | None -> acc)
          by_value []
    in
    let instr p (i : S.Stage.op Mir_instr.t) =
      match i.Mir_instr.op with
      | Mir_sel.Op.Event _ | Mir_sel.Op.Undef _ ->
          transfer (transition_moves p)
          @ [ Mir_phys.Instr.Exec { instr = i; uses = []; defs = [] } ]
      | Mir_sel.Op.Machine op ->
          let operands = T.uses op and cs = T.constraints op in
          let fixed_use k =
            List.find_map
              (function
                | Mir_target.Constraint.Fixed_use { use; view }
                  when Mir_target.Constraint.Use_position.equal use
                         (Mir_target.Constraint.Use_position.of_int k) ->
                    Some view
                | _ -> None)
              cs
          in
          let tied_result k =
            List.find_map
              (function
                | Mir_target.Constraint.Tied { result; use }
                  when Mir_target.Constraint.Use_position.equal use
                         (Mir_target.Constraint.Use_position.of_int k) ->
                    Some result
                | _ -> None)
              cs
          in
          let fixed_result k =
            List.find_map
              (function
                | Mir_target.Constraint.Fixed_result { result; view }
                  when Mir_target.Constraint.Result_position.equal result
                         (Mir_target.Constraint.Result_position.of_int k) ->
                    Some view
                | _ -> None)
              cs
          in
          (* where each result is written: a needed result's piece holds a
             register there *)
          let defs =
            List.mapi
              (fun k (r : Mir_value.t) ->
                if is_flags r then Loc.Reg T.flags_view
                else
                  match fixed_result k with
                  | Some view -> Loc.Reg view
                  | None -> loc r (Mir_point.succ p))
              i.Mir_instr.results
          in
          let uses =
            List.mapi
              (fun k (v : Mir_value.t) ->
                match (fixed_use k, tied_result k) with
                | Some view, _ -> Loc.Reg view
                | None, Some r -> Mir_target.Constraint.nth_result defs r
                | None, None -> loc v p)
              operands
          in
          (* the split transitions here, then fixed and tied operands, all at
             once: every source is read where it was before the instruction,
             so a transition into a trimmed operand's register cannot clobber
             it first *)
          let pre =
            transfer
              (transition_moves p
              @ List.concat
                  (List.mapi
                     (fun k (v : Mir_value.t) ->
                       match (fixed_use k, tied_result k) with
                       | Some view, _ ->
                           [
                             {
                               Mir_parallel_copy.dst = Loc.Reg view;
                               src = loc v (Mir_point.pred p);
                               value = v;
                             };
                           ]
                       | None, Some r ->
                           [
                             {
                               Mir_parallel_copy.dst =
                                 Mir_target.Constraint.nth_result defs r;
                               src = loc v (Mir_point.pred p);
                               value = v;
                             };
                           ]
                       | None, None -> [])
                     operands))
          in
          (* results that are not where their interval holds them *)
          let post =
            transfer
              (List.filter_map
                 (fun ((r : Mir_value.t), d) ->
                   (* a result nothing reads after the instruction stays where
                      it was written *)
                   if
                     is_flags r
                     || not
                          (Hashtbl.mem by_value
                             (Mir_id.Value.to_int r.Mir_value.id))
                   then None
                   else
                     let want = loc r (Mir_point.succ p) in
                     if Loc.equal want d then None
                     else
                       Some { Mir_parallel_copy.dst = want; src = d; value = r })
                 (List.combine i.Mir_instr.results defs))
          in
          pre @ [ Mir_phys.Instr.Exec { instr = i; uses; defs } ] @ post
    in
    let splits = ref [] in
    let fresh_block () =
      let id, next = Mir_id.Block.Next.alloc st.next_block in
      st.next_block <- next;
      id
    in
    (* an edge's moves: every value live into the target, from where the
       source leaves it to where the target expects it *)
    let edge_moves bid (e : Mir_edge.t) =
      let _, bt = span_of bid in
      let tf, _ = span_of e.Mir_edge.target in
      let t = block e.Mir_edge.target in
      let params =
        List.filter_map
          (fun ((pv : Mir_value.t), (a : Mir_value.t)) ->
            if is_flags pv then None
            else
              Some
                {
                  Mir_parallel_copy.dst = loc pv tf;
                  src = loc a (Mir_point.pred bt);
                  value = a;
                })
          (List.combine t.Mir_block.params e.Mir_edge.args)
      in
      let through =
        List.filter_map
          (fun id ->
            match Hashtbl.find_opt by_value (Mir_id.Value.to_int id) with
            | Some (p :: _) when not (is_flags p.Piece.value) ->
                let v = p.Piece.value in
                Some
                  {
                    Mir_parallel_copy.dst = loc v tf;
                    src = loc v (Mir_point.pred bt);
                    value = v;
                  }
            | _ -> None)
          (Mir_id.Value.Set.elements
             (Mir_id.Value.Set.diff
                (live_in e.Mir_edge.target)
                (Mir_id.Value.Set.of_list
                   (List.map
                      (fun (v : Mir_value.t) -> v.Mir_value.id)
                      t.Mir_block.params))))
      in
      transfer (params @ through)
    in
    let entry_params = (block f.Mir_func.entry).Mir_block.params in
    let arg_regs =
      R.args (List.map (fun (v : Mir_value.t) -> v.Mir_value.ty) entry_params)
    in
    let result_regs = R.results f.Mir_func.results in
    let blocks =
      List.map
        (fun (b : block) ->
          let id = b.Mir_block.id in
          let from, to_ = span_of id in
          let prologue =
            if Mir_id.Block.equal id f.Mir_func.entry then
              transfer
                (List.map2
                   (fun (p : Mir_value.t) r ->
                     {
                       Mir_parallel_copy.dst = loc p from;
                       src = Loc.Reg r;
                       value = p;
                     })
                   entry_params arg_regs)
            else []
          in
          let body =
            List.concat
              (List.map
                 (fun (p, i) -> instr p i)
                 (Mir_point.reads from b.Mir_block.body))
          in
          let tail, terminator =
            match b.Mir_block.terminator with
            | Mir_sel.Terminator.Jump e ->
                (edge_moves id e, Mir_phys.Term.Jump e.Mir_edge.target)
            | Mir_sel.Terminator.Branch { test; then_; else_ } ->
                let located =
                  List.map
                    (fun v -> loc v (Mir_point.pred to_))
                    (T.test_uses test)
                in
                let via index (e : Mir_edge.t) =
                  let moves = edge_moves id e in
                  if moves = [] then e.Mir_edge.target
                  else
                    let sid = fresh_block () in
                    splits :=
                      {
                        Mir_phys.Block.id = sid;
                        origin =
                          Mir_phys.Origin.Edge
                            { Mir_phys.Edge_ref.from = id; index };
                        entry = [];
                        body = rematerialize moves;
                        terminator = Mir_phys.Term.Jump e.Mir_edge.target;
                      }
                      :: !splits;
                    sid
                in
                let then_b = via (Mir_phys.Edge_ref.Position.of_int 0) then_
                and else_b = via (Mir_phys.Edge_ref.Position.of_int 1) else_ in
                ( [],
                  Mir_phys.Term.Branch
                    { test; uses = located; then_ = then_b; else_ = else_b } )
            | Mir_sel.Terminator.Return { Mir_return.values; _ } ->
                ( transfer
                    (List.map2
                       (fun (v : Mir_value.t) r ->
                         {
                           Mir_parallel_copy.dst = Loc.Reg r;
                           src = loc v (Mir_point.pred to_);
                           value = v;
                         })
                       values result_regs),
                  Mir_phys.Term.Return
                    { values = List.map (fun r -> Loc.Reg r) result_regs } )
          in
          {
            Mir_phys.Block.id;
            origin = Mir_phys.Origin.Block id;
            entry =
              List.filter_map
                (fun (p : Mir_value.t) ->
                  if is_flags p then None else Some (p, loc p from))
                b.Mir_block.params;
            body = rematerialize (prologue @ body @ tail);
            terminator;
          })
        f.Mir_func.blocks
    in
    {
      Mir_phys.Func.id = f.Mir_func.id;
      name = f.Mir_func.name;
      entry = f.Mir_func.entry;
      params =
        List.combine entry_params (List.map (fun r -> Loc.Reg r) arg_regs);
      results = List.map (fun r -> Loc.Reg r) result_regs;
      slots =
        List.rev_map
          (fun (id, bytes, _) -> { Mir_phys.Slot.id; bytes; align = bytes })
          !slots
        @ cycle_slots (blocks @ !splits);
      frame = None;
      blocks = blocks @ List.rev !splits;
    }

  let allocate ?mutation (sel : S.Verified.t) =
    let s = S.Verified.selected sel in
    let p = s.S.program in
    let st = { mutation; next_block = Mir_program.next_block p } in
    {
      Mir_phys.Program.data_model = p.Mir_program.data_model;
      regions = p.Mir_program.regions;
      views = p.Mir_program.views;
      helpers = p.Mir_program.helpers;
      funcs = List.map (func st) p.Mir_program.funcs;
      main = p.Mir_program.main;
      features = s.S.features;
    }
end
