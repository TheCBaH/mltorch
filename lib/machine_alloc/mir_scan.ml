(* Linear scan proper, one bank at a time, for [Mir_linear_scan]: an
   interval's pieces, the registers fixed constraints block, and the
   free-until and eviction decisions that place or spill each piece. *)

open Machine_ir
module Loc = Mir_phys.Loc

module type POOL = sig
  include Mir_ref_alloc.REGISTERS

  val view :
    Mir_target.Bank.t ->
    bits:Mir_target.Bits.t ->
    Mir_target.Reg_num.t ->
    Mir_target.View.t
  (** register [k] of a bank at a width *)

  val allocatable : Mir_target.Bank.t -> Mir_target.Reg_num.t list
  (** the registers allocation may assign, in preference order *)

  val cycle_in_frame : Mir_target.Bank.t -> bits:Mir_target.Bits.t -> bool
  (** whether a transfer's cycle of values of this shape is broken through a
      frame slot of their size instead of [cycle_scratch], so that register is
      allocatable: a store and a reload where a cycle occurs, no register kept
      out of the pool for one *)
end

(* Fault injection for the evidence suite: one deliberate allocation defect
   each, which the checker or the interpreter must catch. No consumer passes
   one. *)
module Mutation = struct
  type t =
    | Call_interval  (** a call's clobbered views not blocked *)
    | Half_spill  (** a spilled register-wide vector given half its bytes *)
    | Hole  (** an inactive interval's later ranges ignored *)
    | Live_tie
        (** a tied operand's register given to its result while the operand is
            still read after the instruction *)
    | Needed_eviction
        (** an occupant evicted at an instruction that reads or writes it *)
    | Split_move  (** a split inside a block without its transition move *)
end

module Make (T : Mir_sel.TARGET) (R : POOL) = struct
  module S = Mir_sel.Make (T)
  module V = Mir_phys_verify.Make (T)
  module Lv = Mir_liveness.Make (T)

  type func = (S.Stage.op, S.Stage.term) Mir_func.t
  type block = (S.Stage.op, S.Stage.term) Mir_block.t

  let is_flags (v : Mir_value.t) = Mir_type.equal v.Mir_value.ty Mir_type.Flags

  let shape (v : Mir_value.t) =
    match V.shape v.Mir_value.ty with
    | Some s -> s
    | None -> invalid_arg "Mir_linear_scan: a value with no shape"

  module Where = struct
    type t = In of Mir_target.Reg_num.t | Spilled | Unassigned
  end

  (* One allocated piece of a value's interval. *)
  module Piece = struct
    type t = {
      value : Mir_value.t;
      mutable ranges : (Mir_point.t * Mir_point.t) list;
          (** half-open, ascending *)
      mutable uses : Mir_point.t list;  (** ascending *)
      mutable needs : Mir_point.t list;
          (** ascending: where it must be in a register — a read by an
              instruction or a branch, or its own definition *)
      mutable where : Where.t;
    }

    let start p = fst (List.hd p.ranges)
    let stop p = snd (List.hd (List.rev p.ranges))

    let covers p x =
      let open Mir_point.Infix in
      List.exists (fun (a, b) -> a <= x && x < b) p.ranges

    (* The first point at or after [from] both pieces cover. *)
    let intersection p q ~from =
      let open Mir_point.Infix in
      List.fold_left
        (fun acc (a, b) ->
          List.fold_left
            (fun acc (c, d) ->
              let lo = Mir_point.max (Mir_point.max a c) from
              and hi = Mir_point.min b d in
              if lo < hi then
                match acc with Some m when m <= lo -> acc | _ -> Some lo
              else acc)
            acc q.ranges)
        None p.ranges

    let next_use p ~from =
      List.find_opt (fun u -> Mir_point.compare u from >= 0) p.uses

    (* Splits at [s] (a read point): [p] keeps what lies before, the result
       holds the rest, unassigned. *)
    let split p s =
      let open Mir_point.Infix in
      let before, after =
        List.fold_right
          (fun (a, b) (bf, af) ->
            if b <= s then ((a, b) :: bf, af)
            else if a >= s then (bf, (a, b) :: af)
            else ((a, s) :: bf, (s, b) :: af))
          p.ranges ([], [])
      in
      let q =
        {
          value = p.value;
          ranges = after;
          uses = List.filter (fun u -> u >= s) p.uses;
          needs = List.filter (fun u -> u >= s) p.needs;
          where = Where.Unassigned;
        }
      in
      p.ranges <- before;
      p.uses <- List.filter (fun u -> u < s) p.uses;
      p.needs <- List.filter (fun u -> u < s) p.needs;
      q
  end

  (* A register blocked over [lo, hi) by an instruction's constraint. *)
  module Fixed = struct
    type t = {
      view : Mir_target.View.t;
      lo : Mir_point.t;
      hi : Mir_point.t;
      own : Mir_value.t list;
          (** the instruction's results, written after it: never blocked *)
    }
  end

  (* The read point a split for a use at [u] happens at: before the
     instruction reading it, or before the last instruction of a block whose
     terminator reads it (the block's start, if it has none). *)
  let split_for = Mir_point.read_at_or_before

  (* Whether what [p] holds from [at] on must be in a register at once: a
     need no split at or after [at] can come before. *)
  let must (p : Piece.t) ~at =
    let open Mir_point.Infix in
    List.exists (fun r -> r >= at && split_for r <= at) p.Piece.needs

  type st = {
    mutation : Mutation.t option;
    mutable next_block : Mir_id.Block.Next.t;
  }

  let mutated st m = st.mutation = Some m

  (* --- linear scan, one bank at a time ----------------------------------- *)

  let scan st ~bank ~fixed ~weight ~starts ~split_cost ~loops ~uses_of ~prefer
      (pieces : Piece.t list) =
    let bank_pool = R.allocatable bank in
    let view_of (p : Piece.t) k =
      R.view bank ~bits:(snd (shape p.Piece.value)) k
    in
    (* the registers [p] may take: any of the bank's, or, for a value wider
       than a unit (a register group of [c] units), a base that is a
       multiple of [c] whose [c] registers are all allocatable *)
    let candidates (p : Piece.t) =
      match
        Mir_target.Span.of_width ~unit:(T.unit_bits bank)
          (snd (shape p.Piece.value))
      with
      | Mir_target.Span.One -> bank_pool
      | span ->
          List.filter
            (fun k ->
              Mir_target.Span.aligned span k
              && List.for_all
                   (fun m -> List.mem m bank_pool)
                   (Mir_target.Span.members span k))
            bank_pool
    in
    (* how soon [p] is read from [pos], per loop weight: its next use, or —
       when it has none ahead but lives across the back edge of the innermost
       loop holding [pos] — its first use in that loop, on the next trip *)
    let urgency (p : Piece.t) ~pos =
      let open Mir_point.Infix in
      match Piece.next_use p ~from:pos with
      | Some u -> Mir_point.distance ~from:pos ~to_:u /. weight u
      | None -> (
          match List.find_opt (fun (a, b) -> a <= pos && pos < b) loops with
          | Some (a, b) when Piece.covers p (Mir_point.pred b) -> (
              match
                List.find_opt
                  (fun u -> u >= a && u < pos)
                  (uses_of p.Piece.value)
              with
              | Some u ->
                  (Mir_point.distance ~from:pos ~to_:b
                  +. Mir_point.distance ~from:a ~to_:u)
                  /. weight u
              | None -> infinity)
          | _ -> infinity)
    in
    let by_start a b = Mir_point.compare (Piece.start a) (Piece.start b) in
    let all = ref [] in
    let unhandled = ref (List.sort by_start pieces) in
    let push p =
      if p.Piece.ranges <> [] then
        unhandled := List.merge by_start [ p ] !unhandled
    in
    let active = ref [] and inactive = ref [] in
    let reg_of (p : Piece.t) =
      match p.Piece.where with Where.In k -> Some k | _ -> None
    in
    (* the first position a fixed interval on [k] blocks [cur], bit for bit *)
    let fixed_block cur k =
      List.fold_left
        (fun acc (f : Fixed.t) ->
          if
            Mir_target.View.overlap f.Fixed.view (view_of cur k)
            && (not (List.exists (Mir_value.equal cur.Piece.value) f.Fixed.own))
            && not
                 (mutated st Mutation.Call_interval
                 && f.Fixed.own <> []
                 && Mir_point.is_write f.Fixed.lo)
          then
            match
              Piece.intersection cur
                { cur with Piece.ranges = [ (f.Fixed.lo, f.Fixed.hi) ] }
                ~from:(Piece.start cur)
            with
            | Some x -> (
                match acc with Some m when m <= x -> acc | _ -> Some x)
            | None -> acc
          else acc)
        None fixed
    in
    (* a spilled stretch from [p]'s start, then a fresh attempt before its next
       use after [after] *)
    let spill_from (p : Piece.t) ~after =
      p.Piece.where <- Where.Spilled;
      all := p :: !all;
      match
        List.find_opt
          (fun u -> split_for u > after && split_for u > Piece.start p)
          p.Piece.uses
      with
      | Some u ->
          let q = Piece.split p (split_for u) in
          push q
      | None -> ()
    in
    let rec loop () =
      match !unhandled with
      | [] -> ()
      | cur :: rest ->
          unhandled := rest;
          let pos = Piece.start cur in
          (* expire and reclassify *)
          let still, ended =
            List.partition (fun p -> Piece.stop p > pos) !active
          in
          ignore ended;
          let act, inact = List.partition (fun p -> Piece.covers p pos) still in
          let still_i = List.filter (fun p -> Piece.stop p > pos) !inactive in
          let act2, inact2 =
            List.partition (fun p -> Piece.covers p pos) still_i
          in
          active := act @ act2;
          inactive := inact @ inact2;
          let pool = candidates cur in
          (* whether [p]'s register meets [cur]'s at [k]: by overlap, so a
             group and its members interfere *)
          let occupies (p : Piece.t) k =
            match reg_of p with
            | Some j -> Mir_target.View.overlap (view_of p j) (view_of cur k)
            | None -> false
          in
          let free_until k =
            if List.exists (fun p -> occupies p k) !active then pos
            else
              let i =
                if mutated st Mutation.Hole then None
                else
                  List.fold_left
                    (fun acc p ->
                      if occupies p k then
                        match Piece.intersection cur p ~from:pos with
                        | Some x -> (
                            match acc with
                            | Some m when m <= x -> acc
                            | _ -> Some x)
                        | None -> acc
                      else acc)
                    None !inactive
              in
              let f = fixed_block cur k in
              match (i, f) with
              | Some a, Some b -> Mir_point.min a b
              | Some a, None | None, Some a -> a
              | None, None -> Mir_point.never
          in
          (* the value's own last register, else that of the value it is
             tied to, whose piece ends where this one starts *)
          let own =
            List.find_map
              (fun (p : Piece.t) ->
                if Mir_value.equal p.Piece.value cur.Piece.value then reg_of p
                else None)
              !all
          in
          let tied =
            Option.bind (prefer cur.Piece.value) (fun v ->
                List.find_map
                  (fun (p : Piece.t) ->
                    if Mir_value.equal p.Piece.value v && Piece.stop p = pos
                    then reg_of p
                    else None)
                  !all)
          in
          let hint = match own with Some _ -> own | None -> tied in
          let best =
            match tied with
            | Some k
              when own = None && List.mem k pool
                   && free_until k >= Piece.stop cur ->
                Some (k, free_until k)
            | _ ->
                List.fold_left
                  (fun acc k ->
                    let f = free_until k in
                    match acc with
                    | Some (_, g) when g > f -> acc
                    | Some (bk, g) when g = f && Some bk = hint -> acc
                    | Some (_, g) when g = f && Some k <> hint -> acc
                    | _ -> Some (k, f))
                  None pool
          in
          let assign k =
            cur.Piece.where <- Where.In k;
            all := cur :: !all;
            active := cur :: !active
          in
          (match best with
          | Some (k, f) when f >= Piece.stop cur -> assign k
          | Some (k, f) when split_for f > pos && f > pos ->
              (* free for a while: split before it is taken *)
              let s = split_for f in
              let q = Piece.split cur s in
              assign k;
              push q
          | _ -> (
              (* blocked: evict the farthest next use, or spill [cur] *)
              let score k =
                let uses =
                  List.filter_map
                    (fun p ->
                      if
                        occupies p k
                        && (Piece.covers p pos
                           || Option.is_some
                                (Piece.intersection cur p ~from:pos))
                      then Some (urgency p ~pos)
                      else None)
                    (!active @ !inactive)
                in
                let needed =
                  List.exists
                    (fun p ->
                      occupies p k && Piece.covers p pos
                      && must p ~at:(split_for pos))
                    !active
                in
                match fixed_block cur k with
                | Some x when x <= Mir_point.succ pos -> None
                | _ when needed && not (mutated st Mutation.Needed_eviction) ->
                    None
                | _ -> Some (List.fold_left min infinity uses)
              in
              let candidate =
                List.fold_left
                  (fun acc k ->
                    match (score k, acc) with
                    | None, _ -> acc
                    | Some s, Some (_, t) when t >= s -> acc
                    | Some s, _ -> Some (k, s))
                  None pool
              in
              let own = urgency cur ~pos in
              let need = must cur ~at:pos in
              match candidate with
              | Some (k, s) when s >= own || need ->
                  (* evict every occupant of [k] that meets [cur] *)
                  (* an occupant leaves its register where its moves run
                     least often: right after it was last read or needed, at
                     a block start since, or here — the latest of the
                     cheapest *)
                  let split_of (p : Piece.t) =
                    let here = split_for pos in
                    let last =
                      List.fold_left
                        (fun m u -> if u < pos then Mir_point.max m u else m)
                        (Mir_point.pred (Piece.start p))
                        (p.Piece.uses @ p.Piece.needs)
                    in
                    let after = Mir_point.after_instruction last in
                    List.fold_left
                      (fun (best, cost) b ->
                        if b > last && b < here then
                          let c = split_cost b in
                          if c < cost then (b, c) else (best, cost)
                        else (best, cost))
                      (here, split_cost here)
                      (List.rev starts
                      @ if after > Piece.start p then [ after ] else [])
                    |> fst
                  in
                  let evict (p : Piece.t) =
                    if Piece.covers p pos then (
                      active := List.filter (fun q -> q != p) !active;
                      let s_e = split_of p in
                      if s_e > Piece.start p then
                        let r = Piece.split p s_e in
                        spill_from r ~after:pos
                      else (
                        all := List.filter (fun q -> q != p) !all;
                        spill_from p ~after:pos))
                    else
                      match Piece.intersection cur p ~from:pos with
                      | Some _ ->
                          inactive := List.filter (fun q -> q != p) !inactive;
                          (* split where it is live again: a block start *)
                          let y =
                            List.fold_left
                              (fun acc (a, _) ->
                                if a > pos && acc = None then Some a else acc)
                              None p.Piece.ranges
                          in
                          Option.iter
                            (fun y ->
                              let r = Piece.split p (split_for y) in
                              push r)
                            y
                      | None -> ()
                  in
                  List.iter
                    (fun p -> if occupies p k then evict p)
                    (!active @ !inactive);
                  (* still blocked later by a fixed interval: split before it;
                     taken only for a need: split after it *)
                  let blocked =
                    match fixed_block cur k with
                    | Some x when split_for x > pos -> [ split_for x ]
                    | _ -> []
                  and needed =
                    if s < own then [ Mir_point.after_instruction pos ] else []
                  in
                  (match blocked @ needed with
                  | [] -> ()
                  | cuts ->
                      let q =
                        Piece.split cur
                          (List.fold_left Mir_point.min Mir_point.never cuts)
                      in
                      push q);
                  assign k
              | _ -> spill_from cur ~after:pos));
          loop ()
    in
    loop ();
    !all
end
