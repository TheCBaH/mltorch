module Stage = struct
  type t = {
    source : Ssa_id.Buffer.t;
    target : Ssa_id.Buffer.t;
    bytes : int64;
    reads : float;
  }

  let pp ppf t =
    Fmt.pf ppf "%a -> %a (%Ld bytes, %.0f reads)" Ssa_id.Buffer.pp t.source
      Ssa_id.Buffer.pp t.target t.bytes t.reads
end

module BMap = Ssa_id.Buffer.Map
module BSet = Ssa_id.Buffer.Set

let rec fold_instrs f acc (r : Ssa_region.t) =
  List.fold_left
    (fun acc s ->
      match s with
      | Ssa_stmt.Instr i -> f acc i
      | Ssa_stmt.For { body; _ } | Ssa_stmt.Ordered_sum { body; _ } ->
          fold_instrs f acc body
      | Ssa_stmt.If { then_; else_; _ } ->
          fold_instrs f (fold_instrs f acc then_) else_)
    acc r.Ssa_region.body

(* A loop's trips: exact for constant bounds, else the most the bounds' ranges
   allow (a padded window's clamped bounds give the window), else one. *)
let trips ranges ~step lo hi =
  match Ssa_range.trips ranges ~lo ~hi ~step with
  | Ssa_range.Exactly n -> Int64.to_float n
  | Ssa_range.Zero -> 0.
  | Ssa_range.At_least_one | Ssa_range.Unknown -> (
      match (Ssa_range.range ranges lo, Ssa_range.range ranges hi) with
      | Ssa_range.Range l, Ssa_range.Range h
        when Int64.compare l.lo Ssa_const.index_min >= 0
             && Int64.compare h.hi Ssa_const.index_max <= 0
             && Int64.compare step 0L > 0 ->
          Float.max 1.
            (Float.ceil
               (Int64.to_float (Int64.sub h.hi l.lo) /. Int64.to_float step))
      | _ -> 1.)

(* The reads of each buffer by plain loads, weighted by trip counts. *)
let reads ranges entry =
  let add buffer n acc =
    BMap.update buffer (fun c -> Some (Option.value c ~default:0. +. n)) acc
  in
  let rec region w acc (r : Ssa_region.t) =
    List.fold_left
      (fun acc s ->
        match s with
        | Ssa_stmt.Instr i -> (
            match i.Ssa_instr.op with
            | Ssa_op.Load { buffer; _ } | Ssa_op.Load_in_bounds { buffer; _ } ->
                add buffer w acc
            | Ssa_op.Vec_load { buffer; lanes; _ } ->
                add buffer (w *. float_of_int (Ssa_type.Lanes.to_int lanes)) acc
            | _ -> acc)
        | Ssa_stmt.For { lo; hi; step; body; _ } ->
            region (w *. trips ranges ~step lo hi) acc body
        | Ssa_stmt.Ordered_sum { lo; hi; body; _ } ->
            region (w *. trips ranges ~step:1L lo hi) acc body
        | Ssa_stmt.If { then_; else_; _ } ->
            region (w *. 0.5) (region (w *. 0.5) acc then_) else_)
      acc r.Ssa_region.body
  in
  region 1. BMap.empty entry

(* Buffers some operation writes, or names other than to load or check. *)
let pinned entry =
  fold_instrs
    (fun acc (i : Ssa_instr.t) ->
      let e = Ssa_effects.of_op i.Ssa_instr.op in
      let acc = BSet.union acc e.Ssa_effects.writes in
      match i.Ssa_instr.op with
      | Ssa_op.Load _ | Ssa_op.Load_in_bounds _ | Ssa_op.Vec_load _
      | Ssa_op.Check_access _ ->
          acc
      | _ -> BSet.union acc e.Ssa_effects.reads)
    BSet.empty entry

let bytes (b : Ssa_buffer.t) =
  Option.map (Int64.mul 4L) (Ssa_buffer.elements b.Ssa_buffer.extents)

let candidates ~budget ~reuse (p : Ssa_program.t) =
  let counted = reads (Ssa_range.analyze p) p.Ssa_program.entry in
  let pinned = pinned p.Ssa_program.entry in
  let eligible =
    List.filter_map
      (fun (b : Ssa_buffer.t) ->
        let id = b.Ssa_buffer.id in
        match (b.Ssa_buffer.role, b.Ssa_buffer.format, bytes b) with
        | Ssa_buffer.Input, Ssa_format.F32, Some n
          when Int64.compare n 0L > 0 && not (BSet.mem id pinned) ->
            let r = Option.value (BMap.find_opt id counted) ~default:0. in
            let per = r /. Int64.to_float (Int64.div n 4L) in
            if per >= reuse then Some (b, n, r, per) else None
        | _ -> None)
      p.Ssa_program.buffers
  in
  let by_reuse =
    List.stable_sort
      (fun (_, _, _, a) (_, _, _, b) -> Float.compare b a)
      eligible
  in
  let _, taken =
    List.fold_left
      (fun (left, taken) ((_, n, _, _) as c) ->
        if Int64.compare n left <= 0 then (Int64.sub left n, c :: taken)
        else (left, taken))
      (budget, []) by_reuse
  in
  List.rev_map (fun (b, n, r, _) -> (b, n, r)) taken

let rec redirect_region targets (r : Ssa_region.t) =
  {
    r with
    Ssa_region.body = List.map (redirect_stmt targets) r.Ssa_region.body;
  }

and redirect_stmt targets (s : Ssa_region.t Ssa_stmt.t) =
  let swap b = Option.value (BMap.find_opt b targets) ~default:b in
  match s with
  | Ssa_stmt.Instr i ->
      let op =
        match i.Ssa_instr.op with
        | Ssa_op.Load x -> Ssa_op.Load { x with buffer = swap x.buffer }
        | Ssa_op.Load_in_bounds x ->
            Ssa_op.Load_in_bounds { x with buffer = swap x.buffer }
        | Ssa_op.Vec_load x -> Ssa_op.Vec_load { x with buffer = swap x.buffer }
        | Ssa_op.Check_access x ->
            Ssa_op.Check_access { x with buffer = swap x.buffer }
        | op -> op
      in
      Ssa_stmt.Instr { i with Ssa_instr.op }
  | Ssa_stmt.For x ->
      Ssa_stmt.For { x with body = redirect_region targets x.body }
  | Ssa_stmt.Ordered_sum x ->
      Ssa_stmt.Ordered_sum { x with body = redirect_region targets x.body }
  | Ssa_stmt.If x ->
      Ssa_stmt.If
        {
          x with
          then_ = redirect_region targets x.then_;
          else_ = redirect_region targets x.else_;
        }

(* Id supply threaded through the copies' construction. *)
type ids = { value : Ssa_id.Value.Next.t; region : Ssa_id.Region.Next.t }

let mint ids ty =
  let id, value = Ssa_id.Value.Next.alloc ids.value in
  ({ Ssa_value.id; ty }, { ids with value })

let instr ~results ?token op =
  Ssa_stmt.Instr { Ssa_instr.results; op; token; origin = Ssa_origin.Unknown }

(* [for i in [0, n): target[i] <- source[i]], consuming [effect] and
   yielding [out]. *)
let copy ids ~effect ~out (s : Stage.t) =
  let index = Ssa_type.Scalar Ssa_type.Index in
  let f32 = Ssa_type.Scalar Ssa_type.F32 in
  let lo, ids = mint ids index in
  let hi, ids = mint ids index in
  let iv, ids = mint ids index in
  let e_in, ids = mint ids Ssa_type.Effect in
  let v, ids = mint ids f32 in
  let e_mid, ids = mint ids Ssa_type.Effect in
  let e_end, ids = mint ids Ssa_type.Effect in
  let region_id, next_region = Ssa_id.Region.Next.alloc ids.region in
  let body =
    {
      Ssa_region.id = region_id;
      params = [ iv; e_in ];
      body =
        [
          instr ~results:[ v; e_mid ] ~token:e_in
            (Ssa_op.Load_in_bounds
               {
                 buffer = s.Stage.source;
                 at = Ssa_access.Flat iv;
                 decode = Ssa_op.Decode.F32_exact;
               });
          instr ~results:[ e_end ] ~token:e_mid
            (Ssa_op.Store
               {
                 buffer = s.Stage.target;
                 at = Ssa_access.Flat iv;
                 encode = Ssa_op.Encode.F32_exact;
                 value = v;
               });
        ];
      yields = [ e_end ];
    }
  in
  ( [
      instr ~results:[ lo ] (Ssa_op.Const (Ssa_const.Index 0L));
      instr ~results:[ hi ]
        (Ssa_op.Const (Ssa_const.Index (Int64.div s.Stage.bytes 4L)));
      Ssa_stmt.For
        { lo; hi; step = 1L; inits = [ effect ]; results = [ out ]; body };
    ],
    { ids with region = next_region } )

let program ~budget ~reuse ~policy (p : Ssa_program.t) =
  let chosen =
    match policy with
    | Ssa_effects.Conservative -> []
    | Ssa_effects.Distinct_buffers -> candidates ~budget ~reuse p
  in
  let entry = p.Ssa_program.entry in
  match (chosen, List.rev entry.Ssa_region.params) with
  | [], _ | _, [] -> (p, [])
  | _, effect :: rest_rev -> (
      match effect.Ssa_value.ty with
      | Ssa_type.Effect ->
          let first =
            List.fold_left
              (fun m (b : Ssa_buffer.t) ->
                max m (Ssa_id.Buffer.to_int b.Ssa_buffer.id))
              0 p.Ssa_program.buffers
            + 1
          in
          let stages =
            List.mapi
              (fun k ((b : Ssa_buffer.t), bytes, reads) ->
                {
                  Stage.source = b.Ssa_buffer.id;
                  target = Ssa_id.Buffer.of_int (first + k);
                  bytes;
                  reads;
                })
              chosen
          in
          let targets =
            List.fold_left
              (fun m (s : Stage.t) -> BMap.add s.Stage.source s.Stage.target m)
              BMap.empty stages
          in
          let ids =
            {
              value = p.Ssa_program.next_value;
              region = p.Ssa_program.next_region;
            }
          in
          (* the entry's effect now comes out of the last copy; the copies
             chain from a fresh one *)
          let fresh, ids = mint ids Ssa_type.Effect in
          let rec chain ids effect = function
            | [] -> ([], ids)
            | [ s ] -> copy ids ~effect ~out:effect_of_entry s
            | s :: rest ->
                let out, ids = mint ids Ssa_type.Effect in
                let stmts, ids = copy ids ~effect ~out s in
                let more, ids = chain ids out rest in
                (stmts @ more, ids)
          and effect_of_entry = effect in
          let copies, ids = chain ids fresh stages in
          let scratch =
            List.map
              (fun (s : Stage.t) ->
                let b =
                  List.find
                    (fun (b : Ssa_buffer.t) ->
                      Ssa_id.Buffer.equal b.Ssa_buffer.id s.Stage.source)
                    p.Ssa_program.buffers
                in
                {
                  b with
                  Ssa_buffer.id = s.Stage.target;
                  role = Ssa_buffer.Scratch;
                })
              stages
          in
          let redirected = redirect_region targets entry in
          ( {
              p with
              Ssa_program.revision = Ssa_id.Revision.succ p.Ssa_program.revision;
              buffers = p.Ssa_program.buffers @ scratch;
              entry =
                {
                  redirected with
                  Ssa_region.params = List.rev (fresh :: rest_rev);
                  body = copies @ redirected.Ssa_region.body;
                };
              next_value = ids.value;
              next_region = ids.region;
            },
            stages )
      | _ -> (p, []))
