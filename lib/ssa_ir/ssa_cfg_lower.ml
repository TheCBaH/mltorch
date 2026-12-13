type error = Step_leaves_domain

let pp_error fmt = function
  | Step_leaves_domain ->
      Fmt.string fmt
        "a loop's last increment may leave the index domain, so it has no \
         in-domain form"

module Accumulate = struct
  type t = Add | Fuse_products
end

type builder = {
  mutable next_value : Ssa_id.Value.Next.t;
  mutable next_block : Ssa_id.Block.Next.t;
  mutable finished : Ssa_cfg_block.t list;
  (* the block under construction: its id, parameters and operations in
     reverse *)
  mutable id : Ssa_id.Block.t;
  mutable params : Ssa_value.t list;
  mutable body : Ssa_instr.t list;
  (* the origin of the statement being lowered: what the loop control it makes
     is attributed to *)
  mutable origin : Ssa_origin.t;
  ranges : Ssa_range.t;
  accumulate : Accumulate.t;
  esc : error Err.Escape.t;
}

let fresh_value b ty =
  let id, next = Ssa_id.Value.Next.alloc b.next_value in
  b.next_value <- next;
  { Ssa_value.id; ty }

let fresh_block b =
  let id, next = Ssa_id.Block.Next.alloc b.next_block in
  b.next_block <- next;
  id

let emit b i = b.body <- i :: b.body

let pure b ty op =
  let v = fresh_value b ty in
  emit b { Ssa_instr.results = [ v ]; op; token = None; origin = b.origin };
  v

(* Ends the block under construction and starts the next. *)
let finish b terminator ~next ~params =
  b.finished <-
    {
      Ssa_cfg_block.id = b.id;
      params = b.params;
      body = List.rev b.body;
      terminator;
    }
    :: b.finished;
  b.id <- next;
  b.params <- params;
  b.body <- []

let edge target args = { Ssa_cfg_edge.target; args }
let index = Ssa_type.Scalar Ssa_type.Index

(* [iv + step] on the back edge is the one operation the lowering adds that
   carries a proof, so it is the one whose proof is checked here: the largest
   induction value plus the step stays in the domain. *)
let next_index b ~(iv : Ssa_value.t) ~step =
  (match Ssa_range.range b.ranges iv with
  | Ssa_range.Empty -> ()
  | Ssa_range.Range r ->
      if Int64.compare (Int64.add r.hi step) Ssa_const.index_max > 0 then
        Err.Escape.throw b.esc ~pos:__POS__ ~pp_error Step_leaves_domain);
  let s = pure b index (Ssa_op.Const (Ssa_const.Index step)) in
  pure b index (Ssa_op.Index_add_in_domain (iv, s))

let lt b iv hi =
  pure b (Ssa_type.Scalar Ssa_type.Pred)
    (Ssa_op.Index_compare (Ssa_op.Compare.Lt, iv, hi))

(* Whether the bounds prove at least one trip: such a loop is laid out with
   its test at the bottom (entry jumps into the body, whose last block
   branches back or out), one taken branch an iteration instead of two; a loop
   that may run no trip keeps its test in a header. On Coral's RTL core the
   second branch alone kept the vector unit from overlapping iterations. *)
let runs b ~lo ~hi =
  match (Ssa_range.range b.ranges lo, Ssa_range.range b.ranges hi) with
  | Ssa_range.Range l, Ssa_range.Range h -> Int64.compare l.hi h.lo < 0
  | (Ssa_range.Empty | Ssa_range.Range _), _ -> false

let rec stmts b (ss : Ssa_region.t Ssa_stmt.t list) = List.iter (stmt b) ss

and stmt b (s : Ssa_region.t Ssa_stmt.t) =
  match s with
  | Ssa_stmt.Instr i -> emit b i
  | Ssa_stmt.For _ | Ssa_stmt.If _ | Ssa_stmt.Ordered_sum _ ->
      let saved = b.origin in
      (match Ssa_rewrite.origin_of s with
      | Ssa_origin.Unknown -> ()
      | o -> b.origin <- o);
      structured b s;
      b.origin <- saved

and structured b : Ssa_region.t Ssa_stmt.t -> unit = function
  | Ssa_stmt.Instr i -> emit b i
  | Ssa_stmt.For { lo; hi; step; inits; results; body } ->
      let iv, carried =
        match body.Ssa_region.params with
        | iv :: carried -> (iv, carried)
        | [] -> invalid_arg "Ssa_cfg_lower: a loop without an induction value"
      in
      if runs b ~lo ~hi then (
        let body_id = fresh_block b and exit = fresh_block b in
        finish b
          (Ssa_cfg_terminator.Jump (edge body_id (lo :: inits)))
          ~next:body_id ~params:(iv :: carried);
        stmts b body.Ssa_region.body;
        let next = next_index b ~iv ~step in
        let cond = lt b next hi in
        let yields = body.Ssa_region.yields in
        finish b
          (Ssa_cfg_terminator.Branch
             {
               cond;
               then_ = edge body_id (next :: yields);
               else_ = edge exit yields;
             })
          ~next:exit ~params:results)
      else
        let header = fresh_block b
        and body_id = fresh_block b
        and exit = fresh_block b in
        finish b
          (Ssa_cfg_terminator.Jump (edge header (lo :: inits)))
          ~next:header ~params:(iv :: carried);
        let cond = lt b iv hi in
        finish b
          (Ssa_cfg_terminator.Branch
             { cond; then_ = edge body_id []; else_ = edge exit carried })
          ~next:body_id ~params:[];
        stmts b body.Ssa_region.body;
        let next = next_index b ~iv ~step in
        finish b
          (Ssa_cfg_terminator.Jump
             (edge header (next :: body.Ssa_region.yields)))
          ~next:exit ~params:results
  | Ssa_stmt.If { cond; results; then_; else_ } ->
      let then_id = fresh_block b
      and else_id = fresh_block b
      and join = fresh_block b in
      finish b
        (Ssa_cfg_terminator.Branch
           { cond; then_ = edge then_id []; else_ = edge else_id [] })
        ~next:then_id ~params:[];
      stmts b then_.Ssa_region.body;
      finish b
        (Ssa_cfg_terminator.Jump (edge join then_.Ssa_region.yields))
        ~next:else_id ~params:[];
      stmts b else_.Ssa_region.body;
      finish b
        (Ssa_cfg_terminator.Jump (edge join else_.Ssa_region.yields))
        ~next:join ~params:results
  | Ssa_stmt.Ordered_sum { lo; hi; seed; token; results; body } ->
      let iv, body_effect =
        match body.Ssa_region.params with
        | [ iv; e ] -> (iv, e)
        | _ -> invalid_arg "Ssa_cfg_lower: an ordered sum's parameters"
      in
      let acc = fresh_value b seed.Ssa_value.ty in
      let rotated = runs b ~lo ~hi in
      let back, exit =
        if rotated then (
          let body_id = fresh_block b and exit = fresh_block b in
          finish b
            (Ssa_cfg_terminator.Jump (edge body_id [ lo; seed; token ]))
            ~next:body_id ~params:[ iv; acc; body_effect ];
          (body_id, exit))
        else
          let enter = fresh_value b Ssa_type.Effect in
          let header = fresh_block b and body_id = fresh_block b in
          let exit = fresh_block b in
          finish b
            (Ssa_cfg_terminator.Jump (edge header [ lo; seed; token ]))
            ~next:header ~params:[ iv; acc; enter ];
          let cond = lt b iv hi in
          finish b
            (Ssa_cfg_terminator.Branch
               {
                 cond;
                 then_ = edge body_id [ enter ];
                 else_ = edge exit [ acc; enter ];
               })
            ~next:body_id ~params:[ body_effect ];
          (header, exit)
      in
      stmts b body.Ssa_region.body;
      let term, effect_out =
        match body.Ssa_region.yields with
        | [ term; e ] -> (term, e)
        | _ -> invalid_arg "Ssa_cfg_lower: an ordered sum's yields"
      in
      (* the same left fold the structured form defines: a binary32 add rounds
         once, a vector adds lane by lane; under [Fuse_products] a term the body
         makes as one product is fused into the accumulator instead *)
      let product =
        List.find_map
          (function
            | Ssa_stmt.Instr { Ssa_instr.results = [ r ]; op; _ }
              when Ssa_id.Value.equal r.Ssa_value.id term.Ssa_value.id -> (
                match op with
                | Ssa_op.Float_binary (Expr.Value.Mul, x, y)
                | Ssa_op.Lanewise (Ssa_op.Float_binary (Expr.Value.Mul, x, y))
                  ->
                    Some (x, y)
                | _ -> None)
            | _ -> None)
          body.Ssa_region.body
      in
      let add =
        match (b.accumulate, product) with
        | Accumulate.Fuse_products, Some (x, y) -> Ssa_op.Float_fma (x, y, acc)
        | (Accumulate.Add | Accumulate.Fuse_products), _ ->
            Ssa_op.Float_binary (Expr.Value.Add, acc, term)
      in
      let sum =
        match seed.Ssa_value.ty with
        | Ssa_type.Vec _ | Ssa_type.Mask _ ->
            pure b seed.Ssa_value.ty (Ssa_op.Lanewise add)
        | Ssa_type.Effect | Ssa_type.Local | Ssa_type.Scalar _ ->
            pure b seed.Ssa_value.ty add
      in
      let next = next_index b ~iv ~step:1L in
      if rotated then
        let cond = lt b next hi in
        finish b
          (Ssa_cfg_terminator.Branch
             {
               cond;
               then_ = edge back [ next; sum; effect_out ];
               else_ = edge exit [ sum; effect_out ];
             })
          ~next:exit ~params:results
      else
        finish b
          (Ssa_cfg_terminator.Jump (edge back [ next; sum; effect_out ]))
          ~next:exit ~params:results

let program ?(accumulate = Accumulate.Add) (p : Ssa_program.t) =
  let entry = p.Ssa_program.entry in
  let first = Ssa_id.Block.Next.first in
  let id, next_block = Ssa_id.Block.Next.alloc first in
  Err.Escape.with_escape @@ fun esc ->
  let b =
    {
      next_value = p.Ssa_program.next_value;
      next_block;
      finished = [];
      id;
      params = entry.Ssa_region.params;
      body = [];
      origin = Ssa_origin.Unknown;
      ranges = Ssa_range.analyze p;
      accumulate;
      esc;
    }
  in
  stmts b entry.Ssa_region.body;
  (match entry.Ssa_region.yields with
  | [ e ] -> finish b (Ssa_cfg_terminator.Return e) ~next:id ~params:[]
  | _ -> invalid_arg "Ssa_cfg_lower: the entry yields the effect alone");
  {
    Ssa_cfg.buffers = p.Ssa_program.buffers;
    entry = id;
    blocks = List.rev b.finished;
    scan_limits = p.Ssa_program.scan_limits;
    next_value = b.next_value;
  }
