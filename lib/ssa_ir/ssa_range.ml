(* Integer ranges of the values a program computes, and the claims they back.

   A range is a fact about every execution that reaches the value's definition:
   [Empty] says none does (the definition is unreachable), and a missing fact is
   the whole domain, never an assumption. Sums and products are formed in [int64]
   from operands that are in the 32-bit index domain, so they cannot wrap, and a
   checked operation's own range is its wide range clipped to the domain, because
   an execution that left it failed before producing the value.

   The analysis is derived from the program and never stored on it. A pass asks
   for it, and {!Ssa_verify} asks for it again to check a claim the program makes
   (an operation marked proven): a claim is accepted only where this analysis
   re-derives it. *)

type range = Empty | Range of { lo : int64; hi : int64 }

let domain = Range { lo = Ssa_const.index_min; hi = Ssa_const.index_max }
let top = Range { lo = Int64.min_int; hi = Int64.max_int }
let point n = Range { lo = n; hi = n }

let join a b =
  match (a, b) with
  | Empty, x | x, Empty -> x
  | Range a, Range b ->
      Range { lo = Stdlib.min a.lo b.lo; hi = Stdlib.max a.hi b.hi }

let meet a b =
  match (a, b) with
  | Empty, _ | _, Empty -> Empty
  | Range a, Range b ->
      let lo = Stdlib.max a.lo b.lo and hi = Stdlib.min a.hi b.hi in
      if Int64.compare lo hi > 0 then Empty else Range { lo; hi }

let subset r ~lo ~hi =
  match r with
  | Empty -> true
  | Range r -> Int64.compare r.lo lo >= 0 && Int64.compare r.hi hi <= 0

let within_domain r = subset r ~lo:Ssa_const.index_min ~hi:Ssa_const.index_max

(* Monotone nondecreasing maps act on the endpoints. *)
let map_monotone f = function
  | Empty -> Empty
  | Range r -> Range { lo = f r.lo; hi = f r.hi }

let add a b =
  match (a, b) with
  | Empty, _ | _, Empty -> Empty
  | Range a, Range b ->
      Range { lo = Int64.add a.lo b.lo; hi = Int64.add a.hi b.hi }

(* A scale by a literal swaps the endpoints when the literal is negative. *)
let scale k = function
  | Empty -> Empty
  | Range r ->
      let a = Int64.mul k r.lo and b = Int64.mul k r.hi in
      Range { lo = Stdlib.min a b; hi = Stdlib.max a b }

let floor_div n d =
  let q = Int64.div n d and r = Int64.rem n d in
  if Int64.compare r 0L < 0 then Int64.pred q else q

let ceil_div n d = Int64.neg (floor_div (Int64.neg n) d)

(* ---- relational bounds: linear forms and loop facts ---------------------------

   A window loop is [for k in [max (0, a), min (K, b))] and an access inside it
   is at [base + k]. Its bounds check follows from the loop's bounds only
   relationally ([k >= -base] makes [base + k >= 0]), which an interval over
   [k] and [base] separately cannot see. So an induction value keeps the facts
   its bounds give, [d * k >= a] and [d * k <= a], and a bound on a coordinate's
   linear form is proved by replacing [c * k] with the matching fact's side and
   checking what is left by interval. The loop's own bounds are the proof: the
   program claims nothing. Values are immutable, so a fact may mention any value
   in scope at the loop. *)

module Lin = struct
  type t = { terms : (Ssa_value.t * int64) list; const : int64 }

  (* Coefficients and constants stay small enough that a product with an index
     range, and a sum of a few of them, cannot wrap [int64]. *)
  let max_coef = 0x10_0000L
  let max_const = 0x100_0000_0000L

  let within bound n =
    Int64.compare n (Int64.neg bound) >= 0 && Int64.compare n bound <= 0

  let const c = { terms = []; const = c }

  let rec merge a b =
    match (a, b) with
    | [], l | l, [] -> Some l
    | ((va, ca) :: ra as la), ((vb, cb) :: rb as lb) ->
        let c = Ssa_id.Value.compare va.Ssa_value.id vb.Ssa_value.id in
        if c < 0 then Option.map (fun r -> (va, ca) :: r) (merge ra lb)
        else if c > 0 then Option.map (fun r -> (vb, cb) :: r) (merge la rb)
        else
          let sum = Int64.add ca cb in
          if not (within max_coef sum) then None
          else
            Option.map
              (fun r -> if Int64.equal sum 0L then r else (va, sum) :: r)
              (merge ra rb)

  let add a b =
    match merge a.terms b.terms with
    | None -> None
    | Some terms ->
        let c = Int64.add a.const b.const in
        if within max_const c then Some { terms; const = c } else None

  let scale k f =
    if not (within max_coef k) then None
    else if Int64.equal k 0L then Some (const 0L)
    else
      let terms = List.map (fun (v, c) -> (v, Int64.mul k c)) f.terms in
      let c = Int64.mul k f.const in
      if
        List.for_all (fun (_, c) -> within max_coef c) terms
        && within max_const c
      then Some { terms; const = c }
      else None

  let sub a b = Option.bind (scale (-1L) b) (add a)
end

type fact = { d : int64; bound : Lin.t }
type facts = { lower : fact list; upper : fact list }

type t = {
  ranges : range Ssa_id.Value.Map.t;
  defs : Ssa_op.t Ssa_id.Value.Map.t;
  facts : facts Ssa_id.Value.Map.t;
}

let ( let* ) = Option.bind
let definition t (v : Ssa_value.t) = Ssa_id.Value.Map.find_opt v.Ssa_value.id t

(* The linear form of an index value, through the additions, scalings and
   constants that define it; anything else is an atom. A checked operation is
   taken as its mathematical result, because an execution where it fails never
   reaches the access. *)
let rec linear defs (v : Ssa_value.t) =
  let atom = Some { Lin.terms = [ (v, 1L) ]; const = 0L } in
  match definition defs v with
  | Some (Ssa_op.Const (Ssa_const.Index n | Ssa_const.I64 n)) ->
      if Lin.within Lin.max_const n then Some (Lin.const n) else None
  | Some (Ssa_op.Index_add (a, b) | Ssa_op.Index_add_in_domain (a, b)) ->
      let* x = linear defs a in
      let* y = linear defs b in
      Lin.add x y
  | Some (Ssa_op.Index_scale (k, a) | Ssa_op.Index_scale_in_domain (k, a)) ->
      let* x = linear defs a in
      Lin.scale k x
  | Some _ | None -> atom

(* [bound = e + c], [e] the one atom of the form at coefficient 1. *)
let single_atom (f : Lin.t) =
  match f.Lin.terms with [ (a, 1L) ] -> Some (a, f.Lin.const) | _ -> None

(* [k >= lo]: [max] and [clamp_low] give one fact per operand, and
   [k >= ceil (x / d) + c] gives [d * k >= x + d * c]. *)
let rec lower_facts defs (lo : Ssa_value.t) =
  match definition defs lo with
  | Some (Ssa_op.Index_clamp_low a) ->
      { d = 1L; bound = Lin.const 0L } :: lower_facts defs a
  | Some (Ssa_op.Index_max (a, b)) -> lower_facts defs a @ lower_facts defs b
  | Some _ | None -> (
      match linear defs lo with
      | None -> []
      | Some f -> (
          let plain = [ { d = 1L; bound = f } ] in
          match single_atom f with
          | Some (atom, c) -> (
              match definition defs atom with
              | Some (Ssa_op.Index_ceil_div (d, x)) -> (
                  match
                    let* x = linear defs x in
                    let* dc = Lin.scale d (Lin.const c) in
                    Lin.add x dc
                  with
                  | Some bound -> { d; bound } :: plain
                  | None -> plain)
              | Some _ | None -> plain)
          | None -> plain))

(* [k < hi], so [k <= hi - 1]: [min] gives one fact per operand, and
   [k <= floor (x / d) + c - 1] gives [d * k <= x + d * (c - 1)]. *)
let rec upper_facts defs (hi : Ssa_value.t) =
  match definition defs hi with
  | Some (Ssa_op.Index_min (a, b)) -> upper_facts defs a @ upper_facts defs b
  | Some _ | None -> (
      match linear defs hi with
      | None -> []
      | Some f -> (
          let plain =
            match Lin.add f (Lin.const (-1L)) with
            | Some bound -> [ { d = 1L; bound } ]
            | None -> []
          in
          match single_atom f with
          | Some (atom, c) -> (
              match definition defs atom with
              | Some (Ssa_op.Index_floor_div (d, x)) -> (
                  match
                    let* x = linear defs x in
                    let* dc = Lin.scale d (Lin.const (Int64.pred c)) in
                    Lin.add x dc
                  with
                  | Some bound -> { d; bound } :: plain
                  | None -> plain)
              | Some _ | None -> plain)
          | None -> plain))

(* [x + (-m) * floor (x / m)], the floor modulus of [x] by a positive literal
   [m]: the modulus when [s] is that second term of the sum with [x]. Its value
   is in [0, m - 1] whatever [x] is, which no interval over the three operations
   separately can see. *)
let modulus defs (x : Ssa_value.t) (s : Ssa_value.t) =
  match definition defs s with
  | Some (Ssa_op.Index_scale (k, q) | Ssa_op.Index_scale_in_domain (k, q))
    when Int64.compare k 0L < 0 -> (
      match definition defs q with
      | Some (Ssa_op.Index_floor_div (m, x'))
        when Int64.equal m (Int64.neg k)
             && Ssa_id.Value.equal x.Ssa_value.id x'.Ssa_value.id ->
          Some m
      | Some _ | None -> None)
  | Some _ | None -> None

let of_type (v : Ssa_value.t) =
  match v.Ssa_value.ty with
  | Ssa_type.Scalar Ssa_type.Index -> domain
  | _ -> top

let range t (v : Ssa_value.t) =
  match Ssa_id.Value.Map.find_opt v.Ssa_value.id t.ranges with
  | Some r -> r
  | None -> of_type v

let analyze (p : Ssa_program.t) =
  let ranges = ref Ssa_id.Value.Map.empty in
  let defs = ref Ssa_id.Value.Map.empty in
  let facts = ref Ssa_id.Value.Map.empty in
  let set (v : Ssa_value.t) r =
    ranges := Ssa_id.Value.Map.add v.Ssa_value.id r !ranges
  in
  let get (v : Ssa_value.t) =
    match Ssa_id.Value.Map.find_opt v.Ssa_value.id !ranges with
    | Some r -> r
    | None -> of_type v
  in
  (* The checked operations keep only what survives their own failure. *)
  let checked r = meet r domain in
  let op (i : Ssa_instr.t) =
    let result = List.hd i.Ssa_instr.results in
    let set_result r = set result r in
    defs := Ssa_id.Value.Map.add result.Ssa_value.id i.Ssa_instr.op !defs;
    match i.Ssa_instr.op with
    | Ssa_op.Const (Ssa_const.Index n) | Ssa_op.Const (Ssa_const.I64 n) ->
        set_result (point n)
    | Ssa_op.Convert (Ssa_op.Convert.Index_to_i64, a) -> set_result (get a)
    | Ssa_op.Index_add (a, b) | Ssa_op.Index_add_in_domain (a, b) ->
        let sum = checked (add (get a) (get b)) in
        let residue =
          match
            match modulus !defs a b with
            | Some m -> Some m
            | None -> modulus !defs b a
          with
          | Some m -> Range { lo = 0L; hi = Int64.pred m }
          | None -> domain
        in
        set_result (meet sum residue)
    | Ssa_op.Index_scale (k, a) | Ssa_op.Index_scale_in_domain (k, a) ->
        set_result (checked (scale k (get a)))
    | Ssa_op.Index_clamp_low a ->
        set_result (map_monotone (fun x -> Stdlib.max 0L x) (get a))
    | Ssa_op.Index_floor_div (k, a) ->
        set_result (map_monotone (fun x -> floor_div x k) (get a))
    | Ssa_op.Index_ceil_div (k, a) ->
        set_result (map_monotone (fun x -> ceil_div x k) (get a))
    | Ssa_op.Index_max (a, b) -> (
        match (get a, get b) with
        | Empty, _ | _, Empty -> set_result Empty
        | Range a, Range b ->
            set_result
              (Range { lo = Stdlib.max a.lo b.lo; hi = Stdlib.max a.hi b.hi }))
    | Ssa_op.Index_min (a, b) -> (
        match (get a, get b) with
        | Empty, _ | _, Empty -> set_result Empty
        | Range a, Range b ->
            set_result
              (Range { lo = Stdlib.min a.lo b.lo; hi = Stdlib.min a.hi b.hi }))
    | Ssa_op.Index_of_i64 a -> set_result (meet (get a) domain)
    | Ssa_op.Select (_, a, b) -> (
        match result.Ssa_value.ty with
        | Ssa_type.Scalar (Ssa_type.Index | Ssa_type.I64) ->
            set_result (join (get a) (get b))
        | _ -> ())
    | Ssa_op.Attend _ | Ssa_op.Check_access _ | Ssa_op.Check_gather _
    | Ssa_op.Check_local _ | Ssa_op.Check_scan _ | Ssa_op.Const _
    | Ssa_op.Contract _ | Ssa_op.Convert _ | Ssa_op.Float_binary _
    | Ssa_op.Float_compare _ | Ssa_op.Float_fma _ | Ssa_op.Float_max _
    | Ssa_op.Float_to_i64 _ | Ssa_op.Float_unary _ | Ssa_op.I64_arith _
    | Ssa_op.I64_compare _ | Ssa_op.I64_div _ | Ssa_op.Index_compare _
    | Ssa_op.Load _ | Ssa_op.Load_in_bounds _ | Ssa_op.Local_alloc _
    | Ssa_op.Lanewise _ | Ssa_op.Local_read _ | Ssa_op.Local_write _
    | Ssa_op.Mark _ | Ssa_op.Mark_lanes _ | Ssa_op.Meter_charge
    | Ssa_op.Meter_release _ | Ssa_op.Meter_reserve _ | Ssa_op.Meter_reset
    | Ssa_op.Pool_better _ | Ssa_op.Pred_not _ | Ssa_op.Pred_or _
    | Ssa_op.Store _ | Ssa_op.Vec_extract _ | Ssa_op.Vec_insert _
    | Ssa_op.Vec_iota _ | Ssa_op.Vec_load _ | Ssa_op.Vec_local_read _
    | Ssa_op.Vec_local_write _ | Ssa_op.Vec_splat _ | Ssa_op.Vec_store _
    | Ssa_op.View_call _ ->
        ()
  in
  let rec region (r : Ssa_region.t) = List.iter stmt r.Ssa_region.body
  and induction ~lo ~hi ~step (iv : Ssa_value.t) =
    facts :=
      Ssa_id.Value.Map.add iv.Ssa_value.id
        { lower = lower_facts !defs lo; upper = upper_facts !defs hi }
        !facts;
    (* a loop that cannot run has no induction value: its body is unreachable *)
    match (get lo, get hi) with
    | Empty, _ | _, Empty -> set iv Empty
    | Range l, Range h ->
        if Int64.compare h.hi l.lo <= 0 then set iv Empty
        else if Int64.equal l.lo l.hi && Int64.equal h.lo h.hi then
          (* constant bounds: the last value the stride reaches, exactly *)
          if Int64.compare h.lo l.lo <= 0 then set iv Empty
          else
            let trips =
              Int64.div (Int64.add (Int64.sub h.lo l.lo) (Int64.pred step)) step
            in
            set iv
              (Range
                 {
                   lo = l.lo;
                   hi = Int64.add l.lo (Int64.mul (Int64.pred trips) step);
                 })
        else
          set iv (Range { lo = l.lo; hi = Stdlib.max l.lo (Int64.pred h.hi) })
  and stmt : Ssa_region.t Ssa_stmt.t -> unit = function
    | Ssa_stmt.Instr i -> op i
    | Ssa_stmt.For { lo; hi; step; body; _ } ->
        (match body.Ssa_region.params with
        | iv :: _ -> induction ~lo ~hi ~step iv
        | [] -> ());
        region body
    | Ssa_stmt.If { results; then_; else_; _ } ->
        region then_;
        region else_;
        List.iteri
          (fun k (res : Ssa_value.t) ->
            match res.Ssa_value.ty with
            | Ssa_type.Scalar (Ssa_type.Index | Ssa_type.I64) ->
                set res
                  (join
                     (get (List.nth then_.Ssa_region.yields k))
                     (get (List.nth else_.Ssa_region.yields k)))
            | _ -> ())
          results
    | Ssa_stmt.Ordered_sum { lo; hi; body; _ } ->
        (match body.Ssa_region.params with
        | iv :: _ -> induction ~lo ~hi ~step:1L iv
        | [] -> ());
        region body
  in
  region p.Ssa_program.entry;
  { ranges = !ranges; defs = !defs; facts = !facts }

(* ---- the claims the ranges back ---------------------------------------------- *)

let add_stays_in_domain t a b = within_domain (add (range t a) (range t b))
let scale_stays_in_domain t k a = within_domain (scale k (range t a))

(* The range of a linear form: each atom's range scaled by its coefficient. *)
let lin_range t (f : Lin.t) =
  List.fold_left
    (fun acc (a, c) -> add acc (scale c (range t a)))
    (point f.Lin.const) f.Lin.terms

(* [f >= 0] (for [`Lower]) or [f <= 0] (for [`Upper]). With [c * k] in [f] and a
   fact [d * k >= a] (or [<= a]) where [c = m * d], [c * k] is bounded by [m * a]
   on the side the sign of [m] picks, so it is replaced by that. *)
let rec provable t ~depth side (f : Lin.t) =
  (match (lin_range t f, side) with
    | Empty, _ -> true
    | Range r, `Lower -> Int64.compare r.lo 0L >= 0
    | Range r, `Upper -> Int64.compare r.hi 0L <= 0)
  || depth > 0
     && List.exists
          (fun ((atom : Ssa_value.t), c) ->
            match Ssa_id.Value.Map.find_opt atom.Ssa_value.id t.facts with
            | None -> false
            | Some b ->
                let facts =
                  match (side, Int64.compare c 0L > 0) with
                  | `Lower, true | `Upper, false -> b.lower
                  | `Lower, false | `Upper, true -> b.upper
                in
                List.exists
                  (fun { d; bound } ->
                    Int64.equal (Int64.rem c d) 0L
                    &&
                    match
                      let* without =
                        Lin.sub f { Lin.terms = [ (atom, c) ]; const = 0L }
                      in
                      let* by = Lin.scale (Int64.div c d) bound in
                      Lin.add without by
                    with
                    | Some f' -> provable t ~depth:(depth - 1) side f'
                    | None -> false)
                  facts)
          f.Lin.terms

(* A coordinate component inside [0, extent) by its own range, or relationally
   through the bounds of the loops it is made from. *)
let in_extent t (v : Ssa_value.t) extent =
  subset (range t v) ~lo:0L ~hi:(Int64.pred extent)
  ||
  match linear t.defs v with
  | None -> false
  | Some f -> (
      provable t ~depth:2 `Lower f
      &&
      match Lin.add f (Lin.const (Int64.sub 1L extent)) with
      | Some g -> provable t ~depth:2 `Upper g
      | None -> false)

(* Every coordinate component inside the buffer's extent on its axis, or the flat
   offset inside its element count. *)
let in_bounds t (b : Ssa_buffer.t) (at : Ssa_access.t) =
  match at with
  | Ssa_access.Coord c ->
      Expr.Coord.foldi
        (fun axis ok v ->
          ok && in_extent t v (Expr.Coord.get b.Ssa_buffer.extents axis))
        true c
  | Ssa_access.Flat o -> (
      match Ssa_buffer.elements b.Ssa_buffer.extents with
      | Some n -> subset (range t o) ~lo:0L ~hi:(Int64.pred n)
      | None -> false)

(* A view's whole footprint inside the buffer: its base is at least 0 and at
   most [elements - 1 - reach], so the last cell the descriptor touches from
   any base the value can take is a cell. A base alone is not a bound. *)
let view_in_bounds t (b : Ssa_buffer.t) ~(base : Ssa_value.t) ~reach =
  match Ssa_buffer.elements b.Ssa_buffer.extents with
  | Some n when Int64.compare reach 0L >= 0 && Int64.compare reach n < 0 ->
      subset (range t base) ~lo:0L ~hi:(Int64.sub (Int64.pred n) reach)
  | Some _ | None -> false

(* Every lane of a vector access inside the buffer: along each axis the first
   lane's coordinate range, moved by the span the lanes' steps add, stays inside
   the extent. The steps are literals, so the span is exact. *)
let lanes_in_bounds t (b : Ssa_buffer.t) ~(at : Ssa_value.t Expr.Coord.t)
    ~(steps : int64 Expr.Coord.t) ~lanes =
  let reach = Int64.of_int (Ssa_type.Lanes.to_int lanes - 1) in
  Expr.Coord.foldi
    (fun axis ok v ->
      ok
      &&
      let span = Int64.mul reach (Expr.Coord.get steps axis) in
      let extent = Expr.Coord.get b.Ssa_buffer.extents axis in
      (* a coordinate the lanes do not move along is one scalar coordinate:
         the loops' bounds may prove it, as for a scalar access *)
      if Int64.equal span 0L then in_extent t v extent
      else
        match range t v with
        | Empty -> true
        | Range r ->
            Int64.compare (Int64.add r.lo (Stdlib.min 0L span)) 0L >= 0
            && Int64.compare (Int64.add r.hi (Stdlib.max 0L span)) extent < 0)
    true at

(* The slots of the scratch object [local] names, when an allocation in the
   program defines it: a value of any other origin names no object this
   analysis can bound. *)
let local_slots t (local : Ssa_value.t) =
  match definition t.defs local with
  | Some (Ssa_op.Local_alloc { slots; _ }) -> Some slots
  | Some _ | None -> None

(* Every lane of a vector access to a scratch object inside it: cells [at] to
   [at + lanes - 1], so [at] inside the first [slots - lanes + 1] cells, by its
   range or relationally through the loops it is made from. *)
let local_lanes_in_bounds t ~(local : Ssa_value.t) ~(at : Ssa_value.t) ~lanes =
  match local_slots t local with
  | None -> false
  | Some slots ->
      let reach = Int64.of_int (Ssa_type.Lanes.to_int lanes - 1) in
      let extent = Int64.sub slots reach in
      Int64.compare extent 0L > 0 && in_extent t at extent

(* What a loop's bounds say about how often its body runs. *)
type trips = At_least_one | Exactly of int64 | Unknown | Zero

let trips t ~lo ~hi ~step =
  match (range t lo, range t hi) with
  | Empty, _ | _, Empty -> Zero
  | Range l, Range h ->
      if Int64.equal l.lo l.hi && Int64.equal h.lo h.hi then
        if Int64.compare h.lo l.lo <= 0 then Zero
        else
          Exactly
            (Int64.div (Int64.add (Int64.sub h.lo l.lo) (Int64.pred step)) step)
      else if Int64.compare h.hi l.lo <= 0 then Zero
      else if Int64.compare h.lo l.hi > 0 then At_least_one
      else Unknown
