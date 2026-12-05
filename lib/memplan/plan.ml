open Units

module Step_plan = struct
  type t = {
    node : Node_id.t;
    budget : Size.t;
    scratch : Offset.t;
    temporaries : (Buffer_id.t * Offset.t) list;
    cost : float;
  }
end

type t = {
  order : Node_id.t list;
  steps : Step_plan.t list;
  fast : Pack.Rect.t list;
  slow : Pack.Rect.t list;
  node_cost : float;
  slow_footprint : Size.t;
  total : float;
}

let reservation problem v ~budget =
  let alignment = Problem.alignment problem in
  let capacity = Problem.fast_capacity problem in
  let budget = Size.align_up ~alignment budget in
  let total = Size.add budget (Problem.temporary_bytes problem v) in
  if Size.compare total capacity > 0 then None
  else
    let scratch = Offset.of_size (Size.sub capacity total) in
    let _, temporaries =
      List.fold_left
        (fun (cursor, acc) b ->
          let size = (Problem.buffer problem b).size in
          (Offset.add cursor (Size.align_up ~alignment size), (b, cursor) :: acc))
        (Offset.add scratch budget, [])
        (Problem.temporaries problem v)
    in
    Some (scratch, List.rev temporaries)

let resident problem plan =
  let fast = Array.make (Problem.buffer_count problem) false in
  List.iter
    (fun (r : Pack.Rect.t) -> fast.(Buffer_id.to_int r.buffer) <- true)
    plan.fast;
  fun b -> (Problem.buffer problem b).mandatory || fast.(Buffer_id.to_int b)

module Memory = struct
  type t = Fast | Slow

  let pp ppf = function
    | Fast -> Fmt.string ppf "fast"
    | Slow -> Fmt.string ppf "slow"
end

module Above = struct
  type t = { buffer : Buffer_id.t; step : Step.t }
end

module Overlap = struct
  type t = { memory : Memory.t; first : Buffer_id.t; second : Buffer_id.t }
end

module Over_capacity = struct
  type t = { footprint : Size.t; capacity : Size.t }
end

module Error = struct
  type t =
    | Above_reservation of Above.t
    | Budget_not_candidate of Node_id.t
    | Cost_mismatch of Node_id.t
    | Duplicate_placement of Buffer_id.t
    | Footprint_mismatch
    | Infinite_cost of Node_id.t
    | Mandatory_in_slow of Buffer_id.t
    | Misaligned of Buffer_id.t
    | Node_cost_mismatch
    | Order of Order.Error.t
    | Overlap of Overlap.t
    | Problem of Problem.Error.t
    | Reservation_mismatch of Node_id.t
    | Shape_mismatch of Buffer_id.t
    | Slow_over_capacity of Over_capacity.t
    | Step_mismatch of Step.t
    | Temporary_placed of Buffer_id.t
    | Total_mismatch
    | Unplaced of Buffer_id.t

  let pp ppf = function
    | Above_reservation { buffer; step } ->
        Fmt.pf ppf "%a reaches into the reservation at %a" Buffer_id.pp buffer
          Step.pp step
    | Budget_not_candidate v ->
        Fmt.pf ppf "budget of %a is not a candidate" Node_id.pp v
    | Cost_mismatch v -> Fmt.pf ppf "cost of %a does not recompute" Node_id.pp v
    | Duplicate_placement b -> Fmt.pf ppf "%a placed twice" Buffer_id.pp b
    | Footprint_mismatch -> Fmt.string ppf "slow footprint does not recompute"
    | Infinite_cost v -> Fmt.pf ppf "%a cannot run at its budget" Node_id.pp v
    | Mandatory_in_slow b ->
        Fmt.pf ppf "mandatory %a in slow memory" Buffer_id.pp b
    | Misaligned b -> Fmt.pf ppf "%a is misaligned" Buffer_id.pp b
    | Node_cost_mismatch -> Fmt.string ppf "node cost does not recompute"
    | Order e -> Order.Error.pp ppf e
    | Overlap { memory; first; second } ->
        Fmt.pf ppf "%a and %a overlap in %a memory" Buffer_id.pp first
          Buffer_id.pp second Memory.pp memory
    | Problem e -> Problem.Error.pp ppf e
    | Reservation_mismatch v ->
        Fmt.pf ppf "reservation of %a does not match its budget" Node_id.pp v
    | Shape_mismatch b ->
        Fmt.pf ppf "%a has the wrong lifetime or size" Buffer_id.pp b
    | Slow_over_capacity { footprint; capacity } ->
        Fmt.pf ppf "slow footprint %a exceeds capacity %a" Size.pp footprint
          Size.pp capacity
    | Step_mismatch s -> Fmt.pf ppf "%a does not match the order" Step.pp s
    | Temporary_placed b -> Fmt.pf ppf "temporary %a is placed" Buffer_id.pp b
    | Total_mismatch -> Fmt.string ppf "total does not recompute"
    | Unplaced b -> Fmt.pf ppf "%a is not placed" Buffer_id.pp b
end

module Witness = struct
  type plan = t
  type t = plan

  let plan w = w
end

let ( let* ) = Result.bind
let fail e = Err.fail ~pos:__POS__ ~pp_error:Error.pp e
let guard ok e = if ok then Ok () else fail e

let check_steps problem order (plan : t) =
  let* () =
    guard
      (List.compare_lengths plan.steps (Order.nodes order) = 0)
      (Error.Step_mismatch (Step.of_int (List.length plan.steps)))
  in
  Err.List.iter
    (fun (s, (st : Step_plan.t)) ->
      let* () =
        guard
          (Node_id.equal st.node (Order.node_at order s))
          (Error.Step_mismatch s)
      in
      let* () =
        guard
          (List.exists (Size.equal st.budget)
             (Problem.node problem st.node).budgets)
          (Error.Budget_not_candidate st.node)
      in
      let same (a, x) (b, y) = Buffer_id.equal a b && Offset.equal x y in
      match reservation problem st.node ~budget:st.budget with
      | Some (scratch, temps)
        when Offset.equal scratch st.scratch
             && List.equal same temps st.temporaries ->
          Ok ()
      | Some _ | None -> fail (Error.Reservation_mismatch st.node))
    (List.combine (Order.steps order) plan.steps)

let check_placement problem order (plan : t) =
  let alignment = Problem.alignment problem in
  let seen = Array.make (Problem.buffer_count problem) None in
  let mark memory (r : Pack.Rect.t) =
    let b = r.buffer in
    let* () =
      guard
        (Buffer_id.to_int b < Problem.buffer_count problem)
        (Error.Problem (Problem.Error.Unknown_buffer b))
    in
    let* () =
      guard (not (Problem.is_temporary problem b)) (Error.Temporary_placed b)
    in
    let* () =
      guard (seen.(Buffer_id.to_int b) = None) (Error.Duplicate_placement b)
    in
    seen.(Buffer_id.to_int b) <- Some memory;
    let* () =
      guard
        (Order.Life.equal r.life (Order.life problem order b)
        && Size.equal r.size (Problem.buffer problem b).size)
        (Error.Shape_mismatch b)
    in
    guard (Offset.is_aligned ~alignment r.offset) (Error.Misaligned b)
  in
  let* () = Err.List.iter (mark Memory.Fast) plan.fast in
  let* () = Err.List.iter (mark Memory.Slow) plan.slow in
  Err.List.iter
    (fun b ->
      if Problem.is_temporary problem b then Ok ()
      else
        match seen.(Buffer_id.to_int b) with
        | None -> fail (Error.Unplaced b)
        | Some Memory.Slow when (Problem.buffer problem b).mandatory ->
            fail (Error.Mandatory_in_slow b)
        | Some (Memory.Fast | Memory.Slow) -> Ok ())
    (Problem.buffers problem)

let check_below (plan : t) =
  let scratch =
    Array.of_list (List.map (fun (st : Step_plan.t) -> st.scratch) plan.steps)
  in
  Err.List.iter
    (fun (r : Pack.Rect.t) ->
      Err.List.iter
        (fun s ->
          guard
            (Offset.compare (Pack.Rect.end_ r) scratch.(Step.to_int s) <= 0)
            (Error.Above_reservation { buffer = r.buffer; step = s }))
        (Order.Life.steps r.life))
    plan.fast

let check_overlap memory rects =
  let rec go = function
    | [] -> Ok ()
    | r :: rest ->
        let* () =
          Err.List.iter
            (fun (o : Pack.Rect.t) ->
              guard
                (not (Pack.Rect.conflict r o))
                (Error.Overlap
                   { memory; first = r.Pack.Rect.buffer; second = o.buffer }))
            rest
        in
        go rest
  in
  go rects

let check_numbers problem (plan : t) =
  let resident = resident problem plan in
  let* () =
    Err.List.iter
      (fun (st : Step_plan.t) ->
        let* curve =
          Err.map_error ~pos:__POS__ ~pp_error:Error.pp
            (fun e -> Error.Problem e)
            (Problem.curve problem st.node ~resident)
        in
        let cost = Curve.cost_at curve st.budget in
        let* () = guard (Float.is_finite cost) (Error.Infinite_cost st.node) in
        guard (Float.equal cost st.cost) (Error.Cost_mismatch st.node))
      plan.steps
  in
  let node_cost =
    List.fold_left (fun acc (st : Step_plan.t) -> acc +. st.cost) 0. plan.steps
  in
  let* () =
    guard (Float.equal node_cost plan.node_cost) Error.Node_cost_mismatch
  in
  let footprint = Pack.footprint plan.slow in
  let* () =
    guard (Size.equal footprint plan.slow_footprint) Error.Footprint_mismatch
  in
  let* () =
    match Problem.slow_capacity problem with
    | Some capacity when Size.compare footprint capacity > 0 ->
        fail (Error.Slow_over_capacity { footprint; capacity })
    | Some _ | None -> Ok ()
  in
  let total =
    node_cost +. (Problem.slow_weight problem *. Size.to_float footprint)
  in
  guard (Float.equal total plan.total) Error.Total_mismatch

let check problem plan =
  let* order =
    Err.map_error ~pos:__POS__ ~pp_error:Error.pp
      (fun e -> Error.Order e)
      (Order.of_list problem plan.order)
  in
  let* () = check_steps problem order plan in
  let* () = check_placement problem order plan in
  let* () = check_below plan in
  let* () = check_overlap Memory.Fast plan.fast in
  let* () = check_overlap Memory.Slow plan.slow in
  let* () = check_numbers problem plan in
  Ok plan
