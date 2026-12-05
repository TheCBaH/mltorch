open Units

module Params = struct
  type t = { iterations : int }

  let default = { iterations = 30 }
end

module Infeasible = struct
  type t =
    | Infinite_cost of Node_id.t
    | Mandatory_does_not_fit of Buffer_id.t
    | Slow_over_capacity of Plan.Over_capacity.t

  let pp ppf = function
    | Infinite_cost v ->
        Fmt.pf ppf "%a has no finite cost that fits" Node_id.pp v
    | Mandatory_does_not_fit b ->
        Fmt.pf ppf "mandatory %a does not fit fast memory" Buffer_id.pp b
    | Slow_over_capacity { footprint; capacity } ->
        Fmt.pf ppf "slow footprint %a exceeds capacity %a" Size.pp footprint
          Size.pp capacity
end

module Error = struct
  type t =
    | Infeasible of Infeasible.t
    | Invalid_plan of Plan.Error.t
    | Problem of Problem.Error.t

  let pp ppf = function
    | Infeasible e -> Fmt.pf ppf "infeasible: %a" Infeasible.pp e
    | Invalid_plan e -> Fmt.pf ppf "invalid plan: %a" Plan.Error.pp e
    | Problem e -> Problem.Error.pp ppf e
end

type ctx = {
  problem : Problem.t;
  order : Order.t;
  steps : Step.t list;
  lives : Order.Life.t array;  (** Per buffer. *)
  alignment : Alignment.t;
  capacity : Size.t;
  esc : Problem.Error.t Err.Escape.t;
}

let curve ctx v resident =
  Err.Escape.or_throw ctx.esc (Problem.curve ctx.problem v ~resident)

let size ctx b = (Problem.buffer ctx.problem b).size
let life ctx b = ctx.lives.(Buffer_id.to_int b)
let mandatory ctx b = (Problem.buffer ctx.problem b).mandatory

(* What a node's step holds at the top of fast memory. *)
let reserved ctx v budget =
  Size.add
    (Size.align_up ~alignment:ctx.alignment budget)
    (Problem.temporary_bytes ctx.problem v)

let fits ctx v ~room budget = Size.compare (reserved ctx v budget) room <= 0

(* Per step, the address the reservation starts at. *)
let tops ctx budgets =
  List.map
    (fun s ->
      let v = Order.node_at ctx.order s in
      Offset.of_size
        (Size.sub ctx.capacity (reserved ctx v budgets.(Node_id.to_int v))))
    ctx.steps
  |> Array.of_list

let item ctx tops b =
  let life = life ctx b in
  let limit =
    List.fold_left
      (fun acc s -> Offset.min acc tops.(Step.to_int s))
      (Offset.of_size ctx.capacity)
      (Order.Life.steps life)
  in
  { Pack.Item.buffer = b; life; size = size ctx b; limit = Some limit }

let least_budgets ctx =
  Array.of_list
    (List.map (Problem.min_budget ctx.problem) (Problem.nodes ctx.problem))

let by_buffer (a : Pack.Rect.t) (b : Pack.Rect.t) =
  Buffer_id.compare a.buffer b.buffer

let ( let* ) = Result.bind

let pack_mandatory ctx budgets =
  let mandatory =
    List.filter
      (fun b -> mandatory ctx b && not (Problem.is_temporary ctx.problem b))
      (Problem.buffers ctx.problem)
    |> List.stable_sort (fun a b -> Size.compare (size ctx b) (size ctx a))
  in
  let attempt budgets =
    match
      Pack.pack ~alignment:ctx.alignment []
        (List.map (item ctx (tops ctx budgets)) mandatory)
    with
    | placed, [] -> Ok (placed, budgets)
    | _, b :: _ -> Error b
  in
  match attempt budgets with
  | Ok _ as ok -> ok
  | Error _ -> (
      match attempt (least_budgets ctx) with
      | Ok _ as ok -> ok
      | Error b -> Error (Infeasible.Mandatory_does_not_fit b))

(* Each step's node takes the largest corner that fits under the highest
   resident buffer live there, if that beats its budget. *)
let grow ctx fast resident budgets =
  let budgets = Array.copy budgets in
  let high = Array.make (List.length ctx.steps) Offset.zero in
  List.iter
    (fun (r : Pack.Rect.t) ->
      List.iter
        (fun s ->
          let i = Step.to_int s in
          high.(i) <- Offset.max high.(i) (Pack.Rect.end_ r))
        (Order.Life.steps r.life))
    fast;
  List.iter
    (fun s ->
      let v = Order.node_at ctx.order s in
      let i = Node_id.to_int v in
      let room = Size.sub ctx.capacity (Offset.to_size high.(Step.to_int s)) in
      let c = curve ctx v resident in
      match Curve.best ~fits:(fits ctx v ~room) ~price:0. c with
      | Some (b, cost)
        when Size.compare b budgets.(i) > 0
             && cost < Curve.cost_at c budgets.(i) ->
          budgets.(i) <- b
      | Some _ | None -> ())
    ctx.steps;
  budgets

let score ctx fast resident budgets =
  let* steps =
    Err.List.map
      (fun s ->
        let node = Order.node_at ctx.order s in
        let budget = budgets.(Node_id.to_int node) in
        let cost = Curve.cost_at (curve ctx node resident) budget in
        match Plan.reservation ctx.problem node ~budget with
        | Some (scratch, temporaries) when Float.is_finite cost ->
            Ok { Plan.Step_plan.node; budget; scratch; temporaries; cost }
        | Some _ | None -> Err.fail ~pos:__POS__ (Infeasible.Infinite_cost node))
      ctx.steps
    |> Err.payload
  in
  let slow =
    List.filter
      (fun b -> not (Problem.is_temporary ctx.problem b || resident b))
      (Problem.buffers ctx.problem)
    |> List.map (fun b ->
        {
          Pack.Item.buffer = b;
          life = life ctx b;
          size = size ctx b;
          limit = None;
        })
    |> Pack.pack_slow ~alignment:ctx.alignment
  in
  let slow_footprint = Pack.footprint slow in
  let* () =
    match Problem.slow_capacity ctx.problem with
    | Some capacity when Size.compare slow_footprint capacity > 0 ->
        Error
          (Infeasible.Slow_over_capacity
             { footprint = slow_footprint; capacity })
    | Some _ | None -> Ok ()
  in
  let node_cost =
    List.fold_left (fun acc (st : Plan.Step_plan.t) -> acc +. st.cost) 0. steps
  in
  Ok
    {
      Plan.order = Order.nodes ctx.order;
      steps;
      fast = List.sort by_buffer fast;
      slow = List.sort by_buffer slow;
      node_cost;
      slow_footprint;
      total =
        node_cost
        +. (Problem.slow_weight ctx.problem *. Size.to_float slow_footprint);
    }

(* [rank] orders the optional buffers, highest first; [penalty] is what each
   saves its users. *)
let realize ctx ~budgets ~wanted ~penalty ~rank ~fill ~grow:grow_budgets =
  let* fast, budgets = pack_mandatory ctx budgets in
  let tops = tops ctx budgets in
  let optional =
    List.filter (fun b -> not (mandatory ctx b)) (Problem.buffers ctx.problem)
    |> List.stable_sort (fun a b ->
        Float.compare rank.(Buffer_id.to_int b) rank.(Buffer_id.to_int a))
  in
  let place fast keep =
    fst
      (Pack.pack ~alignment:ctx.alignment fast
         (List.map (item ctx tops) (List.filter keep optional)))
  in
  let fast = place fast (fun b -> wanted.(Buffer_id.to_int b)) in
  let fast =
    if fill then
      place fast (fun b ->
          (not wanted.(Buffer_id.to_int b)) && penalty.(Buffer_id.to_int b) > 0.)
    else fast
  in
  let in_fast = Array.make (Problem.buffer_count ctx.problem) false in
  List.iter
    (fun (r : Pack.Rect.t) -> in_fast.(Buffer_id.to_int r.buffer) <- true)
    fast;
  let resident b = mandatory ctx b || in_fast.(Buffer_id.to_int b) in
  let budgets =
    if grow_budgets then grow ctx fast resident budgets else budgets
  in
  score ctx fast resident budgets

let diff a b = if Float.equal a b then 0. else a -. b

(* What each optional buffer's users would lose with it in slow memory, the
   others' residency as [wanted] says. *)
let penalties ctx ~budgets ~wanted =
  let wanted b = wanted.(Buffer_id.to_int b) in
  Array.of_list
    (List.map
       (fun b ->
         if mandatory ctx b then 0.
         else
           List.fold_left
             (fun acc v ->
               let budget = budgets.(Node_id.to_int v) in
               let at resident = Curve.cost_at (curve ctx v resident) budget in
               let without =
                 at (fun x -> (not (Buffer_id.equal x b)) && wanted x)
               in
               let with_ = at (fun x -> Buffer_id.equal x b || wanted x) in
               acc +. diff without with_)
             0.
             (Problem.users ctx.problem b))
       (Problem.buffers ctx.problem))

let choose_budgets ctx ~wanted ~prices =
  let wanted b = wanted.(Buffer_id.to_int b) in
  Array.of_list
    (List.map
       (fun v ->
         let price = prices.(Step.to_int (Order.step ctx.order v)) in
         match
           Curve.best
             ~fits:(fits ctx v ~room:ctx.capacity)
             ~price (curve ctx v wanted)
         with
         | Some (b, _) -> b
         | None -> Problem.min_budget ctx.problem v)
       (Problem.nodes ctx.problem))

(* The typical value of a byte for a step: the mean slope of each node's
   all-slow curve from its first corner to its last. *)
let price_scale ctx =
  let slopes =
    List.filter_map
      (fun v ->
        match Curve.corners (curve ctx v (fun _ -> false)) with
        | (b0, c0) :: (_ :: _ as rest) ->
            let bl, cl = List.nth rest (List.length rest - 1) in
            Some ((c0 -. cl) /. Size.to_float (Size.sub bl b0))
        | [ _ ] | [] -> None)
      (Problem.nodes ctx.problem)
  in
  match slopes with
  | [] -> 0.
  | _ -> List.fold_left ( +. ) 0. slopes /. float_of_int (List.length slopes)

let prefix_sums prices =
  let n = Array.length prices in
  let pre = Array.make (n + 1) 0. in
  Array.iteri (fun s p -> pre.(s + 1) <- pre.(s) +. p) prices;
  fun (l : Order.Life.t) ->
    pre.(Step.to_int l.last + 1) -. pre.(Step.to_int l.first)

let better candidate best =
  match (candidate, best) with
  | Ok c, Ok b -> if c.Plan.total < b.Plan.total then candidate else best
  | Ok _, Error _ -> candidate
  | Error _, (Ok _ | Error _) -> best

let make_ctx problem order esc =
  {
    problem;
    order;
    steps = Order.steps order;
    lives =
      Array.of_list
        (List.map (Order.life problem order) (Problem.buffers problem));
    alignment = Problem.alignment problem;
    capacity = Problem.fast_capacity problem;
    esc;
  }

let run_naive ctx =
  let zeros = Array.make (Problem.buffer_count ctx.problem) 0. in
  realize ctx ~budgets:(least_budgets ctx)
    ~wanted:(Array.make (Problem.buffer_count ctx.problem) false)
    ~penalty:zeros ~rank:zeros ~fill:false ~grow:false

let iterate ctx ~sigma ~prices ~wanted k =
  let budgets = choose_budgets ctx ~wanted ~prices in
  let penalty = penalties ctx ~budgets ~wanted in
  let rent_rate = prefix_sums prices in
  let floor = if sigma > 0. then sigma *. 1e-6 else 1. in
  let buffers = Array.of_list (Problem.buffers ctx.problem) in
  let wanted =
    Array.map
      (fun b ->
        let p = penalty.(Buffer_id.to_int b) in
        p > 0. && p > Size.to_float (size ctx b) *. rent_rate (life ctx b))
      buffers
  in
  (* Value density: penalty per byte-step at the life's mean price, held above
     a floor so that free steps still rank by penalty per byte-step. *)
  let rank =
    Array.map
      (fun b ->
        let p = penalty.(Buffer_id.to_int b) in
        let l = life ctx b in
        let len = float_of_int (List.length (Order.Life.steps l)) in
        let byte_steps = Size.to_float (size ctx b) *. len in
        if byte_steps = 0. then if p > 0. then infinity else 0.
        else p /. (byte_steps *. Float.max floor (rent_rate l /. len)))
      buffers
  in
  let candidate =
    realize ctx ~budgets ~wanted ~penalty ~rank ~fill:true ~grow:true
  in
  (* A step's load: the wanted and the multi-step mandatory buffers live there,
     and its reservation (which holds the temporaries). *)
  let load = Array.make (Array.length prices + 1) 0. in
  Array.iter
    (fun b ->
      if
        wanted.(Buffer_id.to_int b)
        || (mandatory ctx b && not (Problem.is_temporary ctx.problem b))
      then begin
        let l = life ctx b and bytes = Size.to_float (size ctx b) in
        load.(Step.to_int l.first) <- load.(Step.to_int l.first) +. bytes;
        load.(Step.to_int l.last + 1) <- load.(Step.to_int l.last + 1) -. bytes
      end)
    buffers;
  let capacity = Float.max 1. (Size.to_float ctx.capacity) in
  let step = sigma /. Float.sqrt (float_of_int k) in
  let _, prices =
    Array.fold_left_map
      (fun (s, running) p ->
        let running = running +. load.(s) in
        let v = Order.node_at ctx.order (Step.of_int s) in
        let total =
          running +. Size.to_float (reserved ctx v budgets.(Node_id.to_int v))
        in
        ( (s + 1, running),
          Float.max 0. (p +. (step *. (total -. capacity) /. capacity)) ))
      (0, 0.) prices
  in
  (candidate, prices, wanted)

let finish problem result =
  match result with
  | Error e ->
      Err.map_error ~pos:__POS__ ~pp_error:Error.pp
        (fun e -> Error.Problem e)
        (Error e)
  | Ok (Error infeasible) ->
      Err.fail ~pos:__POS__ ~pp_error:Error.pp (Error.Infeasible infeasible)
  | Ok (Ok plan) ->
      Err.map_error ~pos:__POS__ ~pp_error:Error.pp
        (fun e -> Error.Invalid_plan e)
        (Plan.check problem plan)

let naive ?order problem =
  let order = Option.value order ~default:(Order.kahn problem) in
  finish problem
    (Err.Escape.with_escape (fun esc -> run_naive (make_ctx problem order esc)))

let plan ?(params = Params.default) ?order problem =
  let order = Option.value order ~default:(Order.kahn problem) in
  let run esc =
    let ctx = make_ctx problem order esc in
    let sigma = price_scale ctx in
    let rec loop k best prices wanted =
      if k > params.iterations then best
      else
        let candidate, prices, wanted = iterate ctx ~sigma ~prices ~wanted k in
        loop (k + 1) (better candidate best) prices wanted
    in
    loop 1 (run_naive ctx)
      (Array.make (List.length ctx.steps) 0.)
      (Array.of_list
         (List.map (fun b -> not (mandatory ctx b)) (Problem.buffers problem)))
  in
  finish problem (Err.Escape.with_escape run)
