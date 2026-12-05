open Units

module Buffer = struct
  type t = {
    size : Size.t;
    producer : Node_id.t;
    consumers : Node_id.t list;
    live_out : bool;
    mandatory : bool;
  }
end

module Node = struct
  type t = { operands : Buffer_id.t list; budgets : Size.t list }
end

let max_operands = 30

type cost =
  Node_id.t -> budget:Size.t -> resident:(Buffer_id.t -> bool) -> float

module Spec = struct
  type t = {
    nodes : Node.t list;
    buffers : Buffer.t list;
    fast_capacity : Size.t;
    slow_capacity : Size.t option;
    alignment : Alignment.t;
    slow_weight : float;
    cost : cost;
  }
end

module Bad_cost = struct
  type t = { node : Node_id.t; budget : Size.t; cost : float }
end

module Operand = struct
  type t = { node : Node_id.t; buffer : Buffer_id.t }
end

module Error = struct
  type t =
    | Budgets_not_ascending of Node_id.t
    | Byte_total_overflow
    | Capacity_misaligned of Size.t
    | Consumer_is_producer of Buffer_id.t
    | Cycle of Node_id.t
    | Invalid_cost of Bad_cost.t
    | Invalid_slow_weight of float
    | No_budgets of Node_id.t
    | No_finite_cost of Node_id.t
    | Repeated_operand of Operand.t
    | Reservation_over_capacity of Node_id.t
    | Too_many_operands of Node_id.t
    | Unknown_buffer of Buffer_id.t
    | Unknown_node of Node_id.t

  let pp ppf = function
    | Budgets_not_ascending v ->
        Fmt.pf ppf "budgets of %a are not strictly ascending" Node_id.pp v
    | Byte_total_overflow -> Fmt.string ppf "byte total overflows"
    | Capacity_misaligned c ->
        Fmt.pf ppf "fast capacity %a is not a multiple of the alignment" Size.pp
          c
    | Consumer_is_producer b ->
        Fmt.pf ppf "%a is consumed by its producer" Buffer_id.pp b
    | Cycle v -> Fmt.pf ppf "%a is on a cycle" Node_id.pp v
    | Invalid_cost { node; budget; cost } ->
        Fmt.pf ppf "cost of %a at budget %a is %g" Node_id.pp node Size.pp
          budget cost
    | Invalid_slow_weight w -> Fmt.pf ppf "slow weight %g" w
    | No_budgets v -> Fmt.pf ppf "%a has no candidate budget" Node_id.pp v
    | No_finite_cost v ->
        Fmt.pf ppf "%a has no finite cost for some residency" Node_id.pp v
    | Repeated_operand { node; buffer } ->
        Fmt.pf ppf "%a lists %a twice" Node_id.pp node Buffer_id.pp buffer
    | Reservation_over_capacity v ->
        Fmt.pf ppf "%a's least budget and temporaries exceed fast capacity"
          Node_id.pp v
    | Too_many_operands v ->
        Fmt.pf ppf "%a has more than %d operands" Node_id.pp v max_operands
    | Unknown_buffer b -> Fmt.pf ppf "unknown buffer %a" Buffer_id.pp b
    | Unknown_node v -> Fmt.pf ppf "unknown node %a" Node_id.pp v
end

type t = {
  spec : Spec.t;
  nodes : Node.t array;
  buffers : Buffer.t array;
  operands : Buffer_id.t array array;
  users : Node_id.t list array;
  temporary : bool array;
  temporaries : Buffer_id.t list array;
  temporary_bytes : Size.t array;
  kahn : Node_id.t list;
  memo : (int, (Curve.t, Error.t) Err.t) Hashtbl.t array;
}

let ( let* ) = Result.bind
let fail e = Err.fail ~pos:__POS__ ~pp_error:Error.pp e
let guard ok e = if ok then Ok () else fail e

let rec ascending = function
  | a :: (b :: _ as rest) -> Size.compare a b < 0 && ascending rest
  | [ _ ] | [] -> true

let validate_node ~buffer_count i (node : Node.t) =
  let v = Node_id.of_int i in
  let* () = guard (node.budgets <> []) (Error.No_budgets v) in
  let* () = guard (ascending node.budgets) (Error.Budgets_not_ascending v) in
  let* () =
    guard
      (List.compare_length_with node.operands max_operands <= 0)
      (Error.Too_many_operands v)
  in
  Err.List.fold_left
    (fun seen b ->
      let* () =
        guard (Buffer_id.to_int b < buffer_count) (Error.Unknown_buffer b)
      in
      let* () =
        guard
          (not (List.exists (Buffer_id.equal b) seen))
          (Error.Repeated_operand { node = v; buffer = b })
      in
      Ok (b :: seen))
    [] node.operands
  |> Result.map ignore

let validate_buffer ~node_count i (buffer : Buffer.t) =
  let b = Buffer_id.of_int i in
  let known v = guard (Node_id.to_int v < node_count) (Error.Unknown_node v) in
  let* () = known buffer.producer in
  let* () = Err.List.iter known buffer.consumers in
  guard
    (not (List.exists (Node_id.equal buffer.producer) buffer.consumers))
    (Error.Consumer_is_producer b)

(* Every size, budget and capacity summed, each with an alignment of padding,
   must stay below a quarter of [Int64.max_int]: every offset, end and footprint
   the planner computes is bounded by that sum, so its unchecked [int64]
   arithmetic cannot wrap. *)
let byte_total (spec : Spec.t) =
  let headroom = Int64.div Int64.max_int 4L in
  let alignment = (spec.alignment :> int64) in
  let add acc n =
    match acc with
    | None -> None
    | Some a ->
        let s = Int64.add a (Int64.add n alignment) in
        if Int64.compare s a < 0 || Int64.compare s headroom > 0 then None
        else Some s
  in
  let sizes = List.map (fun (b : Buffer.t) -> (b.size :> int64)) spec.buffers in
  let budgets =
    List.concat_map
      (fun (n : Node.t) -> List.map (fun b -> (b : Size.t :> int64)) n.budgets)
      spec.nodes
  in
  let capacities =
    (spec.fast_capacity :> int64)
    :: Option.fold ~none:[]
         ~some:(fun c -> [ (c : Size.t :> int64) ])
         spec.slow_capacity
  in
  List.fold_left add (Some 0L) (capacities @ sizes @ budgets) <> None

(* Smallest ready node first. Every edge runs from a producer to a consumer. *)
let kahn ~node_count (buffers : Buffer.t array) =
  let module S = Set.Make (Int) in
  let succs = Array.make node_count S.empty in
  Array.iter
    (fun (b : Buffer.t) ->
      let p = Node_id.to_int b.producer in
      List.iter
        (fun c -> succs.(p) <- S.add (Node_id.to_int c) succs.(p))
        b.consumers)
    buffers;
  let indegree = Array.make node_count 0 in
  Array.iter (S.iter (fun c -> indegree.(c) <- indegree.(c) + 1)) succs;
  let ready =
    S.of_list
      (List.filter (fun v -> indegree.(v) = 0) (List.init node_count Fun.id))
  in
  let rec go ready acc =
    match S.min_elt_opt ready with
    | None -> List.rev acc
    | Some v ->
        let ready =
          S.fold
            (fun c ready ->
              indegree.(c) <- indegree.(c) - 1;
              if indegree.(c) = 0 then S.add c ready else ready)
            succs.(v) (S.remove v ready)
        in
        go ready (v :: acc)
  in
  let order = go ready [] in
  if List.compare_length_with order node_count = 0 then
    Ok (List.map Node_id.of_int order)
  else
    let scheduled = S.of_list order in
    let stuck =
      List.find (fun v -> not (S.mem v scheduled)) (List.init node_count Fun.id)
    in
    fail (Error.Cycle (Node_id.of_int stuck))

let validate (spec : Spec.t) =
  let nodes = Array.of_list spec.nodes
  and buffers = Array.of_list spec.buffers in
  let node_count = Array.length nodes and buffer_count = Array.length buffers in
  let* () =
    guard
      (Float.is_finite spec.slow_weight && spec.slow_weight >= 0.)
      (Error.Invalid_slow_weight spec.slow_weight)
  in
  let* () =
    guard
      (Size.is_aligned ~alignment:spec.alignment spec.fast_capacity)
      (Error.Capacity_misaligned spec.fast_capacity)
  in
  let* () =
    Err.List.iter Fun.id (List.mapi (validate_node ~buffer_count) spec.nodes)
  in
  let* () =
    Err.List.iter Fun.id (List.mapi (validate_buffer ~node_count) spec.buffers)
  in
  let* () = guard (byte_total spec) Error.Byte_total_overflow in
  let temporary =
    Array.map
      (fun (b : Buffer.t) -> b.mandatory && b.consumers = [] && not b.live_out)
      buffers
  in
  let temporaries = Array.make node_count [] in
  for i = buffer_count - 1 downto 0 do
    if temporary.(i) then
      let p = Node_id.to_int buffers.(i).producer in
      temporaries.(p) <- Buffer_id.of_int i :: temporaries.(p)
  done;
  let temporary_bytes =
    Array.map
      (List.fold_left
         (fun acc b ->
           Size.add acc
             (Size.align_up ~alignment:spec.alignment
                buffers.(Buffer_id.to_int b).size))
         Size.zero)
      temporaries
  in
  let* () =
    Err.List.iter
      (fun i ->
        let least = List.hd nodes.(i).budgets in
        let reservation =
          Size.add
            (Size.align_up ~alignment:spec.alignment least)
            temporary_bytes.(i)
        in
        guard
          (Size.compare reservation spec.fast_capacity <= 0)
          (Error.Reservation_over_capacity (Node_id.of_int i)))
      (List.init node_count Fun.id)
  in
  let* kahn = kahn ~node_count buffers in
  let users = Array.make buffer_count [] in
  for v = node_count - 1 downto 0 do
    List.iter
      (fun b ->
        let i = Buffer_id.to_int b in
        users.(i) <- Node_id.of_int v :: users.(i))
      nodes.(v).operands
  done;
  Ok
    {
      spec;
      nodes;
      buffers;
      operands = Array.map (fun (n : Node.t) -> Array.of_list n.operands) nodes;
      users;
      temporary;
      temporaries;
      temporary_bytes;
      kahn;
      memo = Array.init node_count (fun _ -> Hashtbl.create 4);
    }

let node_count p = Array.length p.nodes
let buffer_count p = Array.length p.buffers
let nodes p = List.init (node_count p) Node_id.of_int
let buffers p = List.init (buffer_count p) Buffer_id.of_int
let node p v = p.nodes.(Node_id.to_int v)
let buffer p b = p.buffers.(Buffer_id.to_int b)
let fast_capacity p = p.spec.fast_capacity
let slow_capacity p = p.spec.slow_capacity
let alignment p = p.spec.alignment
let slow_weight p = p.spec.slow_weight
let is_temporary p b = p.temporary.(Buffer_id.to_int b)
let temporaries p v = p.temporaries.(Node_id.to_int v)
let temporary_bytes p v = p.temporary_bytes.(Node_id.to_int v)
let users p b = p.users.(Buffer_id.to_int b)
let min_budget p v = List.hd (node p v).budgets
let kahn_order p = p.kahn

let compute p v mask =
  let operands = p.operands.(Node_id.to_int v) in
  let resident b =
    let rec find k =
      if k = Array.length operands then false
      else if Buffer_id.equal operands.(k) b then mask land (1 lsl k) <> 0
      else find (k + 1)
    in
    find 0
  in
  let* samples =
    Err.List.map
      (fun budget ->
        let cost = p.spec.cost v ~budget ~resident in
        if Float.is_nan cost || cost = neg_infinity then
          fail (Error.Invalid_cost { node = v; budget; cost })
        else Ok (budget, cost))
      (node p v).budgets
  in
  let curve = Curve.of_samples samples in
  if Curve.is_empty curve then fail (Error.No_finite_cost v) else Ok curve

let curve p v ~resident =
  let operands = p.operands.(Node_id.to_int v) in
  let mask, _ =
    Array.fold_left
      (fun (mask, bit) b ->
        ( (if (buffer p b).mandatory || resident b then mask lor bit else mask),
          bit lsl 1 ))
      (0, 1) operands
  in
  let memo = p.memo.(Node_id.to_int v) in
  match Hashtbl.find_opt memo mask with
  | Some c -> c
  | None ->
      let c = compute p v mask in
      Hashtbl.add memo mask c;
      c
