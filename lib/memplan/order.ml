open Units

type t = { nodes : Node_id.t array; step_of : Step.t array }

module Edge = struct
  type t = { producer : Node_id.t; consumer : Node_id.t }
end

module Error = struct
  type t =
    | Dependency_violated of Edge.t
    | Duplicate_node of Node_id.t
    | Missing_node of Node_id.t
    | Unknown_node of Node_id.t

  let pp ppf = function
    | Dependency_violated { producer; consumer } ->
        Fmt.pf ppf "%a runs before its producer %a" Node_id.pp consumer
          Node_id.pp producer
    | Duplicate_node v -> Fmt.pf ppf "%a appears twice" Node_id.pp v
    | Missing_node v -> Fmt.pf ppf "%a is missing" Node_id.pp v
    | Unknown_node v -> Fmt.pf ppf "unknown node %a" Node_id.pp v
end

let ( let* ) = Result.bind
let fail e = Err.fail ~pos:__POS__ ~pp_error:Error.pp e
let guard ok e = if ok then Ok () else fail e

let make nodes =
  let nodes = Array.of_list nodes in
  let step_of = Array.make (Array.length nodes) (Step.of_int 0) in
  Array.iteri (fun s v -> step_of.(Node_id.to_int v) <- Step.of_int s) nodes;
  { nodes; step_of }

let of_list problem nodes =
  let count = Problem.node_count problem in
  let seen = Array.make count false in
  let* () =
    Err.List.iter
      (fun v ->
        let i = Node_id.to_int v in
        let* () = guard (i < count) (Error.Unknown_node v) in
        let* () = guard (not seen.(i)) (Error.Duplicate_node v) in
        seen.(i) <- true;
        Ok ())
      nodes
  in
  let* () =
    Err.List.iter
      (fun v -> guard seen.(Node_id.to_int v) (Error.Missing_node v))
      (Problem.nodes problem)
  in
  let order = make nodes in
  let* () =
    Err.List.iter
      (fun b ->
        let { Problem.Buffer.producer; consumers; _ } =
          Problem.buffer problem b
        in
        let p = order.step_of.(Node_id.to_int producer) in
        Err.List.iter
          (fun consumer ->
            guard
              (Step.compare p order.step_of.(Node_id.to_int consumer) < 0)
              (Error.Dependency_violated { producer; consumer }))
          consumers)
      (Problem.buffers problem)
  in
  Ok order

let kahn problem = make (Problem.kahn_order problem)
let nodes o = Array.to_list o.nodes
let length o = Array.length o.nodes
let steps o = List.init (length o) Step.of_int
let step o v = o.step_of.(Node_id.to_int v)
let node_at o s = o.nodes.(Step.to_int s)

module Life = struct
  type t = { first : Step.t; last : Step.t }

  let equal a b = Step.equal a.first b.first && Step.equal a.last b.last

  let overlaps a b =
    Step.compare a.first b.last <= 0 && Step.compare b.first a.last <= 0

  let mem s l = Step.compare l.first s <= 0 && Step.compare s l.last <= 0

  let steps l =
    List.init
      (Step.to_int l.last - Step.to_int l.first + 1)
      (fun k -> Step.of_int (Step.to_int l.first + k))

  let pp ppf l = Fmt.pf ppf "[%a, %a]" Step.pp l.first Step.pp l.last
end

let life problem o b =
  let { Problem.Buffer.producer; consumers; live_out; _ } =
    Problem.buffer problem b
  in
  let first = step o producer in
  let last =
    if live_out then Step.of_int (length o - 1)
    else
      List.fold_left
        (fun acc c ->
          let s = step o c in
          if Step.compare s acc > 0 then s else acc)
        first consumers
  in
  { Life.first; last }
