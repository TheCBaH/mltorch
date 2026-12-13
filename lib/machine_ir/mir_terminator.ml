(* How a generic block ends. *)
type t =
  | Branch of Mir_branch.t
  | Fail of Mir_fail.t
  | Jump of Mir_edge.t
  | Return of Mir_return.t

let edges = function
  | Branch { Mir_branch.then_; else_; _ } -> [ then_; else_ ]
  | Jump e -> [ e ]
  | Fail _ | Return _ -> []

let successors t =
  List.map (fun (e : Mir_edge.t) -> e.Mir_edge.target) (edges t)

(* Value operands, edge arguments and order states included. *)
let operands = function
  | Branch { Mir_branch.cond; then_; else_ } ->
      (cond :: Mir_edge.operands then_) @ Mir_edge.operands else_
  | Fail { Mir_fail.payload; order; _ } -> payload @ [ order ]
  | Jump e -> Mir_edge.operands e
  | Return { Mir_return.values; order } -> values @ [ order ]

(* Each value operand and edge argument through [f]; order states are kept. *)
let map_values f t =
  let edge (e : Mir_edge.t) =
    { e with Mir_edge.args = List.map f e.Mir_edge.args }
  in
  match t with
  | Branch { Mir_branch.cond; then_; else_ } ->
      Branch
        { Mir_branch.cond = f cond; then_ = edge then_; else_ = edge else_ }
  | Fail fl ->
      Fail { fl with Mir_fail.payload = List.map f fl.Mir_fail.payload }
  | Jump e -> Jump (edge e)
  | Return r ->
      Return { r with Mir_return.values = List.map f r.Mir_return.values }
