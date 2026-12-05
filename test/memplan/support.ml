(* Builders and printers shared by the memplan tests. *)

open Memplan
open Units

let size n = Size.of_int64 (Int64.of_int n)
let node i = Node_id.of_int i
let buf i = Buffer_id.of_int i

let alignment n =
  match Alignment.of_int64 (Int64.of_int n) with
  | Some a -> a
  | None -> invalid_arg "alignment"

let buffer ?(consumers = []) ?(live_out = false) ?(mandatory = false) ~producer
    n =
  {
    Problem.Buffer.size = size n;
    producer = node producer;
    consumers = List.map node consumers;
    live_out;
    mandatory;
  }

let node_spec ~operands budgets =
  {
    Problem.Node.operands = List.map buf operands;
    budgets = List.map size budgets;
  }

let ok pp_error = function
  | Ok x -> x
  | Error e -> Fmt.failwith "%a" (Err.Error.pp_kind pp_error) e

let print_error pp_error = function
  | Ok _ -> Fmt.pr "ok@."
  | Error e -> Fmt.pr "%a@." (Err.Error.pp_kind pp_error) e

let pp_rect ppf (r : Pack.Rect.t) =
  Fmt.pf ppf "%a %a @%a+%a" Buffer_id.pp r.buffer Order.Life.pp r.life Offset.pp
    r.offset Size.pp r.size

let print_plan (p : Plan.t) =
  List.iteri
    (fun s (st : Plan.Step_plan.t) ->
      Fmt.pr "s%d %a budget=%a scratch=%a%a cost=%g@." s Node_id.pp st.node
        Size.pp st.budget Offset.pp st.scratch
        Fmt.(
          list ~sep:nop (fun ppf (b, o) ->
              pf ppf " %a@%a" Buffer_id.pp b Offset.pp o))
        st.temporaries st.cost)
    p.steps;
  List.iter (Fmt.pr "fast %a@." pp_rect) p.fast;
  List.iter (Fmt.pr "slow %a@." pp_rect) p.slow;
  Fmt.pr "node_cost=%g slow_footprint=%a total=%g@." p.node_cost Size.pp
    p.slow_footprint p.total

(* splitmix64: each draw returns a value and the next state. [int64] only, so
   the same draws come out under js_of_ocaml. *)
module Rng = struct
  type t = int64

  let next (s : t) =
    let s = Int64.add s 0x9E3779B97F4A7C15L in
    let z = s in
    let z =
      Int64.mul
        (Int64.logxor z (Int64.shift_right_logical z 30))
        0xBF58476D1CE4E5B9L
    in
    let z =
      Int64.mul
        (Int64.logxor z (Int64.shift_right_logical z 27))
        0x94D049BB133111EBL
    in
    (Int64.logxor z (Int64.shift_right_logical z 31), s)

  (* Uniform in [lo, hi]. *)
  let int lo hi s =
    let z, s = next s in
    (lo + Int64.to_int (Int64.unsigned_rem z (Int64.of_int (hi - lo + 1))), s)

  let float s =
    let z, s = next s in
    (Int64.to_float (Int64.shift_right_logical z 11) *. 0x1p-53, s)
end
