(* The planner on a hand-sized graph, and the checker against mutated plans. *)

open Memplan
open Units
open Support

(* n0 -> b0 -> n1, n2;  n1 -> b1 -> n2;  n0 -> b4 (mandatory) -> n2;
   n1 has a temporary b3; n2's output b2 is mandatory and a graph output. *)
let sizes = [| 96; 64; 32; 16; 48 |]

let cost v ~budget ~resident =
  let operands = [| [ 0 ]; [ 0; 1 ]; [ 0; 1; 2 ] |].(Node_id.to_int v) in
  let chunks = Float.ceil (256. /. Size.to_float budget) in
  (10. *. chunks)
  +. List.fold_left
       (fun acc o ->
         if resident (buf o) then acc else acc +. (float_of_int sizes.(o) /. 2.))
       0. operands

let spec ?(capacity = 256) ?slow_capacity () =
  {
    Problem.Spec.nodes =
      [
        node_spec ~operands:[ 0 ] [ 16; 64; 128 ];
        node_spec ~operands:[ 0; 1 ] [ 16; 64; 128 ];
        node_spec ~operands:[ 0; 1; 2 ] [ 16; 64 ];
      ];
    buffers =
      [
        buffer ~producer:0 ~consumers:[ 1; 2 ] 96;
        buffer ~producer:1 ~consumers:[ 2 ] 64;
        buffer ~producer:2 ~live_out:true ~mandatory:true 32;
        buffer ~producer:1 ~mandatory:true 16;
        buffer ~producer:0 ~consumers:[ 2 ] ~mandatory:true 48;
      ];
    fast_capacity = size capacity;
    slow_capacity = Option.map size slow_capacity;
    alignment = alignment 16;
    slow_weight = 0.01;
    cost;
  }

let problem ?capacity ?slow_capacity () =
  ok Problem.Error.pp (Problem.validate (spec ?capacity ?slow_capacity ()))

let planned p = Plan.Witness.plan (ok Planner.Error.pp (Planner.plan p))

let%expect_test "naive and priced plans" =
  let p = problem () in
  print_plan (Plan.Witness.plan (ok Planner.Error.pp (Planner.naive p)));
  [%expect
    {|
    s0 n0 budget=16 scratch=240 cost=208
    s1 n1 budget=16 scratch=224 b3@240 cost=240
    s2 n2 budget=16 scratch=240 cost=240
    fast b2 [s2, s2] @48+32
    fast b4 [s0, s2] @0+48
    slow b0 [s0, s2] @0+96
    slow b1 [s1, s2] @96+64
    node_cost=688 slow_footprint=160 total=689.6
    |}];
  print_plan (planned p);
  [%expect
    {|
    s0 n0 budget=64 scratch=192 cost=40
    s1 n1 budget=64 scratch=176 b3@240 cost=72
    s2 n2 budget=64 scratch=192 cost=72
    fast b0 [s0, s2] @80+96
    fast b2 [s2, s2] @48+32
    fast b4 [s0, s2] @0+48
    slow b1 [s1, s2] @0+64
    node_cost=184 slow_footprint=64 total=184.64
    |}]

let%expect_test "infeasible problems" =
  print_error Planner.Error.pp (Planner.plan (problem ~capacity:64 ()));
  print_error Planner.Error.pp (Planner.plan (problem ~slow_capacity:8 ()));
  [%expect
    {|
    infeasible: mandatory b4 does not fit fast memory
    infeasible: slow footprint 160 exceeds capacity 8
    |}]

(* Each mutation of a valid plan must be refused, for the reason named. *)
let%expect_test "the checker refuses every mutation" =
  let p = problem () in
  let plan = planned p in
  let check name mutated =
    Fmt.pr "%-22s " name;
    print_error Plan.Error.pp (Plan.check p mutated)
  in
  let rect b rects =
    List.find (fun (r : Pack.Rect.t) -> Buffer_id.equal r.buffer (buf b)) rects
  in
  let without b =
    List.filter (fun (r : Pack.Rect.t) ->
        not (Buffer_id.equal r.buffer (buf b)))
  in
  let move b (r : Pack.Rect.t) rects = r :: without b rects in
  let first_step f =
    match plan.steps with s :: rest -> f s :: rest | [] -> []
  in
  let b0 = rect 0 plan.fast and b4 = rect 4 plan.fast in
  check "unchanged" plan;
  check "order" { plan with order = List.rev plan.order };
  check "budget"
    { plan with steps = first_step (fun s -> { s with budget = size 32 }) };
  check "reservation"
    {
      plan with
      steps =
        first_step (fun s ->
            { s with scratch = Offset.add s.scratch (size 16) });
    };
  check "temporary placed"
    { plan with slow = { b0 with buffer = buf 3; size = size 16 } :: plan.slow };
  check "duplicate" { plan with slow = b0 :: plan.slow };
  check "unplaced" { plan with fast = without 2 plan.fast };
  check "mandatory in slow"
    {
      plan with
      fast = without 4 plan.fast;
      slow = { b4 with offset = Offset.of_int64 64L } :: plan.slow;
    };
  check "shape" { plan with fast = move 0 { b0 with size = size 80 } plan.fast };
  check "misaligned"
    {
      plan with
      fast = move 0 { b0 with offset = Offset.add b0.offset (size 8) } plan.fast;
    };
  check "above reservation"
    {
      plan with
      fast = move 4 { b4 with offset = Offset.of_int64 160L } plan.fast;
    };
  check "overlap"
    { plan with fast = move 4 { b4 with offset = b0.offset } plan.fast };
  check "cost"
    { plan with steps = first_step (fun s -> { s with cost = s.cost +. 1. }) };
  check "node cost" { plan with node_cost = plan.node_cost +. 1. };
  check "footprint" { plan with slow_footprint = size 0 };
  check "total" { plan with total = plan.total -. 1. };
  [%expect
    {|
    unchanged              ok
    order                  n1 runs before its producer n0
    budget                 budget of n0 is not a candidate
    reservation            reservation of n0 does not match its budget
    temporary placed       temporary b3 is placed
    duplicate              b0 placed twice
    unplaced               b2 is not placed
    mandatory in slow      mandatory b4 in slow memory
    shape                  b0 has the wrong lifetime or size
    misaligned             b0 is misaligned
    above reservation      b4 reaches into the reservation at s0
    overlap                b4 and b0 overlap in fast memory
    cost                   cost of n0 does not recompute
    node cost              node cost does not recompute
    footprint              slow footprint does not recompute
    total                  total does not recompute
    |}]
