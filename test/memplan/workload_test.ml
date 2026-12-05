(* Seeded random workloads in the shape of the planner design's demo: a chain
   of nodes, each reading recent outputs and the odd skip connection, each
   streaming a weight block from slow memory in chunks its budget sets. Every
   plan must pass the checker, and pricing must never lose to the naive plan
   or to fewer iterations. *)

open Memplan
open Units
open Support

let kib n = n * 1024

(* Node [v] produces buffer [2v] (its output, optional) and [2v + 1] (its
   temporary, mandatory). *)
let workload ~nodes ~capacity seed =
  (* Each draw takes the generator's state and returns the next one. *)
  let chance p s =
    let x, s = Rng.float s in
    (x < p, s)
  in
  let maybe draw s = function
    | false -> ([], s)
    | true ->
        let x, s = draw s in
        ([ x ], s)
  in
  let node_inputs s v =
    if v = 0 then (s, [])
    else
      let back lo hi s =
        let d, s = Rng.int lo hi s in
        (v - d, s)
      in
      let first, s = back 1 (min 6 v) s in
      let take, s = chance 0.4 s in
      let second, s = maybe (back 1 (min 6 v)) s take in
      let take, s = if v > 8 then chance 0.12 s else (false, s) in
      let skip, s = maybe (back 8 (min 30 v)) s take in
      (s, List.sort_uniq compare ((first :: second) @ skip))
  in
  let s, inputs =
    Array.fold_left_map node_inputs seed (Array.init nodes Fun.id)
  in
  let sizes lo hi s =
    Array.fold_left_map
      (fun s () ->
        let x, s = Rng.int lo hi s in
        (s, kib x))
      s (Array.make nodes ())
  in
  let s, out_size = sizes 8 160 s in
  let s, tmp_size = sizes 1 16 s in
  let _, weight = sizes 16 256 s in
  let weight = Array.map float_of_int weight in
  let consumers = Array.make nodes [] in
  Array.iteri
    (fun v ins -> List.iter (fun u -> consumers.(u) <- v :: consumers.(u)) ins)
    inputs;
  let buffers =
    List.concat
      (List.init nodes (fun v ->
           [
             buffer ~producer:v
               ~consumers:(List.rev consumers.(v))
               ~live_out:(v = nodes - 1)
               out_size.(v);
             buffer ~producer:v ~mandatory:true tmp_size.(v);
           ]))
  in
  let operands v = List.map (fun u -> 2 * u) inputs.(v) @ [ 2 * v ] in
  (* c = ceil (W / (b / 2)) chunks; inputs re-read once per chunk; 16 and 256
     bytes per ns from slow and fast memory; resident inputs make each chunk
     cheap. Stepwise, non-additive, and coupling budget with residency. *)
  let cost v ~budget ~resident =
    let v = Node_id.to_int v in
    let w = weight.(v) in
    let c = Float.ceil (w /. (Size.to_float budget /. 2.)) in
    let slow, fast =
      List.fold_left
        (fun (s, f) u ->
          let bytes = float_of_int out_size.(u) in
          if resident (buf (2 * u)) then (s, f +. bytes) else (s +. bytes, f))
        (0., 0.) inputs.(v)
    in
    let o = float_of_int out_size.(v) in
    let o_slow, o_fast = if resident (buf (2 * v)) then (0., o) else (o, 0.) in
    Float.max 0.
      (((w +. (c *. slow) +. o_slow) /. 16.)
      +. (((c *. fast) +. o_fast) /. 256.)
      -. ((slow +. fast) *. w /. 1e6))
    +. (50. *. c)
  in
  ok Problem.Error.pp
    (Problem.validate
       {
         Problem.Spec.nodes =
           List.init nodes (fun v ->
               node_spec ~operands:(operands v)
                 (List.map kib [ 16; 32; 64; 128; 256 ]));
         buffers;
         fast_capacity = size capacity;
         slow_capacity = None;
         alignment = alignment 64;
         slow_weight = 0.001;
         cost;
       })

let summary p (plan : Plan.t) =
  let resident =
    List.length
      (List.filter
         (fun (r : Pack.Rect.t) -> not (Problem.buffer p r.buffer).mandatory)
         plan.fast)
  in
  Fmt.str "total=%.0f nodes=%.0f slow=%dKiB resident=%d" plan.total
    plan.node_cost
    (Int64.to_int (Size.to_int64 plan.slow_footprint) / 1024)
    resident

let%expect_test "the demo-shaped workload" =
  let p = workload ~nodes:80 ~capacity:(kib 1024) 7L in
  let naive = Plan.Witness.plan (ok Planner.Error.pp (Planner.naive p)) in
  let priced = Plan.Witness.plan (ok Planner.Error.pp (Planner.plan p)) in
  Fmt.pr "naive  %s@.priced %s@." (summary p naive) (summary p priced);
  [%expect
    {|
    naive  total=9466182 nodes=9465188 slow=970KiB resident=0
    priced total=111748 nodes=111336 slow=402KiB resident=65 |}]

let%expect_test
    "random workloads: checked, never worse than naive or fewer iterations" =
  let seeds = List.init 24 (fun i -> Int64.of_int (1000 + i)) in
  let improved =
    List.fold_left
      (fun improved seed ->
        let nodes, _ = Rng.int 4 40 seed in
        let capacity, _ = Rng.int 2 16 (Int64.add seed 1L) in
        let p = workload ~nodes ~capacity:(kib (64 * capacity)) seed in
        let total r = (Plan.Witness.plan (ok Planner.Error.pp r)).Plan.total in
        let naive = total (Planner.naive p) in
        let few = total (Planner.plan ~params:{ iterations = 3 } p) in
        let many = total (Planner.plan p) in
        if few > naive || many > few then
          Fmt.pr "seed %Ld: naive %g, 3 iterations %g, 30 iterations %g@." seed
            naive few many;
        if many < naive then improved + 1 else improved)
      0 seeds
  in
  Fmt.pr "%d of %d improved on naive@." improved (List.length seeds);
  [%expect {| 24 of 24 improved on naive |}]
