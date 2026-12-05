(* Curves, packing, validation and orders. *)

open Memplan
open Units
open Support

let print_curve c =
  Fmt.pr "%a@."
    Fmt.(list ~sep:(any " ") (fun ppf (b, c) -> pf ppf "%a:%g" Size.pp b c))
    (Curve.corners c)

let%expect_test "a curve keeps the left corner of each step" =
  let c =
    Curve.of_samples
      [
        (size 16, 90.);
        (size 32, 50.);
        (size 64, 50.);
        (size 128, 60.);
        (size 256, 10.);
      ]
  in
  print_curve c;
  Fmt.pr "at 8: %g, at 100: %g, at 300: %g@."
    (Curve.cost_at c (size 8))
    (Curve.cost_at c (size 100))
    (Curve.cost_at c (size 300));
  let best price =
    match
      Curve.best ~fits:(fun b -> Size.compare b (size 200) <= 0) ~price c
    with
    | Some (b, _) -> Fmt.pr "price %g: %a@." price Size.pp b
    | None -> Fmt.pr "price %g: none@." price
  in
  (* 16: 90 + 16p; 32: 50 + 32p. *)
  best 0.;
  best 3.;
  print_curve (Curve.of_samples [ (size 16, infinity); (size 32, 7.) ]);
  [%expect
    {|
    16:90 32:50 256:10
    at 8: inf, at 100: 50, at 300: 10
    price 0: 32
    price 3: 16
    32:7
    |}]

let rect b first last offset sz =
  {
    Pack.Rect.buffer = buf b;
    life = { Order.Life.first = Step.of_int first; last = Step.of_int last };
    offset = Offset.of_int64 (Int64.of_int offset);
    size = size sz;
  }

let item ?limit b first last sz =
  {
    Pack.Item.buffer = buf b;
    life = { Order.Life.first = Step.of_int first; last = Step.of_int last };
    size = size sz;
    limit = Option.map (fun l -> Offset.of_int64 (Int64.of_int l)) limit;
  }

let%expect_test "best fit takes the smallest gap, aligned, under the limit" =
  let alignment = alignment 16 in
  let placed = [ rect 0 0 3 0 40; rect 1 0 3 64 32; rect 2 0 3 200 16 ] in
  let show i =
    Fmt.pr "%a@."
      Fmt.(option ~none:(any "none") Offset.pp)
      (Pack.find_offset ~alignment placed i)
  in
  (* Gaps: [40, 64) aligned to 48 holds 16; [96, 200) holds up to 104. *)
  show (item 9 1 2 16);
  show (item 9 1 2 20);
  show (item 9 1 2 120);
  show (item ~limit:120 9 1 2 20);
  show (item ~limit:120 9 1 2 120);
  (* Not live together with anything: the bottom. *)
  show (item 9 4 5 500);
  [%expect {|
    48
    96
    224
    96
    none
    0
    |}]

let%expect_test "slow packing keeps the smallest of three orders" =
  let rects =
    Pack.pack_slow ~alignment:(alignment 1)
      [ item 0 0 0 10; item 1 0 3 4; item 2 1 3 10; item 3 2 3 2 ]
  in
  List.iter (Fmt.pr "%a@." pp_rect) (List.sort compare rects);
  Fmt.pr "footprint %a@." Size.pp (Pack.footprint rects);
  [%expect
    {|
    b0 [s0, s0] @0+10
    b1 [s0, s3] @10+4
    b2 [s1, s3] @0+10
    b3 [s2, s3] @14+2
    footprint 16
    |}]

let cost _ ~budget:_ ~resident:_ = 1.

let spec ?(capacity = 256) nodes buffers =
  {
    Problem.Spec.nodes;
    buffers;
    fast_capacity = size capacity;
    slow_capacity = None;
    alignment = alignment 16;
    slow_weight = 0.;
    cost;
  }

let%expect_test "validation" =
  let check s = print_error Problem.Error.pp (Problem.validate s) in
  let two =
    [ node_spec ~operands:[ 0 ] [ 16 ]; node_spec ~operands:[] [ 16 ] ]
  in
  check (spec two [ buffer ~producer:0 ~consumers:[ 1 ] 8 ]);
  check (spec ~capacity:250 two []);
  check (spec [ node_spec ~operands:[] [ 32; 16 ] ] []);
  check (spec [ node_spec ~operands:[] [] ] []);
  check (spec [ node_spec ~operands:[ 0; 0 ] [ 16 ] ] [ buffer ~producer:0 8 ]);
  check (spec [ node_spec ~operands:[ 3 ] [ 16 ] ] []);
  check (spec two [ buffer ~producer:0 ~consumers:[ 0 ] 8 ]);
  check
    (spec two
       [
         buffer ~producer:0 ~consumers:[ 1 ] 8;
         buffer ~producer:1 ~consumers:[ 0 ] 8;
       ]);
  check (spec [ node_spec ~operands:[] [ 16 ] ] [ buffer ~producer:4 8 ]);
  check
    (spec
       [ node_spec ~operands:[] [ 240 ] ]
       [ buffer ~mandatory:true ~producer:0 17 ]);
  check
    (spec
       [ node_spec ~operands:(List.init 31 Fun.id) [ 16 ] ]
       (List.init 31 (fun _ -> buffer ~producer:0 8)));
  let huge = Size.of_int64 (Int64.div Int64.max_int 3L) in
  check
    {
      (spec
         [ node_spec ~operands:[] [ 16 ] ]
         [ { (buffer ~producer:0 0) with size = huge } ])
      with
      Problem.Spec.slow_capacity = Some huge;
    };
  [%expect
    {|
    ok
    fast capacity 250 is not a multiple of the alignment
    budgets of n0 are not strictly ascending
    n0 has no candidate budget
    n0 lists b0 twice
    unknown buffer b3
    b0 is consumed by its producer
    n0 is on a cycle
    unknown node n4
    n0's least budget and temporaries exceed fast capacity
    n0 has more than 30 operands
    byte total overflows
    |}]

let%expect_test "orders" =
  let p =
    ok Problem.Error.pp
      (Problem.validate
         (spec
            [
              node_spec ~operands:[] [ 16 ];
              node_spec ~operands:[] [ 16 ];
              node_spec ~operands:[] [ 16 ];
            ]
            [
              buffer ~producer:2 ~consumers:[ 0 ] 8;
              buffer ~producer:0 ~consumers:[ 1 ] 8;
              buffer ~live_out:true ~producer:1 8;
              buffer ~producer:2 8;
            ]))
  in
  let o = Order.kahn p in
  Fmt.pr "kahn %a@." Fmt.(list ~sep:(any " ") Node_id.pp) (Order.nodes o);
  List.iter
    (fun b -> Fmt.pr "%a %a@." Buffer_id.pp b Order.Life.pp (Order.life p o b))
    (Problem.buffers p);
  let check l =
    print_error Order.Error.pp (Order.of_list p (List.map node l))
  in
  check [ 2; 0; 1 ];
  check [ 0; 2; 1 ];
  check [ 2; 0 ];
  check [ 2; 0; 0 ];
  check [ 2; 0; 7 ];
  [%expect
    {|
    kahn n2 n0 n1
    b0 [s0, s1]
    b1 [s1, s2]
    b2 [s2, s2]
    b3 [s0, s0]
    ok
    n0 runs before its producer n2
    n1 is missing
    n0 appears twice
    unknown node n7
    |}]
