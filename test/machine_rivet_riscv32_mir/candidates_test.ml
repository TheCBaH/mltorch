(* Register grouping chosen per invocation under qemu: [Mir_model.prepare]'s
   candidates are tried in order and the first that compiles is taken, each
   run bitwise against the binary32 oracle. The reference tanh GELU has a
   masked compare whose two vector operands outlive it, leaving the three
   groups of eight none for its result once the mask takes v0, so it falls
   back to groups of four while its pointwise multiply keeps groups of eight;
   alone, groups of eight refuse it. *)

module T = Machine_model_test.Model_test
module R = Machine_rivet_riscv32_mir.Rv32_mir_route
module Route = Machine_model.Mir_model_route.Route

let planned target =
  Ssa_backends.Pipeline.Planned
    { numerics = Ssa_ir.Ssa_numerics.Fp32_ordered; target }

(* the route, reporting the invocations it made executable *)
let candidate registers =
  let target =
    match registers with
    | R.Registers.Grouped8 -> Ssa_ir.Ssa_target.zve32f128_m8
    | R.Registers.Grouped | R.Registers.Single -> Ssa_ir.Ssa_target.zve32f128
  in
  let route =
    match R.route ~cpu:(Bf16_native_test.cpu 128) ~registers () with
    | Route.Custom c ->
        Route.Custom
          {
            c with
            exec =
              (fun ~sites g ->
                let r = c.exec ~sites g in
                if Result.is_ok r then
                  Fmt.pr "  %s@." (R.Registers.name registers);
                r);
          }
    | r -> r
  in
  (route, planned target)

let fixture name = List.assoc name T.transformer_fixtures

let%expect_test "the first candidate that compiles is taken" =
  let run label order name =
    Fmt.pr "%s:@." label;
    T.check
      ~candidates:(fun _ -> List.map candidate order)
      ~pipeline:(planned Ssa_ir.Ssa_target.zve32f128)
      ~oracle:T.Fp32 ~constant:T.positive ~calls:1 "  ran" (fixture name)
  in
  run "gelu, eight then four"
    [ R.Registers.Grouped8; R.Registers.Grouped ]
    "tanh gelu mul 1x33";
  run "gelu, eight only" [ R.Registers.Grouped8 ] "tanh gelu mul 1x33";
  run "add, four then eight"
    [ R.Registers.Grouped; R.Registers.Grouped8 ]
    "residual add 1x33";
  [%expect
    {|
    gelu, eight then four:
      grouped
      grouped8
      ran (2 invocations): bitwise
    gelu, eight only:
      grouped8
      ran: refused: invocation 0 (n0): publish: physical verifier: allocated fn0 bb2: target constraint: an undeclared slot
    add, four then eight:
      grouped
      ran (1 invocations): bitwise |}]

(* The accumulators of RMS norm's sum under each grouping's plan: one at
   LMUL 8, whose three groups two accumulators and a loaded vector exhausted
   (the zero seeding them was spilled and reloaded per row), up to four at
   LMUL 4. A sum kept in ordered chunks reports one part too; the short-sum
   test tells the two apart by value. *)
let%expect_test "each grouping's sum schedule" =
  List.iter
    (fun (rows, hidden) ->
      let g =
        Machine_model_test.Transformer_fixtures.rms_norm_graph ~narrow:false
          ~rows ~hidden ()
      in
      List.iter
        (fun inv ->
          List.iter
            (fun (name, target) ->
              match
                Ssa_backends.plan
                  ~numerics:Ssa_ir.Ssa_numerics.Simd_fp32_relaxed ~target inv
              with
              | Error e -> Fmt.pr "%dx%d %s: %s@." rows hidden name e
              | Ok p ->
                  Fmt.pr "%dx%d %s: %a@." rows hidden name
                    Fmt.(list ~sep:comma string)
                    (List.map
                       (fun (d : Ssa_ir.Ssa_vector_sum.Decision.t) ->
                         match d.outcome with
                         | Ssa_ir.Ssa_vector_sum.Decision.Scheduled { parts } ->
                             Fmt.str "%d parts" (parts :> int)
                         | Ssa_ir.Ssa_vector_sum.Decision.Kept_sequential r ->
                             Ssa_ir.Ssa_vector_sum.Reason.name r)
                       p.Ssa_ir.Ssa_plan.sums))
            [
              ("grouped8", Ssa_ir.Ssa_target.zve32f128_m8);
              ("grouped", Ssa_ir.Ssa_target.zve32f128);
            ])
        (T.bundle g).Loop_ir.Loop_bundle.invocations)
    [ (1, 33); (1, 67); (2, 160) ];
  [%expect
    {|
    1x33 grouped8: 1 parts
    1x33 grouped: 1 parts
    1x67 grouped8: 1 parts
    1x67 grouped: 2 parts
    2x160 grouped8: 1 parts
    2x160 grouped: 4 parts |}]

(* The automatic order of an ordered binary32 kernel
   ([Registers.ordered_fp32]): groups of four first only where LMUL 8 lowers
   a loop to scalar code that LMUL 4 vectorizes. An add of x to itself keeps
   groups of eight below sixteen trips (scalar at every width), takes four at
   16 to 31, where only LMUL 4 has a full vector, and eight again from 32;
   each graph runs under the order chosen, bitwise. *)
let%expect_test "the automatic order follows the plans" =
  let module F = Native_test.Graph_fixtures in
  let graph op ~h ~w () =
    F.build "order"
      Graph_builder.(
        let* x = input ~shape:(F.s 1 1 1 1 h w) () in
        match op with
        | `Add -> add x x
        | `Exp -> exp x
        | `Sigmoid -> sigmoid x
        | `Silu -> silu x
        | `Softmax axis -> softmax { Reduce.Softmax.axis } x)
  in
  let run label op ~h ~w =
    let g = graph op ~h ~w in
    let orders =
      List.map
        (fun inv -> R.Registers.ordered_fp32 ~contractions:true inv)
        (T.bundle (g ())).Loop_ir.Loop_bundle.invocations
    in
    Fmt.pr "%s %dx%d: %a@." label h w
      Fmt.(list ~sep:(any "; ") (list ~sep:(any " ") string))
      (List.map (List.map R.Registers.name) orders);
    T.check
      ~candidates:(fun inv ->
        List.map candidate (R.Registers.ordered_fp32 ~contractions:true inv))
      ~pipeline:(planned Ssa_ir.Ssa_target.zve32f128)
      ~contractions:true ~oracle:T.Fp32 ~calls:1 "  ran" g
  in
  List.iter (fun w -> run "add" `Add ~h:1 ~w) [ 4; 8; 15; 16; 17; 31; 32; 33 ];
  run "sigmoid" `Sigmoid ~h:1 ~w:16;
  run "silu" `Silu ~h:1 ~w:16;
  run "sigmoid" `Sigmoid ~h:16 ~w:64;
  run "exp" `Exp ~h:16 ~w:64;
  List.iter
    (fun (h, w) ->
      run "softmax C" (`Softmax Axis.C) ~h ~w;
      run "softmax W" (`Softmax Axis.W) ~h ~w)
    [ (16, 16); (16, 64); (16, 67) ];
  [%expect
    {|
    add 1x4: grouped8 grouped single
      grouped8
      ran (1 invocations): bitwise
    add 1x8: grouped8 grouped single
      grouped8
      ran (1 invocations): bitwise
    add 1x15: grouped8 grouped single
      grouped8
      ran (1 invocations): bitwise
    add 1x16: grouped grouped8 single
      grouped
      ran (1 invocations): bitwise
    add 1x17: grouped grouped8 single
      grouped
      ran (1 invocations): bitwise
    add 1x31: grouped grouped8 single
      grouped
      ran (1 invocations): bitwise
    add 1x32: grouped8 grouped single
      grouped8
      ran (1 invocations): bitwise
    add 1x33: grouped8 grouped single
      grouped8
      ran (1 invocations): bitwise
    sigmoid 1x16: grouped grouped8 single
      grouped
      ran (1 invocations): bitwise
    silu 1x16: grouped grouped8 single
      grouped
      ran (1 invocations): bitwise
    sigmoid 16x64: grouped8 grouped single
      grouped
      ran (1 invocations): bitwise
    exp 16x64: grouped8 grouped single
      grouped
      ran (1 invocations): bitwise
    softmax C 16x16: grouped grouped8 single
      grouped
      ran (1 invocations): bitwise
    softmax W 16x16: grouped grouped8 single
      grouped
      ran (1 invocations): bitwise
    softmax C 16x64: grouped8 grouped single
      grouped
      ran (1 invocations): bitwise
    softmax W 16x64: grouped grouped8 single
      grouped
      ran (1 invocations): bitwise
    softmax C 16x67: grouped8 grouped single
      grouped
      ran (1 invocations): bitwise
    softmax W 16x67: grouped grouped8 single
      grouped
      ran (1 invocations): bitwise |}]

(* The rule over hand-made reports: planning failures, a mixed plan and the
   lane bounds on either side. *)
let%expect_test "the order rule" =
  let module V = Ssa_ir.Ssa_vectorize in
  let decision outcome =
    {
      V.Decision.loop = Ssa_ir.Ssa_id.Region.of_int 0;
      trips = 0L;
      work = 0L;
      executions = 1L;
      ops = [];
      outcome;
    }
  in
  let short trips =
    decision
      (V.Decision.Kept_scalar
         (V.Reason.Too_short
            {
              trips;
              lanes =
                (Ssa_ir.Ssa_target.f32
                   (R.Registers.target R.Registers.Grouped8))
                  .Ssa_ir.Ssa_target.lanes;
            }))
  in
  let vector = decision V.Decision.Vectorized in
  let show label ~m8 ~m4 =
    let order =
      R.Registers.order ~vectorized:(function
        | R.Registers.Grouped8 -> m8
        | R.Registers.Grouped -> m4
        | R.Registers.Single -> None)
    in
    Fmt.pr "%s: %a@." label
      Fmt.(list ~sep:(any " ") string)
      (List.map R.Registers.name order)
  in
  let lanes r =
    Ssa_ir.Ssa_type.Lanes.to_int
      (Ssa_ir.Ssa_target.f32 (R.Registers.target r)).Ssa_ir.Ssa_target.lanes
  in
  Fmt.pr "lanes: grouped %d, grouped8 %d@."
    (lanes R.Registers.Grouped)
    (lanes R.Registers.Grouped8);
  show "15 trips" ~m8:(Some [ short 15L ]) ~m4:(Some [ vector ]);
  show "16 trips" ~m8:(Some [ short 16L ]) ~m4:(Some [ vector ]);
  show "31 trips" ~m8:(Some [ short 31L ]) ~m4:(Some [ vector ]);
  show "32 trips" ~m8:(Some [ short 32L ]) ~m4:(Some [ vector ]);
  show "16 trips, LMUL 4 scalar"
    ~m8:(Some [ short 16L ])
    ~m4:(Some [ short 16L ]);
  show "16 trips, LMUL 4 unplanned" ~m8:(Some [ short 16L ]) ~m4:None;
  show "mixed at LMUL 8" ~m8:(Some [ vector; short 16L ]) ~m4:(Some [ vector ]);
  show "LMUL 8 unplanned" ~m8:None ~m4:(Some [ vector ]);
  show "no loops" ~m8:(Some []) ~m4:(Some [ vector ]);
  [%expect
    {|
    lanes: grouped 16, grouped8 32
    15 trips: grouped8 grouped single
    16 trips: grouped grouped8 single
    31 trips: grouped grouped8 single
    32 trips: grouped8 grouped single
    16 trips, LMUL 4 scalar: grouped8 grouped single
    16 trips, LMUL 4 unplanned: grouped8 grouped single
    mixed at LMUL 8: grouped8 grouped single
    LMUL 8 unplanned: grouped8 grouped single
    no loops: grouped8 grouped single |}]
