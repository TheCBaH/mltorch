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
    | R.Registers.Grouped8 -> Ssa_ir.Ssa_target.zve32f128_x32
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
      ran: refused: invocation 0 (n0): publish: physical verifier: allocated fn0 bb7: target constraint: an undeclared slot
    add, four then eight:
      grouped
      ran (1 invocations): bitwise |}]

(* [Registers.auto] from each grouping's plan: groups of eight first, except
   where only groups of four give a sum several accumulators (a relaxed RMS
   norm of sixty-seven terms, one accumulator across thirty-two lanes) *)
let%expect_test "the automatic order follows the plans' accumulators" =
  List.iter
    (fun (name, numerics) ->
      List.iter
        (fun (rows, hidden) ->
          let g =
            Machine_model_test.Transformer_fixtures.rms_norm_graph ~narrow:false
              ~rows ~hidden ()
          in
          List.iter
            (fun inv ->
              let order =
                R.Registers.auto ~reassociated:(fun r ->
                    match
                      Ssa_backends.plan ~numerics
                        ~target:
                          (match r with
                          | R.Registers.Grouped8 ->
                              Ssa_ir.Ssa_target.zve32f128_x32
                          | R.Registers.Grouped | R.Registers.Single ->
                              Ssa_ir.Ssa_target.zve32f128)
                        inv
                    with
                    | Ok p -> Ssa_ir.Ssa_vector_sum.reassociated p.sums
                    | Error e -> failwith e)
              in
              Fmt.pr "%s %dx%d: %s@." name rows hidden
                (String.concat ", " (List.map R.Registers.name order)))
            (T.bundle g).Loop_ir.Loop_bundle.invocations)
        [ (1, 33); (1, 67); (2, 160) ])
    [
      ("ordered", Ssa_ir.Ssa_numerics.Fp32_ordered);
      ("relaxed", Ssa_ir.Ssa_numerics.Simd_fp32_relaxed);
    ];
  [%expect
    {|
    ordered 1x33: grouped8, grouped, single
    ordered 1x67: grouped8, grouped, single
    ordered 2x160: grouped8, grouped, single
    relaxed 1x33: grouped8, grouped, single
    relaxed 1x67: grouped, grouped8, single
    relaxed 2x160: grouped8, grouped, single |}]
