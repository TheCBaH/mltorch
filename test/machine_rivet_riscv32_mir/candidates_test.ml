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
      ran: refused: invocation 0 (n0): publish: physical verifier: allocated fn0 bb7: target constraint: an undeclared slot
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
