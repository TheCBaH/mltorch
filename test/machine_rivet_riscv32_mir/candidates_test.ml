(* Register grouping chosen per invocation under qemu: [Mir_model.prepare]'s
   candidates are tried in order and the first that compiles is taken, each
   run bitwise against the binary32 oracle. The reference tanh GELU reads
   three vectors at once in its exponential, more than the two groups of
   eight allocate, so it falls back to groups of four while its pointwise
   multiply keeps groups of eight; alone, groups of eight refuse it. *)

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
