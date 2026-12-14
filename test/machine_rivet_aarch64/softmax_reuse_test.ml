(* Softmax's reused exponential against its original definition, native on
   AArch64: binary64 calling the C library's exp, and ordered binary32 with
   the generated exp, scalar and NEON. See {!Machine_model_test.Softmax_reuse}. *)

module S = Machine_model_test.Softmax_reuse
module Rt = Machine_rivet_aarch64.Rivet_a64_route

let planned target =
  Ssa_backends.Pipeline.Planned
    { numerics = Ssa_ir.Ssa_numerics.Fp32_ordered; target }

let%expect_test "softmax's two definitions natively" =
  S.check
    ~route:
      (Rt.route ~runtime:Machine_rivet_aarch64.Rivet_a64_runtime.System_libm ())
    ~pipeline:Ssa_backends.Pipeline.Exact ~expected:S.reference "exact";
  List.iter
    (fun target ->
      S.check ~route:(Rt.route ()) ~pipeline:(planned target)
        target.Ssa_ir.Ssa_target.name)
    [ Ssa_ir.Ssa_target.scalar; Ssa_ir.Ssa_target.neon128 ];
  [%expect
    {|
    exact, softmax over C 16x16, ordinary (1 invocations): same true, oracle true
    exact, softmax over C 16x16, stress (1 invocations): same true, oracle true
    exact, softmax over C 16x64, ordinary (1 invocations): same true, oracle true
    exact, softmax over C 16x64, stress (1 invocations): same true, oracle true
    exact, softmax over C 16x67, ordinary (1 invocations): same true, oracle true
    exact, softmax over C 16x67, stress (1 invocations): same true, oracle true
    exact, softmax over W 16x16, ordinary (1 invocations): same true, oracle true
    exact, softmax over W 16x16, stress (1 invocations): same true, oracle true
    exact, softmax over W 16x64, ordinary (1 invocations): same true, oracle true
    exact, softmax over W 16x64, stress (1 invocations): same true, oracle true
    exact, softmax over W 16x67, ordinary (1 invocations): same true, oracle true
    exact, softmax over W 16x67, stress (1 invocations): same true, oracle true
    exact, softmax over C 16x1, ordinary (1 invocations): same true, oracle true
    exact, softmax over C 16x1, stress (1 invocations): same true, oracle true
    exact, softmax over W 1x16, ordinary (1 invocations): same true, oracle true
    exact, softmax over W 1x16, stress (1 invocations): same true, oracle true
    scalar, softmax over C 16x16, ordinary (1 invocations): same true, oracle true
    scalar, softmax over C 16x16, stress (1 invocations): same true, oracle true
    scalar, softmax over C 16x64, ordinary (1 invocations): same true, oracle true
    scalar, softmax over C 16x64, stress (1 invocations): same true, oracle true
    scalar, softmax over C 16x67, ordinary (1 invocations): same true, oracle true
    scalar, softmax over C 16x67, stress (1 invocations): same true, oracle true
    scalar, softmax over W 16x16, ordinary (1 invocations): same true, oracle true
    scalar, softmax over W 16x16, stress (1 invocations): same true, oracle true
    scalar, softmax over W 16x64, ordinary (1 invocations): same true, oracle true
    scalar, softmax over W 16x64, stress (1 invocations): same true, oracle true
    scalar, softmax over W 16x67, ordinary (1 invocations): same true, oracle true
    scalar, softmax over W 16x67, stress (1 invocations): same true, oracle true
    scalar, softmax over C 16x1, ordinary (1 invocations): same true, oracle true
    scalar, softmax over C 16x1, stress (1 invocations): same true, oracle true
    scalar, softmax over W 1x16, ordinary (1 invocations): same true, oracle true
    scalar, softmax over W 1x16, stress (1 invocations): same true, oracle true
    neon128, softmax over C 16x16, ordinary (1 invocations): same true, oracle true
    neon128, softmax over C 16x16, stress (1 invocations): same true, oracle true
    neon128, softmax over C 16x64, ordinary (1 invocations): same true, oracle true
    neon128, softmax over C 16x64, stress (1 invocations): same true, oracle true
    neon128, softmax over C 16x67, ordinary (1 invocations): same true, oracle true
    neon128, softmax over C 16x67, stress (1 invocations): same true, oracle true
    neon128, softmax over W 16x16, ordinary (1 invocations): same true, oracle true
    neon128, softmax over W 16x16, stress (1 invocations): same true, oracle true
    neon128, softmax over W 16x64, ordinary (1 invocations): same true, oracle true
    neon128, softmax over W 16x64, stress (1 invocations): same true, oracle true
    neon128, softmax over W 16x67, ordinary (1 invocations): same true, oracle true
    neon128, softmax over W 16x67, stress (1 invocations): same true, oracle true
    neon128, softmax over C 16x1, ordinary (1 invocations): same true, oracle true
    neon128, softmax over C 16x1, stress (1 invocations): same true, oracle true
    neon128, softmax over W 1x16, ordinary (1 invocations): same true, oracle true
    neon128, softmax over W 1x16, stress (1 invocations): same true, oracle true |}]
