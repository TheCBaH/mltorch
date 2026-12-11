(* Pointwise segments ({!Loop_ir.Loop_segment}) through the generic route: the
   transformer fixtures built with [fuse], planned binary32 for sixteen lanes,
   each bitwise against the unfused bundle's binary32 oracle under both tanh
   GELU activations. tanh GELU and its multiply become one invocation; a
   residual add or an RMS norm has nothing to fuse. *)

module T = Model_test

let%expect_test "fused transformer fixtures equal the unfused bundle" =
  let pipeline =
    Ssa_backends.Pipeline.Planned
      {
        numerics = Ssa_ir.Ssa_numerics.Fp32_ordered;
        target = Ssa_ir.Ssa_target.zve32f128;
      }
  in
  List.iter
    (fun activation ->
      List.iter
        (fun (name, g) ->
          T.check ~fuse:true ~pipeline ~activation ~oracle:T.Fp32
            ~constant:T.positive ~calls:1
            (Fmt.str "%s, %s" (Activation_policy.name activation) name)
            g)
        (T.transformer_fixtures @ Transformer_fixtures.bf16_out))
    [ Activation_policy.Approximate; Activation_policy.Reference ];
  [%expect
    {|
    approx, residual add 2x160 (1 invocations): bitwise
    approx, residual add 1x67 (1 invocations): bitwise
    approx, residual add 1x33 (1 invocations): bitwise
    approx, rms norm 2x160 (1 invocations): bitwise
    approx, rms norm 1x67 (1 invocations): bitwise
    approx, rms norm 1x33 (1 invocations): bitwise
    approx, tanh gelu mul 2x160 (1 invocations): bitwise
    approx, tanh gelu mul 1x67 (1 invocations): bitwise
    approx, tanh gelu mul 1x33 (1 invocations): bitwise
    approx, residual add bf16->bf16 2x160 (1 invocations): bitwise
    approx, residual add bf16->bf16 1x67 (1 invocations): bitwise
    approx, residual add bf16->bf16 1x33 (1 invocations): bitwise
    approx, rms norm bf16->bf16 2x160 (1 invocations): bitwise
    approx, rms norm bf16->bf16 1x67 (1 invocations): bitwise
    approx, rms norm bf16->bf16 1x33 (1 invocations): bitwise
    approx, tanh gelu mul bf16->bf16 2x160 (1 invocations): bitwise
    approx, tanh gelu mul bf16->bf16 1x67 (1 invocations): bitwise
    approx, tanh gelu mul bf16->bf16 1x33 (1 invocations): bitwise
    reference, residual add 2x160 (1 invocations): bitwise
    reference, residual add 1x67 (1 invocations): bitwise
    reference, residual add 1x33 (1 invocations): bitwise
    reference, rms norm 2x160 (1 invocations): bitwise
    reference, rms norm 1x67 (1 invocations): bitwise
    reference, rms norm 1x33 (1 invocations): bitwise
    reference, tanh gelu mul 2x160 (1 invocations): bitwise
    reference, tanh gelu mul 1x67 (1 invocations): bitwise
    reference, tanh gelu mul 1x33 (1 invocations): bitwise
    reference, residual add bf16->bf16 2x160 (1 invocations): bitwise
    reference, residual add bf16->bf16 1x67 (1 invocations): bitwise
    reference, residual add bf16->bf16 1x33 (1 invocations): bitwise
    reference, rms norm bf16->bf16 2x160 (1 invocations): bitwise
    reference, rms norm bf16->bf16 1x67 (1 invocations): bitwise
    reference, rms norm bf16->bf16 1x33 (1 invocations): bitwise
    reference, tanh gelu mul bf16->bf16 2x160 (1 invocations): bitwise
    reference, tanh gelu mul bf16->bf16 1x67 (1 invocations): bitwise
    reference, tanh gelu mul bf16->bf16 1x33 (1 invocations): bitwise |}]
