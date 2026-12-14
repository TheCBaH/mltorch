(* Softmax's reused exponential against its original definition through the C
   bundle host, binary64: the Loop emitter and the SSA exact kernels against
   the per-node reference. See {!Native_test.Softmax_fixtures.check}. *)

open Softmax_reuse_common

let%expect_test "softmax's two definitions through the C host, binary64" =
  F.check ~run:(run ()) ~expected:reference "loop binary64";
  F.check
    ~run:(run ~kernel:(Ssa_backends.c ~pipeline:Ssa_backends.Pipeline.Exact) ())
    ~expected:reference "ssa exact";
  [%expect
    {|
    loop binary64, softmax over C 16x16, ordinary (1 invocations): same true, oracle true
    loop binary64, softmax over C 16x16, stress (1 invocations): same true, oracle true
    loop binary64, softmax over C 16x64, ordinary (1 invocations): same true, oracle true
    loop binary64, softmax over C 16x64, stress (1 invocations): same true, oracle true
    loop binary64, softmax over C 16x67, ordinary (1 invocations): same true, oracle true
    loop binary64, softmax over C 16x67, stress (1 invocations): same true, oracle true
    loop binary64, softmax over W 16x16, ordinary (1 invocations): same true, oracle true
    loop binary64, softmax over W 16x16, stress (1 invocations): same true, oracle true
    loop binary64, softmax over W 16x64, ordinary (1 invocations): same true, oracle true
    loop binary64, softmax over W 16x64, stress (1 invocations): same true, oracle true
    loop binary64, softmax over W 16x67, ordinary (1 invocations): same true, oracle true
    loop binary64, softmax over W 16x67, stress (1 invocations): same true, oracle true
    loop binary64, softmax over C 16x1, ordinary (1 invocations): same true, oracle true
    loop binary64, softmax over C 16x1, stress (1 invocations): same true, oracle true
    loop binary64, softmax over W 1x16, ordinary (1 invocations): same true, oracle true
    loop binary64, softmax over W 1x16, stress (1 invocations): same true, oracle true
    ssa exact, softmax over C 16x16, ordinary (1 invocations): same true, oracle true
    ssa exact, softmax over C 16x16, stress (1 invocations): same true, oracle true
    ssa exact, softmax over C 16x64, ordinary (1 invocations): same true, oracle true
    ssa exact, softmax over C 16x64, stress (1 invocations): same true, oracle true
    ssa exact, softmax over C 16x67, ordinary (1 invocations): same true, oracle true
    ssa exact, softmax over C 16x67, stress (1 invocations): same true, oracle true
    ssa exact, softmax over W 16x16, ordinary (1 invocations): same true, oracle true
    ssa exact, softmax over W 16x16, stress (1 invocations): same true, oracle true
    ssa exact, softmax over W 16x64, ordinary (1 invocations): same true, oracle true
    ssa exact, softmax over W 16x64, stress (1 invocations): same true, oracle true
    ssa exact, softmax over W 16x67, ordinary (1 invocations): same true, oracle true
    ssa exact, softmax over W 16x67, stress (1 invocations): same true, oracle true
    ssa exact, softmax over C 16x1, ordinary (1 invocations): same true, oracle true
    ssa exact, softmax over C 16x1, stress (1 invocations): same true, oracle true
    ssa exact, softmax over W 1x16, ordinary (1 invocations): same true, oracle true
    ssa exact, softmax over W 1x16, stress (1 invocations): same true, oracle true |}]
