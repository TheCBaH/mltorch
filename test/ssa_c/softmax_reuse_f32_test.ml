(* Softmax's reused exponential against its original definition through the C
   bundle host, ordered binary32: the Loop emitter and the SSA planned kernels
   against the binary32 Loop oracle. See {!Native_test.Softmax_fixtures.check}. *)

open Loop_ir
open Softmax_reuse_common

let%expect_test "softmax's two definitions through the C host, binary32" =
  F.check
    ~run:
      (run ~vector:Loop_target.neon128 ~numerics:Loop_numerics.Fp32_ordered ())
    ~expected:fp32 "loop fp32";
  F.check
    ~run:
      (run ~vector:Loop_target.neon128 ~numerics:Loop_numerics.Fp32_ordered
         ~kernel:(Ssa_backends.c ~pipeline:planned)
         ())
    ~expected:fp32 "ssa planned";
  [%expect
    {|
    loop fp32, softmax over C 16x16, ordinary (1 invocations): same true, oracle true
    loop fp32, softmax over C 16x16, stress (1 invocations): same true, oracle true
    loop fp32, softmax over C 16x64, ordinary (1 invocations): same true, oracle true
    loop fp32, softmax over C 16x64, stress (1 invocations): same true, oracle true
    loop fp32, softmax over C 16x67, ordinary (1 invocations): same true, oracle true
    loop fp32, softmax over C 16x67, stress (1 invocations): same true, oracle true
    loop fp32, softmax over W 16x16, ordinary (1 invocations): same true, oracle true
    loop fp32, softmax over W 16x16, stress (1 invocations): same true, oracle true
    loop fp32, softmax over W 16x64, ordinary (1 invocations): same true, oracle true
    loop fp32, softmax over W 16x64, stress (1 invocations): same true, oracle true
    loop fp32, softmax over W 16x67, ordinary (1 invocations): same true, oracle true
    loop fp32, softmax over W 16x67, stress (1 invocations): same true, oracle true
    loop fp32, softmax over C 16x1, ordinary (1 invocations): same true, oracle true
    loop fp32, softmax over C 16x1, stress (1 invocations): same true, oracle true
    loop fp32, softmax over W 1x16, ordinary (1 invocations): same true, oracle true
    loop fp32, softmax over W 1x16, stress (1 invocations): same true, oracle true
    ssa planned, softmax over C 16x16, ordinary (1 invocations): same true, oracle true
    ssa planned, softmax over C 16x16, stress (1 invocations): same true, oracle true
    ssa planned, softmax over C 16x64, ordinary (1 invocations): same true, oracle true
    ssa planned, softmax over C 16x64, stress (1 invocations): same true, oracle true
    ssa planned, softmax over C 16x67, ordinary (1 invocations): same true, oracle true
    ssa planned, softmax over C 16x67, stress (1 invocations): same true, oracle true
    ssa planned, softmax over W 16x16, ordinary (1 invocations): same true, oracle true
    ssa planned, softmax over W 16x16, stress (1 invocations): same true, oracle true
    ssa planned, softmax over W 16x64, ordinary (1 invocations): same true, oracle true
    ssa planned, softmax over W 16x64, stress (1 invocations): same true, oracle true
    ssa planned, softmax over W 16x67, ordinary (1 invocations): same true, oracle true
    ssa planned, softmax over W 16x67, stress (1 invocations): same true, oracle true
    ssa planned, softmax over C 16x1, ordinary (1 invocations): same true, oracle true
    ssa planned, softmax over C 16x1, stress (1 invocations): same true, oracle true
    ssa planned, softmax over W 1x16, ordinary (1 invocations): same true, oracle true
    ssa planned, softmax over W 1x16, stress (1 invocations): same true, oracle true |}]
