(* Softmax's reused exponential against its original definition on RV32 under
   qemu: ordered binary32 on the scalar unit and Zve32f at VLEN 128 and 1024.
   See {!Machine_model_test.Softmax_reuse}. *)

module S = Machine_model_test.Softmax_reuse
module R = Machine_rivet_riscv32_mir.Rv32_mir_route
open Model_pipelines

let%expect_test "softmax's two definitions under qemu" =
  S.check ~route:(R.route ()) ~pipeline:fp32_scalar "scalar";
  List.iter
    (fun vlen ->
      S.check
        ~route:(R.route ~cpu:(cpu vlen) ())
        ~pipeline:zve32f
        (Fmt.str "zve32f vlen %d" vlen))
    [ 128; 1024 ];
  [%expect
    {|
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
    zve32f vlen 128, softmax over C 16x16, ordinary (1 invocations): same true, oracle true
    zve32f vlen 128, softmax over C 16x16, stress (1 invocations): same true, oracle true
    zve32f vlen 128, softmax over C 16x64, ordinary (1 invocations): same true, oracle true
    zve32f vlen 128, softmax over C 16x64, stress (1 invocations): same true, oracle true
    zve32f vlen 128, softmax over C 16x67, ordinary (1 invocations): same true, oracle true
    zve32f vlen 128, softmax over C 16x67, stress (1 invocations): same true, oracle true
    zve32f vlen 128, softmax over W 16x16, ordinary (1 invocations): same true, oracle true
    zve32f vlen 128, softmax over W 16x16, stress (1 invocations): same true, oracle true
    zve32f vlen 128, softmax over W 16x64, ordinary (1 invocations): same true, oracle true
    zve32f vlen 128, softmax over W 16x64, stress (1 invocations): same true, oracle true
    zve32f vlen 128, softmax over W 16x67, ordinary (1 invocations): same true, oracle true
    zve32f vlen 128, softmax over W 16x67, stress (1 invocations): same true, oracle true
    zve32f vlen 128, softmax over C 16x1, ordinary (1 invocations): same true, oracle true
    zve32f vlen 128, softmax over C 16x1, stress (1 invocations): same true, oracle true
    zve32f vlen 128, softmax over W 1x16, ordinary (1 invocations): same true, oracle true
    zve32f vlen 128, softmax over W 1x16, stress (1 invocations): same true, oracle true
    zve32f vlen 1024, softmax over C 16x16, ordinary (1 invocations): same true, oracle true
    zve32f vlen 1024, softmax over C 16x16, stress (1 invocations): same true, oracle true
    zve32f vlen 1024, softmax over C 16x64, ordinary (1 invocations): same true, oracle true
    zve32f vlen 1024, softmax over C 16x64, stress (1 invocations): same true, oracle true
    zve32f vlen 1024, softmax over C 16x67, ordinary (1 invocations): same true, oracle true
    zve32f vlen 1024, softmax over C 16x67, stress (1 invocations): same true, oracle true
    zve32f vlen 1024, softmax over W 16x16, ordinary (1 invocations): same true, oracle true
    zve32f vlen 1024, softmax over W 16x16, stress (1 invocations): same true, oracle true
    zve32f vlen 1024, softmax over W 16x64, ordinary (1 invocations): same true, oracle true
    zve32f vlen 1024, softmax over W 16x64, stress (1 invocations): same true, oracle true
    zve32f vlen 1024, softmax over W 16x67, ordinary (1 invocations): same true, oracle true
    zve32f vlen 1024, softmax over W 16x67, stress (1 invocations): same true, oracle true
    zve32f vlen 1024, softmax over C 16x1, ordinary (1 invocations): same true, oracle true
    zve32f vlen 1024, softmax over C 16x1, stress (1 invocations): same true, oracle true
    zve32f vlen 1024, softmax over W 1x16, ordinary (1 invocations): same true, oracle true
    zve32f vlen 1024, softmax over W 1x16, stress (1 invocations): same true, oracle true |}]
