module C = Machine_rivet_riscv32_coral.Rv32_mir_coral
module S = Machine_rivet_riscv32_coral_vme_test.Sdpa_composition

let config =
  {
    C.Config.dir = Sys.getenv "CORALNPU_DATA";
    configuration = "vme-core-mini-axi";
    deadline = 3600.;
    flags = [ "--cycles=500000000" ];
  }

let%expect_test "the per-op composition of Sdpa at 64x64" =
  S.run config ~tq:64 ~tk:64 ~d:64;
  [%expect
    {|
    sdpa composition 64x64 d64 (5 invocations): bitwise
      cycles 325923 = 11606 + 11334 + 258137 + 14406 + 30440 |}]

let%expect_test "generated exp and softmax cycles per element at 64x64" =
  Machine_rivet_riscv32_coral_vme_test.Exp_softmax.run config
    ~sizes:[ (64, 64) ];
  [%expect
    {|
    exp 64x64, planned (1 invocations): bitwise
      cycles 123207, 30.1 per element
    softmax over C 64x64, planned (1 invocations): bitwise
      cycles 258137, 63.0 per element
    softmax over W 64x64, planned (1 invocations): bitwise
      cycles 264270, 64.5 per element
    exp 64x64, forced vector (1 invocations): bitwise
      cycles 123207, 30.1 per element
    softmax over C 64x64, forced vector (1 invocations): bitwise
      cycles 258137, 63.0 per element
    softmax over W 64x64, forced vector (1 invocations): bitwise
      cycles 264270, 64.5 per element |}]
