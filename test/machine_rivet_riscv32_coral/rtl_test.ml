(* The same bundles on Coral's RTL vector core (rvv-core-mini-highmem-axi):
   bitwise against the binary32 oracle, scalar and Zve32f, with the cycles and
   instructions each plan takes over its every invocation. The RTL testbench
   is cycle-accurate for the core, so these are the first measured costs of
   the Zve32f plan; qemu's timing says nothing about an RV32 core. *)

module T = Machine_model_test.Model_test
module C = Machine_rivet_riscv32_coral.Rv32_mir_coral

let config =
  {
    C.Config.dir = Sys.getenv "CORALNPU_DATA";
    configuration = "rvv-core-mini-highmem-axi";
    deadline = Deadline.seconds;
    flags = [ "--cycles=500000000" ];
  }

let measure ?(numerics = Ssa_ir.Ssa_numerics.Fp32_ordered) ?(oracle = T.Fp32)
    ?registers target name g =
  let cycles = ref 0L and retired = ref 0L in
  let on_run (o : C.Run.t) =
    cycles := Int64.add !cycles o.C.Run.mcycle;
    retired := Int64.add !retired o.C.Run.minstret
  in
  T.check
    ~route:(C.route ?registers ~on_run config)
    ~pipeline:(Ssa_backends.Pipeline.Planned { numerics; target })
    ~oracle ~constant:T.positive ~calls:1 name g;
  (!cycles, !retired)

let%expect_test "scalar and Zve32f on the RTL vector core" =
  List.iter
    (fun (name, g) ->
      let sc, si = measure Ssa_ir.Ssa_target.scalar (name ^ ", scalar") g in
      let vc, vi =
        measure Ssa_ir.Ssa_target.zve32f128 (name ^ ", zve32f128") g
      in
      Cycle_report.pr
        "  cycles %Ld -> %Ld (%.2fx), instructions %Ld -> %Ld (%.2fx)@." sc vc
        (Int64.to_float sc /. Int64.to_float vc)
        si vi
        (Int64.to_float si /. Int64.to_float vi))
    (T.vector_fixtures @ T.transformer_fixtures @ T.transformer_bf16_fixtures
   @ Machine_model_test.Transformer_fixtures.bf16_out);
  [%expect
    {|
    relu then add over C=32, scalar (2 invocations): bitwise
    relu then add over C=32, zve32f128 (2 invocations): bitwise
      cycles 7452 -> 1348 (5.53x), instructions 4456 -> 937 (4.76x)
    softmax over H, W=32, scalar (1 invocations): bitwise
    softmax over H, W=32, zve32f128 (1 invocations): bitwise
      cycles 179137 -> 179137 (1.00x), instructions 108219 -> 108219 (1.00x)
    layer_norm over H, W=32, scalar (1 invocations): bitwise
    layer_norm over H, W=32, zve32f128 (1 invocations): bitwise
      cycles 42118 -> 42118 (1.00x), instructions 21237 -> 21237 (1.00x)
    conv, batch norm, relu to C=32, scalar (3 invocations): bitwise
    conv, batch norm, relu to C=32, zve32f128 (3 invocations): bitwise
      cycles 183499 -> 23033 (7.97x), instructions 137815 -> 19783 (6.97x)
    residual add 2x160, scalar (1 invocations): bitwise
    residual add 2x160, zve32f128 (1 invocations): bitwise
      cycles 5850 -> 868 (6.74x), instructions 3594 -> 689 (5.22x)
    residual add 1x67, scalar (1 invocations): bitwise
    residual add 1x67, zve32f128 (1 invocations): bitwise
      cycles 1271 -> 303 (4.19x), instructions 776 -> 218 (3.56x)
    residual add 1x33, scalar (1 invocations): bitwise
    residual add 1x33, zve32f128 (1 invocations): bitwise
      cycles 659 -> 186 (3.54x), instructions 402 -> 127 (3.17x)
    rms norm 2x160, scalar (1 invocations): bitwise
    rms norm 2x160, zve32f128 (1 invocations): bitwise
      cycles 11765 -> 3338 (3.52x), instructions 6524 -> 1505 (4.33x)
    rms norm 1x67, scalar (1 invocations): bitwise
    rms norm 1x67, zve32f128 (1 invocations): bitwise
      cycles 2569 -> 911 (2.82x), instructions 1412 -> 440 (3.21x)
    rms norm 1x33, scalar (1 invocations): bitwise
    rms norm 1x33, zve32f128 (1 invocations): bitwise
      cycles 1345 -> 540 (2.49x), instructions 732 -> 258 (2.84x)
    tanh gelu mul 2x160, scalar (2 invocations): bitwise
    tanh gelu mul 2x160, zve32f128 (2 invocations): bitwise
      cycles 70967 -> 13250 (5.36x), instructions 40655 -> 7001 (5.81x)
    tanh gelu mul 1x67, scalar (2 invocations): bitwise
    tanh gelu mul 1x67, zve32f128 (2 invocations): bitwise
      cycles 14958 -> 3483 (4.29x), instructions 8572 -> 1843 (4.65x)
    tanh gelu mul 1x33, scalar (2 invocations): bitwise
    tanh gelu mul 1x33, zve32f128 (2 invocations): bitwise
      cycles 7433 -> 1720 (4.32x), instructions 4269 -> 930 (4.59x)
    residual add bf16 2x160, scalar (1 invocations): bitwise
    residual add bf16 2x160, zve32f128 (1 invocations): bitwise
      cycles 7777 -> 1380 (5.64x), instructions 5199 -> 1279 (4.06x)
    residual add bf16 1x67, scalar (1 invocations): bitwise
    residual add bf16 1x67, zve32f128 (1 invocations): bitwise
      cycles 1673 -> 426 (3.93x), instructions 1111 -> 363 (3.06x)
    residual add bf16 1x33, scalar (1 invocations): bitwise
    residual add bf16 1x33, zve32f128 (1 invocations): bitwise
      cycles 857 -> 245 (3.50x), instructions 567 -> 193 (2.94x)
    rms norm bf16 2x160, scalar (1 invocations): bitwise
    rms norm bf16 2x160, zve32f128 (1 invocations): bitwise
      cycles 14007 -> 4199 (3.34x), instructions 8766 -> 2334 (3.76x)
    rms norm bf16 1x67, scalar (1 invocations): bitwise
    rms norm bf16 1x67, zve32f128 (1 invocations): bitwise
      cycles 3038 -> 1109 (2.74x), instructions 1881 -> 636 (2.96x)
    rms norm bf16 1x33, scalar (1 invocations): bitwise
    rms norm bf16 1x33, zve32f128 (1 invocations): bitwise
      cycles 1576 -> 627 (2.51x), instructions 963 -> 348 (2.77x)
    tanh gelu mul bf16 2x160, scalar (2 invocations): bitwise
    tanh gelu mul bf16 2x160, zve32f128 (2 invocations): bitwise
      cycles 72907 -> 13732 (5.31x), instructions 42590 -> 7561 (5.63x)
    tanh gelu mul bf16 1x67, scalar (2 invocations): bitwise
    tanh gelu mul bf16 1x67, zve32f128 (2 invocations): bitwise
      cycles 15360 -> 3608 (4.26x), instructions 8974 -> 1985 (4.52x)
    tanh gelu mul bf16 1x33, scalar (2 invocations): bitwise
    tanh gelu mul bf16 1x33, zve32f128 (2 invocations): bitwise
      cycles 7631 -> 1776 (4.30x), instructions 4467 -> 994 (4.49x)
    residual add bf16->bf16 2x160, scalar (1 invocations): bitwise
    residual add bf16->bf16 2x160, zve32f128 (1 invocations): bitwise
      cycles 12256 -> 2611 (4.69x), instructions 11280 -> 2229 (5.06x)
    residual add bf16->bf16 1x67, scalar (1 invocations): bitwise
    residual add bf16->bf16 1x67, zve32f128 (1 invocations): bitwise
      cycles 2611 -> 728 (3.59x), instructions 2384 -> 605 (3.94x)
    residual add bf16->bf16 1x33, scalar (1 invocations): bitwise
    residual add bf16->bf16 1x33, zve32f128 (1 invocations): bitwise
      cycles 1319 -> 379 (3.48x), instructions 1194 -> 305 (3.91x)
    rms norm bf16->bf16 2x160, scalar (1 invocations): bitwise
    rms norm bf16->bf16 2x160, zve32f128 (1 invocations): bitwise
      cycles 18484 -> 5446 (3.39x), instructions 14845 -> 3268 (4.54x)
    rms norm bf16->bf16 1x67, scalar (1 invocations): bitwise
    rms norm bf16->bf16 1x67, zve32f128 (1 invocations): bitwise
      cycles 3976 -> 1408 (2.82x), instructions 3154 -> 872 (3.62x)
    rms norm bf16->bf16 1x33, scalar (1 invocations): bitwise
    rms norm bf16->bf16 1x33, zve32f128 (1 invocations): bitwise
      cycles 2038 -> 757 (2.69x), instructions 1590 -> 455 (3.49x)
    tanh gelu mul bf16->bf16 2x160, scalar (2 invocations): bitwise
    tanh gelu mul bf16->bf16 2x160, zve32f128 (2 invocations): bitwise
      cycles 77713 -> 14963 (5.19x), instructions 48991 -> 8531 (5.74x)
    tanh gelu mul bf16->bf16 1x67, scalar (2 invocations): bitwise
    tanh gelu mul bf16->bf16 1x67, zve32f128 (2 invocations): bitwise
      cycles 16365 -> 3907 (4.19x), instructions 10314 -> 2228 (4.63x)
    tanh gelu mul bf16->bf16 1x33, scalar (2 invocations): bitwise
    tanh gelu mul bf16->bf16 1x33, zve32f128 (2 invocations): bitwise
      cycles 8126 -> 1911 (4.25x), instructions 5127 -> 1112 (4.61x) |}]

(* The matrix products on the same core: whole-invocation cycles, and the
   rate in operations a cycle (a multiply-add is two) against the peak
   suite's RVV FP32 GEMM burst of 9.9 at C[9,32], K=64. *)
let%expect_test "matrix products on the RTL vector core" =
  List.iter
    (fun (name, g, macs) ->
      let sc, si = measure Ssa_ir.Ssa_target.scalar (name ^ ", scalar") g in
      let vc, vi =
        measure Ssa_ir.Ssa_target.zve32f128 (name ^ ", zve32f128") g
      in
      let rate c = 2. *. float_of_int macs /. Int64.to_float c in
      Cycle_report.pr
        "  cycles %Ld -> %Ld (%.2fx), instructions %Ld -> %Ld (%.2fx); %.3f -> \
         %.3f ops/cycle@."
        sc vc
        (Int64.to_float sc /. Int64.to_float vc)
        si vi
        (Int64.to_float si /. Int64.to_float vi)
        (rate sc) (rate vc))
    (List.map
       (fun (name, g) -> (name, g, T.contraction_macs g))
       T.contraction_fixtures);
  [%expect
    {|
    linear 9x32 k64, scalar (1 invocations): bitwise
    linear 9x32 k64, zve32f128 (1 invocations): bitwise
      cycles 195948 -> 31122 (6.30x), instructions 89606 -> 25715 (3.48x); 0.188 -> 1.184 ops/cycle
    linear 9x32 k64 bias, scalar (1 invocations): bitwise
    linear 9x32 k64 bias, zve32f128 (1 invocations): bitwise
      cycles 197694 -> 31254 (6.33x), instructions 90049 -> 25815 (3.49x); 0.186 -> 1.179 ops/cycle
    linear 7x29 k63 bias, scalar (1 invocations): bitwise
    linear 7x29 k63 bias, zve32f128 (1 invocations): bitwise
      cycles 140606 -> 75607 (1.86x), instructions 65021 -> 41175 (1.58x); 0.182 -> 0.338 ops/cycle
    bmm 1x9x32 k64, scalar (1 invocations): bitwise
    bmm 1x9x32 k64, zve32f128 (1 invocations): bitwise
      cycles 199836 -> 25673 (7.78x), instructions 93854 -> 22428 (4.18x); 0.184 -> 1.436 ops/cycle
    bmm 3x7x29 k63, scalar (1 invocations): bitwise
    bmm 3x7x29 k63, zve32f128 (1 invocations): bitwise
      cycles 427351 -> 233273 (1.83x), instructions 203759 -> 127809 (1.59x); 0.180 -> 0.329 ops/cycle |}]

(* The contracted policy's fused accumulation ([vfmacc.vv]) against the
   ordered Zve32f plan on the same core: bitwise against each policy's own
   oracle, and the cycles each takes. *)
let%expect_test "matrix products: contracted against ordered Zve32f" =
  List.iter
    (fun (name, g) ->
      let oc, _ = measure Ssa_ir.Ssa_target.zve32f128 (name ^ ", ordered") g in
      let cc, _ =
        measure ~numerics:Ssa_ir.Ssa_numerics.Fp32_contracted
          ~oracle:T.Fp32_contracted Ssa_ir.Ssa_target.zve32f128
          (name ^ ", contracted") g
      in
      let rate c =
        2. *. float_of_int (T.contraction_macs g) /. Int64.to_float c
      in
      Cycle_report.pr "  cycles %Ld -> %Ld (%.2fx); %.3f -> %.3f ops/cycle@." oc
        cc
        (Int64.to_float oc /. Int64.to_float cc)
        (rate oc) (rate cc))
    T.contraction_fixtures;
  [%expect
    {|
    linear 9x32 k64, ordered (1 invocations): bitwise
    linear 9x32 k64, contracted (1 invocations): bitwise
      cycles 31122 -> 26380 (1.18x); 1.184 -> 1.397 ops/cycle
    linear 9x32 k64 bias, ordered (1 invocations): bitwise
    linear 9x32 k64 bias, contracted (1 invocations): bitwise
      cycles 31254 -> 26510 (1.18x); 1.179 -> 1.391 ops/cycle
    linear 7x29 k63 bias, ordered (1 invocations): bitwise
    linear 7x29 k63 bias, contracted (1 invocations): bitwise
      cycles 75607 -> 54678 (1.38x); 0.338 -> 0.468 ops/cycle
    bmm 1x9x32 k64, ordered (1 invocations): bitwise
    bmm 1x9x32 k64, contracted (1 invocations): bitwise
      cycles 25673 -> 20163 (1.27x); 1.436 -> 1.828 ops/cycle
    bmm 3x7x29 k63, ordered (1 invocations): bitwise
    bmm 3x7x29 k63, contracted (1 invocations): bitwise
      cycles 233273 -> 161551 (1.44x); 0.329 -> 0.475 ops/cycle |}]

(* Sixteen-lane vectors in groups of four registers (LMUL 4) against one
   register of four lanes, the same Zve32f plan: bitwise against the oracle,
   and the cycles each takes. *)
let%expect_test "register groups against single registers" =
  let grouped = Machine_rivet_riscv32_mir.Rv32_mir_route.Registers.Grouped in
  List.iter
    (fun (numerics, oracle, pname) ->
      List.iter
        (fun (name, g) ->
          let name = Fmt.str "%s, %s" name pname in
          let sc, _ =
            measure ~numerics ~oracle Ssa_ir.Ssa_target.zve32f128
              (name ^ ", m1") g
          in
          let gc, _ =
            measure ~numerics ~oracle ~registers:grouped
              Ssa_ir.Ssa_target.zve32f128 (name ^ ", m4") g
          in
          Cycle_report.pr "  cycles %Ld -> %Ld (%.2fx)@." sc gc
            (Int64.to_float sc /. Int64.to_float gc))
        (List.hd T.vector_fixtures
        :: List.nth T.vector_fixtures 3
        :: T.contraction_fixtures))
    [
      (Ssa_ir.Ssa_numerics.Fp32_ordered, T.Fp32, "ordered");
      (Ssa_ir.Ssa_numerics.Fp32_contracted, T.Fp32_contracted, "contracted");
    ];
  [%expect
    {|
    relu then add over C=32, ordered, m1 (2 invocations): bitwise
    relu then add over C=32, ordered, m4 (2 invocations): bitwise
      cycles 1348 -> 728 (1.85x)
    conv, batch norm, relu to C=32, ordered, m1 (3 invocations): bitwise
    conv, batch norm, relu to C=32, ordered, m4 (3 invocations): bitwise
      cycles 23033 -> 19365 (1.19x)
    linear 9x32 k64, ordered, m1 (1 invocations): bitwise
    linear 9x32 k64, ordered, m4 (1 invocations): bitwise
      cycles 31122 -> 20852 (1.49x)
    linear 9x32 k64 bias, ordered, m1 (1 invocations): bitwise
    linear 9x32 k64 bias, ordered, m4 (1 invocations): bitwise
      cycles 31254 -> 20907 (1.49x)
    linear 7x29 k63 bias, ordered, m1 (1 invocations): bitwise
    linear 7x29 k63 bias, ordered, m4 (1 invocations): bitwise
      cycles 75607 -> 54638 (1.38x)
    bmm 1x9x32 k64, ordered, m1 (1 invocations): bitwise
    bmm 1x9x32 k64, ordered, m4 (1 invocations): bitwise
      cycles 25673 -> 14930 (1.72x)
    bmm 3x7x29 k63, ordered, m1 (1 invocations): bitwise
    bmm 3x7x29 k63, ordered, m4 (1 invocations): bitwise
      cycles 233273 -> 165190 (1.41x)
    relu then add over C=32, contracted, m1 (2 invocations): bitwise
    relu then add over C=32, contracted, m4 (2 invocations): bitwise
      cycles 1348 -> 728 (1.85x)
    conv, batch norm, relu to C=32, contracted, m1 (3 invocations): bitwise
    conv, batch norm, relu to C=32, contracted, m4 (3 invocations): bitwise
      cycles 21161 -> 18405 (1.15x)
    linear 9x32 k64, contracted, m1 (1 invocations): bitwise
    linear 9x32 k64, contracted, m4 (1 invocations): bitwise
      cycles 26380 -> 20566 (1.28x)
    linear 9x32 k64 bias, contracted, m1 (1 invocations): bitwise
    linear 9x32 k64 bias, contracted, m4 (1 invocations): bitwise
      cycles 26510 -> 20637 (1.28x)
    linear 7x29 k63 bias, contracted, m1 (1 invocations): bitwise
    linear 7x29 k63 bias, contracted, m4 (1 invocations): bitwise
      cycles 54678 -> 51180 (1.07x)
    bmm 1x9x32 k64, contracted, m1 (1 invocations): bitwise
    bmm 1x9x32 k64, contracted, m4 (1 invocations): bitwise
      cycles 20163 -> 13942 (1.45x)
    bmm 3x7x29 k63, contracted, m1 (1 invocations): bitwise
    bmm 3x7x29 k63, contracted, m4 (1 invocations): bitwise
      cycles 161551 -> 146790 (1.10x) |}]

(* The matrix products as generated RVV functions against the planned
   Zve32f loops, both under the contracted policy: bitwise against its
   oracle, and the cycles each takes. *)
let%expect_test "generated contractions against planned loops" =
  List.iter
    (fun (name, g) ->
      let numerics = Ssa_ir.Ssa_numerics.Fp32_contracted
      and oracle = T.Fp32_contracted in
      let lc, _ =
        measure ~numerics ~oracle Ssa_ir.Ssa_target.zve32f128 (name ^ ", loops")
          g
      in
      let cycles = ref 0L in
      let on_run (o : C.Run.t) = cycles := Int64.add !cycles o.C.Run.mcycle in
      T.check ~route:(C.route ~on_run config) ~contractions:true
        ~pipeline:
          (Ssa_backends.Pipeline.Planned
             { numerics; target = Ssa_ir.Ssa_target.zve32f128 })
        ~oracle ~constant:T.positive ~calls:1 (name ^ ", generated") g;
      let rate c =
        2. *. float_of_int (T.contraction_macs g) /. Int64.to_float c
      in
      Cycle_report.pr "  cycles %Ld -> %Ld (%.2fx); %.3f -> %.3f ops/cycle@." lc
        !cycles
        (Int64.to_float lc /. Int64.to_float !cycles)
        (rate lc) (rate !cycles))
    T.contraction_fixtures;
  [%expect
    {|
    linear 9x32 k64, loops (1 invocations): bitwise
    linear 9x32 k64, generated (1 invocations): bitwise
      cycles 26380 -> 9233 (2.86x); 1.397 -> 3.993 ops/cycle
    linear 9x32 k64 bias, loops (1 invocations): bitwise
    linear 9x32 k64 bias, generated (1 invocations): bitwise
      cycles 26510 -> 8563 (3.10x); 1.391 -> 4.305 ops/cycle
    linear 7x29 k63 bias, loops (1 invocations): bitwise
    linear 7x29 k63 bias, generated (1 invocations): bitwise
      cycles 54678 -> 7452 (7.34x); 0.468 -> 3.432 ops/cycle
    bmm 1x9x32 k64, loops (1 invocations): bitwise
    bmm 1x9x32 k64, generated (1 invocations): bitwise
      cycles 20163 -> 3888 (5.19x); 1.828 -> 9.481 ops/cycle
    bmm 3x7x29 k63, loops (1 invocations): bitwise
    bmm 3x7x29 k63, generated (1 invocations): bitwise
      cycles 161551 -> 10508 (15.37x); 0.475 -> 7.302 ops/cycle |}]

(* Transformer operations with register groups: LMUL 1 against LMUL 4, with
   binary32 and bfloat16 inputs (sixteen bfloat16 lanes are half a group,
   loaded at LMUL 2 and widened at once). *)
let%expect_test "transformer operations, register groups" =
  let grouped = Machine_rivet_riscv32_mir.Rv32_mir_route.Registers.Grouped in
  List.iter
    (fun (name, g) ->
      let sc, _ = measure Ssa_ir.Ssa_target.zve32f128 (name ^ ", m1") g in
      let gc, _ =
        measure ~registers:grouped Ssa_ir.Ssa_target.zve32f128 (name ^ ", m4") g
      in
      Cycle_report.pr "  cycles %Ld -> %Ld (%.2fx)@." sc gc
        (Int64.to_float sc /. Int64.to_float gc))
    (T.transformer_fixtures @ T.transformer_bf16_fixtures
   @ Machine_model_test.Transformer_fixtures.bf16_out);
  [%expect
    {|
    residual add 2x160, m1 (1 invocations): bitwise
    residual add 2x160, m4 (1 invocations): bitwise
      cycles 868 -> 448 (1.94x)
    residual add 1x67, m1 (1 invocations): bitwise
    residual add 1x67, m4 (1 invocations): bitwise
      cycles 303 -> 193 (1.57x)
    residual add 1x33, m1 (1 invocations): bitwise
    residual add 1x33, m4 (1 invocations): bitwise
      cycles 186 -> 144 (1.29x)
    rms norm 2x160, m1 (1 invocations): bitwise
    rms norm 2x160, m4 (1 invocations): bitwise
      cycles 3338 -> 2062 (1.62x)
    rms norm 1x67, m1 (1 invocations): bitwise
    rms norm 1x67, m4 (1 invocations): bitwise
      cycles 911 -> 610 (1.49x)
    rms norm 1x33, m1 (1 invocations): bitwise
    rms norm 1x33, m4 (1 invocations): bitwise
      cycles 540 -> 395 (1.37x)
    tanh gelu mul 2x160, m1 (2 invocations): bitwise
    tanh gelu mul 2x160, m4 (2 invocations): bitwise
      cycles 13250 -> 9027 (1.47x)
    tanh gelu mul 1x67, m1 (2 invocations): bitwise
    tanh gelu mul 1x67, m4 (2 invocations): bitwise
      cycles 3483 -> 2414 (1.44x)
    tanh gelu mul 1x33, m1 (2 invocations): bitwise
    tanh gelu mul 1x33, m4 (2 invocations): bitwise
      cycles 1720 -> 1295 (1.33x)
    residual add bf16 2x160, m1 (1 invocations): bitwise
    residual add bf16 2x160, m4 (1 invocations): bitwise
      cycles 1380 -> 530 (2.60x)
    residual add bf16 1x67, m1 (1 invocations): bitwise
    residual add bf16 1x67, m4 (1 invocations): bitwise
      cycles 426 -> 214 (1.99x)
    residual add bf16 1x33, m1 (1 invocations): bitwise
    residual add bf16 1x33, m4 (1 invocations): bitwise
      cycles 245 -> 160 (1.53x)
    rms norm bf16 2x160, m1 (1 invocations): bitwise
    rms norm bf16 2x160, m4 (1 invocations): bitwise
      cycles 4199 -> 2211 (1.90x)
    rms norm bf16 1x67, m1 (1 invocations): bitwise
    rms norm bf16 1x67, m4 (1 invocations): bitwise
      cycles 1109 -> 654 (1.70x)
    rms norm bf16 1x33, m1 (1 invocations): bitwise
    rms norm bf16 1x33, m4 (1 invocations): bitwise
      cycles 627 -> 420 (1.49x)
    tanh gelu mul bf16 2x160, m1 (2 invocations): bitwise
    tanh gelu mul bf16 2x160, m4 (2 invocations): bitwise
      cycles 13732 -> 9159 (1.50x)
    tanh gelu mul bf16 1x67, m1 (2 invocations): bitwise
    tanh gelu mul bf16 1x67, m4 (2 invocations): bitwise
      cycles 3608 -> 2454 (1.47x)
    tanh gelu mul bf16 1x33, m1 (2 invocations): bitwise
    tanh gelu mul bf16 1x33, m4 (2 invocations): bitwise
      cycles 1776 -> 1316 (1.35x)
    residual add bf16->bf16 2x160, m1 (1 invocations): bitwise
    residual add bf16->bf16 2x160, m4 (1 invocations): bitwise
      cycles 2611 -> 650 (4.02x)
    residual add bf16->bf16 1x67, m1 (1 invocations): bitwise
    residual add bf16->bf16 1x67, m4 (1 invocations): bitwise
      cycles 728 -> 245 (2.97x)
    residual add bf16->bf16 1x33, m1 (1 invocations): bitwise
    residual add bf16->bf16 1x33, m4 (1 invocations): bitwise
      cycles 379 -> 186 (2.04x)
    rms norm bf16->bf16 2x160, m1 (1 invocations): bitwise
    rms norm bf16->bf16 2x160, m4 (1 invocations): bitwise
      cycles 5446 -> 2339 (2.33x)
    rms norm bf16->bf16 1x67, m1 (1 invocations): bitwise
    rms norm bf16->bf16 1x67, m4 (1 invocations): bitwise
      cycles 1408 -> 686 (2.05x)
    rms norm bf16->bf16 1x33, m1 (1 invocations): bitwise
    rms norm bf16->bf16 1x33, m4 (1 invocations): bitwise
      cycles 757 -> 449 (1.69x)
    tanh gelu mul bf16->bf16 2x160, m1 (2 invocations): bitwise
    tanh gelu mul bf16->bf16 2x160, m4 (2 invocations): bitwise
      cycles 14963 -> 9279 (1.61x)
    tanh gelu mul bf16->bf16 1x67, m1 (2 invocations): bitwise
    tanh gelu mul bf16->bf16 1x67, m4 (2 invocations): bitwise
      cycles 3907 -> 2481 (1.57x)
    tanh gelu mul bf16->bf16 1x33, m1 (2 invocations): bitwise
    tanh gelu mul bf16->bf16 1x33, m4 (2 invocations): bitwise
      cycles 1911 -> 1343 (1.42x) |}]

(* Thirty-two-lane plans in groups of eight registers (LMUL 8) against
   sixteen-lane ones at LMUL 4: the kernels whose forms need at most two
   vector groups at once (an elementwise add, RMS norm's loops). *)
let%expect_test "groups of eight" =
  let grouped = Machine_rivet_riscv32_mir.Rv32_mir_route.Registers.Grouped in
  let grouped8 = Machine_rivet_riscv32_mir.Rv32_mir_route.Registers.Grouped8 in
  List.iter
    (fun (name, g) ->
      if
        String.starts_with ~prefix:"residual add" name
        || String.starts_with ~prefix:"rms norm" name
      then
        let c4, _ =
          measure ~registers:grouped Ssa_ir.Ssa_target.zve32f128 (name ^ ", m4")
            g
        in
        let c8, _ =
          measure ~registers:grouped8 Ssa_ir.Ssa_target.zve32f128_m8
            (name ^ ", m8") g
        in
        Cycle_report.pr "  cycles %Ld -> %Ld (%.2fx)@." c4 c8
          (Int64.to_float c4 /. Int64.to_float c8))
    T.transformer_fixtures;
  [%expect
    {|
    residual add 2x160, m4 (1 invocations): bitwise
    residual add 2x160, m8 (1 invocations): bitwise
      cycles 448 -> 398 (1.13x)
    residual add 1x67, m4 (1 invocations): bitwise
    residual add 1x67, m8 (1 invocations): bitwise
      cycles 193 -> 174 (1.11x)
    residual add 1x33, m4 (1 invocations): bitwise
    residual add 1x33, m8 (1 invocations): bitwise
      cycles 144 -> 139 (1.04x)
    rms norm 2x160, m4 (1 invocations): bitwise
    rms norm 2x160, m8 (1 invocations): bitwise
      cycles 2062 -> 1707 (1.21x)
    rms norm 1x67, m4 (1 invocations): bitwise
    rms norm 1x67, m8 (1 invocations): bitwise
      cycles 610 -> 539 (1.13x)
    rms norm 1x33, m4 (1 invocations): bitwise
    rms norm 1x33, m8 (1 invocations): bitwise
      cycles 395 -> 364 (1.09x) |}]

(* RMS norm under the relaxed policy in groups of four: its scheduled sum's
   horizontal combine extracts lanes of a sixteen-lane group. The oracle is
   the policy's own schedule on the generic Machine IR route, bitwise. *)
let%expect_test "relaxed sums, register groups" =
  let grouped = Machine_rivet_riscv32_mir.Rv32_mir_route.Registers.Grouped in
  let numerics = Ssa_ir.Ssa_numerics.Simd_fp32_relaxed
  and target = Ssa_ir.Ssa_target.zve32f128 in
  let oracle =
    Machine_model_test.Plan_oracle.make
      ~pipeline:(Ssa_backends.Pipeline.Planned { numerics; target })
      ()
  in
  List.iter
    (fun (name, g) ->
      if String.starts_with ~prefix:"rms norm" name then
        let c, _ =
          measure ~numerics ~oracle ~registers:grouped target (name ^ ", m4") g
        in
        Cycle_report.pr "  cycles %Ld@." c)
    T.transformer_fixtures;
  [%expect
    {|
    rms norm 2x160, m4 (1 invocations): bitwise
      cycles 1142
    rms norm 1x67, m4 (1 invocations): bitwise
      cycles 466
    rms norm 1x33, m4 (1 invocations): bitwise
      cycles 371 |}]

(* The relaxed combine as one vector form on sums whose adjacent-pair tree is
   bit-sensitive (Machine_model_test.Lane_sum_fixtures: the pattern at every
   lane offset, a tail of one to three cells), sixteen lanes at LMUL 4 and
   thirty-two at LMUL 8, bitwise against the policy's own schedule on the
   generic route. *)
let%expect_test "relaxed lane trees" =
  List.iter
    (fun (name, lanes, g, input) ->
      let registers, target =
        if lanes = 32 then
          ( Machine_rivet_riscv32_mir.Rv32_mir_route.Registers.Grouped8,
            Ssa_ir.Ssa_target.zve32f128_m8 )
        else
          ( Machine_rivet_riscv32_mir.Rv32_mir_route.Registers.Grouped,
            Ssa_ir.Ssa_target.zve32f128 )
      in
      let pipeline =
        Ssa_backends.Pipeline.Planned
          { numerics = Ssa_ir.Ssa_numerics.Simd_fp32_relaxed; target }
      in
      T.check
        ~route:(C.route ~registers config)
        ~pipeline
        ~oracle:(Machine_model_test.Plan_oracle.make ~pipeline ())
        ~input ~calls:(lanes - 3) name g)
    Machine_model_test.Lane_sum_fixtures.cases;
  [%expect
    {|
    lane sum 64+1 (1 invocations): bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise
    lane sum 64+2 (1 invocations): bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise
    lane sum 64+3 (1 invocations): bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise
    lane sum 128+1 (1 invocations): bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise
    lane sum 128+2 (1 invocations): bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise
    lane sum 128+3 (1 invocations): bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise, bitwise |}]

(* tanh GELU's kernel window, its first invocation (the [mul] is the second),
   at LMUL 4 under the reference activation and the approximate one, each
   bitwise its own oracle: the binary32 bundle oracle, and the hand-written
   policy oracle. *)
let%expect_test "tanh GELU's kernel under the approximate activation" =
  let module A = Machine_model_test.Approx_fixtures in
  let grouped = Machine_rivet_riscv32_mir.Rv32_mir_route.Registers.Grouped in
  let kernel ?activation ~oracle name g =
    let runs = Queue.create () in
    T.check
      ~route:
        (C.route ~registers:grouped
           ~on_run:(fun (o : C.Run.t) -> Queue.add o.C.Run.mcycle runs)
           config)
      ~pipeline:
        (A.pipeline Ssa_ir.Ssa_numerics.Fp32_ordered Ssa_ir.Ssa_target.zve32f128)
      ?activation ~oracle ~input:A.wide ~calls:1 name g;
    Queue.peek runs
  in
  let total =
    List.fold_left
      (fun (r, a) (name, g) ->
        let rc = kernel ~oracle:T.Fp32 (name ^ ", reference") g in
        let ac =
          kernel ~activation:A.activation ~oracle:A.oracle (name ^ ", approx") g
        in
        Cycle_report.pr "  cycles %Ld -> %Ld (%.2fx), the gelu kernel@." rc ac
          (Int64.to_float rc /. Int64.to_float ac);
        (Int64.add r rc, Int64.add a ac))
      (0L, 0L) A.fixtures
  in
  Cycle_report.pr "  cycles %Ld -> %Ld over the three shapes@." (fst total)
    (snd total);
  [%expect
    {|
    tanh gelu mul 2x160, reference (2 invocations): bitwise
    tanh gelu mul 2x160, approx (2 invocations): bitwise
      cycles 8579 -> 4008 (2.14x), the gelu kernel
    tanh gelu mul 1x67, reference (2 invocations): bitwise
    tanh gelu mul 1x67, approx (2 invocations): bitwise
      cycles 2221 -> 1090 (2.04x), the gelu kernel
    tanh gelu mul 1x33, reference (2 invocations): bitwise
    tanh gelu mul 1x33, approx (2 invocations): bitwise
      cycles 1147 -> 579 (1.98x), the gelu kernel
      cycles 11947 -> 5677 over the three shapes |}]
