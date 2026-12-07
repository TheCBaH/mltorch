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
      cycles 7452 -> 1459 (5.11x), instructions 4456 -> 992 (4.49x)
    softmax over H, W=32, scalar (1 invocations): bitwise
    softmax over H, W=32, zve32f128 (1 invocations): bitwise
      cycles 179137 -> 179137 (1.00x), instructions 108219 -> 108219 (1.00x)
    layer_norm over H, W=32, scalar (1 invocations): bitwise
    layer_norm over H, W=32, zve32f128 (1 invocations): bitwise
      cycles 42118 -> 42118 (1.00x), instructions 21237 -> 21237 (1.00x)
    conv, batch norm, relu to C=32, scalar (3 invocations): bitwise
    conv, batch norm, relu to C=32, zve32f128 (3 invocations): bitwise
      cycles 183499 -> 23318 (7.87x), instructions 137815 -> 19838 (6.95x)
    residual add 2x160, scalar (1 invocations): bitwise
    residual add 2x160, zve32f128 (1 invocations): bitwise
      cycles 5850 -> 868 (6.74x), instructions 3594 -> 689 (5.22x)
    residual add 1x67, scalar (1 invocations): bitwise
    residual add 1x67, zve32f128 (1 invocations): bitwise
      cycles 1271 -> 302 (4.21x), instructions 776 -> 214 (3.63x)
    residual add 1x33, scalar (1 invocations): bitwise
    residual add 1x33, zve32f128 (1 invocations): bitwise
      cycles 659 -> 186 (3.54x), instructions 402 -> 127 (3.17x)
    rms norm 2x160, scalar (1 invocations): bitwise
    rms norm 2x160, zve32f128 (1 invocations): bitwise
      cycles 11765 -> 3538 (3.33x), instructions 6524 -> 1587 (4.11x)
    rms norm 1x67, scalar (1 invocations): bitwise
    rms norm 1x67, zve32f128 (1 invocations): bitwise
      cycles 2569 -> 955 (2.69x), instructions 1412 -> 451 (3.13x)
    rms norm 1x33, scalar (1 invocations): bitwise
    rms norm 1x33, zve32f128 (1 invocations): bitwise
      cycles 1345 -> 560 (2.40x), instructions 732 -> 266 (2.75x)
    tanh gelu mul 2x160, scalar (2 invocations): bitwise
    tanh gelu mul 2x160, zve32f128 (2 invocations): bitwise
      cycles 70967 -> 13790 (5.15x), instructions 40655 -> 7321 (5.55x)
    tanh gelu mul 1x67, scalar (2 invocations): bitwise
    tanh gelu mul 1x67, zve32f128 (2 invocations): bitwise
      cycles 14958 -> 3574 (4.19x), instructions 8572 -> 1940 (4.42x)
    tanh gelu mul 1x33, scalar (2 invocations): bitwise
    tanh gelu mul 1x33, zve32f128 (2 invocations): bitwise
      cycles 7433 -> 1774 (4.19x), instructions 4269 -> 962 (4.44x)
    residual add bf16 2x160, scalar (1 invocations): bitwise
    residual add bf16 2x160, zve32f128 (1 invocations): bitwise
      cycles 7777 -> 1490 (5.22x), instructions 5199 -> 1339 (3.88x)
    residual add bf16 1x67, scalar (1 invocations): bitwise
    residual add bf16 1x67, zve32f128 (1 invocations): bitwise
      cycles 1673 -> 446 (3.75x), instructions 1111 -> 361 (3.08x)
    residual add bf16 1x33, scalar (1 invocations): bitwise
    residual add bf16 1x33, zve32f128 (1 invocations): bitwise
      cycles 857 -> 256 (3.35x), instructions 567 -> 199 (2.85x)
    rms norm bf16 2x160, scalar (1 invocations): bitwise
    rms norm bf16 2x160, zve32f128 (1 invocations): bitwise
      cycles 14007 -> 4737 (2.96x), instructions 8766 -> 2788 (3.14x)
    rms norm bf16 1x67, scalar (1 invocations): bitwise
    rms norm bf16 1x67, zve32f128 (1 invocations): bitwise
      cycles 3038 -> 1203 (2.53x), instructions 1881 -> 706 (2.66x)
    rms norm bf16 1x33, scalar (1 invocations): bitwise
    rms norm bf16 1x33, zve32f128 (1 invocations): bitwise
      cycles 1576 -> 671 (2.35x), instructions 963 -> 386 (2.49x)
    tanh gelu mul bf16 2x160, scalar (2 invocations): bitwise
    tanh gelu mul bf16 2x160, zve32f128 (2 invocations): bitwise
      cycles 72907 -> 15292 (4.77x), instructions 42590 -> 9291 (4.58x)
    tanh gelu mul bf16 1x67, scalar (2 invocations): bitwise
    tanh gelu mul bf16 1x67, zve32f128 (2 invocations): bitwise
      cycles 15360 -> 3894 (3.94x), instructions 8974 -> 2354 (3.81x)
    tanh gelu mul bf16 1x33, scalar (2 invocations): bitwise
    tanh gelu mul bf16 1x33, zve32f128 (2 invocations): bitwise
      cycles 7631 -> 1932 (3.95x), instructions 4467 -> 1167 (3.83x)
    residual add bf16->bf16 2x160, scalar (1 invocations): bitwise
    residual add bf16->bf16 2x160, zve32f128 (1 invocations): bitwise
      cycles 12256 -> 2711 (4.52x), instructions 11280 -> 2339 (4.82x)
    residual add bf16->bf16 1x67, scalar (1 invocations): bitwise
    residual add bf16->bf16 1x67, zve32f128 (1 invocations): bitwise
      cycles 2611 -> 726 (3.60x), instructions 2384 -> 616 (3.87x)
    residual add bf16->bf16 1x33, scalar (1 invocations): bitwise
    residual add bf16->bf16 1x33, zve32f128 (1 invocations): bitwise
      cycles 1319 -> 388 (3.40x), instructions 1194 -> 316 (3.78x)
    rms norm bf16->bf16 2x160, scalar (1 invocations): bitwise
    rms norm bf16->bf16 2x160, zve32f128 (1 invocations): bitwise
      cycles 18484 -> 5940 (3.11x), instructions 14845 -> 3789 (3.92x)
    rms norm bf16->bf16 1x67, scalar (1 invocations): bitwise
    rms norm bf16->bf16 1x67, zve32f128 (1 invocations): bitwise
      cycles 3976 -> 1488 (2.67x), instructions 3154 -> 965 (3.27x)
    rms norm bf16->bf16 1x33, scalar (1 invocations): bitwise
    rms norm bf16->bf16 1x33, zve32f128 (1 invocations): bitwise
      cycles 2038 -> 808 (2.52x), instructions 1590 -> 507 (3.14x)
    tanh gelu mul bf16->bf16 2x160, scalar (2 invocations): bitwise
    tanh gelu mul bf16->bf16 2x160, zve32f128 (2 invocations): bitwise
      cycles 77713 -> 16513 (4.71x), instructions 48991 -> 10331 (4.74x)
    tanh gelu mul bf16->bf16 1x67, scalar (2 invocations): bitwise
    tanh gelu mul bf16->bf16 1x67, zve32f128 (2 invocations): bitwise
      cycles 16365 -> 4180 (3.92x), instructions 10314 -> 2623 (3.93x)
    tanh gelu mul bf16->bf16 1x33, scalar (2 invocations): bitwise
    tanh gelu mul bf16->bf16 1x33, zve32f128 (2 invocations): bitwise
      cycles 8126 -> 2066 (3.93x), instructions 5127 -> 1292 (3.97x) |}]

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
      cycles 195948 -> 38325 (5.11x), instructions 89606 -> 29813 (3.01x); 0.188 -> 0.962 ops/cycle
    linear 9x32 k64 bias, scalar (1 invocations): bitwise
    linear 9x32 k64 bias, zve32f128 (1 invocations): bitwise
      cycles 197694 -> 38560 (5.13x), instructions 90049 -> 29940 (3.01x); 0.186 -> 0.956 ops/cycle
    linear 7x29 k63 bias, scalar (1 invocations): bitwise
    linear 7x29 k63 bias, zve32f128 (1 invocations): bitwise
      cycles 140606 -> 75607 (1.86x), instructions 65021 -> 41175 (1.58x); 0.182 -> 0.338 ops/cycle
    bmm 1x9x32 k64, scalar (1 invocations): bitwise
    bmm 1x9x32 k64, zve32f128 (1 invocations): bitwise
      cycles 199836 -> 27737 (7.20x), instructions 93854 -> 24475 (3.83x); 0.184 -> 1.329 ops/cycle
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
      cycles 38325 -> 34867 (1.10x); 0.962 -> 1.057 ops/cycle
    linear 9x32 k64 bias, ordered (1 invocations): bitwise
    linear 9x32 k64 bias, contracted (1 invocations): bitwise
      cycles 38560 -> 35104 (1.10x); 0.956 -> 1.050 ops/cycle
    linear 7x29 k63 bias, ordered (1 invocations): bitwise
    linear 7x29 k63 bias, contracted (1 invocations): bitwise
      cycles 75607 -> 55763 (1.36x); 0.338 -> 0.459 ops/cycle
    bmm 1x9x32 k64, ordered (1 invocations): bitwise
    bmm 1x9x32 k64, contracted (1 invocations): bitwise
      cycles 27737 -> 24141 (1.15x); 1.329 -> 1.527 ops/cycle
    bmm 3x7x29 k63, ordered (1 invocations): bitwise
    bmm 3x7x29 k63, contracted (1 invocations): bitwise
      cycles 233273 -> 160255 (1.46x); 0.329 -> 0.479 ops/cycle |}]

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
      cycles 1459 -> 730 (2.00x)
    conv, batch norm, relu to C=32, ordered, m1 (3 invocations): bitwise
    conv, batch norm, relu to C=32, ordered, m4 (3 invocations): bitwise
      cycles 23318 -> 19539 (1.19x)
    linear 9x32 k64, ordered, m1 (1 invocations): bitwise
    linear 9x32 k64, ordered, m4 (1 invocations): bitwise
      cycles 38325 -> 25000 (1.53x)
    linear 9x32 k64 bias, ordered, m1 (1 invocations): bitwise
    linear 9x32 k64 bias, ordered, m4 (1 invocations): bitwise
      cycles 38560 -> 25131 (1.53x)
    linear 7x29 k63 bias, ordered, m1 (1 invocations): bitwise
    linear 7x29 k63 bias, ordered, m4 (1 invocations): bitwise
      cycles 75607 -> 54638 (1.38x)
    bmm 1x9x32 k64, ordered, m1 (1 invocations): bitwise
    bmm 1x9x32 k64, ordered, m4 (1 invocations): bitwise
      cycles 27737 -> 14942 (1.86x)
    bmm 3x7x29 k63, ordered, m1 (1 invocations): bitwise
    bmm 3x7x29 k63, ordered, m4 (1 invocations): bitwise
      cycles 233273 -> 165190 (1.41x)
    relu then add over C=32, contracted, m1 (2 invocations): bitwise
    relu then add over C=32, contracted, m4 (2 invocations): bitwise
      cycles 1459 -> 730 (2.00x)
    conv, batch norm, relu to C=32, contracted, m1 (3 invocations): bitwise
    conv, batch norm, relu to C=32, contracted, m4 (3 invocations): bitwise
      cycles 21608 -> 19581 (1.10x)
    linear 9x32 k64, contracted, m1 (1 invocations): bitwise
    linear 9x32 k64, contracted, m4 (1 invocations): bitwise
      cycles 34867 -> 38010 (0.92x)
    linear 9x32 k64 bias, contracted, m1 (1 invocations): bitwise
    linear 9x32 k64 bias, contracted, m4 (1 invocations): bitwise
      cycles 35104 -> 31601 (1.11x)
    linear 7x29 k63 bias, contracted, m1 (1 invocations): bitwise
    linear 7x29 k63 bias, contracted, m4 (1 invocations): bitwise
      cycles 55763 -> 51180 (1.09x)
    bmm 1x9x32 k64, contracted, m1 (1 invocations): bitwise
    bmm 1x9x32 k64, contracted, m4 (1 invocations): bitwise
      cycles 24141 -> 18255 (1.32x)
    bmm 3x7x29 k63, contracted, m1 (1 invocations): bitwise
    bmm 3x7x29 k63, contracted, m4 (1 invocations): bitwise
      cycles 160255 -> 147484 (1.09x) |}]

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
      cycles 34867 -> 9238 (3.77x); 1.057 -> 3.990 ops/cycle
    linear 9x32 k64 bias, loops (1 invocations): bitwise
    linear 9x32 k64 bias, generated (1 invocations): bitwise
      cycles 35104 -> 8568 (4.10x); 1.050 -> 4.303 ops/cycle
    linear 7x29 k63 bias, loops (1 invocations): bitwise
    linear 7x29 k63 bias, generated (1 invocations): bitwise
      cycles 55763 -> 7462 (7.47x); 0.459 -> 3.428 ops/cycle
    bmm 1x9x32 k64, loops (1 invocations): bitwise
    bmm 1x9x32 k64, generated (1 invocations): bitwise
      cycles 24141 -> 3903 (6.19x); 1.527 -> 9.445 ops/cycle
    bmm 3x7x29 k63, loops (1 invocations): bitwise
    bmm 3x7x29 k63, generated (1 invocations): bitwise
      cycles 160255 -> 10518 (15.24x); 0.479 -> 7.295 ops/cycle |}]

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
      cycles 302 -> 218 (1.39x)
    residual add 1x33, m1 (1 invocations): bitwise
    residual add 1x33, m4 (1 invocations): bitwise
      cycles 186 -> 144 (1.29x)
    rms norm 2x160, m1 (1 invocations): bitwise
    rms norm 2x160, m4 (1 invocations): bitwise
      cycles 3538 -> 2065 (1.71x)
    rms norm 1x67, m1 (1 invocations): bitwise
    rms norm 1x67, m4 (1 invocations): bitwise
      cycles 955 -> 651 (1.47x)
    rms norm 1x33, m1 (1 invocations): bitwise
    rms norm 1x33, m4 (1 invocations): bitwise
      cycles 560 -> 401 (1.40x)
    tanh gelu mul 2x160, m1 (2 invocations): bitwise
    tanh gelu mul 2x160, m4 (2 invocations): bitwise
      cycles 13790 -> 9447 (1.46x)
    tanh gelu mul 1x67, m1 (2 invocations): bitwise
    tanh gelu mul 1x67, m4 (2 invocations): bitwise
      cycles 3574 -> 2703 (1.32x)
    tanh gelu mul 1x33, m1 (2 invocations): bitwise
    tanh gelu mul 1x33, m4 (2 invocations): bitwise
      cycles 1774 -> 1337 (1.33x)
    residual add bf16 2x160, m1 (1 invocations): bitwise
    residual add bf16 2x160, m4 (1 invocations): bitwise
      cycles 1490 -> 690 (2.16x)
    residual add bf16 1x67, m1 (1 invocations): bitwise
    residual add bf16 1x67, m4 (1 invocations): bitwise
      cycles 446 -> 286 (1.56x)
    residual add bf16 1x33, m1 (1 invocations): bitwise
    residual add bf16 1x33, m4 (1 invocations): bitwise
      cycles 256 -> 176 (1.45x)
    rms norm bf16 2x160, m1 (1 invocations): bitwise
    rms norm bf16 2x160, m4 (1 invocations): bitwise
      cycles 4737 -> 2431 (1.95x)
    rms norm bf16 1x67, m1 (1 invocations): bitwise
    rms norm bf16 1x67, m4 (1 invocations): bitwise
      cycles 1203 -> 743 (1.62x)
    rms norm bf16 1x33, m1 (1 invocations): bitwise
    rms norm bf16 1x33, m4 (1 invocations): bitwise
      cycles 671 -> 441 (1.52x)
    tanh gelu mul bf16 2x160, m1 (2 invocations): bitwise
    tanh gelu mul bf16 2x160, m4 (2 invocations): bitwise
      cycles 15292 -> 9929 (1.54x)
    tanh gelu mul bf16 1x67, m1 (2 invocations): bitwise
    tanh gelu mul bf16 1x67, m4 (2 invocations): bitwise
      cycles 3894 -> 2819 (1.38x)
    tanh gelu mul bf16 1x33, m1 (2 invocations): bitwise
    tanh gelu mul bf16 1x33, m4 (2 invocations): bitwise
      cycles 1932 -> 1393 (1.39x)
    residual add bf16->bf16 2x160, m1 (1 invocations): bitwise
    residual add bf16->bf16 2x160, m4 (1 invocations): bitwise
      cycles 2711 -> 790 (3.43x)
    residual add bf16->bf16 1x67, m1 (1 invocations): bitwise
    residual add bf16->bf16 1x67, m4 (1 invocations): bitwise
      cycles 726 -> 348 (2.09x)
    residual add bf16->bf16 1x33, m1 (1 invocations): bitwise
    residual add bf16->bf16 1x33, m4 (1 invocations): bitwise
      cycles 388 -> 200 (1.94x)
    rms norm bf16->bf16 2x160, m1 (1 invocations): bitwise
    rms norm bf16->bf16 2x160, m4 (1 invocations): bitwise
      cycles 5940 -> 2531 (2.35x)
    rms norm bf16->bf16 1x67, m1 (1 invocations): bitwise
    rms norm bf16->bf16 1x67, m4 (1 invocations): bitwise
      cycles 1488 -> 807 (1.84x)
    rms norm bf16->bf16 1x33, m1 (1 invocations): bitwise
    rms norm bf16->bf16 1x33, m4 (1 invocations): bitwise
      cycles 808 -> 469 (1.72x)
    tanh gelu mul bf16->bf16 2x160, m1 (2 invocations): bitwise
    tanh gelu mul bf16->bf16 2x160, m4 (2 invocations): bitwise
      cycles 16513 -> 10029 (1.65x)
    tanh gelu mul bf16->bf16 1x67, m1 (2 invocations): bitwise
    tanh gelu mul bf16->bf16 1x67, m4 (2 invocations): bitwise
      cycles 4180 -> 2884 (1.45x)
    tanh gelu mul bf16->bf16 1x33, m1 (2 invocations): bitwise
    tanh gelu mul bf16->bf16 1x33, m4 (2 invocations): bitwise
      cycles 2066 -> 1418 (1.46x) |}]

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
          measure ~registers:grouped8 Ssa_ir.Ssa_target.zve32f128_x32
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
      cycles 218 -> 208 (1.05x)
    residual add 1x33, m4 (1 invocations): bitwise
    residual add 1x33, m8 (1 invocations): bitwise
      cycles 144 -> 139 (1.04x)
    rms norm 2x160, m4 (1 invocations): bitwise
    rms norm 2x160, m8 (1 invocations): bitwise
      cycles 2065 -> 1808 (1.14x)
    rms norm 1x67, m4 (1 invocations): bitwise
    rms norm 1x67, m8 (1 invocations): bitwise
      cycles 651 -> 598 (1.09x)
    rms norm 1x33, m4 (1 invocations): bitwise
    rms norm 1x33, m8 (1 invocations): bitwise
      cycles 401 -> 374 (1.07x) |}]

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
      cycles 1440
    rms norm 1x67, m4 (1 invocations): bitwise
      cycles 561
    rms norm 1x33, m4 (1 invocations): bitwise
      cycles 751 |}]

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
            Ssa_ir.Ssa_target.zve32f128_x32 )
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
        ~oracle:(Machine_model_test.Plan_oracle.make ~pipeline)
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
      cycles 8999 -> 4789 (1.88x), the gelu kernel
    tanh gelu mul 1x67, reference (2 invocations): bitwise
    tanh gelu mul 1x67, approx (2 invocations): bitwise
      cycles 2484 -> 1301 (1.91x), the gelu kernel
    tanh gelu mul 1x33, reference (2 invocations): bitwise
    tanh gelu mul 1x33, approx (2 invocations): bitwise
      cycles 1189 -> 669 (1.78x), the gelu kernel
      cycles 12672 -> 6759 over the three shapes |}]
