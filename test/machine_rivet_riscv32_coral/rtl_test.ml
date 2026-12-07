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
      cycles 7452 -> 1599 (4.66x), instructions 4456 -> 1141 (3.91x)
    softmax over H, W=32, scalar (1 invocations): bitwise
    softmax over H, W=32, zve32f128 (1 invocations): bitwise
      cycles 179137 -> 179137 (1.00x), instructions 108219 -> 108219 (1.00x)
    layer_norm over H, W=32, scalar (1 invocations): bitwise
    layer_norm over H, W=32, zve32f128 (1 invocations): bitwise
      cycles 42118 -> 42118 (1.00x), instructions 21237 -> 21237 (1.00x)
    conv, batch norm, relu to C=32, scalar (3 invocations): bitwise
    conv, batch norm, relu to C=32, zve32f128 (3 invocations): bitwise
      cycles 183499 -> 23699 (7.74x), instructions 137815 -> 20356 (6.77x)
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
      cycles 11765 -> 3556 (3.31x), instructions 6524 -> 1597 (4.09x)
    rms norm 1x67, scalar (1 invocations): bitwise
    rms norm 1x67, zve32f128 (1 invocations): bitwise
      cycles 2569 -> 961 (2.67x), instructions 1412 -> 456 (3.10x)
    rms norm 1x33, scalar (1 invocations): bitwise
    rms norm 1x33, zve32f128 (1 invocations): bitwise
      cycles 1345 -> 566 (2.38x), instructions 732 -> 271 (2.70x)
    tanh gelu mul 2x160, scalar (2 invocations): bitwise
    tanh gelu mul 2x160, zve32f128 (2 invocations): bitwise
      cycles 70967 -> 17015 (4.17x), instructions 40655 -> 9660 (4.21x)
    tanh gelu mul 1x67, scalar (2 invocations): bitwise
    tanh gelu mul 1x67, zve32f128 (2 invocations): bitwise
      cycles 14958 -> 4255 (3.52x), instructions 8572 -> 2439 (3.51x)
    tanh gelu mul 1x33, scalar (2 invocations): bitwise
    tanh gelu mul 1x33, zve32f128 (2 invocations): bitwise
      cycles 7433 -> 2137 (3.48x), instructions 4269 -> 1231 (3.47x)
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
      cycles 14007 -> 4754 (2.95x), instructions 8766 -> 2798 (3.13x)
    rms norm bf16 1x67, scalar (1 invocations): bitwise
    rms norm bf16 1x67, zve32f128 (1 invocations): bitwise
      cycles 3038 -> 1209 (2.51x), instructions 1881 -> 711 (2.65x)
    rms norm bf16 1x33, scalar (1 invocations): bitwise
    rms norm bf16 1x33, zve32f128 (1 invocations): bitwise
      cycles 1576 -> 677 (2.33x), instructions 963 -> 391 (2.46x)
    tanh gelu mul bf16 2x160, scalar (2 invocations): bitwise
    tanh gelu mul bf16 2x160, zve32f128 (2 invocations): bitwise
      cycles 72907 -> 18964 (3.84x), instructions 42590 -> 12034 (3.54x)
    tanh gelu mul bf16 1x67, scalar (2 invocations): bitwise
    tanh gelu mul bf16 1x67, zve32f128 (2 invocations): bitwise
      cycles 15360 -> 4670 (3.29x), instructions 8974 -> 2937 (3.06x)
    tanh gelu mul bf16 1x33, scalar (2 invocations): bitwise
    tanh gelu mul bf16 1x33, zve32f128 (2 invocations): bitwise
      cycles 7631 -> 2346 (3.25x), instructions 4467 -> 1480 (3.02x)
    residual add bf16->bf16 2x160, scalar (1 invocations): bitwise
    residual add bf16->bf16 2x160, zve32f128 (1 invocations): bitwise
      cycles 12256 -> 3111 (3.94x), instructions 11280 -> 2579 (4.37x)
    residual add bf16->bf16 1x67, scalar (1 invocations): bitwise
    residual add bf16->bf16 1x67, zve32f128 (1 invocations): bitwise
      cycles 2611 -> 806 (3.24x), instructions 2384 -> 664 (3.59x)
    residual add bf16->bf16 1x33, scalar (1 invocations): bitwise
    residual add bf16->bf16 1x33, zve32f128 (1 invocations): bitwise
      cycles 1319 -> 428 (3.08x), instructions 1194 -> 340 (3.51x)
    rms norm bf16->bf16 2x160, scalar (1 invocations): bitwise
    rms norm bf16->bf16 2x160, zve32f128 (1 invocations): bitwise
      cycles 18484 -> 6359 (2.91x), instructions 14845 -> 4039 (3.68x)
    rms norm bf16->bf16 1x67, scalar (1 invocations): bitwise
    rms norm bf16->bf16 1x67, zve32f128 (1 invocations): bitwise
      cycles 3976 -> 1573 (2.53x), instructions 3154 -> 1018 (3.10x)
    rms norm bf16->bf16 1x33, scalar (1 invocations): bitwise
    rms norm bf16->bf16 1x33, zve32f128 (1 invocations): bitwise
      cycles 2038 -> 853 (2.39x), instructions 1590 -> 536 (2.97x)
    tanh gelu mul bf16->bf16 2x160, scalar (2 invocations): bitwise
    tanh gelu mul bf16->bf16 2x160, zve32f128 (2 invocations): bitwise
      cycles 77713 -> 20585 (3.78x), instructions 48991 -> 13314 (3.68x)
    tanh gelu mul bf16->bf16 1x67, scalar (2 invocations): bitwise
    tanh gelu mul bf16->bf16 1x67, zve32f128 (2 invocations): bitwise
      cycles 16365 -> 5036 (3.25x), instructions 10314 -> 3254 (3.17x)
    tanh gelu mul bf16->bf16 1x33, scalar (2 invocations): bitwise
    tanh gelu mul bf16->bf16 1x33, zve32f128 (2 invocations): bitwise
      cycles 8126 -> 2520 (3.22x), instructions 5127 -> 1629 (3.15x) |}]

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
      cycles 195948 -> 38449 (5.10x), instructions 89606 -> 30965 (2.89x); 0.188 -> 0.959 ops/cycle
    linear 9x32 k64 bias, scalar (1 invocations): bitwise
    linear 9x32 k64 bias, zve32f128 (1 invocations): bitwise
      cycles 197694 -> 38684 (5.11x), instructions 90049 -> 31092 (2.90x); 0.186 -> 0.953 ops/cycle
    linear 7x29 k63 bias, scalar (1 invocations): bitwise
    linear 7x29 k63 bias, zve32f128 (1 invocations): bitwise
      cycles 140606 -> 76258 (1.84x), instructions 65021 -> 41616 (1.56x); 0.182 -> 0.335 ops/cycle
    bmm 1x9x32 k64, scalar (1 invocations): bitwise
    bmm 1x9x32 k64, zve32f128 (1 invocations): bitwise
      cycles 199836 -> 27479 (7.27x), instructions 93854 -> 25627 (3.66x); 0.184 -> 1.342 ops/cycle
    bmm 3x7x29 k63, scalar (1 invocations): bitwise
    bmm 3x7x29 k63, zve32f128 (1 invocations): bitwise
      cycles 427351 -> 235926 (1.81x), instructions 203759 -> 129132 (1.58x); 0.180 -> 0.325 ops/cycle |}]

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
      cycles 38449 -> 34867 (1.10x); 0.959 -> 1.057 ops/cycle
    linear 9x32 k64 bias, ordered (1 invocations): bitwise
    linear 9x32 k64 bias, contracted (1 invocations): bitwise
      cycles 38684 -> 35104 (1.10x); 0.953 -> 1.050 ops/cycle
    linear 7x29 k63 bias, ordered (1 invocations): bitwise
    linear 7x29 k63 bias, contracted (1 invocations): bitwise
      cycles 76258 -> 55763 (1.37x); 0.335 -> 0.459 ops/cycle
    bmm 1x9x32 k64, ordered (1 invocations): bitwise
    bmm 1x9x32 k64, contracted (1 invocations): bitwise
      cycles 27479 -> 24141 (1.14x); 1.342 -> 1.527 ops/cycle
    bmm 3x7x29 k63, ordered (1 invocations): bitwise
    bmm 3x7x29 k63, contracted (1 invocations): bitwise
      cycles 235926 -> 160255 (1.47x); 0.325 -> 0.479 ops/cycle |}]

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
      cycles 1599 -> 852 (1.88x)
    conv, batch norm, relu to C=32, ordered, m1 (3 invocations): bitwise
    conv, batch norm, relu to C=32, ordered, m4 (3 invocations): bitwise
      cycles 23699 -> 20822 (1.14x)
    linear 9x32 k64, ordered, m1 (1 invocations): bitwise
    linear 9x32 k64, ordered, m4 (1 invocations): bitwise
      cycles 38449 -> 31620 (1.22x)
    linear 9x32 k64 bias, ordered, m1 (1 invocations): bitwise
    linear 9x32 k64 bias, ordered, m4 (1 invocations): bitwise
      cycles 38684 -> 25255 (1.53x)
    linear 7x29 k63 bias, ordered, m1 (1 invocations): bitwise
    linear 7x29 k63 bias, ordered, m4 (1 invocations): bitwise
      cycles 76258 -> 54638 (1.40x)
    bmm 1x9x32 k64, ordered, m1 (1 invocations): bitwise
    bmm 1x9x32 k64, ordered, m4 (1 invocations): bitwise
      cycles 27479 -> 16207 (1.70x)
    bmm 3x7x29 k63, ordered, m1 (1 invocations): bitwise
    bmm 3x7x29 k63, ordered, m4 (1 invocations): bitwise
      cycles 235926 -> 165991 (1.42x)
    relu then add over C=32, contracted, m1 (2 invocations): bitwise
    relu then add over C=32, contracted, m4 (2 invocations): bitwise
      cycles 1599 -> 852 (1.88x)
    conv, batch norm, relu to C=32, contracted, m1 (3 invocations): bitwise
    conv, batch norm, relu to C=32, contracted, m4 (3 invocations): bitwise
      cycles 21827 -> 19769 (1.10x)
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
      cycles 34867 -> 9229 (3.78x); 1.057 -> 3.994 ops/cycle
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
      cycles 3556 -> 2077 (1.71x)
    rms norm 1x67, m1 (1 invocations): bitwise
    rms norm 1x67, m4 (1 invocations): bitwise
      cycles 961 -> 654 (1.47x)
    rms norm 1x33, m1 (1 invocations): bitwise
    rms norm 1x33, m4 (1 invocations): bitwise
      cycles 566 -> 404 (1.40x)
    tanh gelu mul 2x160, m1 (2 invocations): bitwise
    tanh gelu mul 2x160, m4 (2 invocations): bitwise
      cycles 17015 -> 12349 (1.38x)
    tanh gelu mul 1x67, m1 (2 invocations): bitwise
    tanh gelu mul 1x67, m4 (2 invocations): bitwise
      cycles 4255 -> 3317 (1.28x)
    tanh gelu mul 1x33, m1 (2 invocations): bitwise
    tanh gelu mul 1x33, m4 (2 invocations): bitwise
      cycles 2137 -> 1665 (1.28x)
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
      cycles 4754 -> 2446 (1.94x)
    rms norm bf16 1x67, m1 (1 invocations): bitwise
    rms norm bf16 1x67, m4 (1 invocations): bitwise
      cycles 1209 -> 747 (1.62x)
    rms norm bf16 1x33, m1 (1 invocations): bitwise
    rms norm bf16 1x33, m4 (1 invocations): bitwise
      cycles 677 -> 445 (1.52x)
    tanh gelu mul bf16 2x160, m1 (2 invocations): bitwise
    tanh gelu mul bf16 2x160, m4 (2 invocations): bitwise
      cycles 18964 -> 12649 (1.50x)
    tanh gelu mul bf16 1x67, m1 (2 invocations): bitwise
    tanh gelu mul bf16 1x67, m4 (2 invocations): bitwise
      cycles 4670 -> 3383 (1.38x)
    tanh gelu mul bf16 1x33, m1 (2 invocations): bitwise
    tanh gelu mul bf16 1x33, m4 (2 invocations): bitwise
      cycles 2346 -> 1695 (1.38x)
    residual add bf16->bf16 2x160, m1 (1 invocations): bitwise
    residual add bf16->bf16 2x160, m4 (1 invocations): bitwise
      cycles 3111 -> 790 (3.94x)
    residual add bf16->bf16 1x67, m1 (1 invocations): bitwise
    residual add bf16->bf16 1x67, m4 (1 invocations): bitwise
      cycles 806 -> 348 (2.32x)
    residual add bf16->bf16 1x33, m1 (1 invocations): bitwise
    residual add bf16->bf16 1x33, m4 (1 invocations): bitwise
      cycles 428 -> 200 (2.14x)
    rms norm bf16->bf16 2x160, m1 (1 invocations): bitwise
    rms norm bf16->bf16 2x160, m4 (1 invocations): bitwise
      cycles 6359 -> 2543 (2.50x)
    rms norm bf16->bf16 1x67, m1 (1 invocations): bitwise
    rms norm bf16->bf16 1x67, m4 (1 invocations): bitwise
      cycles 1573 -> 812 (1.94x)
    rms norm bf16->bf16 1x33, m1 (1 invocations): bitwise
    rms norm bf16->bf16 1x33, m4 (1 invocations): bitwise
      cycles 853 -> 472 (1.81x)
    tanh gelu mul bf16->bf16 2x160, m1 (2 invocations): bitwise
    tanh gelu mul bf16->bf16 2x160, m4 (2 invocations): bitwise
      cycles 20585 -> 12749 (1.61x)
    tanh gelu mul bf16->bf16 1x67, m1 (2 invocations): bitwise
    tanh gelu mul bf16->bf16 1x67, m4 (2 invocations): bitwise
      cycles 5036 -> 3448 (1.46x)
    tanh gelu mul bf16->bf16 1x33, m1 (2 invocations): bitwise
    tanh gelu mul bf16->bf16 1x33, m4 (2 invocations): bitwise
      cycles 2520 -> 1720 (1.47x) |}]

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
      cycles 2077 -> 2037 (1.02x)
    rms norm 1x67, m4 (1 invocations): bitwise
    rms norm 1x67, m8 (1 invocations): bitwise
      cycles 654 -> 648 (1.01x)
    rms norm 1x33, m4 (1 invocations): bitwise
    rms norm 1x33, m8 (1 invocations): bitwise
      cycles 404 -> 401 (1.01x) |}]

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
      cycles 1452
    rms norm 1x67, m4 (1 invocations): bitwise
      cycles 564
    rms norm 1x33, m4 (1 invocations): bitwise
      cycles 754 |}]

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
      cycles 11901 -> 7366 (1.62x), the gelu kernel
    tanh gelu mul 1x67, reference (2 invocations): bitwise
    tanh gelu mul 1x67, approx (2 invocations): bitwise
      cycles 3098 -> 1870 (1.66x), the gelu kernel
    tanh gelu mul 1x33, reference (2 invocations): bitwise
    tanh gelu mul 1x33, approx (2 invocations): bitwise
      cycles 1517 -> 992 (1.53x), the gelu kernel
      cycles 16516 -> 10228 over the three shapes |}]
