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
      cycles 5883 -> 1284 (4.58x), instructions 3985 -> 894 (4.46x)
    softmax over H, W=32, scalar (1 invocations): bitwise
    softmax over H, W=32, zve32f128 (1 invocations): bitwise
      cycles 174081 -> 174081 (1.00x), instructions 106040 -> 106040 (1.00x)
    layer_norm over H, W=32, scalar (1 invocations): bitwise
    layer_norm over H, W=32, zve32f128 (1 invocations): bitwise
      cycles 34532 -> 34532 (1.00x), instructions 18438 -> 18438 (1.00x)
    conv, batch norm, relu to C=32, scalar (3 invocations): bitwise
    conv, batch norm, relu to C=32, zve32f128 (3 invocations): bitwise
      cycles 158579 -> 20122 (7.88x), instructions 120038 -> 16721 (7.18x)
    residual add 2x160, scalar (1 invocations): bitwise
    residual add 2x160, zve32f128 (1 invocations): bitwise
      cycles 4571 -> 868 (5.27x), instructions 3263 -> 683 (4.78x)
    residual add 1x67, scalar (1 invocations): bitwise
    residual add 1x67, zve32f128 (1 invocations): bitwise
      cycles 1013 -> 304 (3.33x), instructions 713 -> 223 (3.20x)
    residual add 1x33, scalar (1 invocations): bitwise
    residual add 1x33, zve32f128 (1 invocations): bitwise
      cycles 537 -> 182 (2.95x), instructions 373 -> 132 (2.83x)
    rms norm 2x160, scalar (1 invocations): bitwise
    rms norm 2x160, zve32f128 (1 invocations): bitwise
      cycles 9156 -> 3246 (2.82x), instructions 5843 -> 1438 (4.06x)
    rms norm 1x67, scalar (1 invocations): bitwise
    rms norm 1x67, zve32f128 (1 invocations): bitwise
      cycles 2008 -> 841 (2.39x), instructions 1264 -> 408 (3.10x)
    rms norm 1x33, scalar (1 invocations): bitwise
    rms norm 1x33, zve32f128 (1 invocations): bitwise
      cycles 1056 -> 477 (2.21x), instructions 652 -> 230 (2.83x)
    tanh gelu mul 2x160, scalar (2 invocations): bitwise
    tanh gelu mul 2x160, zve32f128 (2 invocations): bitwise
      cycles 68406 -> 13245 (5.16x), instructions 39994 -> 6978 (5.73x)
    tanh gelu mul 1x67, scalar (2 invocations): bitwise
    tanh gelu mul 1x67, zve32f128 (2 invocations): bitwise
      cycles 14436 -> 3465 (4.17x), instructions 8445 -> 1845 (4.58x)
    tanh gelu mul 1x33, scalar (2 invocations): bitwise
    tanh gelu mul 1x33, zve32f128 (2 invocations): bitwise
      cycles 7183 -> 1699 (4.23x), instructions 4210 -> 930 (4.53x)
    residual add bf16 2x160, scalar (1 invocations): bitwise
    residual add bf16 2x160, zve32f128 (1 invocations): bitwise
      cycles 6173 -> 1362 (4.53x), instructions 4865 -> 1273 (3.82x)
    residual add bf16 1x67, scalar (1 invocations): bitwise
    residual add bf16 1x67, zve32f128 (1 invocations): bitwise
      cycles 1348 -> 422 (3.19x), instructions 1048 -> 369 (2.84x)
    residual add bf16 1x33, scalar (1 invocations): bitwise
    residual add bf16 1x33, zve32f128 (1 invocations): bitwise
      cycles 702 -> 239 (2.94x), instructions 538 -> 195 (2.76x)
    rms norm bf16 2x160, scalar (1 invocations): bitwise
    rms norm bf16 2x160, zve32f128 (1 invocations): bitwise
      cycles 11079 -> 4070 (2.72x), instructions 8085 -> 2268 (3.56x)
    rms norm bf16 1x67, scalar (1 invocations): bitwise
    rms norm bf16 1x67, zve32f128 (1 invocations): bitwise
      cycles 2411 -> 1034 (2.33x), instructions 1733 -> 607 (2.86x)
    rms norm bf16 1x33, scalar (1 invocations): bitwise
    rms norm bf16 1x33, zve32f128 (1 invocations): bitwise
      cycles 1255 -> 567 (2.21x), instructions 883 -> 319 (2.77x)
    tanh gelu mul bf16 2x160, scalar (2 invocations): bitwise
    tanh gelu mul bf16 2x160, zve32f128 (2 invocations): bitwise
      cycles 69697 -> 13708 (5.08x), instructions 41922 -> 7538 (5.56x)
    tanh gelu mul bf16 1x67, scalar (2 invocations): bitwise
    tanh gelu mul bf16 1x67, zve32f128 (2 invocations): bitwise
      cycles 14705 -> 3590 (4.10x), instructions 8847 -> 1987 (4.45x)
    tanh gelu mul bf16 1x33, scalar (2 invocations): bitwise
    tanh gelu mul bf16 1x33, zve32f128 (2 invocations): bitwise
      cycles 7316 -> 1756 (4.17x), instructions 4408 -> 994 (4.43x)
    residual add bf16->bf16 2x160, scalar (1 invocations): bitwise
    residual add bf16->bf16 2x160, zve32f128 (1 invocations): bitwise
      cycles 10658 -> 2594 (4.11x), instructions 10949 -> 2223 (4.93x)
    residual add bf16->bf16 1x67, scalar (1 invocations): bitwise
    residual add bf16->bf16 1x67, zve32f128 (1 invocations): bitwise
      cycles 2352 -> 711 (3.31x), instructions 2321 -> 602 (3.86x)
    residual add bf16->bf16 1x33, scalar (1 invocations): bitwise
    residual add bf16->bf16 1x33, zve32f128 (1 invocations): bitwise
      cycles 1196 -> 367 (3.26x), instructions 1165 -> 302 (3.86x)
    rms norm bf16->bf16 2x160, scalar (1 invocations): bitwise
    rms norm bf16->bf16 2x160, zve32f128 (1 invocations): bitwise
      cycles 15882 -> 5329 (2.98x), instructions 14169 -> 3202 (4.43x)
    rms norm bf16->bf16 1x67, scalar (1 invocations): bitwise
    rms norm bf16->bf16 1x67, zve32f128 (1 invocations): bitwise
      cycles 3415 -> 1332 (2.56x), instructions 3006 -> 838 (3.59x)
    rms norm bf16->bf16 1x33, scalar (1 invocations): bitwise
    rms norm bf16->bf16 1x33, zve32f128 (1 invocations): bitwise
      cycles 1749 -> 698 (2.51x), instructions 1510 -> 425 (3.55x)
    tanh gelu mul bf16->bf16 2x160, scalar (2 invocations): bitwise
    tanh gelu mul bf16->bf16 2x160, zve32f128 (2 invocations): bitwise
      cycles 74498 -> 14912 (5.00x), instructions 48324 -> 8508 (5.68x)
    tanh gelu mul bf16->bf16 1x67, scalar (2 invocations): bitwise
    tanh gelu mul bf16->bf16 1x67, zve32f128 (2 invocations): bitwise
      cycles 15711 -> 3885 (4.04x), instructions 10187 -> 2233 (4.56x)
    tanh gelu mul bf16->bf16 1x33, scalar (2 invocations): bitwise
    tanh gelu mul bf16->bf16 1x33, zve32f128 (2 invocations): bitwise
      cycles 7812 -> 1891 (4.13x), instructions 5068 -> 1111 (4.56x) |}]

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
      cycles 177278 -> 28903 (6.13x), instructions 84590 -> 24995 (3.38x); 0.208 -> 1.275 ops/cycle
    linear 9x32 k64 bias, scalar (1 invocations): bitwise
    linear 9x32 k64 bias, zve32f128 (1 invocations): bitwise
      cycles 178947 -> 29009 (6.17x), instructions 84964 -> 25085 (3.39x); 0.206 -> 1.271 ops/cycle
    linear 7x29 k63 bias, scalar (1 invocations): bitwise
    linear 7x29 k63 bias, zve32f128 (1 invocations): bitwise
      cycles 126321 -> 69114 (1.83x), instructions 61101 -> 38368 (1.59x); 0.202 -> 0.370 ops/cycle
    bmm 1x9x32 k64, scalar (1 invocations): bitwise
    bmm 1x9x32 k64, zve32f128 (1 invocations): bitwise
      cycles 176702 -> 22942 (7.70x), instructions 88838 -> 21711 (4.09x); 0.209 -> 1.607 ops/cycle
    bmm 3x7x29 k63, scalar (1 invocations): bitwise
    bmm 3x7x29 k63, zve32f128 (1 invocations): bitwise
      cycles 374049 -> 207624 (1.80x), instructions 192147 -> 119665 (1.61x); 0.205 -> 0.370 ops/cycle |}]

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
      cycles 28903 -> 24041 (1.20x); 1.275 -> 1.533 ops/cycle
    linear 9x32 k64 bias, ordered (1 invocations): bitwise
    linear 9x32 k64 bias, contracted (1 invocations): bitwise
      cycles 29009 -> 24145 (1.20x); 1.271 -> 1.527 ops/cycle
    linear 7x29 k63 bias, ordered (1 invocations): bitwise
    linear 7x29 k63 bias, contracted (1 invocations): bitwise
      cycles 69114 -> 46763 (1.48x); 0.370 -> 0.547 ops/cycle
    bmm 1x9x32 k64, ordered (1 invocations): bitwise
    bmm 1x9x32 k64, contracted (1 invocations): bitwise
      cycles 22942 -> 16936 (1.35x); 1.607 -> 2.177 ops/cycle
    bmm 3x7x29 k63, ordered (1 invocations): bitwise
    bmm 3x7x29 k63, contracted (1 invocations): bitwise
      cycles 207624 -> 129531 (1.60x); 0.370 -> 0.592 ops/cycle |}]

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
      cycles 1284 -> 682 (1.88x)
    conv, batch norm, relu to C=32, ordered, m1 (3 invocations): bitwise
    conv, batch norm, relu to C=32, ordered, m4 (3 invocations): bitwise
      cycles 20122 -> 16455 (1.22x)
    linear 9x32 k64, ordered, m1 (1 invocations): bitwise
    linear 9x32 k64, ordered, m4 (1 invocations): bitwise
      cycles 28903 -> 18470 (1.56x)
    linear 9x32 k64 bias, ordered, m1 (1 invocations): bitwise
    linear 9x32 k64 bias, ordered, m4 (1 invocations): bitwise
      cycles 29009 -> 18526 (1.57x)
    linear 7x29 k63 bias, ordered, m1 (1 invocations): bitwise
    linear 7x29 k63 bias, ordered, m4 (1 invocations): bitwise
      cycles 69114 -> 47658 (1.45x)
    bmm 1x9x32 k64, ordered, m1 (1 invocations): bitwise
    bmm 1x9x32 k64, ordered, m4 (1 invocations): bitwise
      cycles 22942 -> 11936 (1.92x)
    bmm 3x7x29 k63, ordered, m1 (1 invocations): bitwise
    bmm 3x7x29 k63, ordered, m4 (1 invocations): bitwise
      cycles 207624 -> 137497 (1.51x)
    relu then add over C=32, contracted, m1 (2 invocations): bitwise
    relu then add over C=32, contracted, m4 (2 invocations): bitwise
      cycles 1284 -> 682 (1.88x)
    conv, batch norm, relu to C=32, contracted, m1 (3 invocations): bitwise
    conv, batch norm, relu to C=32, contracted, m4 (3 invocations): bitwise
      cycles 18250 -> 15417 (1.18x)
    linear 9x32 k64, contracted, m1 (1 invocations): bitwise
    linear 9x32 k64, contracted, m4 (1 invocations): bitwise
      cycles 24041 -> 18456 (1.30x)
    linear 9x32 k64 bias, contracted, m1 (1 invocations): bitwise
    linear 9x32 k64 bias, contracted, m4 (1 invocations): bitwise
      cycles 24145 -> 18511 (1.30x)
    linear 7x29 k63 bias, contracted, m1 (1 invocations): bitwise
    linear 7x29 k63 bias, contracted, m4 (1 invocations): bitwise
      cycles 46763 -> 43947 (1.06x)
    bmm 1x9x32 k64, contracted, m1 (1 invocations): bitwise
    bmm 1x9x32 k64, contracted, m4 (1 invocations): bitwise
      cycles 16936 -> 10969 (1.54x)
    bmm 3x7x29 k63, contracted, m1 (1 invocations): bitwise
    bmm 3x7x29 k63, contracted, m4 (1 invocations): bitwise
      cycles 129531 -> 116670 (1.11x) |}]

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
      cycles 24041 -> 9124 (2.63x); 1.533 -> 4.040 ops/cycle
    linear 9x32 k64 bias, loops (1 invocations): bitwise
    linear 9x32 k64 bias, generated (1 invocations): bitwise
      cycles 24145 -> 8552 (2.82x); 1.527 -> 4.311 ops/cycle
    linear 7x29 k63 bias, loops (1 invocations): bitwise
    linear 7x29 k63 bias, generated (1 invocations): bitwise
      cycles 46763 -> 7446 (6.28x); 0.547 -> 3.435 ops/cycle
    bmm 1x9x32 k64, loops (1 invocations): bitwise
    bmm 1x9x32 k64, generated (1 invocations): bitwise
      cycles 16936 -> 3881 (4.36x); 2.177 -> 9.499 ops/cycle
    bmm 3x7x29 k63, loops (1 invocations): bitwise
    bmm 3x7x29 k63, generated (1 invocations): bitwise
      cycles 129531 -> 10496 (12.34x); 0.592 -> 7.311 ops/cycle |}]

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
      cycles 304 -> 177 (1.72x)
    residual add 1x33, m1 (1 invocations): bitwise
    residual add 1x33, m4 (1 invocations): bitwise
      cycles 182 -> 128 (1.42x)
    rms norm 2x160, m1 (1 invocations): bitwise
    rms norm 2x160, m4 (1 invocations): bitwise
      cycles 3246 -> 1960 (1.66x)
    rms norm 1x67, m1 (1 invocations): bitwise
    rms norm 1x67, m4 (1 invocations): bitwise
      cycles 841 -> 540 (1.56x)
    rms norm 1x33, m1 (1 invocations): bitwise
    rms norm 1x33, m4 (1 invocations): bitwise
      cycles 477 -> 332 (1.44x)
    tanh gelu mul 2x160, m1 (2 invocations): bitwise
    tanh gelu mul 2x160, m4 (2 invocations): bitwise
      cycles 13245 -> 9022 (1.47x)
    tanh gelu mul 1x67, m1 (2 invocations): bitwise
    tanh gelu mul 1x67, m4 (2 invocations): bitwise
      cycles 3465 -> 2378 (1.46x)
    tanh gelu mul 1x33, m1 (2 invocations): bitwise
    tanh gelu mul 1x33, m4 (2 invocations): bitwise
      cycles 1699 -> 1262 (1.35x)
    residual add bf16 2x160, m1 (1 invocations): bitwise
    residual add bf16 2x160, m4 (1 invocations): bitwise
      cycles 1362 -> 530 (2.57x)
    residual add bf16 1x67, m1 (1 invocations): bitwise
    residual add bf16 1x67, m4 (1 invocations): bitwise
      cycles 422 -> 200 (2.11x)
    residual add bf16 1x33, m1 (1 invocations): bitwise
    residual add bf16 1x33, m4 (1 invocations): bitwise
      cycles 239 -> 148 (1.61x)
    rms norm bf16 2x160, m1 (1 invocations): bitwise
    rms norm bf16 2x160, m4 (1 invocations): bitwise
      cycles 4070 -> 2122 (1.92x)
    rms norm bf16 1x67, m1 (1 invocations): bitwise
    rms norm bf16 1x67, m4 (1 invocations): bitwise
      cycles 1034 -> 592 (1.75x)
    rms norm bf16 1x33, m1 (1 invocations): bitwise
    rms norm bf16 1x33, m4 (1 invocations): bitwise
      cycles 567 -> 366 (1.55x)
    tanh gelu mul bf16 2x160, m1 (2 invocations): bitwise
    tanh gelu mul bf16 2x160, m4 (2 invocations): bitwise
      cycles 13708 -> 9154 (1.50x)
    tanh gelu mul bf16 1x67, m1 (2 invocations): bitwise
    tanh gelu mul bf16 1x67, m4 (2 invocations): bitwise
      cycles 3590 -> 2422 (1.48x)
    tanh gelu mul bf16 1x33, m1 (2 invocations): bitwise
    tanh gelu mul bf16 1x33, m4 (2 invocations): bitwise
      cycles 1756 -> 1287 (1.36x)
    residual add bf16->bf16 2x160, m1 (1 invocations): bitwise
    residual add bf16->bf16 2x160, m4 (1 invocations): bitwise
      cycles 2594 -> 650 (3.99x)
    residual add bf16->bf16 1x67, m1 (1 invocations): bitwise
    residual add bf16->bf16 1x67, m4 (1 invocations): bitwise
      cycles 711 -> 229 (3.10x)
    residual add bf16->bf16 1x33, m1 (1 invocations): bitwise
    residual add bf16->bf16 1x33, m4 (1 invocations): bitwise
      cycles 367 -> 173 (2.12x)
    rms norm bf16->bf16 2x160, m1 (1 invocations): bitwise
    rms norm bf16->bf16 2x160, m4 (1 invocations): bitwise
      cycles 5329 -> 2242 (2.38x)
    rms norm bf16->bf16 1x67, m1 (1 invocations): bitwise
    rms norm bf16->bf16 1x67, m4 (1 invocations): bitwise
      cycles 1332 -> 621 (2.14x)
    rms norm bf16->bf16 1x33, m1 (1 invocations): bitwise
    rms norm bf16->bf16 1x33, m4 (1 invocations): bitwise
      cycles 698 -> 392 (1.78x)
    tanh gelu mul bf16->bf16 2x160, m1 (2 invocations): bitwise
    tanh gelu mul bf16->bf16 2x160, m4 (2 invocations): bitwise
      cycles 14912 -> 9274 (1.61x)
    tanh gelu mul bf16->bf16 1x67, m1 (2 invocations): bitwise
    tanh gelu mul bf16->bf16 1x67, m4 (2 invocations): bitwise
      cycles 3885 -> 2451 (1.59x)
    tanh gelu mul bf16->bf16 1x33, m1 (2 invocations): bitwise
    tanh gelu mul bf16->bf16 1x33, m4 (2 invocations): bitwise
      cycles 1891 -> 1315 (1.44x) |}]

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
      cycles 177 -> 156 (1.13x)
    residual add 1x33, m4 (1 invocations): bitwise
    residual add 1x33, m8 (1 invocations): bitwise
      cycles 128 -> 123 (1.04x)
    rms norm 2x160, m4 (1 invocations): bitwise
    rms norm 2x160, m8 (1 invocations): bitwise
      cycles 1960 -> 1628 (1.20x)
    rms norm 1x67, m4 (1 invocations): bitwise
    rms norm 1x67, m8 (1 invocations): bitwise
      cycles 540 -> 476 (1.13x)
    rms norm 1x33, m4 (1 invocations): bitwise
    rms norm 1x33, m8 (1 invocations): bitwise
      cycles 332 -> 310 (1.07x) |}]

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
      cycles 1026
    rms norm 1x67, m4 (1 invocations): bitwise
      cycles 387
    rms norm 1x33, m4 (1 invocations): bitwise
      cycles 299 |}]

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
      cycles 8574 -> 4003 (2.14x), the gelu kernel
    tanh gelu mul 1x67, reference (2 invocations): bitwise
    tanh gelu mul 1x67, approx (2 invocations): bitwise
      cycles 2201 -> 1069 (2.06x), the gelu kernel
    tanh gelu mul 1x33, reference (2 invocations): bitwise
    tanh gelu mul 1x33, approx (2 invocations): bitwise
      cycles 1130 -> 561 (2.01x), the gelu kernel
      cycles 11905 -> 5633 over the three shapes |}]
