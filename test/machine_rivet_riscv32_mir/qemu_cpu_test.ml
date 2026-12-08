(* The qemu route runs on the executor's [-cpu], never on one derived from the
   encoder profile (whose vector CPU is VLEN 128): at VLEN 1024 a bfloat16
   residual add whose code has no native form (the Zve32f profile) and one
   whose narrowing is native (the Zvfbfwma profile) each record, for every
   process, the [-cpu] they were given. *)

module T = Machine_model_test.Model_test
module R = Machine_rivet_riscv32_mir.Rv32_mir_route
module H = Machine_rivet_riscv32.Rv32_harness
module F = Machine_ir.Mir_bf16
module N = Bf16_native_test

let%expect_test "the qemu route runs on the executor's -cpu" =
  let cpu = N.cpu 1024 in
  let name = "residual add bf16->bf16 1x33" in
  let g = List.assoc name Machine_model_test.Transformer_fixtures.bf16_out in
  let registers = R.Registers.Grouped
  and target = Ssa_ir.Ssa_target.zve32f128 in
  List.iter
    (fun (fname, bf16) ->
      let runs = Queue.create () in
      Fmt.pr "%s, %s: %s@." fname name (N.census ~bf16 ~registers ~target g);
      T.check
        ~route:
          (R.route ~approvals:(R.Approvals.Synthetic bf16) ~cpu ~registers
             ~on_run:(fun o -> Queue.add o.H.cpu runs)
             ())
        ~pipeline:(N.planned target) ~oracle:T.Fp32 ~constant:T.positive
        ~calls:1 "  vlen 1024" g;
      Fmt.pr "  %d runs, -cpu %s@." (Queue.length runs)
        (if Queue.fold (fun ok c -> ok && c = Some cpu) true runs then
           "as given"
         else
           String.concat "; "
             (List.map
                (Option.value ~default:"qemu's default")
                (List.of_seq (Queue.to_seq runs)))))
    [
      ("none", F.Forms.empty); ("narrow_v", F.Forms.of_list [ F.Form.Narrow_v ]);
    ];
  [%expect
    {|
    none, residual add bf16->bf16 1x33: [] rv32imf_zve32f-ilp32f
      vlen 1024 (1 invocations): bitwise
      1 runs, -cpu as given
    narrow_v, residual add bf16->bf16 1x33: [narrow_v] rv32imf_zve32f_zvfbfwma-ilp32f
      vlen 1024 (1 invocations): bitwise
      1 runs, -cpu as given |}]
