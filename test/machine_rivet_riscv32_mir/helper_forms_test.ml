(* The bfloat16 forms a contraction helper's text uses, read back from its
   mnemonics, for each multiply-add variant and a bfloat16 C: what the route
   checks its predicted forms against before admission and the encoder
   profile use them. *)

module K = Coralnpu_kernels.Rvv_contraction
module C = Contraction
module Q = Machine_rivet_riscv32_mir.Rv32_mir_route

let%expect_test "a helper's emitted bfloat16 forms" =
  let d = Wmacc_test.descriptor ~m:3L ~n:32L ~k:8L () in
  let bf16_c =
    Result.get_ok (Err.payload (C.rebuild ~c_format:C.C_format.Bf16 d))
  in
  List.iter
    (fun (label, d, mac) ->
      match K.module_ ~mac d with
      | Ok m ->
          Fmt.pr "%s: %a@." label Machine_ir.Mir_bf16.Forms.pp
            (Q.emitted_bf16 m)
      | Error e ->
          Fmt.pr "%s: refused %s@." label
            (Coralnpu_kernels.Kernel_refusal.to_string e))
    [
      ("widened", d, K.Mac.Widened);
      ("wmacc_vf", d, K.Mac.Wmacc_vf);
      ("wmacc_vf_flh", d, K.Mac.Wmacc_vf_flh);
      ("bf16 C, wmacc_vf", bf16_c, K.Mac.Wmacc_vf);
    ];
  [%expect
    {|
    widened: []
    wmacc_vf: [wmacc_vf]
    wmacc_vf_flh: [flh, wmacc_vf]
    bf16 C, wmacc_vf: [wmacc_vf] |}]
