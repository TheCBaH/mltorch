(* The callee-saved registers a contraction helper still saves: each one its
   body reads goes to a caller-saved temporary the body leaves free, so a
   small product saves none (its call's fixed cost), and only a body that
   uses every temporary keeps some. A register moved onto a temporary already
   in use is caught under qemu. *)

module K = Coralnpu_kernels.Rvv_contraction
module A = Machine_rivet_riscv32_module.Rv32_asm
module C = Contraction

let saved d mac =
  match K.module_ ~mac d with
  | Error e -> "refused " ^ Coralnpu_kernels.Kernel_refusal.to_string e
  | Ok m -> (
      match A.registers_read m.Rivet_asm_core.Normalized_ast.items with
      | [] -> "none"
      | rs -> String.concat " " rs)

let%expect_test "the callee-saved registers a helper saves" =
  List.iter
    (fun (m, n, k, mac) ->
      let d = Wmacc_test.descriptor ~m ~n ~k () in
      Fmt.pr "%s %s: %s@." (Wmacc_test.name d) (K.Mac.name mac) (saved d mac))
    [
      (1L, 1L, 1L, K.Mac.Wmacc_vf_flh);
      (1L, 64L, 4L, K.Mac.Wmacc_vf_flh);
      (3L, 32L, 8L, K.Mac.Widened);
      (3L, 96L, 4L, K.Mac.Wmacc_vf);
      (2L, 1024L, 4L, K.Mac.Wmacc_vf_flh);
    ];
  [%expect
    {|
    1x1x1 k1 wmacc_vf_flh: none
    1x1x64 k4 wmacc_vf_flh: none
    1x3x32 k8 widened: none
    1x3x96 k4 wmacc_vf: none
    1x2x1024 k4 wmacc_vf_flh: none |}]

let%expect_test "a register moved onto a used temporary is caught" =
  List.iter
    (fun (m, n, k) ->
      let d = Wmacc_test.descriptor ~m ~n ~k () in
      match
        Wmacc_test.verdict ~mutation:K.Mutation.Temporary_shared
          ~mac:K.Mac.Wmacc_vf_flh d
      with
      | Ok (_, ok) -> Fmt.pr "%s: bitwise %b@." (Wmacc_test.name d) ok
      | Error _ -> Fmt.pr "%s: the run fails@." (Wmacc_test.name d))
    [ (1L, 1L, 1L) ];
  [%expect {|
    1x1x1 k1: bitwise false |}]
