(* Zvfbfwma's multiply-add through the Coral route: on a configuration whose
   executor is approved for [vfwmaccbf16.vf], a contracted bfloat16 product's
   RVV function takes it, the forms it uses are admitted with the artifact's
   and the image is encoded under the BF16 vector profile; an ordered product
   keeps the widened one. Bitwise on MPACT and on the RTL core, and the
   cycles the RTL core takes either way. *)

module T = Machine_model_test.Model_test
module M = Machine_model.Mir_model
module C = Machine_rivet_riscv32_coral.Rv32_mir_coral
module Q = Machine_rivet_riscv32_mir.Rv32_mir_route
module F = Machine_ir.Mir_bf16

let config configuration =
  {
    C.Config.dir = Sys.getenv "CORALNPU_DATA";
    configuration;
    deadline = Deadline.seconds;
    flags =
      (if configuration = "mpact-m3" then [] else [ "--cycles=500000000" ]);
  }

let pipeline numerics =
  Ssa_backends.Pipeline.Planned
    { numerics; target = Ssa_ir.Ssa_target.zve32f128 }

(* the helpers' own forms and the image's profile, per kernel *)
let helpers configuration numerics g =
  let c = config configuration in
  let bf16 =
    C.approved_forms
      (Err.or_raise ~pp_error:Coral_profile.pp_error (C.executor c))
  in
  match
    M.prepare ~route:(C.route c) ~contractions:true
      ~pipeline:(pipeline numerics) (T.bundle g)
  with
  | Error _ -> "refused"
  | Ok m ->
      String.concat "; "
        (List.map
           (fun (v : M.Kernel_view.t) ->
             match
               Q.publish ~bf16 ~allocation:Q.Allocation.Scanned
                 ~sites:(M.sites v.M.Kernel_view.invocation)
                 v.M.Kernel_view.program
             with
             | Error e -> e
             | Ok p -> (
                 match Q.helpers ~bf16 p.Q.artifact with
                 | Error e -> e
                 | Ok h ->
                     Fmt.str "%a %s" F.Forms.pp
                       (F.Forms.of_list h.Q.Helpers.bf16)
                       (Machine_rivet_riscv32.Rv32_profile.name
                          (Q.image_profile p.Q.artifact h))))
           (M.kernel_views m))

let%expect_test "the forms a bfloat16 product's helper uses" =
  List.iter
    (fun configuration ->
      List.iter
        (fun (label, numerics) ->
          List.iter
            (fun (name, g) ->
              Fmt.pr "%s, %s, %s: %s@." configuration label name
                (helpers configuration numerics (g ())))
            T.bf16_fixtures)
        [
          ("contracted", Ssa_ir.Ssa_numerics.Fp32_contracted);
          ("ordered", Ssa_ir.Ssa_numerics.Fp32_ordered);
        ])
    (* the RTL cores' approvals cover both hosts' archives; MPACT's x86-64
       build has none, so its forms would be the host's *)
    [ "rvv-core-mini-highmem-axi"; "vme-core-mini-axi" ];
  [%expect
    {|
    rvv-core-mini-highmem-axi, contracted, bmm bf16 3x7x29 k63: [flh, wmacc_vf] rv32imf_zve32f_zvfbfwma-ilp32f
    rvv-core-mini-highmem-axi, contracted, linear bf16 9x32 k64: [flh, wmacc_vf] rv32imf_zve32f_zvfbfwma-ilp32f
    rvv-core-mini-highmem-axi, contracted, linear bf16 7x29 k63 bias: [flh, wmacc_vf] rv32imf_zve32f_zvfbfwma-ilp32f
    rvv-core-mini-highmem-axi, ordered, bmm bf16 3x7x29 k63: [] rv32imf_zve32f-ilp32f
    rvv-core-mini-highmem-axi, ordered, linear bf16 9x32 k64: [] rv32imf_zve32f-ilp32f
    rvv-core-mini-highmem-axi, ordered, linear bf16 7x29 k63 bias: [] rv32imf_zve32f-ilp32f
    vme-core-mini-axi, contracted, bmm bf16 3x7x29 k63: [flh, wmacc_vf] rv32imf_zve32f_zvfbfwma-ilp32f
    vme-core-mini-axi, contracted, linear bf16 9x32 k64: [flh, wmacc_vf] rv32imf_zve32f_zvfbfwma-ilp32f
    vme-core-mini-axi, contracted, linear bf16 7x29 k63 bias: [flh, wmacc_vf] rv32imf_zve32f_zvfbfwma-ilp32f
    vme-core-mini-axi, ordered, bmm bf16 3x7x29 k63: [] rv32imf_zve32f-ilp32f
    vme-core-mini-axi, ordered, linear bf16 9x32 k64: [] rv32imf_zve32f-ilp32f
    vme-core-mini-axi, ordered, linear bf16 7x29 k63 bias: [] rv32imf_zve32f-ilp32f |}]

(* operands in their own format, across their range *)
let in_format ~salt id sg = T.in_format sg (T.adversarial_input ~salt id sg)
let constant sg = T.in_format sg (T.adversarial ~salt:3 sg)

let%expect_test "bitwise on MPACT, and the RTL core's cycles" =
  List.iter
    (fun (name, g) ->
      T.check
        ~route:(C.route (config "mpact-m3"))
        ~pipeline:(pipeline Ssa_ir.Ssa_numerics.Fp32_contracted)
        ~oracle:T.Fp32_contracted ~contractions:true ~same:T.same_portable
        ~input:in_format ~constant ~calls:1 ("mpact-m3, " ^ name) g;
      let cycles = ref 0L in
      T.check
        ~route:
          (C.route
             ~on_run:(fun (o : C.Run.t) ->
               cycles := Int64.add !cycles o.C.Run.mcycle)
             (config "rvv-core-mini-highmem-axi"))
        ~pipeline:(pipeline Ssa_ir.Ssa_numerics.Fp32_contracted)
        ~oracle:T.Fp32_contracted ~contractions:true ~same:T.same_portable
        ~input:in_format ~constant ~calls:1 ("rtl, " ^ name) g;
      Cycle_report.pr "  cycles %Ld@." !cycles)
    T.bf16_fixtures;
  [%expect
    {|
    mpact-m3, bmm bf16 3x7x29 k63 (1 invocations): bitwise
    rtl, bmm bf16 3x7x29 k63 (1 invocations): bitwise
      cycles 8356
    mpact-m3, linear bf16 9x32 k64 (1 invocations): bitwise
    rtl, linear bf16 9x32 k64 (1 invocations): bitwise
      cycles 9246
    mpact-m3, linear bf16 7x29 k63 bias (1 invocations): bitwise
    rtl, linear bf16 7x29 k63 bias (1 invocations): bitwise
      cycles 7470 |}]
