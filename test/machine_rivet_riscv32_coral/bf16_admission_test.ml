(* Native bfloat16 forms on Coral are chosen per tested binary: the forms each
   configuration's executor is approved for; a binary with the same name and
   extensions but another artifact digest gets none and is refused at
   admission; and through the standard image path a native narrowing reaches
   the code, encoded under the profile its forms derive, bitwise on the RTL
   core. *)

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
    flags = [ "--cycles=500000000" ];
  }

let profile name =
  Err.or_raise ~pp_error:Coral_profile.pp_error (C.executor (config name))

let admission p forms =
  match C.admit_bf16 p forms with Ok () -> "admitted" | Error e -> e

let%expect_test "approved forms per executor, and admission" =
  List.iter
    (fun name ->
      Fmt.pr "%s: %a@." name F.Forms.pp (C.approved_forms (profile name)))
    (* the RTL cores' rows cover both hosts' archives; MPACT's x86-64 build
       is approved for nothing, so its forms are the host's *)
    [ "core-mini-axi"; "rvv-core-mini-highmem-axi"; "vme-core-mini-axi" ];
  let real = profile "rvv-core-mini-highmem-axi" in
  (* the same name and extensions, another binary *)
  let unqualified =
    { real with Coral_profile.artifact_sha256 = String.make 64 '0' }
  in
  Fmt.pr "unqualified: %a, extensions %s@." F.Forms.pp
    (C.approved_forms unqualified)
    (if unqualified.Coral_profile.extensions = real.Coral_profile.extensions
     then "the same"
     else "different");
  List.iter
    (fun (label, p) ->
      Fmt.pr "%s, narrow_v: %s@." label (admission p [ F.Form.Narrow_v ]);
      Fmt.pr "%s, widen_v: %s@." label (admission p [ F.Form.Widen_v ]))
    [ ("approved", real); ("unqualified", unqualified) ];
  [%expect
    {|
    core-mini-axi: []
    rvv-core-mini-highmem-axi: [flh, narrow_v, scalar_narrow,
                                widen_v_nan_canonical, wmacc_vf, wmacc_vv]
    vme-core-mini-axi: [flh, narrow_v, scalar_narrow, widen_v_nan_canonical,
                        wmacc_vf, wmacc_vv]
    unqualified: [], extensions the same
    approved, narrow_v: admitted
    approved, widen_v: configuration rvv-core-mini-highmem-axi: bf16 form not approved: widen_v
    unqualified, narrow_v: configuration rvv-core-mini-highmem-axi: bf16 form not approved: narrow_v
    unqualified, widen_v: configuration rvv-core-mini-highmem-axi: bf16 form not approved: widen_v |}]

(* A traced run is the traced build's own binary, approved by its own row: a
   traced binary the table does not know gets nothing, though the fast build
   of the same configuration is approved. *)
let%expect_test "a traced run is approved by the traced build's row" =
  let traced name =
    Err.or_raise ~pp_error:Coral_profile.pp_error
      (C.executor
         {
           (config name) with
           C.Config.flags = [ "--cycles=500000000"; "--trace_file=t.fst" ];
         })
  in
  List.iter
    (fun name ->
      let fast = profile name and t = traced name in
      let unknown =
        { t with Coral_profile.artifact_sha256 = String.make 64 '0' }
      in
      Fmt.pr "%s: traced build %s, same configuration %b@." name
        (if
           String.equal t.Coral_profile.artifact_sha256
             fast.Coral_profile.artifact_sha256
         then "the fast one"
         else "its own")
        (String.equal t.Coral_profile.configuration_id
           fast.Coral_profile.configuration_id);
      List.iter
        (fun (label, p) ->
          Fmt.pr "  %s: %a; narrow_v: %s@." label F.Forms.pp
            (C.approved_forms p)
            (admission p [ F.Form.Narrow_v ]))
        [ ("fast", fast); ("traced", t); ("unknown traced", unknown) ])
    [ "rvv-core-mini-highmem-axi"; "vme-core-mini-axi" ];
  [%expect
    {|
    rvv-core-mini-highmem-axi: traced build its own, same configuration true
      fast: [flh, narrow_v, scalar_narrow, widen_v_nan_canonical, wmacc_vf,
             wmacc_vv]; narrow_v: admitted
      traced: [flh, narrow_v, scalar_narrow, widen_v_nan_canonical, wmacc_vf,
               wmacc_vv]; narrow_v: admitted
      unknown traced: []; narrow_v: configuration rvv-core-mini-highmem-axi: bf16 form not approved: narrow_v
    vme-core-mini-axi: traced build its own, same configuration true
      fast: [flh, narrow_v, scalar_narrow, widen_v_nan_canonical, wmacc_vf,
             wmacc_vv]; narrow_v: admitted
      traced: [flh, narrow_v, scalar_narrow, widen_v_nan_canonical, wmacc_vf,
               wmacc_vv]; narrow_v: admitted
      unknown traced: []; narrow_v: configuration vme-core-mini-axi: bf16 form not approved: narrow_v |}]

(* The forms each kernel's code uses on the route and the profile they derive,
   then the run: the standard image path, bitwise. *)
let%expect_test "a native narrowing through the standard image path" =
  let c = config "rvv-core-mini-highmem-axi" in
  let bf16 = C.approved_forms (profile "rvv-core-mini-highmem-axi") in
  let pipeline =
    Ssa_backends.Pipeline.Planned
      {
        numerics = Ssa_ir.Ssa_numerics.Fp32_ordered;
        target = Ssa_ir.Ssa_target.zve32f128;
      }
  in
  List.iter
    (fun (name, g) ->
      if name = "residual add bf16->bf16 2x160" then (
        let route = C.route ~registers:Q.Registers.Grouped c in
        (match M.prepare ~route ~pipeline (T.bundle (g ())) with
        | Error _ -> Fmt.pr "refused@."
        | Ok m ->
            List.iter
              (fun (v : M.Kernel_view.t) ->
                match
                  Q.publish ~bf16 ~registers:Q.Registers.Grouped
                    ~allocation:Q.Allocation.Scanned
                    ~sites:(M.sites v.M.Kernel_view.invocation)
                    v.M.Kernel_view.program
                with
                | Error e -> Fmt.pr "%s@." e
                | Ok p ->
                    Fmt.pr "%a %s@." F.Forms.pp
                      (Q.bf16_forms p.Q.artifact)
                      (Machine_rivet_riscv32.Rv32_profile.name
                         (Q.profile p.Q.artifact)))
              (M.kernel_views m));
        T.check ~route ~pipeline ~oracle:T.Fp32 ~input:T.adversarial_input
          ~constant:(fun sg -> T.adversarial ~salt:3 sg)
          ~calls:1 name g))
    Machine_model_test.Transformer_fixtures.bf16_out;
  [%expect
    {|
    [narrow_v] rv32imf_zve32f_zvfbfwma-ilp32f
    residual add bf16->bf16 2x160 (1 invocations): bitwise |}]
