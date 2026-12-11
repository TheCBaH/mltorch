(* Native bfloat16 conversions under qemu: the bfloat16 results' stores
   ([vfncvtbf16.f.f.w], with or without the NaN fixup) and loads
   ([vfwcvtbf16.f.f.v]) for each set of approved forms, under register groups
   of four and of eight at VLEN 128 and 1024, bitwise against the binary32
   oracle. Each kernel's selected features and the encoder profile they
   derive say which forms reached the code: legalization expands any other
   shape, and with no form approved nothing changes. *)

module T = Machine_model_test.Model_test
module M = Machine_model.Mir_model
module R = Machine_rivet_riscv32_mir.Rv32_mir_route
module F = Machine_ir.Mir_bf16

let planned target =
  Ssa_backends.Pipeline.Planned
    { numerics = Ssa_ir.Ssa_numerics.Fp32_ordered; target }

let cpu vlen =
  Fmt.str
    "rv32,d=false,zve32f=true,vlen=%d,elen=32,zfbfmin=true,zvfbfmin=true,zvfbfwma=true,rvv_ta_all_1s=true,rvv_ma_all_1s=true"
    vlen

let form_sets =
  [
    ("none", F.Forms.empty);
    ("narrow_v", F.Forms.of_list [ F.Form.Narrow_v ]);
    ("narrow_v_nan_fixup", F.Forms.of_list [ F.Form.Narrow_v_nan_fixup ]);
    ("widen_v", F.Forms.of_list [ F.Form.Widen_v ]);
    ("narrow_v, widen_v", F.Forms.of_list [ F.Form.Narrow_v; F.Form.Widen_v ]);
  ]

(* The forms each kernel's selected code uses, and its encoder profile. *)
let census ~bf16 ~registers ~target g =
  match
    M.prepare
      ~route:(R.route ~approvals:(R.Approvals.Synthetic bf16) ~registers ())
      ~pipeline:(planned target)
      (T.bundle (g ()))
  with
  | Error _ -> "refused"
  | Ok m ->
      String.concat "; "
        (List.map
           (fun (v : M.Kernel_view.t) ->
             match
               R.publish ~bf16 ~registers ~allocation:R.Allocation.Scanned
                 ~sites:(M.sites v.M.Kernel_view.invocation)
                 v.M.Kernel_view.program
             with
             | Error e -> e
             | Ok p ->
                 let phys = Machine_model.Mir_artifact.program p.R.artifact in
                 let forms =
                   F.Forms.of_list
                     (List.concat_map
                        (fun (f : _ Machine_ir.Mir_phys.Func.t) ->
                          List.concat_map
                            (fun (b : _ Machine_ir.Mir_phys.Block.t) ->
                              List.filter_map
                                (function
                                  | Machine_ir.Mir_phys.Instr.Exec
                                      {
                                        instr =
                                          {
                                            Machine_ir.Mir_instr.op =
                                              Machine_ir.Mir_sel.Op.Machine o;
                                            _;
                                          };
                                        _;
                                      } ->
                                      Machine_target_riscv32.Rv32_op.bf16_form o
                                  | _ -> None)
                                b.Machine_ir.Mir_phys.Block.body)
                            f.Machine_ir.Mir_phys.Func.blocks)
                        phys.Machine_ir.Mir_phys.Program.funcs)
                 in
                 Fmt.str "%a %s" F.Forms.pp forms
                   (Machine_rivet_riscv32.Rv32_profile.name
                      (R.profile p.R.artifact)))
           (M.kernel_views m))

let residual_adds =
  List.filter
    (fun (name, _) -> String.starts_with ~prefix:"residual add" name)
    Machine_model_test.Transformer_fixtures.bf16_out

let groups =
  [
    (R.Registers.Grouped, Ssa_ir.Ssa_target.zve32f128, "m4");
    (R.Registers.Grouped8, Ssa_ir.Ssa_target.zve32f128_x32, "m8");
  ]

let%expect_test "native bfloat16 conversions under qemu" =
  List.iter
    (fun (registers, target, rname) ->
      List.iter
        (fun (fname, bf16) ->
          List.iter
            (fun (name, g) ->
              Fmt.pr "%s, %s, %s: %s@." rname fname name
                (census ~bf16 ~registers ~target g);
              List.iter
                (fun vlen ->
                  T.check
                    ~route:
                      (R.route ~approvals:(R.Approvals.Synthetic bf16)
                         ~cpu:(cpu vlen) ~registers ())
                    ~pipeline:(planned target) ~oracle:T.Fp32
                    ~constant:T.positive ~calls:1 (Fmt.str "  vlen %d" vlen) g)
                [ 128; 1024 ])
            residual_adds)
        form_sets)
    groups;
  [%expect
    {|
    m4, none, residual add bf16->bf16 2x160: [] rv32imf_zve32f-ilp32f
      vlen 128 (1 invocations): bitwise
      vlen 1024 (1 invocations): bitwise
    m4, none, residual add bf16->bf16 1x67: [] rv32imf_zve32f-ilp32f
      vlen 128 (1 invocations): bitwise
      vlen 1024 (1 invocations): bitwise
    m4, none, residual add bf16->bf16 1x33: [] rv32imf_zve32f-ilp32f
      vlen 128 (1 invocations): bitwise
      vlen 1024 (1 invocations): bitwise
    m4, narrow_v, residual add bf16->bf16 2x160: [narrow_v] rv32imf_zve32f_zvfbfwma-ilp32f
      vlen 128 (1 invocations): bitwise
      vlen 1024 (1 invocations): bitwise
    m4, narrow_v, residual add bf16->bf16 1x67: [narrow_v] rv32imf_zve32f_zvfbfwma-ilp32f
      vlen 128 (1 invocations): bitwise
      vlen 1024 (1 invocations): bitwise
    m4, narrow_v, residual add bf16->bf16 1x33: [narrow_v] rv32imf_zve32f_zvfbfwma-ilp32f
      vlen 128 (1 invocations): bitwise
      vlen 1024 (1 invocations): bitwise
    m4, narrow_v_nan_fixup, residual add bf16->bf16 2x160: [narrow_v_nan_fixup] rv32imf_zve32f_zvfbfwma-ilp32f
      vlen 128 (1 invocations): bitwise
      vlen 1024 (1 invocations): bitwise
    m4, narrow_v_nan_fixup, residual add bf16->bf16 1x67: [narrow_v_nan_fixup] rv32imf_zve32f_zvfbfwma-ilp32f
      vlen 128 (1 invocations): bitwise
      vlen 1024 (1 invocations): bitwise
    m4, narrow_v_nan_fixup, residual add bf16->bf16 1x33: [narrow_v_nan_fixup] rv32imf_zve32f_zvfbfwma-ilp32f
      vlen 128 (1 invocations): bitwise
      vlen 1024 (1 invocations): bitwise
    m4, widen_v, residual add bf16->bf16 2x160: [widen_v] rv32imf_zve32f_zvfbfwma-ilp32f
      vlen 128 (1 invocations): bitwise
      vlen 1024 (1 invocations): bitwise
    m4, widen_v, residual add bf16->bf16 1x67: [widen_v] rv32imf_zve32f_zvfbfwma-ilp32f
      vlen 128 (1 invocations): bitwise
      vlen 1024 (1 invocations): bitwise
    m4, widen_v, residual add bf16->bf16 1x33: [widen_v] rv32imf_zve32f_zvfbfwma-ilp32f
      vlen 128 (1 invocations): bitwise
      vlen 1024 (1 invocations): bitwise
    m4, narrow_v, widen_v, residual add bf16->bf16 2x160: [narrow_v, widen_v] rv32imf_zve32f_zvfbfwma-ilp32f
      vlen 128 (1 invocations): bitwise
      vlen 1024 (1 invocations): bitwise
    m4, narrow_v, widen_v, residual add bf16->bf16 1x67: [narrow_v, widen_v] rv32imf_zve32f_zvfbfwma-ilp32f
      vlen 128 (1 invocations): bitwise
      vlen 1024 (1 invocations): bitwise
    m4, narrow_v, widen_v, residual add bf16->bf16 1x33: [narrow_v, widen_v] rv32imf_zve32f_zvfbfwma-ilp32f
      vlen 128 (1 invocations): bitwise
      vlen 1024 (1 invocations): bitwise
    m8, none, residual add bf16->bf16 2x160: refused
      vlen 128: refused: invocation 0 (n0): publish: physical verifier: allocated fn0 bb4: target constraint: an undeclared slot
      vlen 1024: refused: invocation 0 (n0): publish: physical verifier: allocated fn0 bb4: target constraint: an undeclared slot
    m8, none, residual add bf16->bf16 1x67: refused
      vlen 128: refused: invocation 0 (n0): publish: physical verifier: allocated fn0 bb7: target constraint: an undeclared slot
      vlen 1024: refused: invocation 0 (n0): publish: physical verifier: allocated fn0 bb7: target constraint: an undeclared slot
    m8, none, residual add bf16->bf16 1x33: refused
      vlen 128: refused: invocation 0 (n0): publish: physical verifier: allocated fn0 bb7: target constraint: an undeclared slot
      vlen 1024: refused: invocation 0 (n0): publish: physical verifier: allocated fn0 bb7: target constraint: an undeclared slot
    m8, narrow_v, residual add bf16->bf16 2x160: [narrow_v] rv32imf_zve32f_zvfbfwma-ilp32f
      vlen 128 (1 invocations): bitwise
      vlen 1024 (1 invocations): bitwise
    m8, narrow_v, residual add bf16->bf16 1x67: [narrow_v] rv32imf_zve32f_zvfbfwma-ilp32f
      vlen 128 (1 invocations): bitwise
      vlen 1024 (1 invocations): bitwise
    m8, narrow_v, residual add bf16->bf16 1x33: [narrow_v] rv32imf_zve32f_zvfbfwma-ilp32f
      vlen 128 (1 invocations): bitwise
      vlen 1024 (1 invocations): bitwise
    m8, narrow_v_nan_fixup, residual add bf16->bf16 2x160: [narrow_v_nan_fixup] rv32imf_zve32f_zvfbfwma-ilp32f
      vlen 128 (1 invocations): bitwise
      vlen 1024 (1 invocations): bitwise
    m8, narrow_v_nan_fixup, residual add bf16->bf16 1x67: [narrow_v_nan_fixup] rv32imf_zve32f_zvfbfwma-ilp32f
      vlen 128 (1 invocations): bitwise
      vlen 1024 (1 invocations): bitwise
    m8, narrow_v_nan_fixup, residual add bf16->bf16 1x33: [narrow_v_nan_fixup] rv32imf_zve32f_zvfbfwma-ilp32f
      vlen 128 (1 invocations): bitwise
      vlen 1024 (1 invocations): bitwise
    m8, widen_v, residual add bf16->bf16 2x160: refused
      vlen 128: refused: invocation 0 (n0): publish: physical verifier: allocated fn0 bb4: target constraint: an undeclared slot
      vlen 1024: refused: invocation 0 (n0): publish: physical verifier: allocated fn0 bb4: target constraint: an undeclared slot
    m8, widen_v, residual add bf16->bf16 1x67: refused
      vlen 128: refused: invocation 0 (n0): publish: physical verifier: allocated fn0 bb7: target constraint: an undeclared slot
      vlen 1024: refused: invocation 0 (n0): publish: physical verifier: allocated fn0 bb7: target constraint: an undeclared slot
    m8, widen_v, residual add bf16->bf16 1x33: refused
      vlen 128: refused: invocation 0 (n0): publish: physical verifier: allocated fn0 bb7: target constraint: an undeclared slot
      vlen 1024: refused: invocation 0 (n0): publish: physical verifier: allocated fn0 bb7: target constraint: an undeclared slot
    m8, narrow_v, widen_v, residual add bf16->bf16 2x160: [narrow_v, widen_v] rv32imf_zve32f_zvfbfwma-ilp32f
      vlen 128 (1 invocations): bitwise
      vlen 1024 (1 invocations): bitwise
    m8, narrow_v, widen_v, residual add bf16->bf16 1x67: [narrow_v, widen_v] rv32imf_zve32f_zvfbfwma-ilp32f
      vlen 128 (1 invocations): bitwise
      vlen 1024 (1 invocations): bitwise
    m8, narrow_v, widen_v, residual add bf16->bf16 1x33: [narrow_v, widen_v] rv32imf_zve32f_zvfbfwma-ilp32f
      vlen 128 (1 invocations): bitwise
      vlen 1024 (1 invocations): bitwise |}]

(* NaNs of either sign, infinities, subnormals and values that round to
   infinity through both narrowings, with and without the fixup, compared as
   raw bfloat16 bits; then the narrowing run at the binary32 group's own SEW
   (no [vsetvli] of its own), which qemu shows wrong. *)
let%expect_test "native bfloat16 narrowing on special values" =
  List.iter
    (fun (registers, target, rname) ->
      List.iter
        (fun narrowing ->
          let bf16 = F.Forms.of_list [ narrowing; F.Form.Widen_v ] in
          List.iter
            (fun (name, g) ->
              T.check
                ~route:
                  (R.route ~approvals:(R.Approvals.Synthetic bf16)
                     ~cpu:(cpu 128) ~registers ())
                ~pipeline:(planned target) ~oracle:T.Fp32
                ~input:T.adversarial_input
                ~constant:(fun sg -> T.adversarial ~salt:3 sg)
                ~calls:1
                (Fmt.str "%s, %a, %s" rname F.Form.pp narrowing name)
                g)
            residual_adds)
        [ F.Form.Narrow_v; F.Form.Narrow_v_nan_fixup ])
    groups;
  List.iter
    (fun (name, g) ->
      T.check
        ~route:
          (R.route
             ~mutation:
               Machine_rivet_riscv32_mir.Rv32_mir_module.F.Mutation
               .Bf16_stale_sew
             ~approvals:
               (R.Approvals.Synthetic (F.Forms.of_list [ F.Form.Narrow_v ]))
             ~cpu:(cpu 128) ~registers:R.Registers.Grouped ())
        ~pipeline:(planned Ssa_ir.Ssa_target.zve32f128)
        ~oracle:T.Fp32 ~constant:T.positive ~calls:1 ("stale SEW, " ^ name) g)
    residual_adds;
  [%expect
    {|
    m4, narrow_v, residual add bf16->bf16 2x160 (1 invocations): bitwise
    m4, narrow_v, residual add bf16->bf16 1x67 (1 invocations): bitwise
    m4, narrow_v, residual add bf16->bf16 1x33 (1 invocations): bitwise
    m4, narrow_v_nan_fixup, residual add bf16->bf16 2x160 (1 invocations): bitwise
    m4, narrow_v_nan_fixup, residual add bf16->bf16 1x67 (1 invocations): bitwise
    m4, narrow_v_nan_fixup, residual add bf16->bf16 1x33 (1 invocations): bitwise
    m8, narrow_v, residual add bf16->bf16 2x160 (1 invocations): bitwise
    m8, narrow_v, residual add bf16->bf16 1x67 (1 invocations): bitwise
    m8, narrow_v, residual add bf16->bf16 1x33 (1 invocations): bitwise
    m8, narrow_v_nan_fixup, residual add bf16->bf16 2x160 (1 invocations): bitwise
    m8, narrow_v_nan_fixup, residual add bf16->bf16 1x67 (1 invocations): bitwise
    m8, narrow_v_nan_fixup, residual add bf16->bf16 1x33 (1 invocations): bitwise
    timeout: the monitored command dumped core
    stale SEW, residual add bf16->bf16 2x160 (1 invocations): invocation 0 (n0): unsupported(the process was stopped by signal -5)
    timeout: the monitored command dumped core
    stale SEW, residual add bf16->bf16 1x67 (1 invocations): invocation 0 (n0): unsupported(the process was stopped by signal -5)
    timeout: the monitored command dumped core
    stale SEW, residual add bf16->bf16 1x33 (1 invocations): invocation 0 (n0): unsupported(the process was stopped by signal -5) |}]

(* Approved but expanded: under single registers a sixteen-lane conversion is
   four slices, which no native form covers, so legalization expands it before
   the split; nothing native is selected, the default vector profile encodes
   it, and the answers are unchanged. *)
let%expect_test "approved forms at a shape no form takes stay expanded" =
  let bf16 = F.Forms.of_list [ F.Form.Narrow_v; F.Form.Widen_v ] in
  List.iter
    (fun (name, g) ->
      Fmt.pr "m1, %s: %s@." name
        (census ~bf16 ~registers:R.Registers.Single
           ~target:Ssa_ir.Ssa_target.zve32f128 g);
      T.check
        ~route:
          (R.route ~approvals:(R.Approvals.Synthetic bf16) ~cpu:(cpu 128)
             ~registers:R.Registers.Single ())
        ~pipeline:(planned Ssa_ir.Ssa_target.zve32f128)
        ~oracle:T.Fp32 ~constant:T.positive ~calls:1 "  vlen 128" g)
    residual_adds;
  [%expect
    {|
    m1, residual add bf16->bf16 2x160: [] rv32imf_zve32f-ilp32f
      vlen 128 (1 invocations): bitwise
    m1, residual add bf16->bf16 1x67: [] rv32imf_zve32f-ilp32f
      vlen 128 (1 invocations): bitwise
    m1, residual add bf16->bf16 1x33: [] rv32imf_zve32f-ilp32f
      vlen 128 (1 invocations): bitwise |}]

(* Groups of eight with the loads widened by integer operations (no executor
   is approved for the native widening): thirty-two 16-bit lanes are half a
   group of eight, loaded at LMUL 4 and extended into the whole group, for
   every bfloat16 transformer fixture. LMUL 8 allocates two groups, so an
   instruction reading three vectors stays refused: the reference GELU's
   truncation guard here, and above, with no native narrowing, the integer
   store's NaN select. *)
let%expect_test "every bfloat16 fixture under groups of eight" =
  let bf16 = F.Forms.of_list [ F.Form.Narrow_v ] in
  List.iter
    (fun (name, g) ->
      Fmt.pr "%s: %s@." name
        (census ~bf16 ~registers:R.Registers.Grouped8
           ~target:Ssa_ir.Ssa_target.zve32f128_x32 g);
      List.iter
        (fun vlen ->
          T.check
            ~route:
              (R.route ~approvals:(R.Approvals.Synthetic bf16) ~cpu:(cpu vlen)
                 ~registers:R.Registers.Grouped8 ())
            ~pipeline:(planned Ssa_ir.Ssa_target.zve32f128_x32)
            ~oracle:T.Fp32 ~constant:T.positive ~calls:1
            (Fmt.str "  vlen %d" vlen) g)
        [ 128; 1024 ])
    Machine_model_test.Transformer_fixtures.bf16_out;
  [%expect
    {|
    residual add bf16->bf16 2x160: [narrow_v] rv32imf_zve32f_zvfbfwma-ilp32f
      vlen 128 (1 invocations): bitwise
      vlen 1024 (1 invocations): bitwise
    residual add bf16->bf16 1x67: [narrow_v] rv32imf_zve32f_zvfbfwma-ilp32f
      vlen 128 (1 invocations): bitwise
      vlen 1024 (1 invocations): bitwise
    residual add bf16->bf16 1x33: [narrow_v] rv32imf_zve32f_zvfbfwma-ilp32f
      vlen 128 (1 invocations): bitwise
      vlen 1024 (1 invocations): bitwise
    rms norm bf16->bf16 2x160: [narrow_v] rv32imf_zve32f_zvfbfwma-ilp32f
      vlen 128 (1 invocations): bitwise
      vlen 1024 (1 invocations): bitwise
    rms norm bf16->bf16 1x67: [narrow_v] rv32imf_zve32f_zvfbfwma-ilp32f
      vlen 128 (1 invocations): bitwise
      vlen 1024 (1 invocations): bitwise
    rms norm bf16->bf16 1x33: [narrow_v] rv32imf_zve32f_zvfbfwma-ilp32f
      vlen 128 (1 invocations): bitwise
      vlen 1024 (1 invocations): bitwise
    tanh gelu mul bf16->bf16 2x160: refused
      vlen 128: refused: invocation 0 (n0): publish: physical verifier: allocated fn0 bb4: target constraint: an undeclared slot
      vlen 1024: refused: invocation 0 (n0): publish: physical verifier: allocated fn0 bb4: target constraint: an undeclared slot
    tanh gelu mul bf16->bf16 1x67: refused
      vlen 128: refused: invocation 0 (n0): publish: physical verifier: allocated fn0 bb7: target constraint: an undeclared slot
      vlen 1024: refused: invocation 0 (n0): publish: physical verifier: allocated fn0 bb7: target constraint: an undeclared slot
    tanh gelu mul bf16->bf16 1x33: refused
      vlen 128: refused: invocation 0 (n0): publish: physical verifier: allocated fn0 bb7: target constraint: an undeclared slot
      vlen 1024: refused: invocation 0 (n0): publish: physical verifier: allocated fn0 bb7: target constraint: an undeclared slot |}]
