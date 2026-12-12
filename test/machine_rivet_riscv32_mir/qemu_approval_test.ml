(* The qemu route's executor identity: the [qemu-riscv32] resolved on PATH (its
   real path, digest and [--version] line) and the exact [-cpu]. The route
   offers the lowering what the approval table approves for that identity,
   admission checks an artifact's forms against the same set, and every run
   launches the hashed path. The devcontainer's qemu at the table's [-cpu] has
   a row; the same version and [-cpu] with another digest, the same binary at
   another [-cpu], or no [-cpu] at all have none. *)

module T = Machine_model_test.Model_test
module M = Machine_model.Mir_model
module R = Machine_rivet_riscv32_mir.Rv32_mir_route
module H = Machine_rivet_riscv32.Rv32_harness
module X = Machine_rivet_riscv32.Rv32_process.Executable
module F = Machine_ir.Mir_bf16
module A = Coral_bf16_approval
module N = Bf16_native_test

(* The [-cpu] of the table's qemu rows: the BF16 vector profile's. *)
let table_cpu =
  Option.get
    (Machine_rivet_riscv32.Rv32_profile.qemu_cpu
       Machine_rivet_riscv32.Rv32_profile.Rv32imf_zve32f_zvfbfwma_ilp32f)

(* The same core at VLEN 1024: a [-cpu] no row names. *)
let vlen1024_cpu =
  String.concat ","
    (List.map
       (function "vlen=128" -> "vlen=1024" | field -> field)
       (String.split_on_char ',' table_cpu))

let resolve ?cpu () =
  match R.Executor.resolve ?cpu () with
  | Ok e -> e
  | Error e -> failwith ("qemu_approval_test: " ^ e)

(* The same version and [-cpu] as [e], another executable digest. *)
let unqualified (e : R.Executor.t) =
  {
    e with
    R.Executor.qemu = { e.R.Executor.qemu with X.sha256 = String.make 64 '0' };
  }

let route_forms route =
  match route with
  | Machine_model.Mir_model_route.Route.Custom c ->
      c.Machine_model.Mir_model_route.Custom.bf16
  | _ -> failwith "qemu_approval_test: not a custom route"

let%expect_test "the executor's identity decides the offered forms" =
  let qualified = resolve ~cpu:table_cpu () in
  let row (e : R.Executor.t) =
    match R.Executor.identity e with
    | None -> "no identity"
    | Some i ->
        if
          List.exists
            (fun (r : A.Row.t) -> A.Identity.equal r.identity i)
            A.table
        then "a row"
        else "no row"
  in
  List.iter
    (fun (name, e) ->
      Fmt.pr "%s: %s, approved %a@." name (row e) F.Forms.pp
        (R.Executor.approved e))
    [
      ("table -cpu", qualified);
      ("another digest", unqualified qualified);
      ("vlen 1024", resolve ~cpu:vlen1024_cpu ());
      ("no -cpu", resolve ());
    ];
  (* the route resolves the same identity, and offers its forms unless told
     otherwise *)
  List.iter
    (fun (name, route) ->
      Fmt.pr "route, %s: %a@." name F.Forms.pp (route_forms route))
    [
      ("table -cpu", R.route ~cpu:table_cpu ());
      ("vlen 1024", R.route ~cpu:vlen1024_cpu ());
      ("no -cpu", R.route ());
      ( "vlen 1024, synthetic narrow_v",
        R.route
          ~approvals:
            (R.Approvals.Synthetic (F.Forms.of_list [ F.Form.Narrow_v ]))
          ~cpu:vlen1024_cpu () );
    ];
  [%expect
    {|
    table -cpu: a row, approved [flh, narrow_v, scalar_narrow,
                                 widen_v_nan_canonical, wmacc_vf, wmacc_vv]
    another digest: no row, approved []
    vlen 1024: no row, approved []
    no -cpu: no identity, approved []
    route, table -cpu: [flh, narrow_v, scalar_narrow, widen_v_nan_canonical,
                        wmacc_vf, wmacc_vv]
    route, vlen 1024: []
    route, no -cpu: []
    route, vlen 1024, synthetic narrow_v: [narrow_v] |}]

let name = "residual add bf16->bf16 1x33"
let g = List.assoc name Machine_model_test.Transformer_fixtures.bf16_out
let registers = R.Registers.Grouped
let target = Ssa_ir.Ssa_target.zve32f128

(* The kernel published under [bf16], then prepared for an executor approved
   for [approved]. *)
let admit ~bf16 ~approved =
  match
    M.prepare
      ~route:(R.route ~approvals:(R.Approvals.Synthetic bf16) ~registers ())
      ~pipeline:(N.planned target)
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
             | Error e -> "publish: " ^ e
             | Ok p -> (
                 Fmt.str "%a: " F.Forms.pp (R.bf16_forms p.R.artifact)
                 ^
                 match R.prepare ~bf16:approved p with
                 | Ok _ -> "admitted"
                 | Error e -> e))
           (M.kernel_views m))

let%expect_test "admission checks the artifact against the executor's approvals"
    =
  let qualified = resolve ~cpu:table_cpu () in
  let built = R.Executor.approved qualified in
  List.iter
    (fun (ename, e) ->
      Fmt.pr "built for the table's qemu, on %s: %s@." ename
        (admit ~bf16:built ~approved:(R.Executor.approved e)))
    [
      ("the table's qemu", qualified);
      ("another digest", unqualified qualified);
      ("vlen 1024", resolve ~cpu:vlen1024_cpu ());
    ];
  [%expect
    {|
    built for the table's qemu, on the table's qemu: [narrow_v]: admitted
    built for the table's qemu, on another digest: [narrow_v]: bf16 form not approved: narrow_v
    built for the table's qemu, on vlen 1024: [narrow_v]: bf16 form not approved: narrow_v |}]

let%expect_test "a run launches the hashed executable on the executor's -cpu" =
  let qualified = resolve ~cpu:table_cpu () in
  let runs = Queue.create () in
  let route =
    R.route ~cpu:table_cpu ~registers
      ~on_run:(fun o -> Queue.add (o.H.executable, o.H.cpu) runs)
      ()
  in
  Fmt.pr "%s: %s@." name
    (N.census ~bf16:(route_forms route) ~registers ~target g);
  T.check ~route ~pipeline:(N.planned target) ~oracle:T.Fp32
    ~constant:T.positive ~calls:1 name g;
  Fmt.pr "%d runs; executable %s; -cpu %s@." (Queue.length runs)
    (if
       Queue.fold
         (fun ok (x, _) -> ok && x = qualified.R.Executor.qemu.X.path)
         true runs
     then "the hashed path"
     else String.concat "; " (List.map fst (List.of_seq (Queue.to_seq runs))))
    (if Queue.fold (fun ok (_, c) -> ok && c = Some table_cpu) true runs then
       "the executor's"
     else "another");
  [%expect
    {|
    residual add bf16->bf16 1x33: [narrow_v] rv32imf_zve32f_zvfbfwma-ilp32f
    residual add bf16->bf16 1x33 (1 invocations): bitwise
    1 runs; executable the hashed path; -cpu the executor's |}]

(* The canonical widening ([widen_v_nan_canonical], approved for the table's
   qemu) only under the policy that leaves NaN bits unspecified: the kernel
   published under [Fp32_relaxed] records it, under [Fp32_ordered] the
   integer sequence keeps every NaN's bits. Both run under qemu on inputs
   with NaN cells, equal to their own plan, NaNs compared as one value. *)
let%expect_test "the canonical widening only where the policy permits it" =
  let qualified = resolve ~cpu:table_cpu () in
  let approved = R.Executor.approved qualified in
  let route = R.route ~cpu:table_cpu ~registers () in
  let input ~salt _ (sg : Tensor_sig.t) =
    Tensor.materialize sg.Tensor_sig.shape (fun c ->
        let k = (Vec6.offset sg.Tensor_sig.shape c :> int) + salt in
        if k mod 5 = 2 then Float.nan else float_of_int (k mod 7) -. 2.5)
  in
  List.iter
    (fun numerics ->
      let pipeline = Ssa_backends.Pipeline.Planned { numerics; target } in
      let forms =
        match M.prepare ~route ~pipeline (T.bundle (g ())) with
        | Error _ -> "refused"
        | Ok m ->
            String.concat "; "
              (List.map
                 (fun (v : M.Kernel_view.t) ->
                   match
                     R.publish ~bf16:approved ~registers
                       ~allocation:R.Allocation.Scanned
                       ~sites:(M.sites v.M.Kernel_view.invocation)
                       v.M.Kernel_view.program
                   with
                   | Error e -> "publish: " ^ e
                   | Ok p -> Fmt.str "%a" F.Forms.pp (R.bf16_forms p.R.artifact))
                 (M.kernel_views m))
      in
      Fmt.pr "%s: %s@." (Ssa_ir.Ssa_numerics.name numerics) forms;
      T.check ~route ~pipeline
        ~oracle:(Machine_model_test.Plan_oracle.make ~pipeline ())
        ~input name g)
    [ Ssa_ir.Ssa_numerics.Fp32_ordered; Ssa_ir.Ssa_numerics.Fp32_relaxed ];
  [%expect
    {|
    fp32_ordered: [narrow_v]
    residual add bf16->bf16 1x33 (1 invocations): bitwise, bitwise
    fp32_relaxed: [narrow_v, widen_v_nan_canonical]
    residual add bf16->bf16 1x33 (1 invocations): bitwise, bitwise |}]
