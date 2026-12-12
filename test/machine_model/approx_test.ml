(* The approximate activation through generic Machine IR: tanh GELU bitwise
   the hand-written policy oracle under both binary32 policies that admit it,
   distinct from the reference tanh's meaning, refused elsewhere, and absent
   from every graph without a tanh GELU. *)

module A = Approx_fixtures
module T = Model_test

let ordered = A.pipeline Ssa_ir.Ssa_numerics.Fp32_ordered
let contracted = A.pipeline Ssa_ir.Ssa_numerics.Fp32_contracted

let%expect_test "Fp32_ordered and Fp32_contracted: bitwise the policy oracle" =
  List.iter
    (fun (policy, pipeline) ->
      List.iter
        (fun (target_name, target) ->
          List.iter
            (fun (name, g) ->
              A.check ~pipeline:(pipeline target)
                (Fmt.str "%s, %s, %s" name policy target_name, g))
            A.fixtures)
        [
          ("scalar", Ssa_ir.Ssa_target.scalar);
          ("neon128", Ssa_ir.Ssa_target.neon128);
        ])
    [ ("fp32_ordered", ordered); ("fp32_contracted", contracted) ];
  [%expect
    {|
    tanh gelu mul 2x160, fp32_ordered, scalar, approx (2 invocations): bitwise
    tanh gelu mul 1x67, fp32_ordered, scalar, approx (2 invocations): bitwise
    tanh gelu mul 1x33, fp32_ordered, scalar, approx (2 invocations): bitwise
    tanh gelu mul 2x160, fp32_ordered, neon128, approx (2 invocations): bitwise
    tanh gelu mul 1x67, fp32_ordered, neon128, approx (2 invocations): bitwise
    tanh gelu mul 1x33, fp32_ordered, neon128, approx (2 invocations): bitwise
    tanh gelu mul 2x160, fp32_contracted, scalar, approx (2 invocations): bitwise
    tanh gelu mul 1x67, fp32_contracted, scalar, approx (2 invocations): bitwise
    tanh gelu mul 1x33, fp32_contracted, scalar, approx (2 invocations): bitwise
    tanh gelu mul 2x160, fp32_contracted, neon128, approx (2 invocations): bitwise
    tanh gelu mul 1x67, fp32_contracted, neon128, approx (2 invocations): bitwise
    tanh gelu mul 1x33, fp32_contracted, neon128, approx (2 invocations): bitwise |}]

let%expect_test "the reference tanh's meaning is not the policy's" =
  List.iter
    (fun (name, g) ->
      A.check ~oracle:A.reference_meaning
        ~pipeline:(ordered Ssa_ir.Ssa_target.scalar)
        (name ^ ", against the reference meaning", g))
    A.fixtures;
  [%expect
    {|
    tanh gelu mul 2x160, against the reference meaning, approx (2 invocations): DIFFERS
    tanh gelu mul 1x67, against the reference meaning, approx (2 invocations): DIFFERS
    tanh gelu mul 1x33, against the reference meaning, approx (2 invocations): DIFFERS |}]

let%expect_test "a policy that does not compute in binary32 refuses it" =
  List.iter
    (fun (label, pipeline) ->
      A.check ~pipeline (label, List.hd A.fixtures |> snd))
    [
      ("exact", Ssa_backends.Pipeline.Exact);
      ("representation", Ssa_backends.Pipeline.Representation);
      ( "simd_fp32_relaxed",
        A.pipeline Ssa_ir.Ssa_numerics.Simd_fp32_relaxed
          Ssa_ir.Ssa_target.neon128 );
    ];
  [%expect
    {|
    exact, approx: refused: invocation 0 (n0): the reference_f64 policy does not run the approx activation: it is admitted only where every kernel is binary32; invocation 1 (n1): the reference_f64 policy does not run the approx activation: it is admitted only where every kernel is binary32
    representation, approx: refused: invocation 0 (n0): the reference_f64 policy does not run the approx activation: it is admitted only where every kernel is binary32; invocation 1 (n1): the reference_f64 policy does not run the approx activation: it is admitted only where every kernel is binary32
    simd_fp32_relaxed, approx: refused: invocation 0 (n0): the simd_fp32_relaxed policy does not run the approx activation: it is admitted only where every kernel is binary32; invocation 1 (n1): the simd_fp32_relaxed policy does not run the approx activation: it is admitted only where every kernel is binary32 |}]

(* The coarse activation the same way: bitwise its own hand-written oracle
   under both binary32 policies, and not the approximate activation's. *)
let%expect_test "the coarse activation: bitwise its own oracle" =
  List.iter
    (fun (policy, pipeline) ->
      List.iter
        (fun (target_name, target) ->
          List.iter
            (fun (name, g) ->
              A.check ~activation:Activation_policy.Coarse
                ~oracle:A.coarse_oracle ~pipeline:(pipeline target)
                (Fmt.str "%s, %s, %s" name policy target_name, g))
            A.fixtures)
        [
          ("scalar", Ssa_ir.Ssa_target.scalar);
          ("neon128", Ssa_ir.Ssa_target.neon128);
        ])
    [ ("fp32_ordered", ordered); ("fp32_contracted", contracted) ];
  List.iter
    (fun (name, g) ->
      A.check ~activation:Activation_policy.Coarse
        ~pipeline:(ordered Ssa_ir.Ssa_target.scalar)
        (name ^ ", against the approximate oracle", g))
    A.fixtures;
  A.check ~activation:Activation_policy.Coarse
    ~pipeline:
      (A.pipeline Ssa_ir.Ssa_numerics.Simd_fp32_relaxed
         Ssa_ir.Ssa_target.neon128)
    ("simd_fp32_relaxed", List.hd A.fixtures |> snd);
  [%expect
    {|
    tanh gelu mul 2x160, fp32_ordered, scalar, coarse (2 invocations): bitwise
    tanh gelu mul 1x67, fp32_ordered, scalar, coarse (2 invocations): bitwise
    tanh gelu mul 1x33, fp32_ordered, scalar, coarse (2 invocations): bitwise
    tanh gelu mul 2x160, fp32_ordered, neon128, coarse (2 invocations): bitwise
    tanh gelu mul 1x67, fp32_ordered, neon128, coarse (2 invocations): bitwise
    tanh gelu mul 1x33, fp32_ordered, neon128, coarse (2 invocations): bitwise
    tanh gelu mul 2x160, fp32_contracted, scalar, coarse (2 invocations): bitwise
    tanh gelu mul 1x67, fp32_contracted, scalar, coarse (2 invocations): bitwise
    tanh gelu mul 1x33, fp32_contracted, scalar, coarse (2 invocations): bitwise
    tanh gelu mul 2x160, fp32_contracted, neon128, coarse (2 invocations): bitwise
    tanh gelu mul 1x67, fp32_contracted, neon128, coarse (2 invocations): bitwise
    tanh gelu mul 1x33, fp32_contracted, neon128, coarse (2 invocations): bitwise
    tanh gelu mul 2x160, against the approximate oracle, coarse (2 invocations): DIFFERS
    tanh gelu mul 1x67, against the approximate oracle, coarse (2 invocations): DIFFERS
    tanh gelu mul 1x33, against the approximate oracle, coarse (2 invocations): DIFFERS
    simd_fp32_relaxed, coarse: refused: invocation 0 (n0): the simd_fp32_relaxed policy does not run the coarse activation: it is admitted only where every kernel is binary32; invocation 1 (n1): the simd_fp32_relaxed policy does not run the coarse activation: it is admitted only where every kernel is binary32 |}]

let%expect_test "graphs without a tanh GELU: the same Loop programs" =
  List.iter
    (fun (name, g) ->
      Fmt.pr "%s: %s@." name
        (if
           A.programs ~activation:Activation_policy.Approximate g
           = A.programs ~activation:Activation_policy.Reference g
         then "identical"
         else "DIFFER"))
    A.untouched;
  (* and the one with one: a different program *)
  let _, g = List.hd A.fixtures in
  Fmt.pr "tanh gelu mul: %s@."
    (if
       A.programs ~activation:Activation_policy.Approximate g
       = A.programs ~activation:Activation_policy.Reference g
     then "IDENTICAL"
     else "differs");
  [%expect
    {|
    tanh: identical
    gelu exact: identical
    chain: identical
    tanh gelu mul: differs |}]

(* How far the approximate and the coarse activation move tanh GELU from the reference one,
   both binary32 (the bundle oracle over each bundle), on inputs past the
   clamp: the output is GELU times the second input (|up| <= 12). *)
let%expect_test "distance from the reference activation" =
  List.iter
    (fun (name, g) ->
      let g = g () in
      let inputs =
        List.mapi
          (fun i id -> (id, A.wide ~salt:i i (T.sig_of g id)))
          g.Graph_ir.Graph.inputs
      in
      let run activation =
        T.expected T.Fp32 g (T.bundle ~activation g) ~constants:[] ~inputs
      in
      let reference = run Activation_policy.Reference in
      List.iter
        (fun activation ->
          let d =
            Loop_ir.Loop_numeric_diff.compare ~atol:1e-5 ~rtol:0.
              ~actual:
                (Graph_ir.Tensor_id.Map.find
                   (List.hd g.Graph_ir.Graph.outputs)
                   (run activation))
              ~reference:
                (Graph_ir.Tensor_id.Map.find
                   (List.hd g.Graph_ir.Graph.outputs)
                   reference)
          in
          Fmt.pr "%s, %s: %d cells, max abs %.3g, %d beyond 1e-5@." name
            (Activation_policy.name activation)
            d.Loop_ir.Loop_numeric_diff.cells
            d.Loop_ir.Loop_numeric_diff.max_abs
            d.Loop_ir.Loop_numeric_diff.failing)
        [ Activation_policy.Approximate; Activation_policy.Coarse ])
    A.fixtures;
  [%expect
    {|
    tanh gelu mul 2x160, approx: 320 cells, max abs 0.00132, 107 beyond 1e-5
    tanh gelu mul 2x160, coarse: 320 cells, max abs 0.243, 112 beyond 1e-5
    tanh gelu mul 1x67, approx: 67 cells, max abs 0.00128, 21 beyond 1e-5
    tanh gelu mul 1x67, coarse: 67 cells, max abs 0.243, 23 beyond 1e-5
    tanh gelu mul 1x33, approx: 33 cells, max abs 0.000835, 10 beyond 1e-5
    tanh gelu mul 1x33, coarse: 33 cells, max abs 0.243, 11 beyond 1e-5 |}]

(* The production selection path from a key's spelling: the activation and
   the policy are read off the key, the bundle is built under the activation,
   and the family's own builder runs it. C through the Loop and the SSA routes
   (compiled and run), generic Machine IR through an SSA key; every result
   bitwise the hand-written oracle. *)
let%expect_test "from a key's spelling to a run" =
  let module K = Lowering_key in
  let to_activation = function
    | Loop_ir.Loop_numerics.Activation.Approximate ->
        Activation_policy.Approximate
    | Loop_ir.Loop_numerics.Activation.Coarse -> Activation_policy.Coarse
    | Loop_ir.Loop_numerics.Activation.Reference -> Activation_policy.Reference
  in
  let name, g = List.hd A.fixtures in
  let g = g () in
  let inputs =
    List.mapi
      (fun i id -> (id, A.wide ~salt:i i (T.sig_of g id)))
      g.Graph_ir.Graph.inputs
  in
  let expected =
    match A.oracle with T.Custom f -> f g [] inputs | _ -> assert false
  in
  let verdict outs =
    if
      List.for_all2
        (fun id t ->
          T.bits t = T.bits (Graph_ir.Tensor_id.Map.find id expected))
        g.Graph_ir.Graph.outputs outs
    then "bitwise"
    else "DIFFERS"
  in
  let c ~activation ~numerics ~kernel =
    let b =
      Err.or_raise ~pp_error:Loop_ir.Loop_bundle.pp_error
        (Loop_ir.Loop_bundle.build ~config:Loop_ir.Loop_bundle_c.default_config
           ~activation g)
    in
    let dir = Loop_c_exec.Proc.temp_dir "approx_key" in
    Fun.protect
      ~finally:(fun () -> Loop_c_exec.Proc.remove_tree dir)
      (fun () ->
        match
          Err.payload
            (let open Err.Syntax in
             let* p =
               Loop_c_exec.Host.prepare ~numerics ?kernel ~dir b
                 ~constants:(fun _ -> None)
             in
             Loop_c_exec.Host.run p ~bind:(fun id -> List.assoc_opt id inputs))
        with
        | Ok outs -> verdict outs
        | Error e -> Fmt.str "%a" Loop_c_exec.Host.pp_error e)
  in
  List.iter
    (fun s ->
      let v = Result.get_ok (K.of_name s) in
      let result =
        match v with
        | K.C (K.Route.Loop spec) ->
            c
              ~activation:(to_activation spec.K.Loop_spec.activation)
              ~numerics:(Option.get spec.K.Loop_spec.numerics)
              ~kernel:None
        | K.C (K.Route.Ssa spec) ->
            let numerics = Option.get spec.K.Ssa_spec.numerics in
            c
              ~activation:(to_activation spec.K.Ssa_spec.activation)
              ~numerics
              ~kernel:
                (Some
                   (Ssa_backends.c
                      ~pipeline:
                        (A.pipeline
                           (Option.get
                              (Ssa_ir.Ssa_numerics.of_name
                                 (Loop_ir.Loop_numerics.name numerics)))
                           Ssa_ir.Ssa_target.scalar)))
        | K.Ssa spec -> (
            let numerics = Option.get spec.K.Ssa_spec.numerics in
            let pipeline =
              A.pipeline
                (Option.get
                   (Ssa_ir.Ssa_numerics.of_name
                      (Loop_ir.Loop_numerics.name numerics)))
                Ssa_ir.Ssa_target.scalar
            in
            let b =
              T.bundle ~activation:(to_activation spec.K.Ssa_spec.activation) g
            in
            let module M = Machine_model.Mir_model in
            match M.prepare ~pipeline b with
            | Error rs ->
                Fmt.str "refused: %a" Fmt.(list ~sep:(any "; ") M.Refusal.pp) rs
            | Ok m -> (
                match M.Context.create m ~constants:(fun _ -> None) with
                | Error s -> Fmt.str "%a" M.Stop.pp s
                | Ok cx -> (
                    match
                      M.Context.run cx ~inputs:(fun id ->
                          List.assoc_opt id inputs)
                    with
                    | Ok outs -> verdict outs
                    | Error s -> Fmt.str "%a" M.Stop.pp s)))
        | _ -> "not a route this test runs"
      in
      Fmt.pr "%s, %s: %s@." name s result)
    [
      "c:loop/fp32_ordered/approx";
      "c:ssa/fp32_ordered/approx";
      "ssa:fp32_ordered/approx";
      "ssa:fp32_contracted/approx";
    ];
  [%expect
    {|
    tanh gelu mul 2x160, c:loop/fp32_ordered/approx: bitwise
    tanh gelu mul 2x160, c:ssa/fp32_ordered/approx: bitwise
    tanh gelu mul 2x160, ssa:fp32_ordered/approx: bitwise
    tanh gelu mul 2x160, ssa:fp32_contracted/approx: bitwise |}]

let%expect_test "the C and Wasm builders refuse a policy that is not binary32" =
  let _, g = List.hd A.fixtures in
  let b =
    Err.or_raise ~pp_error:Loop_ir.Loop_bundle.pp_error
      (Loop_ir.Loop_bundle.build ~config:Loop_ir.Loop_bundle_c.default_config
         ~activation:Activation_policy.Approximate (g ()))
  in
  List.iter
    (fun numerics ->
      let n = Loop_ir.Loop_numerics.name numerics in
      (match Err.payload (Loop_ir.Loop_bundle_c.build ~numerics b) with
      | Ok _ -> Fmt.pr "c %s: built@." n
      | Error e -> Fmt.pr "c %s: %a@." n Loop_ir.Loop_bundle_c.pp_error e);
      match Err.payload (Loop_ir.Loop_bundle_wasm.build ~numerics b) with
      | Ok _ -> Fmt.pr "wasm %s: built@." n
      | Error e -> Fmt.pr "wasm %s: %a@." n Loop_ir.Loop_bundle_wasm.pp_error e)
    Loop_ir.Loop_numerics.[ Fp32_ordered; Simd_fp32_relaxed; Reference_f64 ];
  [%expect
    {|
    c fp32_ordered: built
    wasm fp32_ordered: built
    c simd_fp32_relaxed: the simd_fp32_relaxed policy does not run the approx activation: it is admitted only where every kernel is binary32
    wasm simd_fp32_relaxed: the simd_fp32_relaxed policy does not run the approx activation: it is admitted only where every kernel is binary32
    c reference_f64: the reference_f64 policy does not run the approx activation: it is admitted only where every kernel is binary32
    wasm reference_f64: the reference_f64 policy does not run the approx activation: it is admitted only where every kernel is binary32 |}]

(* [Fp32_relaxed]: the coarse activation contracted, bitwise its own
   hand-written oracle on every target with a fused operation and route, and
   not the uncontracted oracle, so the contraction happened. On the scalar
   target, which guarantees no fused operation, nothing is contracted. *)
let%expect_test "Fp32_relaxed: the coarse activation contracted" =
  let module M = Machine_model.Mir_model in
  let relaxed = A.pipeline Ssa_ir.Ssa_numerics.Fp32_relaxed in
  List.iter
    (fun (target_name, target, routes) ->
      List.iter
        (fun (route_name, route) ->
          List.iter
            (fun (name, g) ->
              List.iter
                (fun (input_name, input) ->
                  A.check ?route ~activation:Activation_policy.Coarse ~input
                    ~oracle:A.coarse_relaxed_oracle ~pipeline:(relaxed target)
                    ( Fmt.str "%s, %s, %s, %s" name target_name route_name
                        input_name,
                      g ))
                [ ("wide", A.wide); ("dense", A.dense) ])
            A.fixtures)
        routes)
    [
      ( "neon128",
        Ssa_ir.Ssa_target.neon128,
        [
          ("generic", None); ("aarch64", Some (M.Route.Aarch64 M.Stage.Scanned));
        ] );
      ( "zve32f128",
        Ssa_ir.Ssa_target.zve32f128,
        [
          ("generic", None); ("riscv32", Some (M.Route.Riscv32 M.Stage.Scanned));
        ] );
    ];
  List.iter
    (fun (name, g) ->
      A.check ~activation:Activation_policy.Coarse ~oracle:A.coarse_oracle
        ~pipeline:(relaxed Ssa_ir.Ssa_target.neon128)
        (name ^ ", against the uncontracted oracle", g);
      A.check ~activation:Activation_policy.Coarse ~oracle:A.coarse_oracle
        ~pipeline:(relaxed Ssa_ir.Ssa_target.scalar)
        (name ^ ", scalar target, against the uncontracted oracle", g))
    A.fixtures;
  [%expect
    {|
    tanh gelu mul 2x160, neon128, generic, wide, coarse (2 invocations): bitwise
    tanh gelu mul 2x160, neon128, generic, dense, coarse (2 invocations): bitwise
    tanh gelu mul 1x67, neon128, generic, wide, coarse (2 invocations): bitwise
    tanh gelu mul 1x67, neon128, generic, dense, coarse (2 invocations): bitwise
    tanh gelu mul 1x33, neon128, generic, wide, coarse (2 invocations): bitwise
    tanh gelu mul 1x33, neon128, generic, dense, coarse (2 invocations): bitwise
    tanh gelu mul 2x160, neon128, aarch64, wide, coarse (2 invocations): bitwise
    tanh gelu mul 2x160, neon128, aarch64, dense, coarse (2 invocations): bitwise
    tanh gelu mul 1x67, neon128, aarch64, wide, coarse (2 invocations): bitwise
    tanh gelu mul 1x67, neon128, aarch64, dense, coarse (2 invocations): bitwise
    tanh gelu mul 1x33, neon128, aarch64, wide, coarse (2 invocations): bitwise
    tanh gelu mul 1x33, neon128, aarch64, dense, coarse (2 invocations): bitwise
    tanh gelu mul 2x160, zve32f128, generic, wide, coarse (2 invocations): bitwise
    tanh gelu mul 2x160, zve32f128, generic, dense, coarse (2 invocations): bitwise
    tanh gelu mul 1x67, zve32f128, generic, wide, coarse (2 invocations): bitwise
    tanh gelu mul 1x67, zve32f128, generic, dense, coarse (2 invocations): bitwise
    tanh gelu mul 1x33, zve32f128, generic, wide, coarse (2 invocations): bitwise
    tanh gelu mul 1x33, zve32f128, generic, dense, coarse (2 invocations): bitwise
    tanh gelu mul 2x160, zve32f128, riscv32, wide, coarse (2 invocations): bitwise
    tanh gelu mul 2x160, zve32f128, riscv32, dense, coarse (2 invocations): bitwise
    tanh gelu mul 1x67, zve32f128, riscv32, wide, coarse (2 invocations): bitwise
    tanh gelu mul 1x67, zve32f128, riscv32, dense, coarse (2 invocations): bitwise
    tanh gelu mul 1x33, zve32f128, riscv32, wide, coarse (2 invocations): bitwise
    tanh gelu mul 1x33, zve32f128, riscv32, dense, coarse (2 invocations): bitwise
    tanh gelu mul 2x160, against the uncontracted oracle, coarse (2 invocations): DIFFERS
    tanh gelu mul 2x160, scalar target, against the uncontracted oracle, coarse (2 invocations): bitwise
    tanh gelu mul 1x67, against the uncontracted oracle, coarse (2 invocations): DIFFERS
    tanh gelu mul 1x67, scalar target, against the uncontracted oracle, coarse (2 invocations): bitwise
    tanh gelu mul 1x33, against the uncontracted oracle, coarse (2 invocations): DIFFERS
    tanh gelu mul 1x33, scalar target, against the uncontracted oracle, coarse (2 invocations): bitwise |}]
