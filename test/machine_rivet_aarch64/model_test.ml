(* Whole bundles on the CPU: the model tests' graphs with every invocation
   compiled to an image of its own, each call against the reference
   evaluator. *)

module F = Native_test.Graph_fixtures
module T = Machine_model_test.Model_test
module Rt = Machine_rivet_aarch64.Rivet_a64_route

let route = Rt.route ()

(* Softmax and SDPA call the C library's exp: a declared dependency. *)
let libm =
  Rt.route ~runtime:Machine_rivet_aarch64.Rivet_a64_runtime.System_libm ()

let%expect_test "conv, batch norm, relu natively" =
  T.check ~route ~constant:T.positive ~calls:3 "chain" F.chain;
  [%expect {| chain (3 invocations): bitwise, bitwise, bitwise |}]

let%expect_test "wider chain, and both pipelines" =
  List.iter
    (fun pipeline ->
      T.check ~route ~constant:T.positive ~calls:3
        ("chain " ^ Ssa_backends.Pipeline.name pipeline)
        ~pipeline F.chain)
    [ Ssa_backends.Pipeline.Representation; Ssa_backends.Pipeline.Exact ];
  T.check ~route ~constant:T.positive "wide chain exact" T.wide_chain;
  [%expect
    {|
    chain representation (3 invocations): bitwise, bitwise, bitwise
    chain exact (3 invocations): bitwise, bitwise, bitwise
    wide chain exact (3 invocations): bitwise, bitwise |}]

let%expect_test "Region nodes: locals, scans and the meter in a context" =
  T.check ~route:libm "softmax over C" (fun () ->
      F.build "softmax"
        Graph_builder.(
          let* x = input ~shape:(F.s 1 1 2 3 4 5) () in
          softmax { Reduce.Softmax.axis = Axis.C } x));
  T.check ~route "layer_norm over W, C" (fun () ->
      F.build "layer_norm"
        Graph_builder.(
          let* x = input ~shape:(F.s 1 1 1 2 4 5) () in
          layer_norm
            { Norm.LayerNorm.dims = [ Axis.W; Axis.C ]; eps = 1e-5 }
            ~x ()));
  T.check ~route "rms_norm over C" (fun () ->
      F.build "rms_norm"
        Graph_builder.(
          let* x = input ~shape:(F.s 1 1 1 3 4 5) () in
          rms_norm { Norm.RmsNorm.dims = [ Axis.C ]; eps = 1e-5 } ~x ()));
  T.check ~route:libm "sdpa, masked rows"
    (fun () ->
      F.build "sdpa_mask"
        Graph_builder.(
          let* q = input ~shape:(F.s 1 1 2 3 4 5) () in
          let* k = input ~shape:(F.s 1 1 2 3 6 5) () in
          let* v = input ~shape:(F.s 1 1 2 3 6 5) () in
          let* m = input ~shape:(F.s 1 1 2 3 4 6) () in
          sdpa
            { Attention.Sdpa.scale = Attention.Sdpa.Scale.Default }
            ~query:q ~key:k ~value:v ~mask:m ()))
    ~input:(fun ~salt i sg ->
      if i = 3 then
        Tensor.materialize sg.Tensor_sig.shape (fun c ->
            if
              (Vec6.get c Axis.W :> int) = 1
              || (salt mod 2 = 1 && (Vec6.get c Axis.C :> int) = 0)
            then neg_infinity
            else 0.)
      else T.values ~salt sg);
  [%expect
    {|
    softmax over C (1 invocations): bitwise, bitwise
    layer_norm over W, C (1 invocations): bitwise, bitwise
    rms_norm over C (1 invocations): bitwise, bitwise
    sdpa, masked rows (1 invocations): bitwise, bitwise |}]

let%expect_test "bmm and a padded, strided convolution" =
  T.check ~route "bmm" (fun () ->
      F.build "bmm"
        Graph_builder.(
          let* a = input ~shape:(F.s 1 1 1 2 5 7) () in
          let* b = input ~shape:(F.s 1 1 1 2 7 3) () in
          bmm a b));
  T.check ~route ~constant:T.positive "conv 3x3 stride 2 pad 1" (fun () ->
      F.build "conv"
        Graph_builder.(
          let* x = input ~shape:(F.s 2 1 1 7 7 3) () in
          let* w = constant ~shape:(F.s 4 1 1 3 3 3) () in
          let* bias = constant ~shape:(F.s1c 4) () in
          let axis = F.conv_axis ~kernel:3 ~stride:2 ~pad:1 in
          conv2d
            {
              Conv.Conv2d.h = axis;
              w = axis;
              in_channels = Dim.extent 3;
              groups = Op_config.Pos.of_int 1;
            }
            ~x ~weight:w ~bias ()));
  [%expect
    {|
    bmm (1 invocations): bitwise, bitwise
    conv 3x3 stride 2 pad 1 (1 invocations): bitwise, bitwise |}]

(* The first failing invocation names the record the CPU stored, and the
   context goes on to the next call. *)
let%expect_test
    "the first failing invocation, natively, then the context goes on" =
  let g = T.gather () in
  let b = T.bundle g in
  let m =
    Result.get_ok (T.M.prepare ~route ~pipeline:Ssa_backends.Pipeline.Exact b)
  in
  let cx = Result.get_ok (T.M.Context.create m ~constants:(fun _ -> None)) in
  let self_id, index_id =
    match b.Loop_ir.Loop_bundle.inputs with
    | [ s; i ] -> (s, i)
    | _ -> assert false
  in
  let call idx =
    let inputs =
      [
        (self_id, T.values ~salt:1 (T.sig_of g self_id));
        ( index_id,
          Tensor.materialize_i64 (F.s 1 1 1 1 1 2) (fun c ->
              List.nth idx (Vec6.get c Axis.C :> int)) );
      ]
    in
    Fmt.pr "index [%s]: %s@."
      (String.concat "; " (List.map Int64.to_string idx))
      (match
         T.M.Context.run cx ~inputs:(fun id -> List.assoc_opt id inputs)
       with
      | Ok _ -> "succeeds"
      | Error s -> Fmt.str "%a" T.M.Stop.pp s)
  in
  call [ 2L; -3L ];
  call [ 0L; 3L ];
  call [ -4L; 1L ];
  call [ 1L; 1L ];
  [%expect
    {|
    index [2; -3]: succeeds
    index [0; 3]: invocation 1 (n1): failure gather_index_out_of_range(3:i64, 3:i64)
    index [-4; 1]: invocation 1 (n1): failure gather_index_out_of_range(-4:i64, 3:i64)
    index [1; 1]: succeeds |}]

(* The same bundles with the split linear-scan allocator behind sink
   scheduling: another physical program, the same answers. *)
let%expect_test "scanned allocation natively" =
  let route =
    Rt.route ~allocation:Rt.Allocation.Scanned
      ~runtime:Machine_rivet_aarch64.Rivet_a64_runtime.System_libm ()
  in
  T.check ~route ~constant:T.positive ~calls:3 "chain" F.chain;
  T.check ~route ~constant:T.positive "wide chain exact" T.wide_chain;
  T.check ~route "bmm" (fun () ->
      F.build "bmm"
        Graph_builder.(
          let* a = input ~shape:(F.s 1 1 1 2 5 7) () in
          let* b = input ~shape:(F.s 1 1 1 2 7 3) () in
          bmm a b));
  T.check ~route:libm "softmax over C" (fun () ->
      F.build "softmax"
        Graph_builder.(
          let* x = input ~shape:(F.s 1 1 2 3 4 5) () in
          softmax { Reduce.Softmax.axis = Axis.C } x));
  [%expect
    {|
    chain (3 invocations): bitwise, bitwise, bitwise
    wide chain exact (3 invocations): bitwise, bitwise
    bmm (1 invocations): bitwise, bitwise
    softmax over C (1 invocations): bitwise, bitwise |}]

(* A mapping defect leaves a bundle that compiles, loads and runs. *)
let%expect_test "mapping mutations change a bundle's answer" =
  let module Mu = Machine_rivet_aarch64.Rivet_a64_form.Mutation in
  List.iter
    (fun (name, mutation) ->
      T.check ~route:(Rt.route ~mutation ()) ~constant:T.positive ~calls:1 name
        F.chain)
    [ ("dropped lo12", Mu.Dropped_lo12); ("commuted sub", Mu.Commuted_sub) ];
  [%expect
    {|
    dropped lo12 (3 invocations): DIFFERS
    commuted sub (3 invocations): DIFFERS |}]

(* The default mode adds no third-party runtime: exp runs on the project's own
   code (the kernel tests keep the refusal of the helpers it does not own). *)
let%expect_test "dependency-free carries its own exp" =
  T.check ~route "softmax over C" (fun () ->
      F.build "softmax"
        Graph_builder.(
          let* x = input ~shape:(F.s 1 1 2 3 4 5) () in
          softmax { Reduce.Softmax.axis = Axis.C } x));
  [%expect {| softmax over C (1 invocations): bitwise, bitwise |}]

(* ---- Fp32_ordered: native code is the binary32 oracle ----------------------- *)

let%expect_test "Fp32_ordered: the image route, both allocators" =
  List.iter
    (fun allocation ->
      let route = Rt.route ~allocation () in
      let name n = Fmt.str "%s %s" n (Rt.Allocation.name allocation) in
      T.check ~route ~pipeline:T.fp32_ordered ~oracle:T.Fp32
        ~constant:T.positive ~calls:3 (name "chain") F.chain;
      T.check ~route ~pipeline:T.fp32_ordered ~oracle:T.Fp32
        ~constant:T.positive (name "wide chain") T.wide_chain;
      T.check ~route ~pipeline:T.fp32_ordered ~oracle:T.Fp32
        (name "layer_norm over W, C") (fun () ->
          F.build "layer_norm"
            Graph_builder.(
              let* x = input ~shape:(F.s 1 1 1 2 4 5) () in
              layer_norm
                { Norm.LayerNorm.dims = [ Axis.W; Axis.C ]; eps = 1e-5 }
                ~x ())))
    Rt.Allocation.[ Reference; Scanned ];
  [%expect
    {|
    chain reference (3 invocations): bitwise, bitwise, bitwise
    wide chain reference (3 invocations): bitwise, bitwise
    layer_norm over W, C reference (1 invocations): bitwise, bitwise
    chain scanned (3 invocations): bitwise, bitwise, bitwise
    wide chain scanned (3 invocations): bitwise, bitwise
    layer_norm over W, C scanned (1 invocations): bitwise, bitwise |}]

(* The check can fail: the binary64 reference is not the binary32 answer. *)
let%expect_test "Fp32_ordered is not the binary64 reference" =
  T.check ~route ~pipeline:T.fp32_ordered ~constant:T.positive "chain" F.chain;
  [%expect {| chain (3 invocations): DIFFERS, DIFFERS |}]

(* The same defects under the binary32 policy, against the binary32 oracle: the
   spill and the page mutations change the answer, so the policy's engines are
   as sensitive as the binary64 ones. *)
let%expect_test "Fp32_ordered: mapping mutations change the answer" =
  let module Mu = Machine_rivet_aarch64.Rivet_a64_form.Mutation in
  List.iter
    (fun (name, mutation) ->
      T.check ~route:(Rt.route ~mutation ()) ~pipeline:T.fp32_ordered
        ~oracle:T.Fp32 ~constant:T.positive ~calls:1 name F.chain)
    [ ("dropped lo12", Mu.Dropped_lo12); ("commuted sub", Mu.Commuted_sub) ];
  [%expect
    {|
    dropped lo12 (3 invocations): DIFFERS
    commuted sub (3 invocations): DIFFERS |}]

(* The approximate activation as processes on this CPU: tanh GELU bitwise the
   hand-written policy oracle, scalar and NEON, ordered and contracted. *)
let%expect_test "the approximate activation as processes" =
  let module A = Machine_model_test.Approx_fixtures in
  List.iter
    (fun (label, pipeline) ->
      List.iter
        (fun (name, g) ->
          A.check ~route:(Rt.route ()) ~pipeline (Fmt.str "%s, %s" name label, g))
        A.fixtures)
    [
      ( "fp32_ordered scalar",
        A.pipeline Ssa_ir.Ssa_numerics.Fp32_ordered Ssa_ir.Ssa_target.scalar );
      ( "fp32_ordered neon128",
        A.pipeline Ssa_ir.Ssa_numerics.Fp32_ordered Ssa_ir.Ssa_target.neon128 );
      ( "fp32_contracted neon128",
        A.pipeline Ssa_ir.Ssa_numerics.Fp32_contracted Ssa_ir.Ssa_target.neon128
      );
    ];
  [%expect
    {|
    tanh gelu mul 2x160, fp32_ordered scalar, approx (2 invocations): bitwise
    tanh gelu mul 1x67, fp32_ordered scalar, approx (2 invocations): bitwise
    tanh gelu mul 1x33, fp32_ordered scalar, approx (2 invocations): bitwise
    tanh gelu mul 2x160, fp32_ordered neon128, approx (2 invocations): bitwise
    tanh gelu mul 1x67, fp32_ordered neon128, approx (2 invocations): bitwise
    tanh gelu mul 1x33, fp32_ordered neon128, approx (2 invocations): bitwise
    tanh gelu mul 2x160, fp32_contracted neon128, approx (2 invocations): bitwise
    tanh gelu mul 1x67, fp32_contracted neon128, approx (2 invocations): bitwise
    tanh gelu mul 1x33, fp32_contracted neon128, approx (2 invocations): bitwise |}]
