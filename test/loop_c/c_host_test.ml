open Graph_ir
open Loop_ir

(* The whole-model C backend against the per-node reference evaluator: the same
   graph, constants and inputs, outputs compared bitwise. *)

let tensor_of ~salt (sg : Tensor_sig.t) =
  let v c =
    float_of_int
      ((((Vec6.offset sg.Tensor_sig.shape c :> int) + salt) mod 7) - 3)
    /. 4.
  in
  Tensor.materialize sg.Tensor_sig.shape v

let bits t =
  let (Tensor.Tensor tt) = t in
  let acc = ref [] in
  Vec6.iter tt.Tensor.shape (fun c ->
      acc := Int32.bits_of_float (Tensor.read_at t (Vec6.get c)) :: !acc);
  List.rev !acc

let sig_of_edge (b : Loop_bundle.t) id =
  List.find_map
    (fun (inv : Loop_bundle.invocation) ->
      List.find_map
        (fun ((buf : Loop_buffer.t), edge) ->
          if Tensor_id.equal edge id then Some buf.Loop_buffer.sg else None)
        (List.combine inv.Loop_bundle.program.Loop_program.buffers
           inv.Loop_bundle.edges))
    b.Loop_bundle.invocations
  |> Option.get

let map_of l id = List.assoc_opt id l

let with_dir f =
  let dir = Loop_c_exec.Proc.temp_dir "c_host_test" in
  Fun.protect
    ~finally:(fun () -> Loop_c_exec.Proc.remove_tree dir)
    (fun () -> f dir)

let prepare ?vector ?numerics ?fuse ?(constant = tensor_of ~salt:3) g dir =
  let b =
    Err.or_raise ~pp_error:Loop_bundle.pp_error
      (Loop_bundle.build ~config:Loop_bundle_c.default_config ?fuse g)
  in
  let constants =
    List.map
      (fun id -> (id, constant (sig_of_edge b id)))
      b.Loop_bundle.constants
  in
  let p =
    Err.or_raise ~pp_error:Loop_c_exec.Host.pp_error
      (Loop_c_exec.Host.prepare ?vector ?numerics ~dir b
         ~constants:(map_of constants))
  in
  (b, constants, p)

let check g p b constants ~salt ~poison =
  let inputs =
    List.map
      (fun id -> (id, tensor_of ~salt (sig_of_edge b id)))
      b.Loop_bundle.inputs
  in
  let reference =
    Err.or_raise ~pp_error:Eval_direct.pp_error
      (Eval_direct.run g ~constants ~inputs)
  in
  match Err.payload (Loop_c_exec.Host.run ~poison p ~bind:(map_of inputs)) with
  | Error e -> Fmt.pr "run failed: %a@." Loop_c_exec.Host.pp_error e
  | Ok outs ->
      List.iter2
        (fun id t ->
          Fmt.pr "output t%d identical to the reference: %b@."
            (Tensor_id.to_int id)
            (bits t = bits (Tensor_id.Map.find id reference)))
        g.Graph.outputs outs

let%expect_test "chain: compiled model matches the reference, repeatedly" =
  with_dir (fun dir ->
      let g = Native_test.Graph_fixtures.chain () in
      let b, constants, p = prepare g dir in
      check g p b constants ~salt:0 ~poison:false;
      check g p b constants ~salt:2 ~poison:true;
      check g p b constants ~salt:5 ~poison:true;
      let st = (Loop_c_exec.Host.bundle_c p).Loop_bundle_c.stats in
      Fmt.pr "%d invocations, %d kernels@." st.Loop_bundle_c.invocations
        st.Loop_bundle_c.distinct_kernels);
  [%expect
    {|
    output t9 identical to the reference: true
    output t9 identical to the reference: true
    output t9 identical to the reference: true
    3 invocations, 3 kernels |}]

(* [col2im] tests whether a window position is exact: [raw == stride * (raw /
   stride)]. At stride 1 that collapses to [raw == raw], which gcc rejects under
   -Werror (-Wtautological-compare) unless the emitter prints the constant; at
   stride 2 the comparison is real. Both must compile and agree bitwise. *)
let col2im_graph ~stride ~out ~w ~c =
  let window =
    Im2col.Window.
      {
        kernel = Dim.extent 2;
        dilation = Op_config.Pos.of_int 1;
        pad = Op_config.Nonneg.of_int 0;
        stride = Op_config.Pos.of_int stride;
      }
  in
  let params =
    Im2col.Col2im.
      {
        window = Im2col.Params.{ h = window; w = window };
        output_h = Dim.extent out;
        output_w = Dim.extent out;
      }
  in
  Native_test.Graph_fixtures.build "col2im"
    Graph_builder.(
      let* x = input ~shape:(Vec6.shape ~n:1 ~t:1 ~d:1 ~h:1 ~w ~c) () in
      col2im params x)

let%expect_test "col2im: a stride-1 window's tautological test compiles" =
  with_dir (fun dir ->
      List.iter
        (fun g ->
          let b, constants, p = prepare g dir in
          check g p b constants ~salt:0 ~poison:true)
        [
          col2im_graph ~stride:1 ~out:4 ~w:8 ~c:9;
          col2im_graph ~stride:2 ~out:4 ~w:8 ~c:4;
        ]);
  [%expect
    {|
    output t1 identical to the reference: true
    output t1 identical to the reference: true |}]

(* ---- binary32 kernels under a numerical policy ------------------------------ *)

let wide_chain () =
  let module F = Native_test.Graph_fixtures in
  F.build "wide_chain"
    Graph_builder.(
      let* x = input ~shape:(F.nhwc ~h:10 ~w:10 ~c:8) () in
      let* w =
        constant ~shape:(F.weight_shape ~out_channels:16 ~in_channels:8) ()
      in
      let* bias = constant ~shape:(F.s1c 16) () in
      let* gamma = constant ~shape:(F.s1c 16) () in
      let* beta = constant ~shape:(F.s1c 16) () in
      let* mean = constant ~shape:(F.s1c 16) () in
      let* var = constant ~shape:(F.s1c 16) () in
      let* y = conv2d (F.conv_params ~in_channels:8) ~x ~weight:w ~bias () in
      let* n =
        batch_norm F.bn_params ~x:y ~weight:gamma ~bias:beta ~running_mean:mean
          ~running_var:var ()
      in
      relu n)

(* Strictly positive parameters (a batch-norm variance must be), distinct per
   cell so a wrong lane shows. *)
let positive (sg : Tensor_sig.t) =
  Tensor.materialize sg.Tensor_sig.shape (fun c ->
      0.25
      +. 0.05
         *. float_of_int ((Vec6.offset sg.Tensor_sig.shape c :> int) mod 11))

(* Binary32 kernels are not bitwise the reference: report the largest absolute
   difference from it, against a bound, and the kernels' precisions. *)
let max_diff a b =
  let (Tensor.Tensor ta) = a in
  let m = ref 0. in
  Vec6.iter ta.Tensor.shape (fun c ->
      let x = Tensor.read_at a (Vec6.get c)
      and y = Tensor.read_at b (Vec6.get c) in
      m := Float.max !m (Float.abs (x -. y)));
  !m

let%expect_test
    "Simd_fp32_ordered: a compiled model computes in binary32 where it \
     vectorizes" =
  with_dir (fun dir ->
      let g = wide_chain () in
      let b, constants, p =
        prepare ~vector:Loop_target.neon128
          ~numerics:Loop_numerics.Simd_fp32_ordered ~constant:positive g dir
      in
      let inputs =
        List.map
          (fun id -> (id, tensor_of ~salt:1 (sig_of_edge b id)))
          b.Loop_bundle.inputs
      in
      let reference =
        Err.or_raise ~pp_error:Eval_direct.pp_error
          (Eval_direct.run g ~constants ~inputs)
      in
      let st = (Loop_c_exec.Host.bundle_c p).Loop_bundle_c.stats in
      Fmt.pr "%s: %d of %d invocations binary32@."
        (Loop_numerics.name st.Loop_bundle_c.numerics)
        st.Loop_bundle_c.f32_invocations st.Loop_bundle_c.invocations;
      match Err.payload (Loop_c_exec.Host.run p ~bind:(map_of inputs)) with
      | Error e -> Fmt.pr "run failed: %a@." Loop_c_exec.Host.pp_error e
      | Ok outs ->
          List.iter2
            (fun id t ->
              let d = max_diff t (Tensor_id.Map.find id reference) in
              Fmt.pr
                "output t%d within 1e-4 of the reference: %b; identical: %b@."
                (Tensor_id.to_int id) (d < 1e-4)
                (bits t = bits (Tensor_id.Map.find id reference)))
            g.Graph.outputs outs);
  [%expect
    {|
    simd_fp32_ordered: 3 of 3 invocations binary32
    output t9 within 1e-4 of the reference: true; identical: false |}]

(* ---- the process contract: every rejection has its own exit status ---------- *)

module H = Loop_c_exec.Host
module Proc = Loop_c_exec.Proc

let exit_of = function
  | Ok (Proc.Exited n, _) -> Printf.sprintf "exit %d" n
  | Ok (Proc.Signaled s, _) ->
      (* OCaml's own (negative) signal numbering. *)
      if s = Sys.sigkill then "SIGKILL" else Printf.sprintf "signal %d" s
  | Error m -> "not started: " ^ m

let last_line s =
  match List.rev (List.filter (( <> ) "") (String.split_on_char '\n' s)) with
  | l :: _ -> l
  | [] -> ""

let%expect_test "the binary rejects a bad command line and bad payloads" =
  (* A directory name with a space: no shell is involved anywhere. *)
  let base = Proc.temp_dir "c_host_test" in
  let dir = Filename.concat base "with space" in
  Fun.protect ~finally:(fun () -> Proc.remove_tree base) @@ fun () ->
  let g = Native_test.Graph_fixtures.chain () in
  let b, constants, p = prepare g dir in
  ignore constants;
  let inputs = Filename.concat dir "in.bin"
  and outputs = Filename.concat dir "out.bin" in
  let bind =
    map_of
      (List.map
         (fun id -> (id, tensor_of ~salt:1 (sig_of_edge b id)))
         b.Loop_bundle.inputs)
  in
  Err.or_raise ~pp_error:H.pp_error (H.write_inputs p ~bind ~path:inputs);
  let exe = H.executable p in
  let scrub text =
    (* The temporary directory's name is not deterministic. *)
    let rec go s =
      match Str.search_forward (Str.regexp_string base) s 0 with
      | i ->
          String.sub s 0 i ^ "$DIR"
          ^ go
              (String.sub s
                 (i + String.length base)
                 (String.length s - i - String.length base))
      | exception Not_found -> s
    in
    go text
  in
  let report name r =
    Fmt.pr "%s: %s%s@." name (exit_of r)
      (match r with
      | Ok (_, log) -> scrub (" | " ^ last_line log)
      | Error _ -> "")
  in
  let good = H.command p ~inputs ~outputs in
  report "good" (Proc.run good);
  Fmt.pr "output published: %b@." (Sys.file_exists outputs);
  report "no arguments" (Proc.run [ exe ]);
  report "unknown flag" (Proc.run (good @ [ "--bogus" ]));
  report "missing inputs file"
    (Proc.run (H.command p ~inputs:(Filename.concat dir "absent.bin") ~outputs));
  (* Truncated, wrong-role and wrong-identity payloads. *)
  let bytes = Proc.read_file inputs in
  let variant name f =
    let path = Filename.concat dir (name ^ ".bin") in
    Proc.write_file path (f bytes);
    report name (Proc.run (H.command p ~inputs:path ~outputs))
  in
  variant "truncated" (fun s -> String.sub s 0 (String.length s - 1));
  variant "header only" (fun s -> String.sub s 0 10);
  variant "empty" (fun _ -> "");
  variant "wrong role" (fun s ->
      String.mapi (fun i c -> if i = 12 then '\001' else c) s);
  variant "wrong identity" (fun s ->
      String.mapi
        (fun i c -> if i = 40 then Char.chr (Char.code c lxor 1) else c)
        s);
  variant "bad magic" (fun s ->
      String.mapi (fun i c -> if i = 0 then 'X' else c) s);
  (* The output path may not be an input file, and weights are not inputs. *)
  report "output aliases inputs"
    (Proc.run (H.command p ~inputs ~outputs:inputs));
  report "weights as inputs"
    (Proc.run (H.command p ~inputs:(H.weights_path p) ~outputs));
  Fmt.pr "inputs intact: %b@." (Proc.read_file inputs = bytes);
  [%expect
    {|
    good: exit 0 |
    output published: true
    no arguments: exit 2 | usage: $DIR/with space/model --weights FILE --inputs FILE --outputs FILE [--poison] [--time] [--repeat N]
    unknown flag: exit 2 | usage: $DIR/with space/model --weights FILE --inputs FILE --outputs FILE [--poison] [--time] [--repeat N]
    missing inputs file: exit 3 | $DIR/with space/model: cannot open inputs file $DIR/with space/absent.bin: No such file or directory
    truncated: exit 3 | $DIR/with space/model: inputs file $DIR/with space/truncated.bin has 191 bytes, expected 192
    header only: exit 3 | $DIR/with space/model: inputs file $DIR/with space/header only.bin is truncated (10 bytes)
    empty: exit 3 | $DIR/with space/model: inputs file $DIR/with space/empty.bin is truncated (0 bytes)
    wrong role: exit 3 | $DIR/with space/model: inputs file $DIR/with space/wrong role.bin has the wrong payload role
    wrong identity: exit 3 | $DIR/with space/model: inputs file $DIR/with space/wrong identity.bin was made for a different model
    bad magic: exit 3 | $DIR/with space/model: inputs file $DIR/with space/bad magic.bin is not a payload file
    output aliases inputs: exit 3 | $DIR/with space/model: the output file aliases an input file
    weights as inputs: exit 3 | $DIR/with space/model: inputs file $DIR/with space/weights.bin has 512 bytes, expected 192
    inputs intact: true |}]

let%expect_test "compiler failures are typed and leave the sources behind" =
  let dir = Proc.temp_dir "c_host_test" in
  Fun.protect ~finally:(fun () -> Proc.remove_tree dir) @@ fun () ->
  let g = Native_test.Graph_fixtures.chain () in
  let b =
    Err.or_raise ~pp_error:Loop_bundle.pp_error
      (Loop_bundle.build ~config:Loop_bundle_c.default_config g)
  in
  let constants =
    map_of
      (List.map
         (fun id -> (id, tensor_of ~salt:3 (sig_of_edge b id)))
         b.Loop_bundle.constants)
  in
  let attempt name compiler =
    (match Err.payload (H.prepare ~compiler ~dir b ~constants) with
    | Ok _ -> Fmt.pr "%s: prepared@." name
    | Error (`Compiler_unavailable _) ->
        Fmt.pr "%s: compiler unavailable@." name
    | Error (`Compile_failed (Proc.Exited n, _)) ->
        Fmt.pr "%s: compile failed, exit %d@." name n
    | Error e -> Fmt.pr "%s: %a@." name H.pp_error e);
    Fmt.pr "  sources kept: %b@."
      (Sys.file_exists (Filename.concat dir "model_infer.c"))
  in
  attempt "missing compiler" [ "no-such-compiler-xyz" ];
  attempt "rejected flag" [ "gcc"; "-fno-such-flag-xyz" ];
  [%expect
    {|
    missing compiler: compiler unavailable
      sources kept: true
    rejected flag: compile failed, exit 1
      sources kept: true |}]

let%expect_test "a child killed by a signal is classified, not decoded" =
  Fmt.pr "%s@." (exit_of (Proc.run [ "sh"; "-c"; "kill -KILL $$" ]));
  Fmt.pr "%s@." (exit_of (Proc.run [ "sh"; "-c"; "exit 7" ]));
  [%expect {|
    SIGKILL
    exit 7 |}]

(* ---- inference failures carry the invocation, not the kernel --------------- *)

let poisoned_bundle b ~at failure =
  let invocations =
    List.mapi
      (fun i (inv : Loop_bundle.invocation) ->
        if i <> at then inv
        else
          let p = inv.Loop_bundle.program in
          let always =
            Loop_bool.Index_eq (Loop_index.Const 0, Loop_index.Const 0)
          in
          {
            inv with
            Loop_bundle.program =
              {
                p with
                Loop_program.body =
                  Loop_stmt.Fail_if (always, failure) :: p.Loop_program.body;
              };
          })
      b.Loop_bundle.invocations
  in
  { b with Loop_bundle.invocations }

let%expect_test
    "a failing invocation is reported by position, decoded like the interpreter"
    =
  with_dir (fun dir ->
      let g = Native_test.Graph_fixtures.chain () in
      let b0 =
        Err.or_raise ~pp_error:Loop_bundle.pp_error
          (Loop_bundle.build ~config:Loop_bundle_c.default_config g)
      in
      let constants =
        map_of
          (List.map
             (fun id -> (id, tensor_of ~salt:3 (sig_of_edge b0 id)))
             b0.Loop_bundle.constants)
      in
      let bind =
        map_of
          (List.map
             (fun id -> (id, tensor_of ~salt:0 (sig_of_edge b0 id)))
             b0.Loop_bundle.inputs)
      in
      let buffer =
        List.hd
          (List.nth b0.Loop_bundle.invocations 2).Loop_bundle.program
            .Loop_program.buffers
      in
      let cases =
        [
          ("division by zero", 1, Loop_failure.I64_division_by_zero);
          ( "coordinate out of range",
            2,
            Loop_failure.Load_out_of_range
              {
                buffer;
                coord =
                  Expr.Coord.make ~n:(Loop_index.Const 0)
                    ~t:(Loop_index.Const 0) ~d:(Loop_index.Const 0)
                    ~h:(Loop_index.Const 0) ~w:(Loop_index.Const 99)
                    ~c:(Loop_index.Const 0);
              } );
        ]
      in
      List.iter
        (fun (name, at, failure) ->
          let b = poisoned_bundle b0 ~at failure in
          let sub = Filename.concat dir (string_of_int at) in
          let p =
            Err.or_raise ~pp_error:Loop_c_exec.Host.pp_error
              (Loop_c_exec.Host.prepare ~dir:sub b ~constants)
          in
          match Err.payload (Loop_c_exec.Host.run p ~bind) with
          | Error (`Inference_failed (i, e)) ->
              Fmt.pr "%s: invocation %d, %a@." name i Loop_interp.pp_error e
          | Error e -> Fmt.pr "%s: %a@." name Loop_c_exec.Host.pp_error e
          | Ok _ -> Fmt.pr "%s: no failure@." name)
        cases);
  [%expect
    {|
    division by zero: invocation 1, I64 division by zero
    coordinate out of range: invocation 2, t8[0,0,0,0,99,0] out of range on axis W: 99 |}]

(* A fused segment reads its members' operands when its root runs, so they
   stay live until then: here [gate]'s last reader is the GELU, and without
   that [m], written between the GELU and the multiply, takes its freed block
   before the fused kernel reads it. *)
let gelu_gated ~rows ~hidden =
  let module F = Native_test.Graph_fixtures in
  F.build "gelu_gated"
    Graph_builder.(
      let* x = input ~shape:(F.s 1 1 1 1 rows hidden) () in
      let* p = input ~shape:(F.s 1 1 1 1 rows hidden) () in
      let* w = constant ~shape:(F.s 1 1 1 1 1 hidden) () in
      (* the check binds every input alike, so the two norms differ in [eps]
         to make [gate] and [m] differ *)
      let norm eps x =
        rms_norm { Norm.RmsNorm.dims = [ Axis.C ]; eps } ~x ~weight:w ()
      in
      let* gate = norm 1e-6 x in
      let* g = gelu Pointwise.Gelu.Tanh gate in
      let* m = norm 1e-1 p in
      mul g m)

let%expect_test "a fused segment keeps its members' operands live" =
  with_dir (fun dir ->
      let g = gelu_gated ~rows:2 ~hidden:8 in
      let b, constants, p = prepare ~fuse:true g dir in
      check g p b constants ~salt:0 ~poison:true;
      check g p b constants ~salt:4 ~poison:true;
      Fmt.pr "%d invocations@." (List.length b.Loop_bundle.invocations));
  [%expect
    {|
    output t6 identical to the reference: true
    output t6 identical to the reference: true
    3 invocations |}]
