(* Host baselines for the shared Region and SSA changes. Use the existing
   whole-bundle runners with a single invocation and compare within a route. *)
open Loop_ir
module F = Native_test.Graph_fixtures
module T = Machine_model_test.Model_test
module Proc = Loop_c_exec.Proc
module C = Loop_c_exec.Host
module W = Loop_wasm_exec.Host

let repeats = 2000
let rounds = 5
let constants _ = None
let numerics = Loop_numerics.Fp32_ordered

let planned target =
  Ssa_backends.Pipeline.Planned
    { target; numerics = Ssa_ir.Ssa_numerics.Fp32_ordered }

let command args =
  match Proc.run args with
  | Ok (Proc.Exited 0, log) -> log
  | Ok (_, msg) | Error msg -> failwith msg

let c_runner ~ssa ~dir b bind =
  let kernel =
    if ssa then
      Some (Ssa_backends.c ~pipeline:(planned Ssa_ir.Ssa_target.neon128))
    else None
  in
  let get result = Err.or_raise ~pp_error:C.pp_error result in
  let p =
    get
      (C.prepare ?kernel ~vector:Loop_target.neon128 ~numerics ~dir b ~constants)
  in
  let file = Filename.concat dir in
  (* The stock runner rounds to whole microseconds. Change only its printf
     precision in the temporary directory, leaving the model source intact. *)
  let main = file "model_main.c" in
  let source = Proc.read_file main in
  let detailed =
    Str.replace_first
      (Str.regexp_string "warm_mean %.3f")
      "warm_mean %.9f" source
  in
  if source = detailed then failwith "unexpected C runner timing format";
  Proc.write_file main detailed;
  ignore
    (command
       (C.compiler p
       @ [ main; file "model_infer.c"; "-o"; C.executable p; "-lm" ]));
  let inputs = file "inputs.bin" and outputs = file "outputs.bin" in
  get (C.write_inputs p ~bind ~path:inputs);
  fun () ->
    let log =
      command
        (C.command p ~inputs ~outputs @ [ "--repeat"; string_of_int repeats ])
    in
    let line =
      List.find
        (String.starts_with ~prefix:"model_time_ms:")
        (String.split_on_char '\n' log)
    in
    let ms =
      Scanf.sscanf line
        "model_time_ms: setup %f first_run %f warm_best %f warm_mean %f"
        (fun _ _ _ mean -> mean)
    in
    (get (C.read_outputs p ~path:outputs), ms)

let wasm_runner ~ssa ~dir b bind =
  let kernel =
    if ssa then
      Some (Ssa_backends.wasm ~pipeline:(planned Ssa_ir.Ssa_target.wasm128))
    else None
  in
  let get result = Err.or_raise ~pp_error:W.pp_error result in
  let p =
    get
      (W.prepare ?kernel ~vector:Loop_target.wasm128 ~numerics ~dir b ~constants)
  in
  fun () ->
    let outputs = get (W.run ~repeat:repeats p ~bind) in
    (outputs, List.assoc "warm_run" (W.timings p))

let bench name graph =
  let inputs =
    List.map
      (fun id -> (id, T.values ~salt:1 (T.sig_of graph id)))
      graph.Graph_ir.Graph.inputs
  in
  let bind id = List.assoc_opt id inputs in
  let expected =
    T.expected T.Fp32 graph (T.bundle graph) ~inputs ~constants:[]
  in
  let oracle =
    List.map
      (fun id -> T.bits (Graph_ir.Tensor_id.Map.find id expected))
      graph.Graph_ir.Graph.outputs
  in
  let run backend config target prepare =
    let b =
      Err.or_raise ~pp_error:Loop_bundle.pp_error
        (Loop_bundle.build ~config graph)
    in
    if List.length b.invocations <> 1 then failwith "expected one invocation";
    let plan =
      Result.get_ok
        (Ssa_backends.plan ~target ~numerics:Ssa_ir.Ssa_numerics.Fp32_ordered
           (List.hd b.invocations))
    in
    let outcomes = Ssa_ir.Ssa_vectorize.tally plan.vectorized in
    List.iter
      (fun (reason, (count, _)) ->
        Printf.eprintf "%s %s SSA %s %d\n%!" name backend reason count)
      outcomes;
    List.iter
      (fun ssa ->
        let dir = Proc.temp_dir "host_rows" in
        Fun.protect
          ~finally:(fun () -> Proc.remove_tree dir)
          (fun () ->
            let sample = prepare ~ssa ~dir b bind in
            let times =
              Array.init rounds (fun _ ->
                  let outputs, ms = sample () in
                  if List.map T.bits outputs <> oracle then
                    failwith (name ^ ": output mismatch");
                  ms *. 1000.)
            in
            let sorted = Array.copy times in
            Array.sort Float.compare sorted;
            Printf.printf "%s,%s,%s,%.3f,%s\n%!" name backend
              (if ssa then "SSA" else "Loop")
              sorted.(rounds / 2)
              (String.concat ","
                 (List.map (Printf.sprintf "%.3f") (Array.to_list times)))))
      [ false; true ]
  in
  run "C" Loop_bundle_c.default_config Ssa_ir.Ssa_target.neon128 c_runner;
  run "Wasm" Loop_bundle_wasm.default_config Ssa_ir.Ssa_target.wasm128
    wasm_runner

let () =
  print_endline
    "fixture,backend,route,median_us,run1_us,run2_us,run3_us,run4_us,run5_us";
  List.iter
    (fun width ->
      List.iter
        (fun (label, axis) ->
          let name = Printf.sprintf "softmax %s 16x%d" label width in
          bench name
            (F.build name
               Graph_builder.(
                 let* x = input ~shape:(F.s 1 1 1 1 16 width) () in
                 softmax { Reduce.Softmax.axis } x)))
        [ ("C", Axis.C); ("W", Axis.W) ])
    [ 16; 64; 67 ];
  List.iter
    (fun (label, axis, h, w) ->
      let name = Printf.sprintf "layer norm %s %dx%dx32" label h w in
      bench name
        (F.build name
           Graph_builder.(
             let* x = input ~shape:(F.s 1 1 1 h w 32) () in
             layer_norm { Norm.LayerNorm.dims = [ axis ]; eps = 1e-5 } ~x ())))
    [
      ("H", Axis.H, 5, 3);
      ("W", Axis.W, 3, 5);
      ("H", Axis.H, 32, 1);
      ("W", Axis.W, 1, 32);
    ]
