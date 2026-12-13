(* Compare the ordinary softmax graph to one that materializes the shifted
   exponentials once. Both run against the original graph's ordered oracle.
   Sum only the guest invocation counters across the whole graph. *)
open Graph_ir
module C = Machine_rivet_riscv32_coral.Rv32_mir_coral
module R = Machine_rivet_riscv32_mir.Rv32_mir_route.Registers
module T = Machine_model_test.Model_test
module F = Native_test.Graph_fixtures

let config =
  {
    C.Config.dir = Sys.getenv "CORALNPU_DATA";
    configuration = "vme-core-mini-axi";
    flags = [ "--cycles=50000000" ];
    deadline = 600.;
  }

let graph ~axis ~width ~reuse () =
  F.build "softmax"
    Graph_builder.(
      let* x = input ~shape:(F.s 1 1 1 1 16 width) () in
      if not reuse then softmax { Reduce.Softmax.axis } x
      else
        let params = { Reduce.Sum.dims = [ axis ]; keepdim = true } in
        let* m = amax params x in
        let* y = sub x m in
        let* u = exp y in
        let* s = sum params u in
        div u s)

let run ~axis ~width ~reuse ~stress =
  let original = graph ~axis ~width ~reuse:false () in
  let oracle =
    T.Custom
      (fun g _ inputs ->
        let inputs =
          [ (List.hd original.Graph.inputs, snd (List.hd inputs)) ]
        in
        let out =
          T.expected T.Fp32 original (T.bundle original) ~inputs ~constants:[]
        in
        Tensor_id.Map.singleton (List.hd g.Graph.outputs)
          (Tensor_id.Map.find (List.hd original.Graph.outputs) out))
  in
  let cycles = ref [] in
  let on_run (o : C.Run.t) = cycles := o.mcycle :: !cycles in
  let passed = ref false in
  let same a b =
    passed := if stress then T.same_portable a b else T.bits a = T.bits b;
    !passed
  in
  let input = if stress then Some T.adversarial_input else None in
  T.check ~oracle ~same ?input
    ~route:(C.route ~registers:R.Grouped ~on_run config)
    ~fuse:reuse ~contractions:true
    ~pipeline:
      (Ssa_backends.Pipeline.Planned
         {
           numerics = Ssa_ir.Ssa_numerics.Fp32_ordered;
           target = Ssa_ir.Ssa_target.zve32f128;
         })
    ~calls:1
    (Printf.sprintf "16x%d axis=%s reuse=%b stress=%b" width
       (if axis = Axis.C then "C" else "W")
       reuse stress)
    (graph ~axis ~width ~reuse);
  if not !passed then exit 1;
  Printf.printf "%Ld cycles = %s\n%!"
    (List.fold_left Int64.add 0L !cycles)
    (String.concat " + " (List.map Int64.to_string (List.rev !cycles)))

let () =
  match Array.to_list Sys.argv with
  | [
   _;
   (("C" | "W") as axis);
   width;
   (("original" | "reuse") as mode);
   (("fixture" | "stress") as inputs);
  ] ->
      run
        ~axis:(if axis = "C" then Axis.C else Axis.W)
        ~width:(int_of_string width) ~reuse:(mode = "reuse")
        ~stress:(inputs = "stress")
  | _ ->
      prerr_endline "softmax.exe C|W WIDTH original|reuse fixture|stress";
      exit 2
