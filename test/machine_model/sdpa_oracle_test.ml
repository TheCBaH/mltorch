open Graph_ir
open Model_test

(* bfloat16 Q, K, V widen on load: the binary64 reference and the binary32
   Loop oracle both run on the fixtures the streaming kernel will take, and
   agree to binary32 accuracy. *)
let%expect_test "bfloat16 Sdpa: the reference and the binary32 oracle run" =
  List.iter
    (fun (name, g) ->
      let g = g () in
      let b = bundle g in
      let inputs =
        List.mapi
          (fun i id ->
            let sg = sig_of g id in
            ( id,
              in_format sg
                ( adversarial_input ~salt:i i sg |> fun t ->
                  if i = 3 then t else values ~salt:i sg ) ))
          b.Loop_ir.Loop_bundle.inputs
      in
      let run oracle =
        expected oracle g b ~constants:[] ~inputs |> fun m ->
        List.concat_map
          (fun id ->
            List.map Int64.float_of_bits (bits (Tensor_id.Map.find id m)))
          g.Graph.outputs
      in
      let r = run Reference_f64 and f = run Fp32 in
      let worst =
        List.fold_left2 (fun w x y -> Float.max w (Float.abs (x -. y))) 0. r f
      in
      Fmt.pr "%s: %d cells, reference vs binary32 oracle within 1e-5: %b@." name
        (List.length r) (worst < 1e-5))
    sdpa_bf16_fixtures;
  [%expect
    {|
    sdpa bf16 32x32 d32: 1024 cells, reference vs binary32 oracle within 1e-5: true
    sdpa bf16 64x64 d64: 4096 cells, reference vs binary32 oracle within 1e-5: true
    sdpa bf16 9x29 d64 masked: 576 cells, reference vs binary32 oracle within 1e-5: true |}]
