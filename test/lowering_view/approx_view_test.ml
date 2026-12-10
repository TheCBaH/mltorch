module A = Lowering_view.Artifact
module F = Native_test.Graph_fixtures
module K = Lowering_key
module Lv = Lowering_view

let nobody _ = false

(* The approximate activation through the inspector: a tanh GELU node of a
   bundle built under each activation, against keys naming each. A key naming
   the activation the bundle was not built under is refused; a family whose
   resolved policy does not admit it is refused; the rest emit, and the text an
   approximate bundle gives differs from the reference one's. *)
let%expect_test "keys naming the approximate activation" =
  let g () =
    F.build "gelu"
      Graph_builder.(
        let* x = input ~shape:(F.s 1 1 1 1 2 33) () in
        gelu Pointwise.Gelu.Tanh x)
  in
  let text b v =
    let inv = List.hd b.Loop_ir.Loop_bundle.invocations in
    let a =
      Lv.of_invocation ~activation:b.Loop_ir.Loop_bundle.activation
        ~granted:nobody inv v
    in
    match a.A.body with A.Text { text; _ } -> Ok text | A.Refused r -> Error r
  in
  let bundle activation =
    Err.or_raise ~pp_error:Loop_ir.Loop_bundle.pp_error
      (Loop_ir.Loop_bundle.build ~activation (g ()))
  in
  let approx = bundle Activation_policy.Approximate
  and reference = bundle Activation_policy.Reference in
  List.iter
    (fun s ->
      let v = Result.get_ok (K.of_name s) in
      let reference_key =
        (* the same spelling without its [approx] segment *)
        let drop sep s =
          match String.rindex_opt s sep with
          | Some i
            when String.sub s (i + 1) (String.length s - i - 1) = "approx" ->
              String.sub s 0 i
          | _ -> s
        in
        Result.get_ok (K.of_name (drop ':' (drop '/' s)))
      in
      match (text approx v, text reference v) with
      | Ok a, Error r -> (
          Fmt.pr "%-32s emits; under a reference bundle: %a@." s A.Refusal.pp r;
          match text reference reference_key with
          | Ok t ->
              Fmt.pr "%-32s differs from %s: %b@." "" (K.name reference_key)
                (a <> t)
          | Error r ->
              Fmt.pr "%-32s %s refused: %a@." "" (K.name reference_key)
                A.Refusal.pp r)
      | Ok _, Ok _ -> Fmt.pr "%-32s EMITS UNDER BOTH@." s
      | Error r, _ -> Fmt.pr "%-32s refused: %a@." s A.Refusal.pp r)
    [
      "loop:approx";
      "c:loop/fp32_ordered/approx";
      "wat:loop/fp32_ordered/approx";
      "c:ssa/fp32_ordered/approx";
      "ssa:fp32_contracted/approx";
      "c:loop/simd_fp32_relaxed/approx";
      "c:ssa/exact/approx";
      "js:loop/approx";
    ];
  (* a family whose key has no activation is refused under an approximate
     bundle *)
  (match text approx (K.default K.Machine_ir) with
  | Ok _ -> Fmt.pr "machine_ir EMITS@."
  | Error r -> Fmt.pr "machine_ir: %a@." A.Refusal.pp r);
  [%expect
    {|
    loop:approx                      emits; under a reference bundle: the key names the approx activation, the bundle was built under reference
                                     differs from loop: true
    c:loop/fp32_ordered/approx       emits; under a reference bundle: the key names the approx activation, the bundle was built under reference
                                     differs from c:loop/fp32_ordered: true
    wat:loop/fp32_ordered/approx     emits; under a reference bundle: the key names the approx activation, the bundle was built under reference
                                     differs from wat:loop/fp32_ordered: true
    c:ssa/fp32_ordered/approx        emits; under a reference bundle: the key names the approx activation, the bundle was built under reference
                                     differs from c:ssa/fp32_ordered: true
    ssa:fp32_contracted/approx       emits; under a reference bundle: the key names the approx activation, the bundle was built under reference
                                     differs from ssa:fp32_contracted: true
    c:loop/simd_fp32_relaxed/approx  refused: the simd_fp32_relaxed policy does not run the approx activation: it is admitted only where every kernel is binary32
    c:ssa/exact/approx               refused: the reference_f64 policy does not run the approx activation: it is admitted only where every kernel is binary32
    js:loop/approx                   refused: the reference_f64 policy does not run the approx activation: it is admitted only where every kernel is binary32
    machine_ir: the key names the reference activation, the bundle was built under approx |}]
