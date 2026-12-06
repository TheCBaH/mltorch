(* A bfloat16 narrowing copy folded into its producer: which copies fold, and
   that a folded bundle stores the very bytes the unfolded one does, through
   the binary32 boundary (a binary64 sum of 1 + 2^-8 + 2^-25 is 0x3f80, where
   rounding it directly would give 0x3f81), to nearest even at a midpoint, and
   with every NaN the canonical 0x7FC0. *)

module F = Native_test.Graph_fixtures
module B = Loop_ir.Loop_bundle
module G = Graph_builder

let row = F.s 1 1 1 1 1 4
let to_bf16 r = G.to_copy Pointwise.To_copy.Bfloat16 r

(* r = a + b, stored bfloat16 *)
let add_copy () =
  F.build "add_copy"
    G.(
      let* a = input ~shape:row () in
      let* b = input ~shape:row () in
      let* r = add a b in
      to_bf16 r)

let gelu_copy () =
  F.build "gelu_copy"
    G.(
      let* a = input ~shape:row () in
      let* r = gelu Pointwise.Gelu.Tanh a in
      to_bf16 r)

(* RMS norm over C, a Region-authored producer *)
let rms_copy () =
  F.build "rms_copy"
    G.(
      let* x = input ~shape:row () in
      let* w = input ~shape:row () in
      let* r =
        rms_norm { Norm.RmsNorm.dims = [ Axis.C ]; eps = 1e-6 } ~x ~weight:w ()
      in
      to_bf16 r)

(* the sum read by the copy and by a binary32 product *)
let two_uses () =
  F.build2 "two_uses"
    G.(
      let* a = input ~shape:row () in
      let* b = input ~shape:row () in
      let* r = add a b in
      let* c = to_bf16 r in
      let* m = mul r r in
      return (c, m))

(* the sum is itself a graph output *)
let output_too () =
  F.build2 "output_too"
    G.(
      let* a = input ~shape:row () in
      let* b = input ~shape:row () in
      let* r = add a b in
      let* c = to_bf16 r in
      return (r, c))

(* an integer producer *)
let integer () =
  F.build "integer"
    G.(
      let* a = input ~shape:row () in
      let* l = to_copy Pointwise.To_copy.Long a in
      to_bf16 l)

(* a float producer the fold does not cover *)
let uncovered () =
  F.build "uncovered"
    G.(
      let* a = input ~shape:row () in
      let* r = relu a in
      to_bf16 r)

let kinds (g : Graph_ir.graph) =
  String.concat " "
    (List.map
       (fun (n : Graph_ir.node) -> Graph_ir.op_name n.Graph_common.Node.op)
       g.Graph_common.Graph.nodes)

let%expect_test "which copies fold" =
  List.iter
    (fun (name, g) ->
      let g = g () in
      let folded = Fold_narrowing_copy.apply g in
      Fmt.pr "%-10s %d fold(s): %s -> %s; outputs kept: %b@." name
        (List.length (Fold_narrowing_copy.folds g))
        (kinds g) (kinds folded)
        (folded.Graph_common.Graph.outputs = g.Graph_common.Graph.outputs))
    [
      ("add", add_copy);
      ("gelu", gelu_copy);
      ("two uses", two_uses);
      ("output", output_too);
      ("integer", integer);
      ("uncovered", uncovered);
    ];
  [%expect
    {|
    add        1 fold(s): Add To_copy -> Add; outputs kept: true
    gelu       1 fold(s): Gelu To_copy -> Gelu; outputs kept: true
    two uses   0 fold(s): Add To_copy Mul -> Add To_copy Mul; outputs kept: true
    output     0 fold(s): Add To_copy -> Add To_copy; outputs kept: true
    integer    0 fold(s): To_copy To_copy -> To_copy To_copy; outputs kept: true
    uncovered  0 fold(s): Relu To_copy -> Relu To_copy; outputs kept: true |}]

(* the stored cells as raw bits: bfloat16 halves, or binary32 words *)
let cells (Tensor.Tensor t) =
  let n = Bigarray.Array1.dim t.Tensor.payload.Payload.data in
  match t.Tensor.payload.Payload.fmt with
  | Payload.BF16 ->
      List.init n (fun i ->
          Printf.sprintf "%04x" t.Tensor.payload.Payload.data.{i})
  | Payload.F32 ->
      (* a binary32 NaN's sign is the host's *)
      List.init n (fun i ->
          let x = t.Tensor.payload.Payload.data.{i} in
          if Float.is_nan x then "nan"
          else Printf.sprintf "%08lx" (Int32.bits_of_float x))
  | _ -> [ "?" ]

let negative_nan = Int64.float_of_bits 0xFFF8_0000_0000_0000L

let tensor values =
  Tensor.materialize row (fun c -> List.nth values (Vec6.offset row c :> int))

(* 1 + 2^-8 + 2^-25: binary32 is 1 + 2^-8, a bfloat16 tie, so 0x3f80;
   1 + 2^-7 + 2^-8: a tie between 0x3f81 and 0x3f82, to even 0x3f82;
   -NaN: 0x7fc0; 3.5 exactly: 0x4060 *)
let a = [ 1. +. ldexp 1. (-8); 1. +. ldexp 1. (-7); negative_nan; 3. ]
let b = [ ldexp 1. (-25); ldexp 1. (-8); 0.; 0.5 ]

let run ?(a = a) precision bundle (g : Graph_ir.graph) =
  let inputs =
    List.filteri
      (fun i _ -> i < List.length g.Graph_common.Graph.inputs)
      [ tensor a; tensor b ]
    |> List.combine g.Graph_common.Graph.inputs
  in
  match
    Loop_ir.Loop_bundle_oracle.run ~precision bundle
      ~constants:(fun _ -> None)
      ~inputs:(fun id -> List.assoc_opt id inputs)
  with
  | Ok outs ->
      String.concat " | " (List.map (fun t -> String.concat " " (cells t)) outs)
  | Error e ->
      Fmt.str "%a" Loop_ir.Loop_bundle_oracle.pp_error (Err.Error.kind e)

let%expect_test "folded and unfolded bundles store the same bytes" =
  List.iter
    (fun (name, a, g) ->
      let g = g () in
      let folded = Err.or_raise ~pp_error:B.pp_error (B.build g)
      and unfolded =
        Err.or_raise
          ~pp_error:(fun ppf _ -> Fmt.string ppf "unfolded build")
          (B.build_with ~dialect:Loop_ir.Loop_dialect.native g)
      in
      List.iter
        (fun (label, precision) ->
          let f = run ?a precision folded g
          and u = run ?a precision unfolded g in
          Fmt.pr "%s %s: folded %s (%d invocations), equal to unfolded: %b@."
            name label f
            (List.length folded.B.invocations)
            (String.equal f u))
        [
          ("binary32", Loop_ir.Loop_numerics.Precision.F32);
          ("binary64", Loop_ir.Loop_numerics.Precision.F64);
        ])
    [
      ("add", None, add_copy);
      ("gelu", None, gelu_copy);
      ("two uses", None, two_uses);
      (* finite: a NaN would make every cell of the row NaN *)
      ("rms", Some [ 1. +. ldexp 1. (-8); -2.; 0.75; 3. ], rms_copy);
    ];
  [%expect
    {|
    add binary32: folded 3f80 3f82 7fc0 4060 (1 invocations), equal to unfolded: true
    add binary64: folded 3f80 3f82 7fc0 4060 (1 invocations), equal to unfolded: true
    gelu binary32: folded 3f58 3f5a 7fc0 4040 (1 invocations), equal to unfolded: true
    gelu binary64: folded 3f58 3f5a 7fc0 4040 (1 invocations), equal to unfolded: true
    two uses binary32: folded 3f80 3f82 7fc0 4060 | 3f810080 3f830480 nan 41440000 (3 invocations), equal to unfolded: true
    two uses binary64: folded 3f80 3f82 7fc0 4060 | 3f810080 3f830480 nan 41440000 (3 invocations), equal to unfolded: true
    rms binary32: folded 3287 bb86 0000 3f49 (1 invocations), equal to unfolded: true
    rms binary64: folded 3287 bb86 0000 3f49 (1 invocations), equal to unfolded: true |}]
