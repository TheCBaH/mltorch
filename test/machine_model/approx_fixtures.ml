(* tanh GELU under the approximate activation: the fixtures every Machine IR
   route runs, and the policy oracle they are checked against. The oracle is
   written here by hand from {!F32_math.Value} (each operation rounded to
   binary32, GELU's own operation order around [tanh_approx]), so it is
   independent of the Loop program the engines are made from: a bundle that
   kept the reference tanh, or an engine that changed the sequence, differs. *)

open Graph_ir
module T = Model_test

let activation = Activation_policy.Approximate

(* Inputs from -12 to 12 in quarters, past the clamp ([|gelu inner| > 7.03]
   from [|x| > 4.4]), with a [-0] every 23rd cell. *)
let wide ~salt _ (sg : Tensor_sig.t) =
  Tensor.materialize sg.Tensor_sig.shape (fun c ->
      let k = (Vec6.offset sg.Tensor_sig.shape c :> int) + salt in
      if k mod 23 = 0 then -0. else float_of_int ((k * 37 mod 97) - 48) /. 4.)

let r = F32_math.round32

(* Dense binary32 inputs over [-3, 3], where the tanh is not clamped and the
   squares are inexact: they tell one contraction from another, which the
   quarter steps of [wide] mostly cannot. *)
let dense ~salt _ (sg : Tensor_sig.t) =
  Tensor.materialize sg.Tensor_sig.shape (fun c ->
      let k = (Vec6.offset sg.Tensor_sig.shape c :> int) + salt in
      r ((float_of_int (((k * 7919) + 13) mod 10007) /. 10007. *. 6.) -. 3.))

(* [Pointwise_activation.Gelu]'s tanh form, operation for operation, with
   [tanh] for its inner tanh. *)
let gelu32 ~tanh x =
  let v = r x in
  let cubic = r (v *. r (v *. v)) in
  let inner = r (r 0.7978845608028654 *. r (v +. r (r 0.044715 *. cubic))) in
  r (r (0.5 *. v) *. r (1. +. tanh inner))

(* [tanh_gelu_mul]: the GELU of the first input times the second. *)
let oracle_with ~tanh =
  T.Custom
    (fun (g : graph) _constants inputs ->
      match (g.Graph.inputs, g.Graph.outputs) with
      | [ gate; up ], [ out ] ->
          let gate = List.assoc gate inputs and up = List.assoc up inputs in
          let (Tensor.Tensor t) = gate in
          Tensor_id.Map.singleton out
            (Tensor.materialize t.Tensor.shape (fun c ->
                 r (gelu32 ~tanh (Tensor.read gate c) *. Tensor.read up c)))
      | _ -> invalid_arg "Approx_fixtures.oracle: not a tanh_gelu_mul graph")

let oracle = oracle_with ~tanh:F32_math.Value.tanh_approx

(* The coarse activation's: Coral's form of tanh GELU around [tanh_coarse],
   [h + h * tanh (x (CA + CB x^2))] with [h = x / 2], each operation rounded. *)
let coarse_gelu32 x =
  let v = r x in
  let z = r (v *. r (r 0.79788456 +. r (r 0.035677408 *. r (v *. v)))) in
  let h = r (0.5 *. v) in
  r (h +. r (h *. F32_math.Value.tanh_coarse z))

let coarse_oracle =
  T.Custom
    (fun (g : graph) _constants inputs ->
      match (g.Graph.inputs, g.Graph.outputs) with
      | [ gate; up ], [ out ] ->
          let gate = List.assoc gate inputs and up = List.assoc up inputs in
          let (Tensor.Tensor t) = gate in
          Tensor_id.Map.singleton out
            (Tensor.materialize t.Tensor.shape (fun c ->
                 r (coarse_gelu32 (Tensor.read gate c) *. Tensor.read up c)))
      | _ ->
          invalid_arg "Approx_fixtures.coarse_oracle: not a tanh_gelu_mul graph")

(* The coarse GELU contracted where a policy that contracts everywhere fuses
   it ([Fp32_relaxed] on a target with a fused operation): every add with a
   product operand is one fused operation, the product kept for its other
   uses. Inside the tanh, [27 + y^2] fuses the square and [27 + 9 y^2] the
   multiply by nine; outside, [CA + CB x^2] and [h + h * tanh]. *)
let coarse_relaxed_gelu32 x =
  let fma = F32_math.fma32 in
  let tanh y =
    let hi = r F32_math.tanh_coarse_clamp in
    let upper = if y < hi then y else hi in
    let yc = if -.hi < upper then upper else -.hi in
    let s = r (yc *. yc) in
    r (r (yc *. fma yc yc 27.) /. fma s 9. 27.)
  in
  let v = r x in
  let z = r (v *. fma (r 0.035677408) (r (v *. v)) (r 0.79788456)) in
  let h = r (0.5 *. v) in
  fma h (tanh z) h

let coarse_relaxed_oracle =
  T.Custom
    (fun (g : graph) _constants inputs ->
      match (g.Graph.inputs, g.Graph.outputs) with
      | [ gate; up ], [ out ] ->
          let gate = List.assoc gate inputs and up = List.assoc up inputs in
          let (Tensor.Tensor t) = gate in
          Tensor_id.Map.singleton out
            (Tensor.materialize t.Tensor.shape (fun c ->
                 r
                   (coarse_relaxed_gelu32 (Tensor.read gate c)
                   *. Tensor.read up c)))
      | _ ->
          invalid_arg
            "Approx_fixtures.coarse_relaxed_oracle: not a tanh_gelu_mul graph")

(* The same with the reference tanh's meaning, rounded once: what a bundle
   that kept the reference activation would be near. Approximate results
   must differ from it. *)
let reference_meaning = oracle_with ~tanh:(fun y -> r (Float.tanh y))

(* f32 inputs and output, the three transformer shapes *)
let fixtures =
  List.map
    (fun (rows, hidden) ->
      ( Fmt.str "tanh gelu mul %dx%d" rows hidden,
        fun () ->
          Transformer_fixtures.tanh_gelu_mul ~narrow:false ~rows ~hidden () ))
    [ (2, 160); (1, 67); (1, 33) ]

let pipeline numerics target =
  Ssa_backends.Pipeline.Planned { numerics; target }

(* One fixture on a route under a policy, against the hand-written oracle. *)
let check ?route ?(activation = activation) ?(oracle = oracle) ?(input = wide)
    ~pipeline (name, g) =
  T.check ?route ~pipeline ~activation ~oracle ~input ~calls:1
    (name ^ ", " ^ Activation_policy.name activation)
    g

(* Graphs the activation must not touch: standalone [tanh] (its own formula,
   [-0] to [-0]), exact GELU, and a GELU-free chain. *)
let untouched =
  let module F = Native_test.Graph_fixtures in
  let unary name f () =
    F.build name
      Graph_builder.(
        let* x = input ~shape:(F.s 1 1 1 1 2 33) () in
        f x)
  in
  [
    ("tanh", unary "tanh" (fun x -> Graph_builder.tanh x));
    ("gelu exact", unary "gelu" (Graph_builder.gelu Pointwise.Gelu.Exact));
    ("chain", F.chain);
  ]

(* Every invocation's Loop program, printed, under one activation. *)
let programs ~activation g =
  List.map
    (fun (i : Loop_ir.Loop_bundle.invocation) ->
      Fmt.str "%a" Loop_ir.Loop_pp.program i.Loop_ir.Loop_bundle.program)
    (T.bundle ~activation (g ())).Loop_ir.Loop_bundle.invocations
