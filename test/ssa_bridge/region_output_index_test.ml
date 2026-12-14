open Ssa_bridge
open Ssa_ir
open Loop_ir
open Loop_ir_test
open Loop_programs

(* A vector local read in the final output at the output coordinate of its own
   axis, [e[Output axis]], which a reduction binder never is: the reading the
   reused softmax exponential needs. Every key has its own values, so a local
   carried over from an earlier key would show. Each observation of the program
   is compared with the input doubled: [Region_program.check] and
   [specialize_pixel] (the expansion run as a Pixel kernel), the reference
   materializer over [Region_slots.local_at], [Region_execution], the direct SSA
   lowering, the structured Loop program converted to SSA, and a forced vector
   plan of the direct lowering. *)

let shape ~axis ~extent =
  match axis with
  | Expr.Axis.C -> Vec6.shape ~n:1 ~t:1 ~d:1 ~h:2 ~w:3 ~c:extent
  | _ -> Vec6.shape ~n:1 ~t:1 ~d:1 ~h:2 ~w:extent ~c:3

(* x at a flat offset is the offset plus one: distinct per key and position *)
let data ~axis ~extent =
  let n = (Vec6.numel (shape ~axis ~extent) :> int) in
  Array.init n (fun i -> float_of_int (i + 1))

let after_last read axis =
  read
    (Expr.Index.assume_position
       (Expr.Index.add
          (Expr.Index.of_position (Expr.Index.output axis))
          (Expr.Index.const 1)))

(* e[i] = 2 x[axis := i], then the output reads [e] at [index]. *)
let program ~axis ~extent ~index =
  build
    (Region_program.Builder.vector ~extent:(Slot.extent extent)
       (fun i ->
         Expr.Builder.return
           (Expr.Value.mul (ld (at axis i)) (Expr.Value.const 2.)))
       (fun e -> region_finish ~partition:(whole [ axis ]) (index e axis)))

let max_size = 256
let max_depth = 32
let outcome pp = function Ok t -> Ok t | Error e -> Error (Fmt.str "%a" pp e)

let same a b =
  match (a, b) with
  | Ok a, Ok b -> Tensor.equal_bits a b
  | Error a, Error b -> a = b
  | _ -> false

let show_result = function Ok _ -> "ok" | Error e -> e

let case ~axis ~extent ~index =
  let shape = shape ~axis ~extent in
  let data = data ~axis ~extent in
  let bind = Ssa_fixtures.bind_data ~shape data in
  let p = program ~axis ~extent ~index in
  let checked =
    Result.is_ok (Err.payload (Region_program.check ~max_size ~max_depth p))
  in
  let output kernel =
    outcome Kernel_eval.pp_error
      (Err.payload
         (Err.map
            (fun m -> Tensor_id.Map.find (Loop_fixtures.tid 1) m)
            (Kernel_eval.run kernel ~bind)))
  in
  let kernel = region_kernel_of ~shape p in
  let region = output kernel in
  let pixel =
    match
      Err.payload
        (Region_program.specialize_pixel ~max_size ~max_depth
           ~scan_limits:Expr.Scan_limits.default p)
    with
    | Error e -> Error (Fmt.str "%a" Region_program.pp_error e)
    | Ok body -> output (region_kernel_of ~shape (Region_program.pixel body))
  in
  let slots =
    let input = Option.get (bind (Loop_fixtures.tid 0)) in
    let env =
      Expr_bridge.env ~binding:(fun id ->
          if Tensor_id.equal id (Loop_fixtures.tid 0) then Some input else None)
    in
    outcome Region_eval.pp_error
      (Err.payload (Region_eval.materialize p ~output_shape:shape ~env))
  in
  let oracle =
    Loop_fixtures.f32_tensor shape (fun c ->
        2. *. data.((Vec6.offset shape c :> int)))
  in
  let plan = Fusion_plan.default kernel in
  let direct = Ssa_check.run plan ~bind in
  let structured =
    match Err.payload (Loop_lower.lower_structured plan) with
    | Error _ -> "loop refused"
    | Ok loop -> (
        match Err.payload (Ssa_of_loop.convert loop) with
        | Error (`Unsupported u) -> Fmt.str "%a" Ssa_of_loop_unsupported.pp u
        | Ok s ->
            Fmt.str "%a" Ssa_check.pp_verdict
              (Ssa_check.compare
                 ~reference:(Kernel_eval.run_plan plan ~bind)
                 ~ssa:(Ssa_lower.Ssa_exec.run plan s ~bind)))
  in
  let vector, decisions =
    match
      Ssa_check.run_planned ~numerics:Ssa_numerics.Fp32_ordered
        ~target:(Ssa_target.forced Ssa_target.wasm128)
        plan ~bind
    with
    | verdict, None -> (verdict, "")
    | verdict, Some plan ->
        ( verdict,
          String.concat ","
            (List.map
               (fun (d : Ssa_vectorize.Decision.t) ->
                 match d.Ssa_vectorize.Decision.outcome with
                 | Ssa_vectorize.Decision.Vectorized -> "vectorized"
                 | Ssa_vectorize.Decision.Kept_scalar r ->
                     Ssa_vectorize.Reason.name r)
               plan.Ssa_plan.vectorized) )
  in
  (* the first and last position of the last key *)
  let edges =
    match region with
    | Error _ -> ""
    | Ok t ->
        let at k =
          Tensor.read t
            (match axis with
            | Expr.Axis.C -> Vec6.coord ~n:0 ~t:0 ~d:0 ~h:1 ~w:2 ~c:k
            | _ -> Vec6.coord ~n:0 ~t:0 ~d:0 ~h:1 ~w:k ~c:2)
        in
        Fmt.str " last key %g..%g" (at 0) (at (extent - 1))
  in
  Fmt.pr
    "%a %d: check %b, %s%s; oracle %b, pixel %b, slots %b; direct %a; \
     structured %s; vector %a [%s]@."
    Expr.Axis.pp axis extent checked (show_result region) edges
    (same region (Ok oracle)) (same region pixel) (same region slots)
    Ssa_check.pp_verdict direct structured Ssa_check.pp_verdict vector decisions;
  match pixel with
  | Error e when Result.is_error region -> Fmt.pr "  pixel: %s@." e
  | _ -> ()

let%expect_test "a vector local read at its own output coordinate" =
  List.iter
    (fun axis ->
      List.iter
        (fun extent ->
          case ~axis ~extent ~index:(fun e axis -> e (Expr.Index.output axis)))
        [ 1; 5; 16; 17 ])
    [ Expr.Axis.C; Expr.Axis.W ];
  [%expect
    {|
    C 1: check true, ok last key 12..12; oracle true, pixel true, slots true; direct agree; structured agree; vector agree [too_short]
    C 5: check true, ok last key 52..60; oracle true, pixel true, slots true; direct agree; structured agree; vector agree [too_short,too_short,too_short]
    C 16: check true, ok last key 162..192; oracle true, pixel true, slots true; direct agree; structured agree; vector agree [vectorized,vectorized]
    C 17: check true, ok last key 172..204; oracle true, pixel true, slots true; direct agree; structured agree; vector agree [vectorized,vectorized]
    W 1: check true, ok last key 12..12; oracle true, pixel true, slots true; direct agree; structured agree; vector agree [too_short,too_short]
    W 5: check true, ok last key 36..60; oracle true, pixel true, slots true; direct agree; structured agree; vector agree [too_short,too_short,too_short,too_short]
    W 16: check true, ok last key 102..192; oracle true, pixel true, slots true; direct agree; structured agree; vector agree [vectorized,vectorized]
    W 17: check true, ok last key 108..204; oracle true, pixel true, slots true; direct agree; structured agree; vector agree [vectorized,vectorized] |}]

(* The read past the end fails as an unbound local on every Region path, at the
   last position of the first key; the Pixel expansion instead loads the input
   past its extent, which is the expansion's own failure, not the program's. *)
let%expect_test "a read one past the output coordinate fails at the last" =
  List.iter
    (fun axis ->
      List.iter (fun extent -> case ~axis ~extent ~index:after_last) [ 5; 17 ])
    [ Expr.Axis.C; Expr.Axis.W ];
  [%expect
    {|
    C 5: check true, unbound local #0; oracle false, pixel false, slots true; direct agree on failure: unbound_local; structured agree on failure: unbound_local; vector agree on failure: unbound_local [too_short,too_short,too_short]
      pixel: t0[0,0,0,0,0,5] out of range on axis C: 5
    C 17: check true, unbound local #0; oracle false, pixel false, slots true; direct agree on failure: unbound_local; structured agree on failure: unbound_local; vector agree on failure: unbound_local [vectorized,no_vector_form:check_local]
      pixel: t0[0,0,0,0,0,17] out of range on axis C: 17
    W 5: check true, unbound local #0; oracle false, pixel false, slots true; direct agree on failure: unbound_local; structured agree on failure: unbound_local; vector agree on failure: unbound_local [too_short,too_short,too_short,too_short]
      pixel: t0[0,0,0,0,5,0] out of range on axis W: 5
    W 17: check true, unbound local #0; oracle false, pixel false, slots true; direct agree on failure: unbound_local; structured agree on failure: unbound_local; vector agree on failure: unbound_local [vectorized,no_vector_form:check_local]
      pixel: t0[0,0,0,0,17,0] out of range on axis W: 17 |}]
