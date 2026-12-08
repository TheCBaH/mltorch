(* A sum too short for the relaxed schedule stays sequential in value: where
   the target reduces in order (Zve32f) it runs in chunks of one vector whose
   lanes add in order, the same additions as the sequential fold, so the
   same bits as the scalar binary32 plan. *)

open Ssa_ir
open Ssa_ir_test.Ssa_fixtures
module B = Ssa_builder

let n = 33

(* y = seed + sum of x[w]^2 over the row *)
let sum_of_squares =
  build
    ~buffers:
      [
        buffer 0 ~h:1L ~w:(Int64.of_int n) Ssa_format.F32 Ssa_buffer.Input;
        buffer 1 ~h:1L ~w:1L Ssa_format.F32 Ssa_buffer.Output;
      ]
    (fun bld ->
      let zero = B.index bld 0L in
      let s =
        B.ordered_sum bld ~lo:zero
          ~hi:(B.index bld (Int64.of_int n))
          ~seed:(B.f64 bld 0.)
          (fun bld w ->
            let x =
              B.load_f64 bld (buf 0) ~decode:Ssa_op.Decode.F32_to_f64
                (at bld ~h:zero ~w)
            in
            B.f64_binary bld Expr.Value.Mul x x)
      in
      B.store_f64 bld (buf 1) ~encode:Ssa_op.Encode.F32_round
        (at bld ~h:zero ~w:zero) s)

(* x[0]^2 = 2^24, then ones: added in order each 1 rounds away (2^24 + 1 is a
   tie to the even 2^24), so the sum is 2^24; any other order keeps some *)
let cells = Array.init n (fun i -> if i = 0 then 4096. else 1.)

(* the stored sum: the interpreter writes into the output buffer *)
let run p =
  let out = [| 0. |] in
  let memory = memory [ (0, floats cells); (1, floats out) ] in
  Ssa_ir_test.Ssa_fixtures.run p ~memory;
  out.(0)

let%expect_test "a relaxed sum too short to reassociate keeps its order" =
  let plan target =
    Ssa_plan.resolve ~target ~numerics:Ssa_numerics.Simd_fp32_relaxed
      sum_of_squares
  in
  (* the scalar binary32 plan: the sequential fold the policy's identity
     names for a sum it does not reassociate *)
  let sequential =
    run
      (Ssa_plan.resolve ~numerics:Ssa_numerics.Fp32_ordered sum_of_squares)
        .Ssa_plan.program
  in
  List.iter
    (fun (target : Ssa_target.t) ->
      let p = plan target in
      Fmt.pr "%s: sums [%a]; sum %.0f; same bits as the sequential sum: %b@."
        target.Ssa_target.name
        Fmt.(list ~sep:comma string)
        (List.map
           (fun (d : Ssa_vector_sum.Decision.t) ->
             match d.Ssa_vector_sum.Decision.outcome with
             | Ssa_vector_sum.Decision.Scheduled { parts } ->
                 Fmt.str "scheduled in %d parts" (parts :> int)
             | Ssa_vector_sum.Decision.Kept_sequential r ->
                 Ssa_vector_sum.Reason.name r)
           p.Ssa_plan.sums)
        (run p.Ssa_plan.program)
        (run p.Ssa_plan.program = sequential))
    [ Ssa_target.zve32f128 ];
  [%expect
    {|
    zve32f128: sums [scheduled in 1 parts]; sum 16777216; same bits as the sequential sum: true |}]
