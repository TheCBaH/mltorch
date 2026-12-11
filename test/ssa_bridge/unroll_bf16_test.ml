(* Unrolling a vector loop whose accesses are bfloat16. *)

open Ssa_ir
open Ssa_ir_test.Ssa_fixtures
module B = Ssa_builder
module Unroll = Ssa_blocking.Unroll

let alias = Ssa_effects.Distinct_buffers
let row_buffer id n format role = buffer id ~h:1L ~w:n format role
let idx bld n = B.index bld (Int64.of_int n)

(* y[w] = x[w] + 1 over 40 cells, stored in the input's format. A bfloat16
   load (a shift) and store (one rounding) are light, so the vector loop runs
   two copies a trip and the remainder alone; a binary16 decode is not, and
   its loop keeps one copy. Either way the cells are the unrolled program's
   too. *)
let narrow_add (format : Ssa_format.t) =
  let decode, encode_bf16 =
    match format with
    | Ssa_format.Bf16 -> (Ssa_op.Decode.Bf16_to_f64, true)
    | _ -> (Ssa_op.Decode.F16_to_f64, false)
  in
  build
    ~buffers:
      [
        row_buffer 0 40L format Ssa_buffer.Input;
        row_buffer 1 40L
          (if encode_bf16 then Ssa_format.Bf16 else Ssa_format.F32)
          Ssa_buffer.Output;
      ]
    (fun bld ->
      let B.Nil =
        B.for_ bld ~lo:(idx bld 0) ~hi:(idx bld 40) ~init:B.Nil
          (fun bld w B.Nil ->
            let x = B.load_f64 bld (buf 0) ~decode (at bld ~h:(idx bld 0) ~w) in
            let y = B.f64_binary bld Expr.Value.Add x (B.f64 bld 1.) in
            let here = at bld ~h:(idx bld 0) ~w in
            if encode_bf16 then
              B.store_bf16 bld (buf 1) here (B.f64_to_f32 bld y)
            else B.store_f64 bld (buf 1) ~encode:Ssa_op.Encode.F32_round here y;
            B.Nil)
      in
      ())

let%expect_test "a bfloat16 body unrolls, a binary16 one does not" =
  let target =
    Ssa_target.with_unroll (Unroll.of_int 2)
      (Ssa_target.forced Ssa_target.zve32f128)
  in
  List.iter
    (fun (name, format) ->
      let p = narrow_add format in
      match Ssa_plan.fp32_vector ~alias ~target p with
      | Error _ -> Fmt.pr "%s: not admitted@." name
      | Ok plan ->
          let q = plan.Ssa_plan.program in
          let rec steps (r : Ssa_region.t) =
            List.concat_map
              (function
                | Ssa_stmt.For { step; body; _ } -> step :: steps body | _ -> [])
              r.Ssa_region.body
          in
          let run p =
            (* halves of 0.5 .. 20: the same bits in either format's top *)
            let cells = Array.init 40 (fun i -> 0x3F00 + (i * 16)) in
            let out = Ssa_memory.zeroed (List.nth p.Ssa_program.buffers 1) in
            let memory = memory [ (0, Ssa_memory.Ints cells); (1, out) ] in
            (* the interpreter writes into the output cells *)
            Ssa_ir_test.Ssa_fixtures.run p ~memory;
            out
          in
          Fmt.pr "%s: loop steps [%s]; same result: %b@." name
            (String.concat "; "
               (List.map Int64.to_string (steps q.Ssa_program.entry)))
            (run p = run q))
    [ ("bfloat16", Ssa_format.Bf16); ("binary16", Ssa_format.F16) ];
  [%expect
    {|
    bfloat16: loop steps [32; 16]; same result: true
    binary16: loop steps [16; 16]; same result: true |}]
