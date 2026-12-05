open Ssa_ir
open Ssa_fixtures

(* Staged inputs: each staged program must verify and compute bitwise what the
   unstaged one computes; what is staged follows the reads per element, the
   budget, the alias policy, the format and who names the buffer. *)

let stage ?(budget = 4096L) ?(reuse = 1.)
    ?(policy = Ssa_effects.Distinct_buffers) p =
  Ssa_stage.program ~budget ~reuse ~policy p

let show (q, stages) =
  match stages with
  | [] -> Fmt.pr "nothing staged@."
  | _ ->
      Err.or_raise ~pp_error:Ssa_verify.pp_error (Ssa_verify.check q);
      List.iter (Fmt.pr "%a@." Ssa_stage.Stage.pp) stages

let a =
  Array.init 32 (fun i ->
      Ssa_const.round_f32 (float_of_int ((i * 7 mod 11) - 5) /. 3.))

let b =
  Array.init 24 (fun i ->
      Ssa_const.round_f32 (float_of_int ((i * 5 mod 13) - 6) /. 7.))

(* The interpreter writes the output cells in place; the caller binds every
   buffer, the staged copies included. *)
let product (p, stages) =
  let c = Array.make 48 0. in
  let copies =
    List.map
      (fun (s : Ssa_stage.Stage.t) ->
        ( Ssa_id.Buffer.to_int s.Ssa_stage.Stage.target,
          floats (Array.make (Int64.to_int s.Ssa_stage.Stage.bytes / 4) 0.) ))
      stages
  in
  run p
    ~memory:
      (memory
         ([
            (0, floats (Array.copy a)); (1, floats (Array.copy b)); (2, floats c);
          ]
         @ copies));
  c

let mm = matmul ~m:8 ~k:4 ~n:6

let%expect_test "both operands of a product, most reads per element first" =
  let r = stage mm in
  show r;
  Fmt.pr "bitwise: %b@."
    (Array.for_all2 Core.Float_bits.equal_portable
       (product (mm, []))
       (product r));
  [%expect
    {|
    b1 -> b3 (96 bytes, 192 reads)
    b0 -> b4 (128 bytes, 192 reads)
    bitwise: true |}]

let%expect_test "reuse, budget and policy select" =
  show (stage ~reuse:7. mm);
  show (stage ~budget:100L mm);
  let q, stages = stage ~policy:Ssa_effects.Conservative mm in
  Fmt.pr "conservative: %d staged, same program %b@." (List.length stages)
    (q == mm);
  [%expect
    {|
    b1 -> b3 (96 bytes, 192 reads)
    b1 -> b3 (96 bytes, 192 reads)
    conservative: 0 staged, same program true |}]

(* y[i] = x[i / 4] + z[0] for i in [0, 8): x binary32, z [format]. *)
let small format =
  build
    ~buffers:
      [
        buffer 0 ~h:1L ~w:2L Ssa_format.F32 Ssa_buffer.Input;
        buffer 1 ~h:1L ~w:2L format Ssa_buffer.Input;
        buffer 2 ~h:1L ~w:8L Ssa_format.F32 Ssa_buffer.Output;
      ]
    (fun bld ->
      let module B = Ssa_builder in
      let zero = B.index bld 0L in
      let decode =
        match format with
        | Ssa_format.F64 -> Ssa_op.Decode.F64_to_f64
        | _ -> Ssa_op.Decode.F32_to_f64
      in
      let B.Nil =
        B.for_ bld ~lo:zero ~hi:(B.index bld 8L) ~init:B.Nil (fun bld i B.Nil ->
            let j = B.index_floor_div bld 4L i in
            let x =
              B.load_f64 bld (buf 0) ~decode:Ssa_op.Decode.F32_to_f64
                (at bld ~h:zero ~w:(B.index_min bld j (B.index bld 1L)))
            in
            let z = B.load_f64 bld (buf 1) ~decode (at bld ~h:zero ~w:zero) in
            B.store_f64 bld (buf 2) ~encode:Ssa_op.Encode.F32_round
              (at bld ~h:zero ~w:i)
              (B.f64_binary bld Expr.Value.Add x z);
            B.Nil)
      in
      ())

let%expect_test "a binary64 input, a contraction's operand; the copy loop" =
  show (stage (small Ssa_format.F64));
  (* unread by any load, so staged at reuse 0 unless named elsewhere *)
  let module C = Ssa_contract_plan_test in
  show (stage ~reuse:0. (C.program (C.desc Contraction.Numerics.Ordered)));
  let q, _ = stage (small Ssa_format.F32) in
  Fmt.pr "%a@." Ssa_pp.pp q;
  [%expect
    {|
    b0 -> b3 (8 bytes, 8 reads)
    nothing staged
    buffer b0 in f32 [1, 1, 1, 1, 2, 1]
    buffer b1 in f32 [1, 1, 1, 1, 2, 1]
    buffer b2 out f32 [1, 1, 1, 1, 8, 1]
    buffer b3 scratch f32 [1, 1, 1, 1, 2, 1]
    buffer b4 scratch f32 [1, 1, 1, 1, 2, 1]
    entry(%0:effect) {
      (%1:index) = const 0:index
      (%2:index) = const 2:index
      (%3:effect) = for %1 to %2 step 1 iter(%4:index, %5:effect := %0) {
        (%6:f32, %7:effect) = load.in_bounds.f32_exact b0@%4 effect %5
        (%8:effect) = store.f32_exact b3@%4, %6 effect %7
        yield %8
      }
      (%9:index) = const 0:index
      (%10:index) = const 2:index
      (%11:effect) = for %9 to %10 step 1 iter(%12:index, %13:effect := %3) {
        (%14:f32, %15:effect) = load.in_bounds.f32_exact b1@%12 effect %13
        (%16:effect) = store.f32_exact b4@%12, %14 effect %15
        yield %16
      }
      (%17:index) = const 0:index
      (%18:index) = const 8:index
      (%19:effect) = for %17 to %18 step 1 iter(%20:index, %21:effect := %11) {
        (%22:index) = index.floor_div 4, %20
        (%23:index) = const 1:index
        (%24:index) = index.min %22, %23
        (%25:index) = const 0:index
        (%26:f64, %27:effect) = load.f32_to_f64 b3[%25, %25, %25, %17, %24, %25] effect %21
        (%28:index) = const 0:index
        (%29:f64, %30:effect) = load.f32_to_f64 b4[%28, %28, %28, %17, %17, %28] effect %27
        (%31:f64) = float.add %26, %29
        (%32:index) = const 0:index
        (%33:effect) = store.f32_round b2[%32, %32, %32, %17, %20, %32], %31 effect %30
        yield %33
      }
      yield %19
    } |}]
