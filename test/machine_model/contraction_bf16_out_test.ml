(* Products stored as bfloat16: the narrowing folds into the product, whose C
   becomes bfloat16. Where the route's helpers write a bfloat16 C the
   contraction writes it in place; where they do not, the recognizer keeps a
   binary32 scratch buffer and the kept loops narrow it. Either way a
   contraction still, one invocation shorter, and bitwise on every route. *)

open Model_test
module F = Native_test.Graph_fixtures

let bf16 = Payload.Fmt Payload.BF16

(* [x . weight^T (+ bias)], or [a @ b], then a narrowing copy to bfloat16 *)
let linear ~fmt ~m ~n ~k () =
  F.build "linear_bf16_out"
    Graph_builder.(
      let* x = input ~shape:(F.s 1 1 1 1 m k) ?fmt () in
      let* weight = constant ~shape:(F.s n 1 1 1 1 k) ?fmt () in
      let* b = constant ~shape:(F.s1c n) () in
      let* p =
        linear
          { Linear.Linear.in_features = Dim.extent k }
          ~x ~weight ~bias:b ()
      in
      to_copy Pointwise.To_copy.Bfloat16 p)

let bmm ~batch ~m ~n ~k () =
  F.build "bmm_bf16_out"
    Graph_builder.(
      let* a = input ~shape:(F.s 1 1 1 batch m k) ~fmt:bf16 () in
      let* b = input ~shape:(F.s 1 1 1 batch k n) ~fmt:bf16 () in
      let* p = bmm a b in
      to_copy Pointwise.To_copy.Bfloat16 p)

let fixtures =
  [
    ("linear 9x32 k64 bias ->bf16", linear ~fmt:None ~m:9 ~n:32 ~k:64);
    ( "linear bf16 7x29 k63 bias ->bf16",
      linear ~fmt:(Some bf16) ~m:7 ~n:29 ~k:63 );
    ("bmm bf16 3x7x29 k63 ->bf16", bmm ~batch:3 ~m:7 ~n:29 ~k:63);
  ]

(* The planned program's contractions and scratch buffers, in place asked,
   the helpers writing a bfloat16 C or not. *)
let placement ~bf16_c (inv : Loop_ir.Loop_bundle.invocation) =
  match
    Ssa_backends.plan ~contractions:true
      ~in_place:
        {
          Ssa_ir.Ssa_contract.Capability.bf16_c;
          epilogue = true;
          may_stream_a = false;
        }
      ~numerics:Ssa_ir.Ssa_numerics.Fp32_ordered
      ~target:Ssa_ir.Ssa_target.scalar inv
  with
  | Error e -> e
  | Ok plan ->
      let p = plan.Ssa_ir.Ssa_plan.program in
      let rec contracts (r : Ssa_ir.Ssa_region.t) =
        List.fold_left
          (fun n -> function
            | Ssa_ir.Ssa_stmt.Instr
                { Ssa_ir.Ssa_instr.op = Ssa_ir.Ssa_op.Contract _; _ } ->
                n + 1
            | Ssa_ir.Ssa_stmt.Instr _ -> n
            | Ssa_ir.Ssa_stmt.For { body; _ }
            | Ssa_ir.Ssa_stmt.Ordered_sum { body; _ } ->
                n + contracts body
            | Ssa_ir.Ssa_stmt.If { then_; else_; _ } ->
                n + contracts then_ + contracts else_)
          0 r.Ssa_ir.Ssa_region.body
      in
      let scratch =
        List.length
          (List.filter
             (fun (b : Ssa_ir.Ssa_buffer.t) ->
               b.Ssa_ir.Ssa_buffer.role = Ssa_ir.Ssa_buffer.Scratch)
             p.Ssa_ir.Ssa_program.buffers)
      in
      (* the recognizer's reason, over the same program unrecognized *)
      let reasons =
        match Ssa_backends.program Ssa_backends.Pipeline.Exact inv with
        | Error e -> e
        | Ok exact ->
            let _, found =
              Ssa_ir.Ssa_contract.program ~numerics:Contraction.Numerics.Ordered
                ~capability:
                  {
                    Ssa_ir.Ssa_contract.Capability.bf16_c;
                    epilogue = true;
                    may_stream_a = false;
                  }
                (Ssa_ir.Ssa_plan.binary32_scalar exact)
            in
            String.concat ", "
              (List.map
                 (fun (f : Ssa_ir.Ssa_contract.Found.t) ->
                   Ssa_ir.Ssa_contract.Placement.name
                     f.Ssa_ir.Ssa_contract.Found.placement)
                 found)
      in
      Fmt.str "%d contract, %d scratch (%s)"
        (contracts p.Ssa_ir.Ssa_program.entry)
        scratch reasons

let%expect_test "a bfloat16 product writes C in place or keeps a scratch C" =
  List.iter
    (fun (name, g) ->
      let g = g () in
      let b = bundle g in
      List.iter
        (fun bf16_c ->
          Fmt.pr "%s, bf16_c %b: %d fold(s), %d invocation(s): %s@." name bf16_c
            (List.length (Fold_narrowing_copy.folds g))
            (List.length b.Loop_ir.Loop_bundle.invocations)
            (String.concat "; "
               (List.map (placement ~bf16_c) b.Loop_ir.Loop_bundle.invocations)))
        [ true; false ])
    fixtures;
  [%expect
    {|
    linear 9x32 k64 bias ->bf16, bf16_c true: 1 fold(s), 1 invocation(s): 1 contract, 0 scratch (in_place)
    linear 9x32 k64 bias ->bf16, bf16_c false: 1 fold(s), 1 invocation(s): 1 contract, 1 scratch (scratch output_format)
    linear bf16 7x29 k63 bias ->bf16, bf16_c true: 1 fold(s), 1 invocation(s): 1 contract, 0 scratch (in_place)
    linear bf16 7x29 k63 bias ->bf16, bf16_c false: 1 fold(s), 1 invocation(s): 1 contract, 1 scratch (scratch output_format)
    bmm bf16 3x7x29 k63 ->bf16, bf16_c true: 1 fold(s), 1 invocation(s): 1 contract, 0 scratch (in_place)
    bmm bf16 3x7x29 k63 ->bf16, bf16_c false: 1 fold(s), 1 invocation(s): 1 contract, 1 scratch (scratch output_format) |}]

let%expect_test "a bfloat16 product is bitwise on every pipeline and route" =
  List.iter
    (fun (name, g) ->
      List.iter
        (fun (pname, pipeline, oracle) ->
          List.iter
            (fun (rname, route) ->
              check ?route ~contractions:true ~pipeline ~oracle
                ~input:adversarial_input
                ~constant:(fun sg -> adversarial ~salt:3 sg)
                (Fmt.str "%s, %s, %s" name pname rname)
                g)
            [
              ("generic", None);
              ( "aarch64",
                Some
                  (Machine_model.Mir_model.Route.Aarch64
                     Machine_model.Mir_model.Stage.Scanned) );
              ( "riscv32",
                Some
                  (Machine_model.Mir_model.Route.Riscv32
                     Machine_model.Mir_model.Stage.Scanned) );
            ])
        [
          ("exact", Ssa_backends.Pipeline.Exact, Reference_f64);
          ("fp32", fp32_ordered, Fp32);
          ("fp32 neon128", fp32_vector, Fp32);
        ])
    fixtures;
  [%expect
    {|
    linear 9x32 k64 bias ->bf16, exact, generic (1 invocations): bitwise, bitwise
    linear 9x32 k64 bias ->bf16, exact, aarch64 (1 invocations): bitwise, bitwise
    linear 9x32 k64 bias ->bf16, exact, riscv32: refused: invocation 0 (n0): type f64 has no riscv32 register in this slice
    linear 9x32 k64 bias ->bf16, fp32, generic (1 invocations): bitwise, bitwise
    linear 9x32 k64 bias ->bf16, fp32, aarch64 (1 invocations): bitwise, bitwise
    linear 9x32 k64 bias ->bf16, fp32, riscv32 (1 invocations): bitwise, bitwise
    linear 9x32 k64 bias ->bf16, fp32 neon128, generic (1 invocations): bitwise, bitwise
    linear 9x32 k64 bias ->bf16, fp32 neon128, aarch64 (1 invocations): bitwise, bitwise
    linear 9x32 k64 bias ->bf16, fp32 neon128, riscv32 (1 invocations): bitwise, bitwise
    linear bf16 7x29 k63 bias ->bf16, exact, generic (1 invocations): bitwise, bitwise
    linear bf16 7x29 k63 bias ->bf16, exact, aarch64 (1 invocations): bitwise, bitwise
    linear bf16 7x29 k63 bias ->bf16, exact, riscv32: refused: invocation 0 (n0): type f64 has no riscv32 register in this slice
    linear bf16 7x29 k63 bias ->bf16, fp32, generic (1 invocations): bitwise, bitwise
    linear bf16 7x29 k63 bias ->bf16, fp32, aarch64 (1 invocations): bitwise, bitwise
    linear bf16 7x29 k63 bias ->bf16, fp32, riscv32 (1 invocations): bitwise, bitwise
    linear bf16 7x29 k63 bias ->bf16, fp32 neon128, generic (1 invocations): bitwise, bitwise
    linear bf16 7x29 k63 bias ->bf16, fp32 neon128, aarch64 (1 invocations): bitwise, bitwise
    linear bf16 7x29 k63 bias ->bf16, fp32 neon128, riscv32 (1 invocations): bitwise, bitwise
    bmm bf16 3x7x29 k63 ->bf16, exact, generic (1 invocations): bitwise, bitwise
    bmm bf16 3x7x29 k63 ->bf16, exact, aarch64 (1 invocations): bitwise, bitwise
    bmm bf16 3x7x29 k63 ->bf16, exact, riscv32: refused: invocation 0 (n0): type f64 has no riscv32 register in this slice
    bmm bf16 3x7x29 k63 ->bf16, fp32, generic (1 invocations): bitwise, bitwise
    bmm bf16 3x7x29 k63 ->bf16, fp32, aarch64 (1 invocations): bitwise, bitwise
    bmm bf16 3x7x29 k63 ->bf16, fp32, riscv32 (1 invocations): bitwise, bitwise
    bmm bf16 3x7x29 k63 ->bf16, fp32 neon128, generic (1 invocations): bitwise, bitwise
    bmm bf16 3x7x29 k63 ->bf16, fp32 neon128, aarch64 (1 invocations): bitwise, bitwise
    bmm bf16 3x7x29 k63 ->bf16, fp32 neon128, riscv32 (1 invocations): bitwise, bitwise |}]

(* Prepacked weights under a bfloat16 C: packing rebuilds the descriptor with
   B's strides only, so C keeps its format and the bias its epilogue. Bitwise
   call after call. *)
let%expect_test "a prepacked bfloat16 product keeps its C" =
  List.iter
    (fun (name, g) ->
      List.iter
        (fun (rname, route) ->
          check ?route ~contractions:true ~prepack:true
            ~pipeline:
              (Ssa_backends.Pipeline.Planned
                 {
                   numerics = Ssa_ir.Ssa_numerics.Fp32_contracted;
                   target = Ssa_ir.Ssa_target.zve32f128;
                 })
            ~oracle:Fp32_contracted ~same:same_portable ~input:adversarial_input
            ~constant:(fun sg -> adversarial ~salt:3 sg)
            ~calls:2
            (Fmt.str "%s, %s" name rname)
            g)
        [
          ("generic", None);
          ( "riscv32 scanned",
            Some
              (Machine_model.Mir_model.Route.Riscv32
                 Machine_model.Mir_model.Stage.Scanned) );
        ])
    (List.filter (fun (n, _) -> String.starts_with ~prefix:"linear" n) fixtures);
  [%expect
    {|
    linear 9x32 k64 bias ->bf16, generic (1 invocations, 1 packed): bitwise, bitwise
    linear 9x32 k64 bias ->bf16, riscv32 scanned (1 invocations, 1 packed): bitwise, bitwise
    linear bf16 7x29 k63 bias ->bf16, generic (1 invocations, 1 packed): bitwise, bitwise
    linear bf16 7x29 k63 bias ->bf16, riscv32 scanned (1 invocations, 1 packed): bitwise, bitwise |}]
