(* Products narrowed to bfloat16 through the Coral route: on the vector core
   the RVV function writes the bfloat16 C in place (Zvfbfwma's multiply-add
   too, where approved); on the matrix core Zvt stores no bfloat16 C, so the
   product keeps its binary32 scratch and the loops narrow it; on the scalar
   core the expansion stores it, except a fused bfloat16 product, which has no
   expansion. Each bitwise against its policy's oracle, with the cycles of the
   RTL runs. Then the scalar core's fused-versus-ordered discriminator: the
   sum of [-(1 + 2^-11)] and [(1 + 2^-12)^2] is 2^-24 fused (bfloat16
   0x3380) and 0 ordered, which survives the bfloat16 store. *)

module T = Machine_model_test.Model_test
module C = Machine_rivet_riscv32_coral.Rv32_mir_coral
module G = Native_test.Graph_fixtures

let config configuration =
  {
    C.Config.dir = Sys.getenv "CORALNPU_DATA";
    configuration;
    deadline = Deadline.seconds;
    flags = [ "--cycles=500000000" ];
  }

(* the scalar core's programs planned without vectors *)
let pipeline configuration numerics =
  Ssa_backends.Pipeline.Planned
    {
      numerics;
      target =
        (if configuration = "core-mini-axi" then Ssa_ir.Ssa_target.scalar
         else Ssa_ir.Ssa_target.zve32f128);
    }

let in_format ~salt id sg = T.in_format sg (T.adversarial_input ~salt id sg)
let constant sg = T.in_format sg (T.adversarial ~salt:3 sg)

(* the final program's contractions and scratch buffers *)
let census (p : Ssa_ir.Ssa_program.t) =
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
  Fmt.str "%d contract, %d scratch"
    (contracts p.Ssa_ir.Ssa_program.entry)
    (List.length
       (List.filter
          (fun (b : Ssa_ir.Ssa_buffer.t) ->
            b.Ssa_ir.Ssa_buffer.role = Ssa_ir.Ssa_buffer.Scratch)
          p.Ssa_ir.Ssa_program.buffers))

let%expect_test "bfloat16 products on the vector, matrix and scalar cores" =
  List.iter
    (fun configuration ->
      List.iter
        (fun (label, numerics, oracle) ->
          List.iter
            (fun (name, g) ->
              let runs = Queue.create () and seen = Queue.create () in
              T.check
                ~route:
                  (C.route
                     ~on_run:(fun (o : C.Run.t) ->
                       Queue.push o.C.Run.mcycle runs)
                     (config configuration))
                ~on_program:(fun _ p _ -> Queue.push (census p) seen)
                ~pipeline:(pipeline configuration numerics)
                ~oracle ~contractions:true ~same:T.same_portable
                ~input:in_format ~constant ~calls:1
                (Fmt.str "%s, %s, %s" configuration label name)
                g;
              Fmt.pr "  %s@."
                (String.concat "; " (List.of_seq (Queue.to_seq seen)));
              Cycle_report.pr "  cycles %Ld@." (Queue.fold Int64.add 0L runs))
            Machine_model_test.Contraction_bf16_out_test.fixtures)
        [
          ("contracted", Ssa_ir.Ssa_numerics.Fp32_contracted, T.Fp32_contracted);
          ("ordered", Ssa_ir.Ssa_numerics.Fp32_ordered, T.Fp32);
        ])
    [ "rvv-core-mini-highmem-axi"; "vme-core-mini-axi"; "core-mini-axi" ];
  [%expect
    {|
    rvv-core-mini-highmem-axi, contracted, linear 9x32 k64 bias ->bf16 (1 invocations): bitwise
      1 contract, 0 scratch
      cycles 8757
    rvv-core-mini-highmem-axi, contracted, linear bf16 7x29 k63 bias ->bf16 (1 invocations): bitwise
      1 contract, 0 scratch
      cycles 7618
    rvv-core-mini-highmem-axi, contracted, bmm bf16 3x7x29 k63 ->bf16 (1 invocations): bitwise
      1 contract, 0 scratch
      cycles 8792
    rvv-core-mini-highmem-axi, ordered, linear 9x32 k64 bias ->bf16 (1 invocations): bitwise
      1 contract, 0 scratch
      cycles 13187
    rvv-core-mini-highmem-axi, ordered, linear bf16 7x29 k63 bias ->bf16 (1 invocations): bitwise
      1 contract, 0 scratch
      cycles 10973
    rvv-core-mini-highmem-axi, ordered, bmm bf16 3x7x29 k63 ->bf16 (1 invocations): bitwise
      1 contract, 0 scratch
      cycles 21736
    vme-core-mini-axi, contracted, linear 9x32 k64 bias ->bf16 (1 invocations): bitwise
      1 contract, 1 scratch
      cycles 10551
    vme-core-mini-axi, contracted, linear bf16 7x29 k63 bias ->bf16 (1 invocations): bitwise
      1 contract, 1 scratch
      cycles 11444
    vme-core-mini-axi, contracted, bmm bf16 3x7x29 k63 ->bf16 (1 invocations): bitwise
      1 contract, 1 scratch
      cycles 18634
    vme-core-mini-axi, ordered, linear 9x32 k64 bias ->bf16 (1 invocations): bitwise
      1 contract, 1 scratch
      cycles 6166
    vme-core-mini-axi, ordered, linear bf16 7x29 k63 bias ->bf16 (1 invocations): bitwise
      1 contract, 1 scratch
      cycles 14801
    vme-core-mini-axi, ordered, bmm bf16 3x7x29 k63 ->bf16 (1 invocations): bitwise
      1 contract, 1 scratch
      cycles 31563
    core-mini-axi, contracted, linear 9x32 k64 bias ->bf16 (1 invocations): bitwise
      0 contract, 0 scratch
      cycles 2232242
    core-mini-axi, contracted, linear bf16 7x29 k63 bias ->bf16: refused: invocation 0 (n0): loops cannot realize contract.bf16.b1.m7.n29.k63.a0_63_1.b0_63_1.c203_29_1.zero.fused_sequential.ecol0_1.cbf16 (matrix=false, vector=false)

      cycles 0
    core-mini-axi, contracted, bmm bf16 3x7x29 k63 ->bf16: refused: invocation 0 (n0): loops cannot realize contract.bf16.b3.m7.n29.k63.a441_63_1.b1827_1_29.c203_29_1.zero.fused_sequential.cbf16 (matrix=false, vector=false)

      cycles 0
    core-mini-axi, ordered, linear 9x32 k64 bias ->bf16 (1 invocations): bitwise
      0 contract, 0 scratch
      cycles 2269106
    core-mini-axi, ordered, linear bf16 7x29 k63 bias ->bf16 (1 invocations): bitwise
      0 contract, 0 scratch
      cycles 1651610
    core-mini-axi, ordered, bmm bf16 3x7x29 k63 ->bf16 (1 invocations): bitwise
      0 contract, 0 scratch
      cycles 8633515 |}]

(* [a] 1x2 by [b] 2x1, binary32, narrowed to bfloat16 *)
let discriminator () =
  G.build "bmm_discriminator"
    Graph_builder.(
      let* a = input ~shape:(G.s 1 1 1 1 1 2) () in
      let* b = input ~shape:(G.s 1 1 1 1 2 1) () in
      let* p = bmm a b in
      to_copy Pointwise.To_copy.Bfloat16 p)

let%expect_test "the scalar core runs the descriptor's numerics" =
  let p2 e = ldexp 1. e in
  let input ~salt:_ _ (sg : Tensor_sig.t) =
    let a = [| -.(1. +. p2 (-11)); 1. +. p2 (-12) |]
    and b = [| 1.; 1. +. p2 (-12) |] in
    let cells =
      if Vec6.get sg.Tensor_sig.shape Axis.C = Dim.extent 2 then a else b
    in
    Tensor.materialize sg.Tensor_sig.shape (fun c ->
        cells.((Vec6.offset sg.Tensor_sig.shape c :> int)))
  in
  List.iter
    (fun (label, numerics, oracle, oracle_name) ->
      T.check
        ~route:(C.route (config "core-mini-axi"))
        ~pipeline:(pipeline "core-mini-axi" numerics)
        ~oracle ~contractions:true ~input ~calls:1
        (Fmt.str "%s against the %s oracle" label oracle_name)
        discriminator)
    [
      ( "contracted",
        Ssa_ir.Ssa_numerics.Fp32_contracted,
        T.Fp32_contracted,
        "fused" );
      ("contracted", Ssa_ir.Ssa_numerics.Fp32_contracted, T.Fp32, "ordered");
      ("ordered", Ssa_ir.Ssa_numerics.Fp32_ordered, T.Fp32, "ordered");
      ("ordered", Ssa_ir.Ssa_numerics.Fp32_ordered, T.Fp32_contracted, "fused");
    ];
  [%expect
    {|
    contracted against the fused oracle (1 invocations): bitwise
    contracted against the ordered oracle (1 invocations): DIFFERS
    ordered against the ordered oracle (1 invocations): bitwise
    ordered against the fused oracle (1 invocations): DIFFERS |}]

(* The scalar core expands each contraction and narrows the program again,
   which a plan with vectors cannot be: such a plan is refused, not raised. A
   one-output product and a vector copy beside it. *)
let%expect_test "a vectorized plan on the scalar core is refused" =
  let module S = Ssa_ir in
  let buffer id w role =
    {
      S.Ssa_buffer.id = S.Ssa_id.Buffer.of_int id;
      extents = Expr.Coord.make ~n:1L ~t:1L ~d:1L ~h:1L ~w ~c:1L;
      format = S.Ssa_format.F32;
      role;
    }
  in
  let d =
    Result.get_ok
      (Err.payload
         (Contraction.make ~batch:1L ~m:1L ~n:1L ~k:4L
            ~a:{ Contraction.Operand.batch = 0L; outer = 4L; k = 1L }
            ~b:{ Contraction.Operand.batch = 0L; outer = 1L; k = 1L }
            ~c:{ Contraction.Output.batch = 0L; row = 1L; col = 1L }
            ~format:Contraction.Element.F32 ~seed:Contraction.Seed.Zero
            ~numerics:Contraction.Numerics.Ordered
            ~epilogue:Contraction.Epilogue.Identity))
  in
  let p =
    Result.get_ok
      (Err.payload
         (S.Ssa_builder.program
            ~buffers:
              [
                buffer 0 16L S.Ssa_buffer.Input;
                buffer 1 4L S.Ssa_buffer.Input;
                buffer 2 1L S.Ssa_buffer.Output;
                buffer 3 16L S.Ssa_buffer.Output;
              ]
            (fun bld ->
              let buf = S.Ssa_id.Buffer.of_int in
              S.Ssa_builder.contract bld d ~a:(buf 0) ~b:(buf 1) ~c:(buf 2);
              let z = (S.Ssa_builder.index bld 0L :> S.Ssa_value.t) in
              let at = Expr.Coord.make ~n:z ~t:z ~d:z ~h:z ~w:z ~c:z in
              let steps = Expr.Coord.make ~n:0L ~t:0L ~d:0L ~h:0L ~w:1L ~c:0L in
              let lanes = S.Ssa_type.Lanes.of_int 16 in
              S.Ssa_builder.vec_store bld (buf 3)
                ~encode:S.Ssa_op.Encode.F32_exact ~lanes ~steps at
                (S.Ssa_builder.vec_load bld (buf 0)
                   ~decode:S.Ssa_op.Decode.F32_exact ~lanes ~steps at))))
  in
  (match C.finalize (config "core-mini-axi") p with
  | Ok _ -> Fmt.pr "finalized@."
  | Error e -> Fmt.pr "refused: %s@." e);
  [%expect
    {| refused: configuration core-mini-axi has no vector or matrix unit: a contraction expands only from a plan without vectors |}]
