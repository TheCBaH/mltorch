(* A biased Linear whose A streams through the DTCM ring in more than one
   block: the column bias is the helper's epilogue, so C is written in place
   (no scratch), and the result is bitwise. A row bias under a streamable A
   keeps its scratch C; the SSA suite shows that refusal. *)

module T = Machine_model_test.Model_test
module C = Machine_rivet_riscv32_coral.Rv32_mir_coral
module P = Coral_transfer.Transfer_plan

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

let%expect_test "a column bias over A streamed in several blocks" =
  let subsystem =
    {
      C.Config.dir = Sys.getenv "CORALNPU_SUBSYSTEM_DATA";
      configuration = "subsystem-vector-normal";
      deadline = Deadline.seconds;
      flags = [];
    }
  in
  let m = 48 in
  (* A streamed by fewer rows than it has, so in more than one block *)
  let chosen = Queue.create () and programs = Queue.create () in
  let rule ~budget d =
    let p =
      List.find
        (fun (p : P.t) ->
          match p.P.a with
          | P.A.Streamed { rows } ->
              Coral_transfer.Transfer_units.Rows.to_int rows < m
          | P.A.Copied | P.A.In_place -> false)
        (P.candidates ~budget d)
    in
    Queue.push p chosen;
    p
  in
  let run ?kernel_mutation name =
    T.check
      ~route:(C.route ?kernel_mutation ~transfer:rule subsystem)
      ~on_program:(fun _ p _ -> Queue.push (census p) programs)
      ~contractions:true
      ~pipeline:
        (Ssa_backends.Pipeline.Planned
           {
             numerics = Ssa_ir.Ssa_numerics.Fp32_contracted;
             target = Ssa_ir.Ssa_target.zve32f128;
           })
      ~oracle:T.Fp32_contracted ~constant:T.positive ~calls:1 name
      (T.linear_fixture ~m ~n:32 ~k:64 ~bias:true)
  in
  run "linear 48x32 k64 bias, A streamed";
  Queue.iter (fun p -> Fmt.pr "  plan: %a@." P.pp p) chosen;
  Queue.iter (fun c -> Fmt.pr "  %s@." c) programs;
  [%expect
    {|
    linear 48x32 k64 bias, A streamed (1 invocations): bitwise
      plan: A streamed by 39 rows, B in place
      1 contract, 0 scratch |}];
  (* the epilogue skipped: caught *)
  Queue.clear chosen;
  Queue.clear programs;
  run ~kernel_mutation:Coralnpu_kernels.Rvv_contraction.Mutation.Bias_skipped
    "bias skipped";
  [%expect {| bias skipped (1 invocations): DIFFERS |}]
