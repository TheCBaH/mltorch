open Ssa_ir
module B = Ssa_builder
module Fx = Ssa_ir_test.Ssa_fixtures

(* Vector reads and writes of a scratch object allocated outside the loop:
   which loops take them, which keep their scalar form and why, and that every
   vector program computes what its scalar program did, cell for cell, failure
   for failure, mark for mark, and so does its own scalar-lane expansion. *)

let alias = Ssa_effects.Distinct_buffers
let width = 16

let bufs =
  [
    Fx.buffer 0 ~h:1L ~w:(Int64.of_int width) Ssa_format.F32 Ssa_buffer.Input;
    Fx.buffer 1 ~h:1L ~w:(Int64.of_int width) Ssa_format.F32 Ssa_buffer.Output;
  ]

let idx bld n = B.index bld (Int64.of_int n)

let load_at bld i =
  B.load_f64 bld (Fx.buf 0) ~decode:Ssa_op.Decode.F32_to_f64
    (Fx.at bld ~h:(idx bld 0) ~w:i)

let store_at bld i x =
  B.store_f64 bld (Fx.buf 1) ~encode:Ssa_op.Encode.F32_round
    (Fx.at bld ~h:(idx bld 0) ~w:i)
    x

let for_ bld ~lo ~hi body =
  let B.Nil =
    B.for_ bld ~lo:(idx bld lo) ~hi:(idx bld hi) ~init:B.Nil (fun bld w B.Nil ->
        body bld w;
        B.Nil)
  in
  ()

(* A program over one scratch object of [slots] cells, allocated before any
   loop: [body] builds the loops. *)
let program ?var ?(slots = width) body =
  Fx.build ~buffers:bufs (fun bld ->
      let l = B.local_alloc ?var bld ~slots:(Int64.of_int slots) in
      body bld l)

(* e[w] = 2 x[w] for every cell first, so a later read finds it written. *)
let fill bld l ~trips =
  for_ bld ~lo:0 ~hi:trips (fun bld w ->
      B.mark bld Ssa_mark.Local;
      B.local_write bld l w
        (B.f64_binary bld Expr.Value.Mul (load_at bld w) (B.f64 bld 2.)))

let input =
  Array.init width (fun i ->
      Ssa_const.round_f32 ((float_of_int (i - 5) *. 0.37) +. 0.1))

let execute p =
  let out = Array.make width 0. in
  let counters = Ssa_interp.Counters.create () in
  let memory =
    Fx.memory [ (0, Fx.floats (Array.copy input)); (1, Fx.floats out) ]
  in
  let result =
    match Err.payload (Ssa_interp.run ~counters p ~memory) with
    | Ok () -> "ok"
    | Error e -> Fmt.str "%a" Ssa_interp.pp_error e
    | exception Invalid_argument m -> "defect: " ^ m
  in
  (result, out, List.map (Ssa_interp.Counters.mark counters) Ssa_mark.all)

let same (r, x, m) (r', y, m') =
  r = r' && m = m' && Array.for_all2 Core.Float_bits.equal_portable x y

let rec vector_locals (r : Ssa_region.t) =
  List.fold_left
    (fun n -> function
      | Ssa_stmt.Instr
          {
            Ssa_instr.op = Ssa_op.Vec_local_read _ | Ssa_op.Vec_local_write _;
            _;
          } ->
          n + 1
      | Ssa_stmt.Instr _ -> n
      | Ssa_stmt.For { body; _ } | Ssa_stmt.Ordered_sum { body; _ } ->
          n + vector_locals body
      | Ssa_stmt.If { then_; else_; _ } ->
          n + vector_locals then_ + vector_locals else_)
    0 r.Ssa_region.body

(* The guards and hoisting the vectorizer relies on, as in the pipeline. *)
let prepared p =
  fst
    (Ssa_opt.run ~alias
       ~passes:
         [
           Ssa_opt.simplify;
           Ssa_opt.guards;
           Ssa_opt.simplify;
           Ssa_opt.hoist ~alias;
         ]
       p)

(* The decisions, the vector local accesses made, and agreement with the
   scalar program (directly, and as the vector program's own expansion). *)
let case ?(target = Ssa_target.forced Ssa_target.wasm128) name p =
  let scalar = prepared p in
  let vector, report = Ssa_vectorize.program ~alias ~target scalar in
  let reference = execute scalar in
  let result, _, _ = reference in
  Fmt.pr "%-28s [%s] vector locals %d; %s; vector %b, expansion %b@." name
    (String.concat ", "
    @@ List.map
         (fun (d : Ssa_vectorize.Decision.t) ->
           match d.Ssa_vectorize.Decision.outcome with
           | Ssa_vectorize.Decision.Vectorized -> "vectorized"
           | Ssa_vectorize.Decision.Kept_scalar r -> Ssa_vectorize.Reason.name r)
         report)
    (vector_locals vector.Ssa_program.entry)
    result
    (same reference (execute vector))
    (same reference (execute (Ssa_vec_expand.program vector)))

let%expect_test "consecutive cells, one a lane, vectorize" =
  (* written by one loop, read by the next *)
  case "write, then read"
    (program (fun bld l ->
         fill bld l ~trips:width;
         for_ bld ~lo:0 ~hi:width (fun bld w ->
             store_at bld w
               (B.f64_binary bld Expr.Value.Add (B.local_read bld l w)
                  (B.f64 bld 1.)))));
  (* each iteration reads its cell, then overwrites it: its own cell only *)
  case "read before write"
    (program (fun bld l ->
         fill bld l ~trips:width;
         for_ bld ~lo:0 ~hi:width (fun bld w ->
             let old = B.local_read bld l w in
             B.local_write bld l w
               (B.f64_binary bld Expr.Value.Add old (load_at bld w));
             store_at bld w old)));
  (* written and read back in the same iteration *)
  case "write, then read back"
    (program (fun bld l ->
         for_ bld ~lo:0 ~hi:width (fun bld w ->
             B.local_write bld l w (load_at bld w);
             store_at bld w
               (B.f64_binary bld Expr.Value.Mul (B.local_read bld l w)
                  (B.local_read bld l w)))));
  (* an offset base: cells [3, 3 + trips) of a larger object *)
  case "offset base"
    (program ~slots:(width + 3) (fun bld l ->
         for_ bld ~lo:0 ~hi:width (fun bld w ->
             B.local_write bld l (B.index_add bld w (idx bld 3)) (load_at bld w));
         for_ bld ~lo:3 ~hi:(width + 3) (fun bld w ->
             store_at bld
               (B.index_add bld w (idx bld (-3)))
               (B.local_read bld l w))));
  (* an invariant cell of an object the loop does not write stays one scalar
     read per vector iteration *)
  case "invariant read"
    (program (fun bld l ->
         fill bld l ~trips:width;
         for_ bld ~lo:0 ~hi:width (fun bld w ->
             store_at bld w
               (B.f64_binary bld Expr.Value.Mul (load_at bld w)
                  (B.local_read bld l (idx bld 3))))));
  (* a written object read at a cell no write reaches: a Region's scalar
     local beside its vector local, as the softmax max beside its exponentials *)
  let read_outside ~trips =
    program ~slots:(width + 1) (fun bld l ->
        B.local_write bld l (idx bld 0) (B.f64 bld 0.5);
        for_ bld ~lo:0 ~hi:trips (fun bld w ->
            B.local_write bld l
              (B.index_add bld w (idx bld 1))
              (B.f64_binary bld Expr.Value.Sub (load_at bld w)
                 (B.local_read bld l (idx bld 0))));
        for_ bld ~lo:0 ~hi:trips (fun bld w ->
            store_at bld w (B.local_read bld l (B.index_add bld w (idx bld 1)))))
  in
  case "written, read outside it" (read_outside ~trips:width);
  (* fewer trips than a whole number of vectors: a scalar remainder *)
  case "short tail"
    (program (fun bld l ->
         fill bld l ~trips:13;
         for_ bld ~lo:0 ~hi:13 (fun bld w ->
             store_at bld w (B.local_read bld l w))));
  (* inside an inner reduction, at the vector loop's own index *)
  case "inner reduction"
    (program (fun bld l ->
         fill bld l ~trips:width;
         for_ bld ~lo:0 ~hi:width (fun bld w ->
             let s =
               B.ordered_sum bld ~lo:(idx bld 0) ~hi:(idx bld 3)
                 ~seed:(B.f64 bld 0.) (fun bld _ ->
                   B.mark bld Ssa_mark.Reduction;
                   B.local_read bld l w)
             in
             store_at bld w s)));
  [%expect
    {|
    write, then read             [vectorized, vectorized] vector locals 2; ok; vector true, expansion true
    read before write            [vectorized, vectorized] vector locals 3; ok; vector true, expansion true
    write, then read back        [vectorized] vector locals 3; ok; vector true, expansion true
    offset base                  [vectorized, vectorized] vector locals 2; ok; vector true, expansion true
    invariant read               [vectorized, vectorized] vector locals 1; ok; vector true, expansion true
    written, read outside it     [vectorized, vectorized] vector locals 2; ok; vector true, expansion true
    short tail                   [vectorized, vectorized] vector locals 2; ok; vector true, expansion true
    inner reduction              [vectorized, vectorized] vector locals 2; ok; vector true, expansion true |}]

let%expect_test "each refusal of a scratch access names its condition" =
  (* the iteration reads the cell the previous one wrote *)
  case "carried through a cell"
    (program ~slots:(width + 1) (fun bld l ->
         B.local_write bld l (idx bld 0) (B.f64 bld 1.);
         for_ bld ~lo:0 ~hi:width (fun bld w ->
             B.local_write bld l
               (B.index_add bld w (idx bld 1))
               (B.f64_binary bld Expr.Value.Add (B.local_read bld l w)
                  (load_at bld w)))));
  (* a written object read at an invariant cell *)
  case "written, read elsewhere"
    (program (fun bld l ->
         fill bld l ~trips:width;
         for_ bld ~lo:0 ~hi:width (fun bld w ->
             B.local_write bld l w (B.local_read bld l (idx bld 0)))));
  (* every lane would write one cell *)
  case "one cell for every lane"
    (program (fun bld l ->
         for_ bld ~lo:0 ~hi:width (fun bld w ->
             B.local_write bld l (idx bld 0) (load_at bld w))));
  (* an inner loop moves the written cell onto the next lane's *)
  case "moved by an inner loop"
    (program ~slots:(width + 1) (fun bld l ->
         for_ bld ~lo:0 ~hi:width (fun bld w ->
             for_ bld ~lo:0 ~hi:2 (fun bld k ->
                 B.local_write bld l (B.index_add bld w k) (load_at bld w)))));
  (* a stride of two cells *)
  case "two cells a lane"
    (program ~slots:(2 * width) (fun bld l ->
         for_ bld ~lo:0 ~hi:width (fun bld w ->
             B.local_write bld l (B.index_scale bld 2L w) (load_at bld w))));
  (* the last iterations read past the object: the scalar read fails there,
     so the loop is not vectorized and fails the same way *)
  case "past the object"
    (program ~slots:8 (fun bld l ->
         fill bld l ~trips:8;
         for_ bld ~lo:0 ~hi:width (fun bld w ->
             store_at bld w (B.local_read bld l w))));
  (* the same over a named variable, whose read past the end is a failure row
     and whose range check the guards cannot drop *)
  let var = Expr.Builder.run Expr.Builder.fresh_local in
  case "past a named object"
    (program ~var ~slots:8 (fun bld l ->
         fill bld l ~trips:8;
         for_ bld ~lo:0 ~hi:width (fun bld w ->
             B.check_local bld ~var ~extent:8L w;
             store_at bld w (B.local_read bld l w))));
  (* the same check, proved by the ranges, is dropped and the loop vectorizes *)
  case "a check that cannot fail"
    (program ~var (fun bld l ->
         fill bld l ~trips:width;
         for_ bld ~lo:0 ~hi:width (fun bld w ->
             B.check_local bld ~var ~extent:(Int64.of_int width) w;
             store_at bld w (B.local_read bld l w))));
  (* an object allocated in the loop is a fresh object every iteration *)
  case "allocated in the loop"
    (Fx.build ~buffers:bufs (fun bld ->
         for_ bld ~lo:0 ~hi:width (fun bld w ->
             let l = B.local_alloc bld ~slots:1L in
             B.local_write bld l (idx bld 0) (load_at bld w);
             store_at bld w (B.local_read bld l (idx bld 0)))));
  [%expect
    {|
    carried through a cell       [local_carried] vector locals 0; ok; vector true, expansion true
    written, read elsewhere      [vectorized, local_carried] vector locals 1; ok; vector true, expansion true
    one cell for every lane      [store_through_broadcast] vector locals 0; ok; vector true, expansion true
    moved by an inner loop       [too_short, local_carried] vector locals 0; ok; vector true, expansion true
    two cells a lane             [non_affine_access] vector locals 0; ok; vector true, expansion true
    past the object              [vectorized, local_unproved] vector locals 1; defect: Ssa_interp: a local read outside its object; vector true, expansion true
    past a named object          [vectorized, no_vector_form:check_local] vector locals 1; local #0 is unbound here; vector true, expansion true
    a check that cannot fail     [vectorized, vectorized] vector locals 2; ok; vector true, expansion true
    allocated in the loop        [no_vector_form:local.alloc] vector locals 0; ok; vector true, expansion true |}]

(* A sum over cells a loop stored (a softmax denominator over its
   exponentials): e[w] = x[w]^2, then y = sum of e[w]. The sum's term reads
   consecutive cells, so the scheduler takes it: in order chunks under the
   strict policy, the same bits as the sequential binary32 sum, and
   reassociated under the relaxed one, the same bits as its own oracle. *)
let sum_of_cells n =
  let n64 = Int64.of_int n in
  Fx.build
    ~buffers:
      [
        Fx.buffer 0 ~h:1L ~w:n64 Ssa_format.F32 Ssa_buffer.Input;
        Fx.buffer 1 ~h:1L ~w:1L Ssa_format.F32 Ssa_buffer.Output;
      ]
    (fun bld ->
      let l = B.local_alloc bld ~slots:n64 in
      for_ bld ~lo:0 ~hi:n (fun bld w ->
          let x = load_at bld w in
          B.local_write bld l w (B.f64_binary bld Expr.Value.Mul x x));
      let zero = idx bld 0 in
      let s =
        B.ordered_sum bld ~lo:zero ~hi:(idx bld n) ~seed:(B.f64 bld 0.)
          (fun bld w -> B.local_read bld l w)
      in
      B.store_f64 bld (Fx.buf 1) ~encode:Ssa_op.Encode.F32_round
        (Fx.at bld ~h:zero ~w:zero)
        s)

(* x[0]^2 = 2^24, then ones: in order each 1 rounds away, so the sequential
   sum is 2^24 and any other order keeps some *)
let run_sum n p =
  let out = [| 0. |] in
  let cells = Array.init n (fun i -> if i = 0 then 4096. else 1.) in
  Fx.run p ~memory:(Fx.memory [ (0, Fx.floats cells); (1, Fx.floats out) ]);
  out.(0)

let%expect_test "a sum over stored cells is scheduled" =
  let sequential n =
    run_sum n
      (Ssa_plan.resolve ~alias ~numerics:Ssa_numerics.Fp32_ordered
         (sum_of_cells n))
        .Ssa_plan.program
  in
  List.iter
    (fun (n, numerics) ->
      let p =
        Ssa_plan.resolve ~alias ~target:Ssa_target.zve32f128 ~numerics
          (sum_of_cells n)
      in
      let got = run_sum n p.Ssa_plan.program in
      Fmt.pr
        "%d terms, %s: sums [%s]; vector locals %d; sum %.0f; sequential %b, \
         oracle %b@."
        n
        (Ssa_numerics.name numerics)
        (String.concat ", "
           (List.map
              (fun (d : Ssa_vector_sum.Decision.t) ->
                match d.Ssa_vector_sum.Decision.outcome with
                | Ssa_vector_sum.Decision.Scheduled { parts } ->
                    Fmt.str "scheduled in %d parts" (parts :> int)
                | Ssa_vector_sum.Decision.Kept_sequential r ->
                    Ssa_vector_sum.Reason.name r)
              p.Ssa_plan.sums))
        (vector_locals p.Ssa_plan.program.Ssa_program.entry)
        got
        (Int64.equal (Int64.bits_of_float got)
           (Int64.bits_of_float (sequential n)))
        (Int64.equal (Int64.bits_of_float got)
           (Int64.bits_of_float (run_sum n (Ssa_plan.oracle p)))))
    [
      (13, Ssa_numerics.Fp32_ordered);
      (64, Ssa_numerics.Fp32_ordered);
      (64, Ssa_numerics.Simd_fp32_relaxed);
    ];
  [%expect
    {|
    13 terms, fp32_ordered: sums []; vector locals 0; sum 16777216; sequential true, oracle true
    64 terms, fp32_ordered: sums [scheduled in 1 parts]; vector locals 2; sum 16777216; sequential true, oracle true
    64 terms, simd_fp32_relaxed: sums [scheduled in 2 parts]; vector locals 3; sum 16777278; sequential false, oracle true |}]
