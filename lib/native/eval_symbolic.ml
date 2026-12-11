(* See eval_symbolic.mli. The env maps each edge id to its [Tensor_sig.t] (the
   [S.input] in symbolic mode); since the builder already created a signature for
   every edge, the env starts as [graph.tensors] and a node's operands resolve to
   their producers' signatures directly. A missing optional operand is filled with
   a fresh constant signature, recorded in [consts] for grounding. *)

open Graph_ir

let f32 = Payload.Fmt Payload.F32

type mixed_dtype = {
  mixed_op : string;
  a_fmt : Payload.packed_fmt;
  b_fmt : Payload.packed_fmt;
}

let pp_mixed_dtype fmt
    { mixed_op; a_fmt = Payload.Fmt a_fmt; b_fmt = Payload.Fmt b_fmt } =
  Format.fprintf fmt "%s: unsupported mixed dtype, a=%s b=%s" mixed_op
    (Payload.fmt_name a_fmt) (Payload.fmt_name b_fmt)

let pp_bool_arithmetic fmt
    { mixed_op; a_fmt = Payload.Fmt a_fmt; b_fmt = Payload.Fmt b_fmt } =
  Format.fprintf fmt
    "%s: arithmetic on a Bool operand is not supported, a=%s b=%s" mixed_op
    (Payload.fmt_name a_fmt) (Payload.fmt_name b_fmt)

type scalar_op = { scalar_op : string; fmt : Payload.packed_fmt }

let pp_bool_scalar_arithmetic fmt { scalar_op; fmt = Payload.Fmt f } =
  Format.fprintf fmt "%s: arithmetic on a Bool operand is not supported, x=%s"
    scalar_op (Payload.fmt_name f)

let is_i64 = function Payload.Fmt Payload.I64 -> true | _ -> false

(* The ops whose second output is an argmax-style index. *)
let is_index_output (op : Graph_ir.op) output =
  Output_ordinal.equal output Output_ordinal.one
  &&
  match op with
  | Adaptive_max_pool2d_with_indices _ | Max_dim _ | Max_pool2d_with_indices _
    ->
      true
  | _ -> false

let is_bool = function Payload.Fmt Payload.Bool -> true | _ -> false

(* [Eval_direct]'s mixed-dtype fix (a mismatched I64/F32 pair fails at checked
   admission rather than silently computing through the default float
   path -- see its own comment) only reaches Direct-mode graphs: Symbolic's
   [process_node] dispatches every op through [E.pixel] uniformly, with no
   format check at all, so the identical mixed pair here still silently
   builds an [S.load]-based pixel that promotes the I64 operand via
   [Payload.get_float] in DOUBLE precision before a single F32 rounding --
   the exact defect class Direct's own fix closed. This closes the same gap
   for Symbolic; it does not add I64,I64 dispatch here (Symbolic still has no
   [Compute_i64] wiring for these ops), so a matching I64,I64 pair is unaffected
   and unchanged. *)
let check_mixed_dtype (gr : graph) op =
  let fmt_of r = (Tensor_id.Map.find r gr.Graph.tensors).Tensor_sig.fmt in
  let check_pair mixed_op a b =
    let a_fmt = fmt_of a and b_fmt = fmt_of b in
    (* Arithmetic on Bool stays rejected, checked FIRST so a Bool paired with
       I64 reports the Bool reason, not
       the unrelated I64-mixing one below -- matching [Eval_direct]'s own
       precedence for the identical check on the Direct route. *)
    if is_bool a_fmt || is_bool b_fmt then
      Err.or_raise ~pp_error:pp_bool_arithmetic
        (Err.fail ~pos:__POS__ { mixed_op; a_fmt; b_fmt })
    else if Bool.equal (is_i64 a_fmt) (is_i64 b_fmt) then ()
    else
      Err.or_raise ~pp_error:pp_mixed_dtype
        (Err.fail ~pos:__POS__ { mixed_op; a_fmt; b_fmt })
  in
  let check_scalar_op scalar_op x =
    let fmt = fmt_of x in
    if is_bool fmt then
      Err.or_raise ~pp_error:pp_bool_scalar_arithmetic
        (Err.fail ~pos:__POS__ { scalar_op; fmt })
  in
  match op with
  | Add { Pointwise.Bin.a; b } -> check_pair "add" a b
  | Sub { Pointwise.Bin.a; b } -> check_pair "sub" a b
  | Mul { Pointwise.Bin.a; b } -> check_pair "mul" a b
  | Mul_scalar { Pointwise.Scalar_bin.x; _ } -> check_scalar_op "mul_scalar" x
  (* The Symbolic twin of [Eval_direct]'s own extension of this same check
     to the rest of the `*_scalar` family (see that file's own comment) --
     Symbolic's [process_node] dispatches every one of these six through
     [E.pixel] uniformly, with no format check of its own before this. *)
  | Add_scalar { Pointwise.Scalar_bin.x; _ } -> check_scalar_op "add_scalar" x
  | Div_scalar { Pointwise.Scalar_bin.x; _ } -> check_scalar_op "div_scalar" x
  | Floor_div_scalar { Pointwise.Scalar_bin.x; _ } ->
      check_scalar_op "floor_div_scalar" x
  | Pow { Pointwise.Scalar_bin.x; _ } -> check_scalar_op "pow" x
  | Rpow_scalar { Pointwise.Scalar_bin.x; _ } -> check_scalar_op "rpow_scalar" x
  | Rsub_scalar { Pointwise.Rsub_scalar.x; _ } ->
      check_scalar_op "rsub_scalar" x
  | Addcmul { Pointwise.Addcmul.self; tensor1; tensor2; _ } ->
      check_scalar_op "addcmul" self;
      check_scalar_op "addcmul" tensor1;
      check_scalar_op "addcmul" tensor2
  | Diff _ ->
      let (_ : Vec6.shape list) =
        Err.or_raise ~pp_error:Graph_shape.pp_error
          (Graph_shape.output_shape op ~sig_of:(fun r ->
               Err.return (Tensor_id.Map.find r gr.Graph.tensors)))
      in
      ()
  | _ -> ()

(* An exact int64 pixel for an I64-formatted [Factory.Arange] node:
   [start + i*step], mirroring [Factory.Arange.Compute(S).pixel]'s own float
   formula shape but built directly from [Expr.Value]'s typed int64
   constructors ([i64_const]/[i64_add]/[i64_mul]/[i64_of_index]) rather than
   through [Eval_op.Make (Symbolic)]/[Semantics.SEMANTICS] -- [Eval_op.Make]
   is parametrized over [SEMANTICS] alone, not [TYPED_SEMANTICS], so it
   cannot reach these. No
   [Expr.Builder] needed either: per [Expr.Value]'s own doc, "I64_const/
   I64_binary need no environment and cannot fail." Safe against overflow
   with NO checked-arithmetic node of its own: [Factory.Arange.length_exact]
   already proves [start + i*step < stop <= max_int] for every [i] below the
   count it admits, so a plain modular
   [i64_add]/[i64_mul] here computes the identical value
   [Factory.Arange.value_i64_exact]'s CHECKED version would, for every index
   this pixel is ever evaluated at. *)
let i64_arange_pixel
    ({ Factory.Arange.Exact.start; step; _ } : Factory.Arange.Exact.t) =
  Expr.Value.i64_add
    (Expr.Value.i64_const start)
    (Expr.Value.i64_mul
       (Expr.Value.i64_const step)
       (Expr.Value.i64_of_index (Symbolic.of_index Symbolic.out_vec.Vec6.c)))

let first_free_tid (g : graph) =
  Tensor_id.Map.fold
    (fun k _ acc -> Tensor_id.Next.after k acc)
    g.Graph.tensors Tensor_id.Next.first

let stage_sources (g : graph) =
  ( List.map
      (fun id -> (id, Tensor_id.Map.find id g.Graph.tensors))
      g.Graph.inputs,
    g.Graph.input_kinds )

(* Shared by [run] (folded over the whole graph) and [node_program] (applied to
   one node): [limits], [fill] and [pixel] are threaded in rather than closed
   over, so a single-node caller can supply its own per-node [fill]/id
   counter without dragging in a whole-graph [consts] ref. [pixel] is
   [Eval_op.Make (Symbolic).pixel]; passed as a plain function since
   [Eval_op.Make]'s instantiation is otherwise fixed by the [SEMANTICS]
   argument alone and this is its only use here. *)
let process_node ~limits ~fill ~pixel (gr : graph) (env, stages, stages_i64)
    (node : node) =
  let op = node.Node.op in
  check_mixed_dtype gr op;
  let operand r = Tensor_id.Map.find r env in
  let shape_of r = (Tensor_id.Map.find r env).Tensor_sig.shape in
  let outs = Output_ordinal.indexed node.Node.outputs in
  match (op, outs) with
  (* An exact-Arange node with a real ATen-sourced int64 bound produces a
       [Stage_i64.t] instead of an ordinary float [Stage.t] -- the Symbolic
       twin of [eval_direct.ml]'s own [Some e -> value_i64_exact ...] branch.
       [exact = None] (a legacy float-scalar Arange, even when [fmt = I64])
       falls through to the unchanged generic float pixel below, exactly as
       before: there is no exact int64 view to build one from. *)
  | Arange { Factory.Arange.params = { fmt; exact = Some e; _ } }, [ (_, oid) ]
    when is_i64 fmt ->
      let out_sig = Tensor_id.Map.find oid gr.Graph.tensors in
      let st =
        {
          Stage_program.Stage_i64.id = oid;
          sg = out_sig;
          pixel = i64_arange_pixel e;
        }
      in
      (Tensor_id.Map.add oid out_sig env, stages, st :: stages_i64)
  (* The Symbolic twin of [Eval_direct]'s own dtype-preserving [Reshape]
       arm: the default arm below reaches [Reshape.Reshape.Compute(Symbolic)
       .pixel], whose final [Symbolic.load] builds an ordinary float [Load]
       expression, round-tripping every format through [Payload.get_float] at
       grounding time -- lossy above 2^53 for an I64 source. Branch on the
       OPERAND's declared signature format (paired with [Graph_builder.
       reshape]'s own I64-only fmt threading), routing an I64 source through
       [Compute_i64 (Symbolic) (Symbolic)] instead, which builds an
       [I64_load] expression via [Symbolic.i64_load] -- no [x_t]/materialized
       tensor needed at construction time, unlike Direct, since a symbolic
       pixel is a deferred expression, not an immediate value. An int64-to-int64
       consumer needs nothing more: [Kernel.Value_i64.t]'s existing
       forward-reference
       machinery ([check_values_i64_order]/[materialize_values_i64], already
       built for exactly this) resolves the resulting [I64_load] of an
       earlier [values_i64] entry (e.g. an upstream exact Arange) without any
       further change. *)
  | Reshape { Reshape.Reshape.params; x }, [ (_, oid) ]
    when is_i64 (operand x).Tensor_sig.fmt ->
      let out_sig = Tensor_id.Map.find oid gr.Graph.tensors in
      let x_sig = operand x in
      let module C = Reshape.Reshape.Compute_i64 (Symbolic) (Symbolic) in
      let pixel =
        Expr.Builder.run
          (C.pixel params ~x_shape:x_sig.Tensor_sig.shape ~x:x_sig
             Symbolic.out_vec)
      in
      let st = { Stage_program.Stage_i64.id = oid; sg = out_sig; pixel } in
      (Tensor_id.Map.add oid out_sig env, stages, st :: stages_i64)
  (* The Symbolic twin of [Eval_direct]'s own dtype-preserving [Permute]
       arm, the same shape as the [Reshape] arm just above (same rationale,
       same [Compute_i64 (Symbolic) (Symbolic)] instantiation, same "no [x_t]
       needed" reason -- see that arm's own comment). *)
  | Permute { Permute.Permute.perm; x }, [ (_, oid) ]
    when is_i64 (operand x).Tensor_sig.fmt ->
      let out_sig = Tensor_id.Map.find oid gr.Graph.tensors in
      let x_sig = operand x in
      let module C = Permute.Permute.Compute_i64 (Symbolic) (Symbolic) in
      let pixel = Expr.Builder.run (C.pixel perm ~x:x_sig Symbolic.out_vec) in
      let st = { Stage_program.Stage_i64.id = oid; sg = out_sig; pixel } in
      (Tensor_id.Map.add oid out_sig env, stages, st :: stages_i64)
  (* The Symbolic twin of [Eval_direct]'s exact int64 [Add_scalar]: taken when
       the output edge is I64, which the builder sets only for an I64 operand
       and an integral scalar. *)
  | Add_scalar { Pointwise.Scalar_bin.x; scalar }, [ (_, oid) ]
    when is_i64 (Tensor_id.Map.find oid gr.Graph.tensors).Tensor_sig.fmt ->
      let out_sig = Tensor_id.Map.find oid gr.Graph.tensors in
      let x_sig = operand x in
      let module C = Pointwise.Add_scalar.Compute_i64 (Symbolic) (Symbolic) in
      let pixel = Expr.Builder.run (C.pixel ~scalar x_sig Symbolic.out_vec) in
      let st = { Stage_program.Stage_i64.id = oid; sg = out_sig; pixel } in
      (Tensor_id.Map.add oid out_sig env, stages, st :: stages_i64)
  (* The Symbolic twin of the exact int64 [Mul_scalar], taken when the output
       edge is I64 (an I64 operand and an integral scalar). *)
  | Mul_scalar { Pointwise.Scalar_bin.x; scalar }, [ (_, oid) ]
    when is_i64 (Tensor_id.Map.find oid gr.Graph.tensors).Tensor_sig.fmt ->
      let out_sig = Tensor_id.Map.find oid gr.Graph.tensors in
      let x_sig = operand x in
      let module C =
        Pointwise.Mul_scalar.Compute_i64_exact (Symbolic) (Symbolic)
      in
      let pixel = Expr.Builder.run (C.pixel ~scalar x_sig Symbolic.out_vec) in
      let st = { Stage_program.Stage_i64.id = oid; sg = out_sig; pixel } in
      (Tensor_id.Map.add oid out_sig env, stages, st :: stages_i64)
  (* The Symbolic twins of the exact int64 data-movement arms in [Eval_direct]. *)
  | Clone { Pointwise.Clone.x }, [ (_, oid) ]
    when is_i64 (operand x).Tensor_sig.fmt ->
      let out_sig = Tensor_id.Map.find oid gr.Graph.tensors in
      let x_sig = operand x in
      let module C = Pointwise.Clone.Compute_i64 (Symbolic) (Symbolic) in
      let pixel = Expr.Builder.run (C.pixel x_sig Symbolic.out_vec) in
      let st = { Stage_program.Stage_i64.id = oid; sg = out_sig; pixel } in
      (Tensor_id.Map.add oid out_sig env, stages, st :: stages_i64)
  | Expand { Pointwise.Expand.params = _; x }, [ (_, oid) ]
    when is_i64 (operand x).Tensor_sig.fmt ->
      let out_sig = Tensor_id.Map.find oid gr.Graph.tensors in
      let x_sig = operand x in
      let module C = Pointwise.Expand.Compute_i64 (Symbolic) (Symbolic) in
      let pixel =
        Expr.Builder.run
          (C.pixel ~x_shape:x_sig.Tensor_sig.shape x_sig Symbolic.out_vec)
      in
      let st = { Stage_program.Stage_i64.id = oid; sg = out_sig; pixel } in
      (Tensor_id.Map.add oid out_sig env, stages, st :: stages_i64)
  | Repeat { Repeat.Repeat.params = _; x }, [ (_, oid) ]
    when is_i64 (operand x).Tensor_sig.fmt ->
      let out_sig = Tensor_id.Map.find oid gr.Graph.tensors in
      let x_sig = operand x in
      let module C = Repeat.Repeat.Compute_i64 (Symbolic) (Symbolic) in
      let pixel =
        Expr.Builder.run
          (C.pixel ~x_shape:x_sig.Tensor_sig.shape x_sig Symbolic.out_vec)
      in
      let st = { Stage_program.Stage_i64.id = oid; sg = out_sig; pixel } in
      (Tensor_id.Map.add oid out_sig env, stages, st :: stages_i64)
  | RepeatInterleave { Repeat.RepeatInterleave.params; x }, [ (_, oid) ]
    when is_i64 (operand x).Tensor_sig.fmt ->
      let out_sig = Tensor_id.Map.find oid gr.Graph.tensors in
      let x_sig = operand x in
      let module C = Repeat.RepeatInterleave.Compute_i64 (Symbolic) (Symbolic)
      in
      let pixel = Expr.Builder.run (C.pixel params x_sig Symbolic.out_vec) in
      let st = { Stage_program.Stage_i64.id = oid; sg = out_sig; pixel } in
      (Tensor_id.Map.add oid out_sig env, stages, st :: stages_i64)
  (* The Symbolic twin of [Eval_direct]'s dtype-preserving [Slice]: same
       [Compute_i64 (Symbolic) (Symbolic)] shape as [Permute] above. *)
  | Slice { Split.Slice.params; x }, [ (_, oid) ]
    when is_i64 (operand x).Tensor_sig.fmt ->
      let out_sig = Tensor_id.Map.find oid gr.Graph.tensors in
      let x_sig = operand x in
      let module C = Split.Slice.Compute_i64 (Symbolic) (Symbolic) in
      let pixel = Expr.Builder.run (C.pixel params ~x:x_sig Symbolic.out_vec) in
      let st = { Stage_program.Stage_i64.id = oid; sg = out_sig; pixel } in
      (Tensor_id.Map.add oid out_sig env, stages, st :: stages_i64)
  (* The Symbolic twin of [Eval_direct]'s own dtype-preserving tensor-tensor
       [Add]/[Sub]/[Mul] arms: [check_mixed_dtype] above already raises on a
       mismatched I64/F32 pair for these three ops, so by the time a node
       reaches this match, [is_i64] on ONE operand already implies the other
       agrees -- checking just [a]'s format (not both, unlike Direct's own
       arm, which has no preceding [check_mixed_dtype] of its own) is
       therefore sufficient, not merely convenient. Same [Compute_i64
       (Symbolic) (Symbolic)] shape as Reshape/Permute above: already
       carrier-generic, no change to [pointwise_binary.ml]. *)
  (* The Symbolic twin of [Eval_direct]'s dtype-preserving [Abs]: an int64
     operand builds the exact int64 pixel (an [I64_load], a signed comparison
     and a [Select] over int64), staged as an int64 stage like [Add] below. *)
  | Abs { Pointwise.Abs.x }, [ (_, oid) ] when is_i64 (operand x).Tensor_sig.fmt
    ->
      let out_sig = Tensor_id.Map.find oid gr.Graph.tensors in
      let x_sig = operand x in
      let module C = Pointwise.Abs.Compute_i64 (Symbolic) (Symbolic) in
      let pixel = Expr.Builder.run (C.pixel x_sig Symbolic.out_vec) in
      let st = { Stage_program.Stage_i64.id = oid; sg = out_sig; pixel } in
      (Tensor_id.Map.add oid out_sig env, stages, st :: stages_i64)
  | Add { Pointwise.Bin.a; b }, [ (_, oid) ]
    when is_i64 (operand a).Tensor_sig.fmt ->
      let out_sig = Tensor_id.Map.find oid gr.Graph.tensors in
      let a_sig = operand a and b_sig = operand b in
      let module C = Pointwise.Add.Compute_i64 (Symbolic) (Symbolic) in
      let pixel =
        Expr.Builder.run
          (C.pixel ~a_shape:a_sig.Tensor_sig.shape
             ~b_shape:b_sig.Tensor_sig.shape a_sig b_sig Symbolic.out_vec)
      in
      let st = { Stage_program.Stage_i64.id = oid; sg = out_sig; pixel } in
      (Tensor_id.Map.add oid out_sig env, stages, st :: stages_i64)
  | Diff { Diff.Diff.params; x; prepend; append }, [ (_, oid) ]
    when is_i64 (operand x).Tensor_sig.fmt ->
      let out_sig = Tensor_id.Map.find oid gr.Graph.tensors in
      let module C = Diff.Diff.Compute_i64 (Symbolic) (Symbolic) in
      let source r =
        let sg = operand r in
        (sg.Tensor_sig.shape, sg)
      in
      let pixel =
        Expr.Builder.run
          (C.pixel params ~x:(source x)
             ~prepend:(Option.map source prepend)
             ~append:(Option.map source append) Symbolic.out_vec)
      in
      let st = { Stage_program.Stage_i64.id = oid; sg = out_sig; pixel } in
      (Tensor_id.Map.add oid out_sig env, stages, st :: stages_i64)
  | Sub { Pointwise.Bin.a; b }, [ (_, oid) ]
    when is_i64 (operand a).Tensor_sig.fmt ->
      let out_sig = Tensor_id.Map.find oid gr.Graph.tensors in
      let a_sig = operand a and b_sig = operand b in
      let module C = Pointwise.Sub.Compute_i64 (Symbolic) (Symbolic) in
      let pixel =
        Expr.Builder.run
          (C.pixel ~a_shape:a_sig.Tensor_sig.shape
             ~b_shape:b_sig.Tensor_sig.shape a_sig b_sig Symbolic.out_vec)
      in
      let st = { Stage_program.Stage_i64.id = oid; sg = out_sig; pixel } in
      (Tensor_id.Map.add oid out_sig env, stages, st :: stages_i64)
  | Mul { Pointwise.Bin.a; b }, [ (_, oid) ]
    when is_i64 (operand a).Tensor_sig.fmt ->
      let out_sig = Tensor_id.Map.find oid gr.Graph.tensors in
      let a_sig = operand a and b_sig = operand b in
      let module C = Pointwise.Mul.Compute_i64 (Symbolic) (Symbolic) in
      let pixel =
        Expr.Builder.run
          (C.pixel ~a_shape:a_sig.Tensor_sig.shape
             ~b_shape:b_sig.Tensor_sig.shape a_sig b_sig Symbolic.out_vec)
      in
      let st = { Stage_program.Stage_i64.id = oid; sg = out_sig; pixel } in
      (Tensor_id.Map.add oid out_sig env, stages, st :: stages_i64)
  (* The Symbolic twin of [Eval_direct]'s own explicit int64-input
       promotion for [Mul_scalar]: unlike Reshape/Permute/Add/Sub/Mul, the
       OUTPUT here stays the ordinary float carrier (ATen promotes an
       integer tensor times a float scalar to a float result) -- so this
       produces an ordinary [Stage.t], pushed onto [stages], not a
       [Stage_i64.t]. Only the READ changes: [Pointwise.Mul_scalar.
       Compute_i64 (Symbolic) (Symbolic)] uses [Symbolic.i64_load]/
       [Symbolic.i64_to_float] (an explicit checked cast) rather than the
       default arm's [Symbolic.load], which round-trips through
       [Payload.get_float] and would perform the identical promotion only
       incidentally. [Symbolic.i64_to_float : int64 repr -> Symbolic.t]
       already matches [Compute_i64]'s own [T.i64_to_float] requirement, so
       no change to [pointwise_binary.ml] was needed here either. *)
  | Mul_scalar { Pointwise.Scalar_bin.x; scalar }, [ (_, oid) ]
    when is_i64 (operand x).Tensor_sig.fmt ->
      let out_sig = Tensor_id.Map.find oid gr.Graph.tensors in
      let x_sig = operand x in
      let module C = Pointwise.Mul_scalar.Compute_i64 (Symbolic) (Symbolic) in
      let pixel = Expr.Builder.run (C.pixel ~scalar x_sig Symbolic.out_vec) in
      let st =
        {
          Stage_program.Stage.id = oid;
          sg = out_sig;
          computation = Region_group.Ref.Solo (Region_program.pixel pixel);
        }
      in
      (Tensor_id.Map.add oid out_sig env, st :: stages, stages_i64)
  (* The Symbolic twin of [Eval_direct]'s own dtype-preserving [To_copy]
       [Float] arm: [Compute(Symbolic).pixel]'s [Float] arm already returns
       [S.load x out] unchanged, so this is architecture-only, same rationale
       as [Mul_scalar] above -- an explicit [Symbolic.i64_load]/
       [Symbolic.i64_to_float] promotion instead of the default arm's
       generic float [S.load]. Output stays the ordinary float carrier (a
       [Stage.t], not [Stage_i64.t]), matching [Mul_scalar]'s own shape.
       [Long]/[Bool] targets are untouched, matching [Eval_direct]'s own
       scope for this arm ([Compute_i64] only has a [Float] case). *)
  | ( To_copy { Pointwise.To_copy.target = Pointwise.To_copy.Float; x },
      [ (_, oid) ] )
    when is_i64 (operand x).Tensor_sig.fmt ->
      let out_sig = Tensor_id.Map.find oid gr.Graph.tensors in
      let x_sig = operand x in
      let module C = Pointwise.To_copy.Compute_i64 (Symbolic) (Symbolic) in
      let pixel = Expr.Builder.run (C.pixel x_sig Symbolic.out_vec) in
      let st =
        {
          Stage_program.Stage.id = oid;
          sg = out_sig;
          computation = Region_group.Ref.Solo (Region_program.pixel pixel);
        }
      in
      (Tensor_id.Map.add oid out_sig env, st :: stages, stages_i64)
  (* [To_copy]'s [Long] target on an F32 or Bool operand: the checked
       Float-to-I64 cast ([Symbolic.float_to_i64], whose bounds check runs at
       evaluation time) as an exact int64 stage, mirroring [Eval_direct]'s
       [Compute_to_long] arm. A Bool operand reads as exact 0./1., so the same
       cast is exact for it. This is the int64-reads-float direction that
       [Kernel.create] now admits, so the stage may read a computed float
       stage (mvitv2's [add.Tensor -> _to_copy(Long)]). Other operand formats
       keep the default arm, unchanged. *)
  | ( To_copy { Pointwise.To_copy.target = Pointwise.To_copy.Long; x },
      [ (_, oid) ] )
    when match (operand x).Tensor_sig.fmt with
         | Payload.Fmt Payload.F32 | Payload.Fmt Payload.Bool -> true
         | _ -> false ->
      let out_sig = Tensor_id.Map.find oid gr.Graph.tensors in
      let x_sig = operand x in
      let module C = Pointwise.To_copy.Compute_to_long (Symbolic) (Symbolic) in
      let pixel = Expr.Builder.run (C.pixel x_sig Symbolic.out_vec) in
      let st = { Stage_program.Stage_i64.id = oid; sg = out_sig; pixel } in
      (Tensor_id.Map.add oid out_sig env, stages, st :: stages_i64)
  (* The Symbolic twin of [Eval_direct]'s own dtype-preserving [Unbind]
       bypass (T7.1): the default arm below reaches [Split.Unbind.Compute
       (Symbolic).pixel], whose [S.load] round-trips every format through
       [Payload.get_float], lossy above 2^53 for an I64 source. Branch on
       [x]'s declared format, routing every output through [Compute_i64
       (Symbolic) (Symbolic)] instead -- a plain fold over [outs] (this op
       is multi-output, unlike Reshape/Permute/Add/Sub/Mul above), building
       a [Stage_i64.t] per output rather than a [Stage.t]. *)
  | Unbind { Split.Unbind.params; x }, _ when is_i64 (operand x).Tensor_sig.fmt
    ->
      let x_sig = operand x in
      let module C = Split.Unbind.Compute_i64 (Symbolic) (Symbolic) in
      let env, stages_i64 =
        List.fold_left
          (fun (env, stages_i64) (output, oid) ->
            let out_sig = Tensor_id.Map.find oid gr.Graph.tensors in
            let pixel =
              Expr.Builder.run
                (C.pixel params ~output ~x:x_sig Symbolic.out_vec)
            in
            let st =
              { Stage_program.Stage_i64.id = oid; sg = out_sig; pixel }
            in
            (Tensor_id.Map.add oid out_sig env, st :: stages_i64))
          (env, stages_i64) outs
      in
      (env, stages, stages_i64)
  (* The Symbolic twin of [Eval_direct]'s own dtype-preserving
       [Split_with_sizes] bypass (T7.1), same shape as [Unbind] just above
       (same rationale, same per-output fold, same [Compute_i64 (Symbolic)
       (Symbolic)] instantiation). *)
  | Split_with_sizes { Split.Split_with_sizes.params; x }, _
    when is_i64 (operand x).Tensor_sig.fmt ->
      let x_sig = operand x in
      let module C = Split.Split_with_sizes.Compute_i64 (Symbolic) (Symbolic) in
      let env, stages_i64 =
        List.fold_left
          (fun (env, stages_i64) (output, oid) ->
            let out_sig = Tensor_id.Map.find oid gr.Graph.tensors in
            let offset =
              Split.Split_with_sizes.offset_of ~output
                params.Split.Split_with_sizes.sizes
            in
            let pixel =
              Expr.Builder.run
                (C.pixel ~offset params ~x:x_sig Symbolic.out_vec)
            in
            let st =
              { Stage_program.Stage_i64.id = oid; sg = out_sig; pixel }
            in
            (Tensor_id.Map.add oid out_sig env, st :: stages_i64))
          (env, stages_i64) outs
      in
      (env, stages, stages_i64)
  (* A multi-output Region-authored node (project step 19: today only
       Lstm) builds ONE shared group and hands every sibling stage a
       [Grouped] reference into it, rather than each independently building
       its own projected program -- see [Region_computation.group]. Every
       other case (single-output, or not Region-authored at all) keeps the
       existing one-stage-per-output-edge path unchanged, just wrapping its
       [Region_program.t] as [Solo]. *)
  | _, _ when List.length outs > 1 && Region_computation.is_region_authored op
    ->
      let group =
        match
          Region_computation.group ~limits ~op ~operand:(fun id ->
              Tensor_id.Map.find_opt id env)
        with
        | Ok group -> group
        | Error error ->
            Err.raise_error ~pp_error:Region_computation.pp_error error
      in
      let env, stages =
        List.fold_left
          (fun (env, stages) (output, oid) ->
            let out_sig = Tensor_id.Map.find oid gr.Graph.tensors in
            let st =
              {
                Stage_program.Stage.id = oid;
                sg = out_sig;
                computation =
                  Region_group.Ref.Grouped
                    (group, Region_computation.emitter_of_output output);
              }
            in
            (Tensor_id.Map.add oid out_sig env, st :: stages))
          (env, stages) outs
      in
      (env, stages, stages_i64)
  | _, _ ->
      let env, stages, stages_i64 =
        List.fold_left
          (fun (env, stages, stages_i64) (output, oid) ->
            let out_sig = Tensor_id.Map.find oid gr.Graph.tensors in
            let float_pixel () =
              Expr.Builder.run
                (pixel op ~output ~operand ~shape_of ~fill Symbolic.out_vec)
            in
            if is_index_output op output && is_i64 out_sig.Tensor_sig.fmt then
              (* A pooled/reduced INDEX output is declared I64 (ATen returns
                   int64 indices). The float pixel is the flat index, a small
                   non-negative integer carried exactly in the working float,
                   so the checked cast is exact; the stage reads the same
                   float operand the value output does. *)
              let pixel = Expr.Value.float_to_i64 (float_pixel ()) in
              let st =
                { Stage_program.Stage_i64.id = oid; sg = out_sig; pixel }
              in
              (Tensor_id.Map.add oid out_sig env, stages, st :: stages_i64)
            else
              let regional =
                if Region_computation.is_region_authored op then
                  Some
                    (Region_computation.program ~limits ~op ~output
                       ~output_shape:out_sig.shape
                       ~operand:(fun id -> Tensor_id.Map.find_opt id env)
                       ~fill:(fun _role value shape -> fill value shape))
                else None
              in
              let computation =
                match regional with
                | Some (Ok program) -> Region_group.Ref.Solo program
                | Some (Error error) ->
                    Err.raise_error ~pp_error:Region_computation.pp_error error
                | None ->
                    Region_group.Ref.Solo
                      (Region_program.pixel (float_pixel ()))
              in
              let st =
                { Stage_program.Stage.id = oid; sg = out_sig; computation }
              in
              (Tensor_id.Map.add oid out_sig env, st :: stages, stages_i64))
          (env, stages, stages_i64) outs
      in
      (env, stages, stages_i64)

(* The [fill]/[consts] pair [run] and [node_program] each build: ids are
   minted from [first_free_tid g] in both, since ids only need to be disjoint
   WITHIN one [Stage_program.t], not across the whole graph -- a per-node
   counter starting at the same base as the whole-graph one is therefore
   fine, never colliding with that program's own stage/input ids. *)
let fresh_fill (g : graph) =
  let consts = ref [] in
  let next_const = ref (first_free_tid g) in
  let fill v shape =
    let id, next = Tensor_id.Next.alloc !next_const in
    next_const := next;
    let sg = Tensor_sig.create ~id ~name:"" ~shape ~fmt:f32 () in
    consts := (sg, v) :: !consts;
    sg
  in
  (fill, consts)

let run ?(limits = Kernel.Limits.default) (g : graph) : Stage_program.t =
  (* [Symbolic] is stateless, so there is no instance to create. Each stage body
     is a construction computation, run below from [Expr.Builder.initial]: stage
     expressions therefore REUSE reducer ordinals, which is correct because a
     reducer identity means nothing outside the expression that binds it. A
     consumer that composes two stages must freshen the inserted one. *)
  let module E = Eval_op.Make (Symbolic) in
  let fill, consts = fresh_fill g in
  let _env, rev_stages, rev_stages_i64 =
    List.fold_left
      (fun acc node ->
        process_node ~limits ~fill ~pixel:(E.pixel ?activation:None) g acc node)
      (g.Graph.tensors, [], []) g.Graph.nodes
  in
  let inputs, input_kinds = stage_sources g in
  {
    Stage_program.inputs;
    input_kinds;
    consts = List.rev !consts;
    stages = List.rev rev_stages;
    stages_i64 = List.rev rev_stages_i64;
    outputs = g.Graph.outputs;
  }

(* The per-node twin of [run] (design §4.1): the same [process_node], applied
   to one node instead of folded over the graph. [inputs] is the node's own
   operand signatures ([Graph_ir.operands], not [g.Graph.inputs] -- an
   upstream node's output is a boundary "Load" here even though [run]'s own
   whole-graph program would resolve it from an earlier stage, because a
   one-node [Kernel_adapt.of_stage_program] has no earlier stage to resolve
   it from; the caller (the [Node_executor] seam) binds every operand
   directly). [input_kinds] narrows the graph's own sparse classification to
   just those operand ids, so a node reading a weight/activation input still
   carries that classification into the one-node program. [outputs] is the
   node's full output list -- [Loop_node_program.lower] (design §4.3) is what
   later narrows to one [Output_ordinal.t] via [~outputs:[oid]]. *)
let node_program ?(limits = Kernel.Limits.default) ?activation (g : graph)
    (node : node) : Stage_program.t =
  let module E = Eval_op.Make (Symbolic) in
  let fill, consts = fresh_fill g in
  let _env, rev_stages, rev_stages_i64 =
    process_node ~limits ~fill ~pixel:(E.pixel ?activation) g
      (g.Graph.tensors, [], []) node
  in
  (* An operand read twice ([Mul x x]) is one input: the program's boundary
     names each tensor once. *)
  let operand_ids =
    List.fold_left
      (fun acc id -> if List.mem id acc then acc else acc @ [ id ])
      [] (operands node.Node.op)
  in
  let inputs =
    List.map (fun id -> (id, Tensor_id.Map.find id g.Graph.tensors)) operand_ids
  in
  let input_kinds =
    List.fold_left
      (fun acc id ->
        match Tensor_id.Map.find_opt id g.Graph.input_kinds with
        | Some k -> Tensor_id.Map.add id k acc
        | None -> acc)
      Tensor_id.Map.empty operand_ids
  in
  {
    Stage_program.inputs;
    input_kinds;
    consts = List.rev !consts;
    stages = List.rev rev_stages;
    stages_i64 = List.rev rev_stages_i64;
    outputs = node.Node.outputs;
  }

(* [node_program] over a fused segment: [process_node] folded over its nodes in
   order, so a member's output is an earlier stage of the root's, not a
   boundary input. [inputs] is every operand no member produces, each once in
   order of first use; [outputs] is the last node's (the root's). *)
let segment_program ?(limits = Kernel.Limits.default) ?activation (g : graph)
    (nodes : node list) : Stage_program.t =
  let module E = Eval_op.Make (Symbolic) in
  let fill, consts = fresh_fill g in
  let _env, rev_stages, rev_stages_i64 =
    List.fold_left
      (process_node ~limits ~fill ~pixel:(E.pixel ?activation) g)
      (g.Graph.tensors, [], []) nodes
  in
  let produced = List.concat_map (fun (n : node) -> n.Node.outputs) nodes in
  let operand_ids =
    List.fold_left
      (fun acc id ->
        if List.mem id acc || List.mem id produced then acc else acc @ [ id ])
      []
      (List.concat_map (fun (n : node) -> operands n.Node.op) nodes)
  in
  let inputs =
    List.map (fun id -> (id, Tensor_id.Map.find id g.Graph.tensors)) operand_ids
  in
  let input_kinds =
    List.fold_left
      (fun acc id ->
        match Tensor_id.Map.find_opt id g.Graph.input_kinds with
        | Some k -> Tensor_id.Map.add id k acc
        | None -> acc)
      Tensor_id.Map.empty operand_ids
  in
  {
    Stage_program.inputs;
    input_kinds;
    consts = List.rev !consts;
    stages = List.rev rev_stages;
    stages_i64 = List.rev rev_stages_i64;
    outputs = (List.nth nodes (List.length nodes - 1)).Node.outputs;
  }
