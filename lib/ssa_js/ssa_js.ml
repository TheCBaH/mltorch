open Ssa_ir
module A = Js_ast
module R = Loop_ir.Loop_js_runtime
module F = Loop_ir.Loop_js_failure
module LF = Loop_ir.Loop_failure
open Ssa_js_ctx

type error = Ssa_js_ctx.error

let pp_error = Ssa_js_ctx.pp_error
let function_name = Ssa_js_ctx.function_name
let typed_array = Ssa_js_ctx.typed_array

(* ---- one instruction ----------------------------------------------------------- *)

module Op = Ssa_js_ctx.Operation

let refuse cx what = Ssa_js_ctx.refuse cx (`Unsupported_operation what)

let unary cx ~f32 (op : Expr.Value.unary_op) a =
  ignore cx;
  let r =
    match op with
    | Expr.Value.Cos -> math "cos" [ a ]
    | Expr.Value.Erf ->
        if f32 then refuse cx Op.Binary32_erf else runtime R.Name.Erf [ a ]
    | Expr.Value.Exp ->
        if f32 then runtime R.Name.Exp_f32 [ a ] else math "exp" [ a ]
    | Expr.Value.Log -> math "log" [ a ]
    | Expr.Value.Round_bf16 -> refuse cx Op.Bfloat16_rounding
    | Expr.Value.Sin -> math "sin" [ a ]
    | Expr.Value.Sqrt -> math "sqrt" [ a ]
    | Expr.Value.Trunc -> math "trunc" [ a ]
  in
  if f32 then math "fround" [ r ] else r

let binary_op : Expr.Value.binary_op -> A.binop = function
  | Expr.Value.Add -> A.Add
  | Expr.Value.Div -> A.Div
  | Expr.Value.Mul -> A.Mul
  | Expr.Value.Sub -> A.Sub

let cmp : Ssa_op.Compare.t -> A.binop = function
  | Ssa_op.Compare.Eq -> A.Eq_strict
  | Ssa_op.Compare.Lt -> A.Lt

let first_result (i : Ssa_instr.t) =
  match i.Ssa_instr.results with
  | r :: _ -> r
  | [] -> invalid_arg "Ssa_js: an instruction without a result"

(* A binary32 contraction as its own loop nest over three typed arrays: the sum
   rounded after each product, as [Ordered] says, or each step one exact fused
   multiply-add, as [Fused_sequential] says: JavaScript has none, so the
   runtime's [fma_f32] does it. The paired numerics are refused. *)
let contract cx (d : Contraction.t) ~a ~b ~c ~bias =
  (match d.Contraction.format with
  | Contraction.Element.F32 -> ()
  | Contraction.Element.Bf16 | Contraction.Element.I8 _ ->
      refuse cx Op.Contraction_format);
  (match d.Contraction.c_format with
  | Contraction.C_format.Accumulator -> ()
  | Contraction.C_format.Bf16 -> refuse cx Op.Contraction_c_format);
  (match d.Contraction.numerics with
  | Contraction.Numerics.Ordered | Contraction.Numerics.Fused_sequential -> ()
  | Contraction.Numerics.Paired -> refuse cx Op.Contraction_paired);
  let stride (what : [ `Extent | `Stride ]) (x : int64) =
    if Int64.compare x 0x7FFF_FFFFL > 0 then
      refuse cx
        (match what with
        | `Extent -> Op.Contraction_extent_past_31_bits
        | `Stride -> Op.Contraction_stride_past_31_bits)
    else idx_lit x
  in
  let ao = d.Contraction.a and bo = d.Contraction.b in
  let co = d.Contraction.c in
  let tb = temp cx and ti = temp cx and tj = temp cx and tk = temp cx in
  let acc = temp cx in
  (* the sum of [counter * stride] terms, a stride of zero dropped *)
  let index terms =
    match
      List.filter_map
        (fun (t, (s : int64)) ->
          if Int64.equal s 0L then None
          else Some (bin A.Mul (A.Var t) (stride `Stride s)))
        terms
    with
    | [] -> num 0.
    | t :: rest -> List.fold_left (fun acc t -> bin A.Add acc t) t rest
  in
  let a_at =
    index
      [
        (tb, ao.Contraction.Operand.batch);
        (ti, ao.Contraction.Operand.outer);
        (tk, ao.Contraction.Operand.k);
      ]
  and b_at =
    index
      [
        (tb, bo.Contraction.Operand.batch);
        (tj, bo.Contraction.Operand.outer);
        (tk, bo.Contraction.Operand.k);
      ]
  and c_at =
    index
      [
        (tb, co.Contraction.Output.batch);
        (ti, co.Contraction.Output.row);
        (tj, co.Contraction.Output.col);
      ]
  in
  let cell buffer at = A.Index (buffer_var cx buffer, at) in
  let loop counter extent body =
    A.Stmt.For
      {
        var = counter;
        init = num 0.;
        test = bin A.Lt (A.Var counter) (stride `Extent extent);
        body;
      }
  in
  let seed =
    match d.Contraction.seed with
    | Contraction.Seed.Zero -> num 0.
    | Contraction.Seed.Tensor -> cell c c_at
  in
  [
    loop tb d.Contraction.batch
      [
        loop ti d.Contraction.m
          [
            loop tj d.Contraction.n
              ([
                 A.Stmt.Let (acc, seed);
                 loop tk d.Contraction.k
                   [
                     A.Stmt.Assign
                       ( A.Lvar acc,
                         A.Eq,
                         match d.Contraction.numerics with
                         | Contraction.Numerics.Fused_sequential ->
                             runtime R.Name.Fma_f32
                               [ cell a a_at; cell b b_at; A.Var acc ]
                         | Contraction.Numerics.Ordered
                         | Contraction.Numerics.Paired ->
                             math "fround"
                               [
                                 bin A.Add (A.Var acc)
                                   (math "fround"
                                      [ bin A.Mul (cell a a_at) (cell b b_at) ]);
                               ] );
                   ];
               ]
              (* the epilogue's bias, added once after the last step *)
              @ (let add (e : Contraction.Bias.t) along =
                   match bias with
                   | None -> invalid_arg "Ssa_js: an epilogue without its bias"
                   | Some x ->
                       [
                         A.Stmt.Assign
                           ( A.Lvar acc,
                             A.Eq,
                             math "fround"
                               [
                                 bin A.Add (A.Var acc)
                                   (cell x
                                      (index
                                         [
                                           (tb, e.Contraction.Bias.batch);
                                           (along, e.Contraction.Bias.stride);
                                         ]));
                               ] );
                       ]
                 in
                 match d.Contraction.epilogue with
                 | Contraction.Epilogue.Identity -> []
                 | Contraction.Epilogue.Bias_col e -> add e tj
                 | Contraction.Epilogue.Bias_row e -> add e ti)
              @ [
                  A.Stmt.Assign
                    (A.Lindex (buffer_var cx c, c_at), A.Eq, A.Var acc);
                ]);
          ];
      ];
  ]

let instr cx ~(limits : Expr.Scan_limits.t) (i : Ssa_instr.t) : A.Stmt.t list =
  let v = var cx in
  let op = i.Ssa_instr.op in
  let set e = assign cx (first_result i) e in
  match op with
  | Ssa_op.Mark _ | Ssa_op.Mark_lanes _ -> []
  | Ssa_op.Attend _ -> refuse cx Op.Attention
  | Ssa_op.View_call _ -> refuse cx Op.View_call
  | Ssa_op.Contract { desc = d; a; b; c; bias; _ } ->
      contract cx d ~a ~b ~c ~bias
  | Ssa_op.Check_access { buffer; at } -> (
      let b = find_buffer cx buffer in
      match at with
      | Ssa_access.Coord c -> check_coord cx b c
      | Ssa_access.Flat _ -> [])
  | Ssa_op.Check_gather { raw; extent } ->
      [
        if_
          (bin A.Or
             (bin A.Lt (v raw) (num (-.Int64.to_float extent)))
             (bin A.Ge (v raw) (idx_lit extent)))
          [
            return_
              (record F.Kind.Gather_index_out_of_range
                 [
                   (F.Field.Raw, A.Call (member (v raw) "toString", []));
                   (F.Field.Extent, idx_lit extent);
                 ]);
          ];
      ]
  | Ssa_op.Check_local { var = lv; at; extent } ->
      let s =
        site cx
          (LF.Local_out_of_range
             {
               local = lv;
               index = Loop_ir.Loop_index.Const 0;
               extent = Int64.to_int extent;
             })
      in
      [
        if_
          (bin A.Or
             (bin A.Lt (v at) (num 0.))
             (bin A.Ge (v at) (idx_lit extent)))
          [
            return_
              (record F.Kind.Unbound_local [ (F.Field.Site, lit (s :> int)) ]);
          ];
      ]
  | Ssa_op.Check_scan { var = lv; row; lane; row_extent; lane_extent } ->
      let row_site =
        site cx
          (LF.Scan_row_out_of_range
             {
               local = lv;
               row = Loop_ir.Loop_index.Const 0;
               lane = Loop_ir.Loop_index.Const 0;
               extent = Int64.to_int row_extent;
             })
      in
      let lane_site =
        site cx
          (LF.Scan_lane_out_of_range
             {
               local = lv;
               row = Loop_ir.Loop_index.Const 0;
               lane = Loop_ir.Loop_index.Const 0;
               extent = Int64.to_int lane_extent;
             })
      in
      let rec_ which s extent =
        record F.Kind.Scan_projection
          [
            (F.Field.Which, string (F.Projection.to_string which));
            (F.Field.Cached, bool (Option.is_some lv));
            (F.Field.Row, v row);
            (F.Field.Lane, v lane);
            (F.Field.Extent, idx_lit extent);
            (F.Field.Site, lit s);
          ]
      in
      [
        if_
          (bin A.Or
             (bin A.Lt (v row) (num 0.))
             (bin A.Ge (v row) (idx_lit row_extent)))
          [ return_ (rec_ F.Projection.Row (row_site :> int) row_extent) ];
        if_
          (bin A.Or
             (bin A.Lt (v lane) (num 0.))
             (bin A.Ge (v lane) (idx_lit lane_extent)))
          [ return_ (rec_ F.Projection.Lane (lane_site :> int) lane_extent) ];
      ]
  | Ssa_op.Const c ->
      set
        (match c with
        | Ssa_const.F32 x | Ssa_const.F64 x -> num x
        | Ssa_const.I64 n -> big_lit n
        | Ssa_const.Index n -> idx_lit n
        | Ssa_const.Pred b -> bool b)
  | Ssa_op.Convert (c, a) ->
      set
        (match c with
        | Ssa_op.Convert.F32_to_f64 -> v a
        | Ssa_op.Convert.F64_to_f32 -> math "fround" [ v a ]
        | Ssa_op.Convert.I64_to_f64 -> number_of (v a)
        | Ssa_op.Convert.I64_to_f32 -> refuse cx Op.Int64_to_binary32
        | Ssa_op.Convert.Index_to_f64 -> float_of_index (v a)
        | Ssa_op.Convert.Index_to_i64 -> big_of (v a))
  | Ssa_op.Float_binary (o, a, b) ->
      let r = bin (binary_op o) (v a) (v b) in
      set (if is_f32 (first_result i) then math "fround" [ r ] else r)
  | Ssa_op.Float_compare (c, a, b) -> set (bin (cmp c) (v a) (v b))
  | Ssa_op.Float_fma (a, b, c) ->
      if is_f32 (first_result i) then
        set (runtime R.Name.Fma_f32 [ v a; v b; v c ])
      else refuse cx Op.Binary64_fma
  | Ssa_op.Float_max (a, b) -> set (math "max" [ v a; v b ])
  | Ssa_op.Float_to_i64 a ->
      let x = v a in
      if_
        (A.Unary
           ( A.Not,
             bin A.And
               (bin A.Ge x (num (-9223372036854775808.)))
               (bin A.Lt x (num 9223372036854775808.)) ))
        [ return_ (runtime R.Name.I64_from_float_failure [ x ]) ]
      :: set (big_of (math "trunc" [ x ]))
  | Ssa_op.Float_unary (o, a) ->
      set (unary cx ~f32:(is_f32 (first_result i)) o (v a))
  | Ssa_op.I64_arith (o, a, b) ->
      set
        (as_int64
           (bin
              (match o with
              | Ssa_op.I64_op.Add -> A.Add
              | Ssa_op.I64_op.Mul -> A.Mul
              | Ssa_op.I64_op.Sub -> A.Sub)
              (v a) (v b)))
  | Ssa_op.I64_compare (c, a, b) | Ssa_op.Index_compare (c, a, b) ->
      set (bin (cmp c) (v a) (v b))
  | Ssa_op.I64_div (a, b) ->
      if_
        (bin A.Eq_strict (v b) (big_lit 0L))
        [ return_ (record F.Kind.I64_division_by_zero []) ]
      :: if_
           (bin A.And
              (bin A.Eq_strict (v a) (big_lit Int64.min_int))
              (bin A.Eq_strict (v b) (big_lit (-1L))))
           [ return_ (record F.Kind.I64_division_overflow []) ]
      :: set (bin A.Div (v a) (v b))
  | Ssa_op.Index_add (a, b) ->
      let r = first_result i in
      let defined = set (bin A.Add (v a) (v b)) in
      defined
      @ [
          if_
            (outside_int32 (var cx r))
            [
              return_
                (record F.Kind.Index_overflow
                   [
                     ( F.Field.Op,
                       string (F.Overflow_op.to_string F.Overflow_op.Add) );
                     (F.Field.Lhs, v a);
                     (F.Field.Rhs, v b);
                   ]);
            ];
        ]
  | Ssa_op.Index_add_in_domain (a, b) -> set (bin A.Add (v a) (v b))
  | Ssa_op.Index_ceil_div (k, a) ->
      set (math "ceil" [ bin A.Div (v a) (idx_lit k) ])
  | Ssa_op.Index_clamp_low a -> set (math "max" [ num 0.; v a ])
  | Ssa_op.Index_floor_div (k, a) ->
      set (math "floor" [ bin A.Div (v a) (idx_lit k) ])
  | Ssa_op.Index_max (a, b) -> set (math "max" [ v a; v b ])
  | Ssa_op.Index_min (a, b) -> set (math "min" [ v a; v b ])
  | Ssa_op.Index_of_i64 a -> set (number_of (v a))
  | Ssa_op.Index_scale (k, a) ->
      let r = first_result i in
      let defined = set (bin A.Mul (idx_lit k) (v a)) in
      defined
      @ [
          if_
            (outside_int32 (var cx r))
            [
              return_
                (record F.Kind.Index_overflow
                   [
                     ( F.Field.Op,
                       string (F.Overflow_op.to_string F.Overflow_op.Mul) );
                     (F.Field.Lhs, idx_lit k);
                     (F.Field.Rhs, v a);
                   ]);
            ];
        ]
  | Ssa_op.Index_scale_in_domain (k, a) -> set (bin A.Mul (idx_lit k) (v a))
  | Ssa_op.Lanewise _ -> refuse cx Op.Lane_wise
  | Ssa_op.Load { buffer; at; decode = d }
  | Ssa_op.Load_in_bounds { buffer; at; decode = d } ->
      let b = find_buffer cx buffer in
      let check =
        match (op, at) with
        | Ssa_op.Load _, Ssa_access.Coord c -> check_coord cx b c
        | _ -> []
      in
      let cell = A.Index (buffer_var cx buffer, access_offset cx b at) in
      check @ set (decode cx b d ~at cell)
  | Ssa_op.Local_alloc { slots; var = lv } ->
      let r = first_result i in
      let stmts =
        set (A.New (A.Global A.Global.Float64_array, [ idx_lit slots ]))
      in
      Ssa_ir.Ssa_id.Value.Tbl.replace cx.locals r.Ssa_value.id (slots, lv);
      stmts
  | Ssa_op.Local_read { local; at; cell = _ } ->
      let check =
        match Ssa_ir.Ssa_id.Value.Tbl.find_opt cx.locals local.Ssa_value.id with
        | Some (slots, Some lv) ->
            let s =
              site cx
                (LF.Local_out_of_range
                   {
                     local = lv;
                     index = Loop_ir.Loop_index.Const 0;
                     extent = Int64.to_int slots;
                   })
            in
            [
              if_
                (bin A.Or
                   (bin A.Lt (v at) (num 0.))
                   (bin A.Ge (v at) (idx_lit slots)))
                [
                  return_
                    (record F.Kind.Unbound_local
                       [ (F.Field.Site, lit (s :> int)) ]);
                ];
            ]
        | Some (_, None) | None -> []
      in
      check @ set (A.Index (v local, v at))
  | Ssa_op.Local_write { local; at; value } ->
      [ A.Stmt.Assign (A.Lindex (v local, v at), A.Eq, v value) ]
  | Ssa_op.Meter_charge ->
      [
        if_
          (bin A.Le (A.Var scan_remaining) (num 0.))
          [
            meter_failure F.Meter.Updates_exhausted
              (exact_number (Expr.Scan_limits.max_updates limits));
          ];
        A.Stmt.Assign (A.Lvar scan_remaining, A.Minus_eq, num 1.);
      ]
  | Ssa_op.Meter_release width ->
      [
        A.Stmt.Assign
          (A.Lvar scan_live, A.Minus_eq, num (2. *. Int64.to_float width));
      ]
  | Ssa_op.Meter_reserve width ->
      let live = 2. *. Int64.to_float width in
      let max_state = Expr.Scan_limits.max_state limits in
      [
        if_
          (bin A.Gt (bin A.Add (A.Var scan_live) (num live)) (lit max_state))
          [ meter_failure F.Meter.State_over_limit (lit max_state) ];
        A.Stmt.Assign (A.Lvar scan_live, A.Plus_eq, num live);
      ]
  | Ssa_op.Meter_reset ->
      [
        A.Stmt.Assign
          ( A.Lvar scan_remaining,
            A.Eq,
            exact_number (Expr.Scan_limits.max_updates limits) );
        A.Stmt.Assign (A.Lvar scan_live, A.Eq, num 0.);
      ]
  | Ssa_op.Pool_better (best, value) ->
      set (runtime R.Name.Pool_better [ v best; v value ])
  | Ssa_op.Pred_not a -> set (A.Unary (A.Not, v a))
  | Ssa_op.Pred_or (a, b) -> set (bin A.Or (v a) (v b))
  | Ssa_op.Select (p, a, b) -> set (A.Cond (v p, v a, v b))
  | Ssa_op.Store { buffer; at; encode; value } ->
      let b = find_buffer cx buffer in
      let e =
        match encode with
        | Ssa_op.Encode.Bf16_round ->
            (* the runtime's [float_to_bf16], [Expr.Value.bf16_value]'s
               pattern *)
            runtime R.Name.Float_to_bf16 [ v value ]
        | Ssa_op.Encode.Bool_nonzero ->
            A.Cond (bin A.Ne_strict (v value) (num 0.), num 1., num 0.)
        | Ssa_op.Encode.F32_exact | Ssa_op.Encode.F32_round | Ssa_op.Encode.I64
          ->
            v value
      in
      [
        A.Stmt.Assign
          (A.Lindex (buffer_var cx buffer, access_offset cx b at), A.Eq, e);
      ]
  | Ssa_op.Vec_extract _ | Ssa_op.Vec_insert _ | Ssa_op.Vec_iota _
  | Ssa_op.Vec_load _ | Ssa_op.Vec_local_read _ | Ssa_op.Vec_local_write _
  | Ssa_op.Vec_splat _ | Ssa_op.Vec_store _ ->
      refuse cx Op.Vector

(* ---- control flow -------------------------------------------------------------- *)

let rec region cx ~limits (r : Ssa_region.t) =
  List.concat_map (stmt cx ~limits) r.Ssa_region.body

and stmt cx ~limits (s : Ssa_region.t Ssa_stmt.t) : A.Stmt.t list =
  match s with
  | Ssa_stmt.Instr i -> instr cx ~limits i
  | Ssa_stmt.For { lo; hi; step; inits; results; body } ->
      let iv, carried =
        match body.Ssa_region.params with
        | iv :: carried -> (iv, carried)
        | [] -> invalid_arg "Ssa_js: a loop without an induction value"
      in
      ignore (define cx iv);
      List.iter (fun p -> ignore (define cx p)) carried;
      let trips = temp cx and k = temp cx in
      let span = bin A.Sub (var cx hi) (var cx lo) in
      let count =
        if Int64.equal step 1L then math "max" [ num 0.; span ]
        else
          math "max" [ num 0.; math "ceil" [ bin A.Div span (idx_lit step) ] ]
      in
      let init_carried =
        List.concat
          (List.map2
             (fun (p : Ssa_value.t) init ->
               if is_erased p then []
               else [ A.Stmt.Assign (A.Lvar (ident cx p), A.Eq, var cx init) ])
             carried inits)
      in
      let set_iv =
        A.Stmt.Assign
          ( A.Lvar (ident cx iv),
            A.Eq,
            bin A.Add (var cx lo) (bin A.Mul (A.Var k) (idx_lit step)) )
      in
      let body_stmts = region cx ~limits body in
      let transfer =
        let moves =
          List.filter
            (fun ((p : Ssa_value.t), (y : Ssa_value.t)) ->
              (not (is_erased p)) && not (Ssa_value.equal p y))
            (List.combine carried body.Ssa_region.yields)
        in
        let temps = List.map (fun (p, y) -> (p, temp cx, y)) moves in
        List.map (fun (_, t, y) -> A.Stmt.Const (t, var cx y)) temps
        @ List.map
            (fun ((p : Ssa_value.t), t, _) ->
              A.Stmt.Assign (A.Lvar (ident cx p), A.Eq, A.Var t))
            temps
      in
      let results_stmts =
        List.concat
          (List.map2
             (fun (r : Ssa_value.t) (p : Ssa_value.t) ->
               if is_erased r then [] else assign cx r (var cx p))
             results carried)
      in
      (A.Stmt.Const (trips, count) :: init_carried)
      @ [
          A.Stmt.For
            {
              var = k;
              init = num 0.;
              test = bin A.Lt (A.Var k) (A.Var trips);
              body = (set_iv :: body_stmts) @ transfer;
            };
        ]
      @ results_stmts
  | Ssa_stmt.If { cond; results; then_; else_ } ->
      List.iter (fun r -> ignore (define cx r)) results;
      let arm (r : Ssa_region.t) =
        (* the arm's statements define what its yields name: build them first *)
        let stmts = region cx ~limits r in
        stmts
        @ List.concat
            (List.map2
               (fun (res : Ssa_value.t) y ->
                 if is_erased res then []
                 else [ A.Stmt.Assign (A.Lvar (ident cx res), A.Eq, var cx y) ])
               results r.Ssa_region.yields)
      in
      let yes = arm then_ in
      let no = arm else_ in
      [ A.Stmt.If (var cx cond, yes, no) ]
  | Ssa_stmt.Ordered_sum { lo; hi; seed; token = _; results; body } ->
      let iv =
        match body.Ssa_region.params with
        | iv :: _ -> iv
        | [] -> invalid_arg "Ssa_js: a sum without an induction value"
      in
      ignore (define cx iv);
      let trips = temp cx and k = temp cx and acc = temp cx in
      let span = bin A.Sub (var cx hi) (var cx lo) in
      let term = List.hd body.Ssa_region.yields in
      let body_stmts = region cx ~limits body in
      let sum = bin A.Add (A.Var acc) (var cx term) in
      let sum = if is_f32 seed then math "fround" [ sum ] else sum in
      let results_stmts =
        match results with s :: _ -> assign cx s (A.Var acc) | [] -> []
      in
      [
        A.Stmt.Const (trips, math "max" [ num 0.; span ]);
        A.Stmt.Let (acc, var cx seed);
        A.Stmt.For
          {
            var = k;
            init = num 0.;
            test = bin A.Lt (A.Var k) (A.Var trips);
            body =
              A.Stmt.Assign
                (A.Lvar (ident cx iv), A.Eq, bin A.Add (var cx lo) (A.Var k))
              :: body_stmts
              @ [ A.Stmt.Assign (A.Lvar acc, A.Eq, sum) ];
          };
      ]
      @ results_stmts

let rec uses_meter (r : Ssa_region.t) =
  List.exists
    (function
      | Ssa_stmt.Instr i -> (
          match i.Ssa_instr.op with
          | Ssa_op.Meter_charge | Ssa_op.Meter_release _
          | Ssa_op.Meter_reserve _ | Ssa_op.Meter_reset ->
              true
          | _ -> false)
      | Ssa_stmt.For { body; _ } | Ssa_stmt.Ordered_sum { body; _ } ->
          uses_meter body
      | Ssa_stmt.If { then_; else_; _ } -> uses_meter then_ || uses_meter else_)
    r.Ssa_region.body

let arguments (p : Ssa_program.t) =
  let seen = ref Ssa_id.Buffer.Set.empty in
  let note bid = seen := Ssa_id.Buffer.Set.add bid !seen in
  let rec region (r : Ssa_region.t) = List.iter stmt r.Ssa_region.body
  and stmt = function
    | Ssa_stmt.Instr i -> (
        match i.Ssa_instr.op with
        | Ssa_op.Check_access { buffer; _ }
        | Ssa_op.Load { buffer; _ }
        | Ssa_op.Load_in_bounds { buffer; _ }
        | Ssa_op.Store { buffer; _ }
        | Ssa_op.Vec_load { buffer; _ }
        | Ssa_op.Vec_store { buffer; _ } ->
            note buffer
        | Ssa_op.Contract { a; b; c; bias; _ } ->
            note a;
            note b;
            note c;
            Option.iter note bias
        | _ -> ())
    | Ssa_stmt.For { body; _ } | Ssa_stmt.Ordered_sum { body; _ } -> region body
    | Ssa_stmt.If { then_; else_; _ } ->
        region then_;
        region else_
  in
  region p.Ssa_program.entry;
  List.filter
    (fun (b : Ssa_buffer.t) -> Ssa_id.Buffer.Set.mem b.Ssa_buffer.id !seen)
    p.Ssa_program.buffers

(* The helpers the entry function needs: start from its free names, add every
   helper that defines one of them, and repeat with the added helpers' own free
   names. *)
let prelude entry =
  let needed_by (h : R.Helper.t) needed =
    List.exists (fun d -> Js_ident.Set.mem d needed) h.R.Helper.defines
  in
  let rec fix chosen needed =
    let added =
      List.filter
        (fun h -> (not (List.memq h chosen)) && needed_by h needed)
        R.helpers
    in
    if added = [] then chosen
    else
      let needed =
        List.fold_left
          (fun acc (h : R.Helper.t) ->
            Js_ident.Set.union acc (Js_check.free h.R.Helper.body))
          needed added
      in
      fix (chosen @ added) needed
  in
  let chosen = fix [] (Js_check.free [ A.Stmt.Function entry ]) in
  List.concat_map
    (fun h -> if List.memq h chosen then h.R.Helper.body else [])
    R.helpers

let program ?buffers ?sites (p : Ssa_program.t) =
  (match Err.payload (Ssa_verify.check p) with
  | Ok () -> ()
  | Error e ->
      invalid_arg
        (Fmt.str "Ssa_js.program: the program does not verify: %a"
           Ssa_verify.pp_error e));
  let buffers = Option.value buffers ~default:(arguments p) in
  Err.export ~pos:__POS__ ~pp_error
  @@ Err.Escape.with_escape
  @@ fun esc ->
  let cx =
    {
      esc;
      names = Ssa_ir.Ssa_id.Value.Tbl.create 64;
      decls = [];
      next_name = Ssa_ir.Ssa_emit_id.Name.Next.first;
      next_temp = Ssa_ir.Ssa_emit_id.Name.Next.first;
      sites = [];
      site_count = Ssa_ir.Ssa_emit_id.Site.Next.first;
      tables = [];
      locals = Ssa_ir.Ssa_id.Value.Tbl.create 8;
      buffers;
      site_table = sites;
    }
  in
  let body, limits =
    let limits = p.Ssa_program.scan_limits in
    let entry = p.Ssa_program.entry in
    List.iter (fun v -> ignore (define cx v)) entry.Ssa_region.params;
    (region cx ~limits entry, limits)
  in
  let params = List.mapi (fun i _ -> id ("b" ^ string_of_int i)) buffers in
  let decls = List.rev_map (fun (n, init) -> A.Stmt.Let (n, init)) cx.decls in
  let meter =
    if uses_meter p.Ssa_program.entry then
      [
        A.Stmt.Let
          (scan_remaining, exact_number (Expr.Scan_limits.max_updates limits));
        A.Stmt.Let (scan_live, num 0.);
      ]
    else []
  in
  let entry_fn =
    {
      A.Func.name = id function_name;
      params;
      body = decls @ cx.tables @ meter @ body @ [ A.Stmt.Return (Some A.Null) ];
    }
  in
  let program = { A.Program.prelude = prelude entry_fn; entry = entry_fn } in
  (match Js_check.closed program with
  | Ok () -> ()
  | Error faults ->
      invalid_arg
        (Fmt.str "Ssa_js.program: the program is not closed: %a"
           Fmt.(list ~sep:(any "; ") Js_check.Fault.pp)
           faults));
  ( program,
    match sites with
    | Some table -> table
    | None -> Array.of_list (List.rev cx.sites) )
