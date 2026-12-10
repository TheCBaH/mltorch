type error =
  [ `Kernel of Kernel.error
  | `Lower of Loop_lower.error
  | `Unresolved_source of Tensor_id.t ]

let pp_error fmt : [< error ] -> unit = function
  | `Kernel e -> Kernel.pp_error fmt e
  | `Lower e -> Loop_lower.pp_error fmt e
  | `Unresolved_source id ->
      Format.fprintf fmt "region program reads unresolved source %a"
        Tensor_id.pp id

(* Disjoint from every source id used in THIS mini-kernel -- [Kernel.create]'s
   own [Duplicate_id] check is scoped to its own [inputs]/[values], not the
   whole model graph, so nothing wider is needed. *)
let fresh_id ~disjoint_from =
  let max_id =
    Tensor_id.Set.fold
      (fun id acc -> max acc (Tensor_id.to_int id))
      disjoint_from (-1)
  in
  Tensor_id.of_int (max_id + 1)

(* [bindings] gives whole packed tensors, not signatures -- every source
   becomes a [Caller] input with its [Tensor_sig.t] derived from the tensor
   it is actually bound to, real operand or synthetic default alike (the two
   are indistinguishable at this point, and [Loop_lower]'s own
   [input_sources] treats [Caller]/[Captured_constant] identically, so
   nothing is lost by not preserving [region_result]'s [Filled] distinction
   here). *)
let tensor_sig_of_binding ~id (Tensor.Tensor t) =
  let quant =
    match t.Tensor.payload.Payload.quant with
    | Payload.No_quant -> None
    | Payload.Quant q -> Some q
  in
  Tensor_sig.create ~id ~name:"loop_js region source" ~shape:t.Tensor.shape
    ~fmt:(Payload.Fmt t.Tensor.payload.Payload.fmt) ?quant ()

(* A value's store conversion from its declared format: bfloat16 rounds at the
   store, as [Kernel_adapt] decides for a stage. *)
let result_of = function
  | Payload.Fmt Payload.BF16 -> Kernel.Result_conversion.Round_bf16
  | _ -> Kernel.Result_conversion.Round_f32

let plan_sigs ?(out_fmt = Payload.Fmt Payload.F32) ~limits ~out_shape ~sigs
    program =
  let open Err.Syntax in
  let sources = Region_program.Fold.sources program in
  let source_ids =
    Expr.Source.Set.fold
      (fun s acc -> Tensor_id.Set.add (Expr_bridge.id_of_source s) acc)
      sources Tensor_id.Set.empty
  in
  let* inputs =
    Err.List.map
      (fun id ->
        match Tensor_id.Map.find_opt id sigs with
        | Some sg ->
            Err.return { Kernel.Input.id; sg; binding = Kernel.Binding.Caller }
        | None -> Err.fail (`Unresolved_source id))
      (Tensor_id.Set.elements source_ids)
  in
  let value_id = fresh_id ~disjoint_from:source_ids in
  let sg =
    Tensor_sig.create ~id:value_id ~name:"loop_js region target"
      ~shape:out_shape ~fmt:out_fmt ()
  in
  let value =
    {
      Kernel.Value.id = value_id;
      sg;
      computation = Region_group.Ref.Solo program;
      result = result_of out_fmt;
    }
  in
  let+ kernel =
    Kernel.create ~limits ~inputs ~values:[ value ] ~outputs:[ value_id ] ()
    |> Err.map_error (fun e -> `Kernel e)
  in
  Fusion_plan.default kernel

let lower_sigs ~limits ~out_shape ~sigs program =
  let open Err.Syntax in
  let* plan = plan_sigs ~limits ~out_shape ~sigs program in
  Loop_lower.lower plan |> Err.map_error (fun e -> `Lower e)

(* The group sibling of [lower] (T7.2): the SAME shape, but for several
   sibling values sharing one [Region_group.t] (project step 19 -- today
   only Lstm) rather than one standalone [Region_program.t]. Unlike [lower],
   no caller-supplied [~out_shape] is needed: each [selected] ordinal's own
   [Region_group.Emitter.t] already carries its [output_shape] (a group
   projects several DIFFERENTLY-shaped outputs off one shared recurrence --
   Lstm's own output/h_n/c_n are a real example -- so the shape has to live
   per-ordinal in the group itself, unlike a solo program's single result).
   [selected]'s own sources are one union, the same "every selected member's
   own [Region_group.Ref.sources]" fold [Loop_lower.lower]'s whole-graph
   [group_unit] uses -- both read the same shared locals, so both need the
   same source closure to bind them. An ordinal outside [group]'s own range
   is a caller defect ([Option.get], not a typed error), matching
   [Region_execution.materialize_group]'s own convention: every caller here
   derives [selected] from [group] itself, same as that function's callers
   do. *)
let plan_group_sigs ~limits ~sigs ~(selected : Region_group.Ordinal.t list)
    (group : Region_group.t) =
  let open Err.Syntax in
  let sources =
    List.fold_left
      (fun acc ordinal ->
        Expr.Source.Set.union acc
          (Option.get (Region_group.sources group ordinal)))
      Expr.Source.Set.empty selected
  in
  let source_ids =
    Expr.Source.Set.fold
      (fun s acc -> Tensor_id.Set.add (Expr_bridge.id_of_source s) acc)
      sources Tensor_id.Set.empty
  in
  let* inputs =
    Err.List.map
      (fun id ->
        match Tensor_id.Map.find_opt id sigs with
        | Some sg ->
            Err.return { Kernel.Input.id; sg; binding = Kernel.Binding.Caller }
        | None -> Err.fail (`Unresolved_source id))
      (Tensor_id.Set.elements source_ids)
  in
  let first_id = fresh_id ~disjoint_from:source_ids in
  let values =
    List.mapi
      (fun i ordinal ->
        let emitter = Option.get (Region_group.emitter group ordinal) in
        let id = Tensor_id.of_int ((first_id :> int) + i) in
        let sg =
          Tensor_sig.create ~id ~name:"loop_js region target"
            ~shape:emitter.Region_group.Emitter.output_shape
            ~fmt:(Payload.Fmt Payload.F32) ()
        in
        {
          Kernel.Value.id;
          sg;
          computation = Region_group.Ref.Grouped (group, ordinal);
          result = Kernel.Result_conversion.Round_f32;
        })
      selected
  in
  let* kernel =
    Kernel.create ~limits ~inputs ~values
      ~outputs:(List.map (fun (v : Kernel.Value.t) -> v.id) values)
      ()
    |> Err.map_error (fun e -> `Kernel e)
  in
  Err.return
    ( Fusion_plan.default kernel,
      List.map2
        (fun ordinal (v : Kernel.Value.t) -> (ordinal, v.Kernel.Value.id))
        selected values )

let lower_group_sigs ~limits ~sigs ~selected group =
  let open Err.Syntax in
  let* plan, ids = plan_group_sigs ~limits ~sigs ~selected group in
  let+ program = Loop_lower.lower plan |> Err.map_error (fun e -> `Lower e) in
  (program, ids)

let sigs_of_bindings bindings =
  Tensor_id.Map.mapi
    (fun id tensor -> tensor_sig_of_binding ~id tensor)
    bindings

let lower ~limits ~out_shape ~bindings program =
  lower_sigs ~limits ~out_shape ~sigs:(sigs_of_bindings bindings) program

let lower_group ~limits ~bindings ~selected group =
  lower_group_sigs ~limits ~sigs:(sigs_of_bindings bindings) ~selected group
