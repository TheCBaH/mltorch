(* One plan through every route. The SSA routes are run with mark counters;
   the generic route over bytes packed here from the bound tensors, never
   through the SSA memory. Comparisons go through [Mir_compare]: outputs as
   exact binary32 cells, failures by kind, static identity and payload, and
   the logical marks, including a failure's prefix. *)

open Ssa_ir
open Machine_ir
open Machine_interp
open Machine_lower

module Route = struct
  type t = { name : string; observation : Mir_observation.t }
end

let all_events counts = List.map (fun e -> (e, counts e)) Mir_event.all

let ssa_events (c : Ssa_interp.Counters.t) =
  all_events (fun e ->
      let m =
        match e with
        | Mir_event.Emitter -> Ssa_mark.Emitter
        | Mir_event.Key -> Ssa_mark.Key
        | Mir_event.Local -> Ssa_mark.Local
        | Mir_event.Reduction -> Ssa_mark.Reduction
        | Mir_event.Scan -> Ssa_mark.Scan
        | Mir_event.Scan_update -> Ssa_mark.Scan_update
      in
      Int64.of_int (Ssa_interp.Counters.mark c m))

let f32_cell x = Mir_const.f32_bits (Int32.bits_of_float x)

(* The outputs of a tensor map, as binary32 cells in row-major order. *)
let tensor_outputs (p : Ssa_program.t) m =
  List.filter_map
    (fun (b : Ssa_buffer.t) ->
      match b.Ssa_buffer.role with
      | Ssa_buffer.Output ->
          let shape = Ssa_lower.Ssa_sig.shape b in
          let n =
            Int64.to_int (Option.get (Ssa_buffer.elements b.Ssa_buffer.extents))
          in
          let cells = Array.make n None in
          (match
             Tensor_id.Map.find_opt
               (Tensor_id.of_int (b.Ssa_buffer.id :> int))
               m
           with
          | Some
              (Tensor.Tensor
                 { Tensor.payload = { Payload.fmt = Payload.BF16; data; _ }; _ })
            when b.Ssa_buffer.format = Ssa_format.Bf16 ->
              (* the stored bits, as the generic route reads a 16-bit cell *)
              Vec6.iter shape (fun c ->
                  let i = (Vec6.offset shape c :> int) in
                  cells.(i) <-
                    Some
                      {
                        Mir_const.ty = Mir_type.i64;
                        bits = Int64.of_int data.{i};
                      })
          | Some t ->
              Vec6.iter shape (fun c ->
                  cells.((Vec6.offset shape c :> int)) <-
                    Some (f32_cell (Tensor.read t c)))
          | None -> ());
          Some { Mir_observation.Output.source = Ssa_buffer.source b; cells }
      | Ssa_buffer.Input | Ssa_buffer.Scratch -> None)
    p.Ssa_program.buffers

let ssa_route name ?engine plan p ~bind =
  let counters = Ssa_interp.Counters.create () in
  let r = Ssa_lower.Ssa_exec.run ~counters ?engine plan p ~bind in
  let status, outputs =
    match Err.payload r with
    | Ok m -> (Mir_observation.Status.Success, tensor_outputs p m)
    | Error (#Ssa_interp.failure as f) ->
        (Mir_observation.Status.Failure (Mir_ssa_rows.row f), [])
    | Error e ->
        ( Mir_observation.Status.Unsupported
            (Fmt.str "%a" Ssa_lower.Ssa_exec.pp_error e),
          [] )
  in
  {
    Route.name;
    observation =
      { Mir_observation.status; outputs; events = ssa_events counters };
  }

(* The bytes of a bound binary32 input, packed little-endian in row-major
   order. *)
let pack (b : Ssa_buffer.t) (Tensor.Tensor tr as t) =
  (* the tensor's own shape, in row-major order: a buffer may declare the same
     dense cells with axes merged *)
  let shape = tr.Tensor.shape in
  let n =
    Int64.to_int (Option.get (Ssa_buffer.elements b.Ssa_buffer.extents))
  in
  (* a quantized or half-precision buffer holds its stored cells,
     little-endian *)
  let cells width get =
    let bytes = Bytes.make (width * n) '\000' in
    for i = 0 to n - 1 do
      let x = get i in
      if width = 1 then Bytes.set_uint8 bytes i (x land 0xFF)
      else Bytes.set_uint16_le bytes (2 * i) (x land 0xFFFF)
    done;
    Bytes.to_string bytes
  in
  let data = tr.Tensor.payload.Payload.data in
  match (b.Ssa_buffer.format, tr.Tensor.payload.Payload.fmt) with
  | Ssa_format.I8 _, Payload.I8 -> cells 1 (fun i -> data.{i})
  | Ssa_format.I16 _, Payload.I16 -> cells 2 (fun i -> data.{i})
  | Ssa_format.F16, Payload.F16 -> cells 2 (fun i -> data.{i})
  | Ssa_format.Bf16, Payload.BF16 -> cells 2 (fun i -> data.{i})
  | Ssa_format.I64, Payload.I64 ->
      let bytes = Bytes.make (8 * n) '\000' in
      Vec6.iter shape (fun c ->
          match
            Tensor.read_i64_at6 t (fun axis -> Dim.to_int (Vec6.get c axis))
          with
          | Ok v ->
              Bytes.set_int64_le bytes (8 * (Vec6.offset shape c :> int)) v
          | Error _ -> invalid_arg "Mir_source.pack: an i64 input is not i64");
      Bytes.to_string bytes
  | _ ->
      let bytes = Bytes.make (4 * n) '\000' in
      Vec6.iter shape (fun c ->
          Bytes.set_int32_le bytes
            (4 * (Vec6.offset shape c :> int))
            (Int32.bits_of_float (Tensor.read t c)));
      Bytes.to_string bytes

let mir_outputs memory binding (layout : Mir_layout_map.Entry.t list) =
  List.filter_map
    (fun (e : Mir_layout_map.Entry.t) ->
      let b = e.Mir_layout_map.Entry.buffer in
      match b.Ssa_buffer.role with
      | Ssa_buffer.Output ->
          let key =
            Option.get
              (Mir_interp.Binding.instance binding e.Mir_layout_map.Entry.region)
          in
          let n = Int64.to_int e.Mir_layout_map.Entry.elements in
          let size = Int64.to_int e.Mir_layout_map.Entry.elem_bytes in
          let bytes =
            Mir_memory.read_bytes memory key ~offset:0L
              ~n:
                (Err.or_raise ~pp_error:Core.Storage_units.pp_error
                   (Core.Storage_units.Byte_size.of_int64
                      (Int64.of_int (size * n))))
          in
          let ty =
            match b.Ssa_buffer.format with
            | Ssa_format.F32 -> Mir_type.F32
            | Ssa_format.F64 -> Mir_type.F64
            | Ssa_format.Bool -> Mir_type.i8
            | _ -> Mir_type.i64
          in
          let cells =
            Array.init n (fun i ->
                let rec word k acc =
                  if k < 0 then Some acc
                  else
                    match bytes.((size * i) + k) with
                    | None -> None
                    | Some x ->
                        word (k - 1)
                          (Int64.logor (Int64.shift_left acc 8) (Int64.of_int x))
                in
                Option.map
                  (fun bits -> { Mir_const.ty; bits })
                  (word (size - 1) 0L))
          in
          Some { Mir_observation.Output.source = Ssa_buffer.source b; cells }
      | Ssa_buffer.Input | Ssa_buffer.Scratch -> None)
    layout

let observe_run (r : Mir_interp.run) ~outputs =
  let status =
    match r.Mir_interp.outcome with
    | Mir_interp.Outcome.Success _ -> Mir_observation.Status.Success
    | Mir_interp.Outcome.Failure row -> Mir_observation.Status.Failure row
    | Mir_interp.Outcome.Defect (d, _) -> Mir_observation.Status.Defect d
    | Mir_interp.Outcome.Fuel_exhausted -> Mir_observation.Status.Fuel_exhausted
    | Mir_interp.Outcome.Unsupported s -> Mir_observation.Status.Unsupported s
  in
  {
    Mir_observation.status;
    outputs =
      (match status with
      | Mir_observation.Status.Success -> outputs ()
      | _ -> []);
    events = r.Mir_interp.events;
  }

(* The generic route: [input] gives a bound input buffer's bytes; outputs
   start zeroed, the established host contract. *)
let mir_route ?fuel (lowered : Mir_lower.result) ~input =
  let program = Mir_verify.Generic.program lowered.Mir_lower.program in
  let memory = Mir_memory.create () in
  let bound region =
    List.find_map
      (fun (e : Mir_layout_map.Entry.t) ->
        if not (Mir_id.Region.equal e.Mir_layout_map.Entry.region region) then
          None
        else
          let b = e.Mir_layout_map.Entry.buffer in
          match b.Ssa_buffer.role with
          | Ssa_buffer.Input -> input b
          | Ssa_buffer.Output ->
              Some (String.make (Int64.to_int (Mir_layout_map.size e)) '\000')
          | Ssa_buffer.Scratch -> None)
      lowered.Mir_lower.layout
  in
  let observation =
    match Mir_interp.instantiate program memory ~bound with
    | Error e ->
        {
          Mir_observation.status = Mir_observation.Status.Unsupported e;
          outputs = [];
          events = [];
        }
    | Ok binding ->
        let r =
          Mir_interp.run ?fuel ~models:Machine_interp.Mir_math_model.all
            lowered.Mir_lower.program memory binding ~args:[]
        in
        observe_run r ~outputs:(fun () ->
            mir_outputs memory binding lowered.Mir_lower.layout)
  in
  { Route.name = "generic"; observation }

let verdict ~(expected : Route.t) ~(actual : Route.t) =
  match
    Mir_compare.observations ~expected:expected.Route.observation
      ~actual:actual.Route.observation ()
  with
  | Ok () -> None
  | Error d ->
      Some
        (Fmt.str "%s vs %s: %a" expected.Route.name actual.Route.name
           Mir_compare.Difference.pp d)

let status_name (o : Mir_observation.t) =
  match o.Mir_observation.status with
  | Mir_observation.Status.Success -> "ok"
  | Mir_observation.Status.Failure r ->
      Fmt.str "%a" Mir_failure.pp r.Mir_observation.Row.failure
  | s -> Fmt.str "%a" Mir_compare.Difference.pp_status s

(* Every route of one plan; the report names the first disagreement, the
   reference's own verdict against the SSA route, and the generic status. *)
let check ?mutation ?offsets_mutation ?narrow_mutation ?cse_mutation plan ~bind
    =
  match Err.payload (Ssa_lower.Ssa_lower_plan.lower plan) with
  | Error e ->
      Fmt.str "refused by source lowering: %a" Ssa_lower.Ssa_lower_plan.pp_error
        e
  | Ok p -> (
      let resolved = Ssa_plan.resolve ~numerics:Ssa_numerics.Reference_f64 p in
      let p = resolved.Ssa_plan.program in
      match
        Err.payload
          (Mir_lower.program ?mutation
             ~planning:(Some (Mir_lower.summary resolved))
             p)
      with
      | Error r -> Fmt.str "refused: %a" Mir_lower.Refusal.pp r
      | Ok lowered ->
          let reference =
            Ssa_bridge.Ssa_check.compare
              ~reference:(Kernel_eval.run_plan plan ~bind)
              ~ssa:(Ssa_lower.Ssa_exec.run plan p ~bind)
          in
          let structured = ssa_route "structured" plan p ~bind in
          let cfg =
            ssa_route "cfg" ~engine:Ssa_lower.Ssa_exec.Cfg plan p ~bind
          in
          let input (b : Ssa_buffer.t) =
            Option.map (pack b)
              (bind (Tensor_id.of_int (b.Ssa_buffer.id :> int)))
          in
          let generic = mir_route lowered ~input in
          (* the same program with loop-invariant address terms hoisted *)
          let offsets =
            {
              (mir_route
                 {
                   lowered with
                   Mir_lower.program =
                     Mir_offsets.program ?mutation:offsets_mutation
                       lowered.Mir_lower.program;
                 }
                 ~input)
              with
              Route.name = "offsets";
            }
          in
          (* then its in-domain index arithmetic at 32 bits *)
          let narrowed =
            {
              (mir_route
                 {
                   lowered with
                   Mir_lower.program =
                     Mir_narrow.program ?mutation:narrow_mutation
                       (Mir_offsets.program lowered.Mir_lower.program);
                 }
                 ~input)
              with
              Route.name = "narrowed";
            }
          in
          (* then repeated computations within a block merged *)
          let merged =
            {
              (mir_route
                 {
                   lowered with
                   Mir_lower.program =
                     Mir_cse.program ?mutation:cse_mutation
                       (Mir_narrow.program
                          (Mir_offsets.program lowered.Mir_lower.program));
                 }
                 ~input)
              with
              Route.name = "merged";
            }
          in
          let disagreements =
            List.filter_map Fun.id
              [
                verdict ~expected:structured ~actual:cfg;
                verdict ~expected:structured ~actual:generic;
                verdict ~expected:structured ~actual:offsets;
                verdict ~expected:structured ~actual:narrowed;
                verdict ~expected:structured ~actual:merged;
              ]
          in
          Fmt.str "%s [reference: %a]%s"
            (status_name generic.Route.observation)
            Ssa_bridge.Ssa_check.pp_verdict reference
            (match disagreements with
            | [] -> ""
            | d -> " DISAGREE " ^ String.concat "; " d))

(* Where a plan's kernel computes its view addresses, lowered and then after
   the selectors' generic passes: [addr] instructions in the entry block,
   elsewhere, and the views they name. *)
let addresses plan =
  let place g =
    String.concat "; "
      (List.map
         (fun (f : (Mir_op.t, _) Mir_func.t) ->
           let entry, other, views =
             List.fold_left
               (fun acc (b : (Mir_op.t, _) Mir_block.t) ->
                 let here =
                   Mir_id.Block.equal b.Mir_block.id f.Mir_func.entry
                 in
                 List.fold_left
                   (fun (entry, other, views) (i : Mir_op.t Mir_instr.t) ->
                     match i.Mir_instr.op with
                     | Mir_op.Addr v ->
                         if here then (entry + 1, other, v :: views)
                         else (entry, other + 1, v :: views)
                     | _ -> (entry, other, views))
                   acc b.Mir_block.body)
               (0, 0, []) f.Mir_func.blocks
           in
           Fmt.str "%d at entry, %d elsewhere, %d views" entry other
             (List.length (List.sort_uniq compare views)))
         (Mir_verify.Generic.program g).Mir_program.funcs)
  in
  match Err.payload (Ssa_lower.Ssa_lower_plan.lower plan) with
  | Error e -> Fmt.str "refused: %a" Ssa_lower.Ssa_lower_plan.pp_error e
  | Ok p -> (
      let resolved = Ssa_plan.resolve ~numerics:Ssa_numerics.Reference_f64 p in
      match
        Err.payload
          (Mir_lower.program
             ~planning:(Some (Mir_lower.summary resolved))
             resolved.Ssa_plan.program)
      with
      | Error r -> Fmt.str "refused: %a" Mir_lower.Refusal.pp r
      | Ok lowered ->
          let g = lowered.Mir_lower.program in
          Fmt.str "lowered %s; merged %s" (place g)
            (place
               (Mir_cse.program (Mir_narrow.program (Mir_offsets.program g)))))

(* Generic vector operations in a lowered program. *)
let vector_ops (lowered : Mir_lower.result) =
  List.fold_left
    (fun n (f : (Mir_op.t, _) Mir_func.t) ->
      List.fold_left
        (fun n (b : (Mir_op.t, _) Mir_block.t) ->
          List.fold_left
            (fun n (i : Mir_op.t Mir_instr.t) ->
              if
                List.exists
                  (fun (v : Mir_value.t) ->
                    match v.Mir_value.ty with
                    | Mir_type.Mask _ | Mir_type.Vec _ -> true
                    | _ -> false)
                  (Mir_op.operands i.Mir_instr.op @ i.Mir_instr.results)
              then n + 1
              else n)
            n b.Mir_block.body)
        n f.Mir_func.blocks)
    0 (Mir_verify.Generic.program lowered.Mir_lower.program).Mir_program.funcs

(* A plan resolved for a vector target under [numerics]: the plan's oracle
   (its vectors spelled out lane by lane) and its own program on the
   structured interpreter, against the generic route. *)
(* The native bfloat16 loads and stores a lowering emitted. *)
let bf16_ops (lowered : Mir_lower.result) =
  List.fold_left
    (fun n (f : (Mir_op.t, _) Mir_func.t) ->
      List.fold_left
        (fun n (b : (Mir_op.t, _) Mir_block.t) ->
          List.fold_left
            (fun n (i : Mir_op.t Mir_instr.t) ->
              match i.Mir_instr.op with
              | Mir_op.Load_bf16 _ | Mir_op.Store_bf16 _ -> n + 1
              | _ -> n)
            n b.Mir_block.body)
        n f.Mir_func.blocks)
    0 (Mir_verify.Generic.program lowered.Mir_lower.program).Mir_program.funcs

let check_planned ?mutation ?split_mutation ?bf16 ?(register_bytes = 16L)
    ~target ~numerics plan ~bind =
  match Err.payload (Ssa_lower.Ssa_lower_plan.lower plan) with
  | Error e ->
      Fmt.str "refused by source lowering: %a" Ssa_lower.Ssa_lower_plan.pp_error
        e
  | Ok p -> (
      let resolved =
        Ssa_plan.resolve ~target ~alias:Ssa_effects.Distinct_buffers ~numerics p
      in
      let p = resolved.Ssa_plan.program in
      match
        Err.payload
          (Mir_lower.program ?mutation ?bf16
             ~planning:(Some (Mir_lower.summary ~target resolved))
             p)
      with
      | Error r -> Fmt.str "refused: %a" Mir_lower.Refusal.pp r
      | Ok lowered ->
          let oracle =
            ssa_route "oracle" plan (Ssa_plan.oracle resolved) ~bind
          in
          let planned = ssa_route "planned" plan p ~bind in
          let generic =
            mir_route lowered ~input:(fun b ->
                Option.map (pack b)
                  (bind (Tensor_id.of_int (b.Ssa_buffer.id :> int))))
          in
          (* the same program with its vectors in [register_bytes] slices *)
          let split =
            match
              Err.payload
                (Mir_vsplit.program ?mutation:split_mutation ~register_bytes
                   lowered.Mir_lower.program)
            with
            | Error r ->
                {
                  Route.name = "split";
                  observation =
                    {
                      Mir_observation.status =
                        Mir_observation.Status.Unsupported
                          (Fmt.str "%a" Mir_vsplit.Refusal.pp r);
                      outputs = [];
                      events = [];
                    };
                }
            | Ok program ->
                {
                  (mir_route { lowered with Mir_lower.program } ~input:(fun b ->
                       Option.map (pack b)
                         (bind (Tensor_id.of_int (b.Ssa_buffer.id :> int)))))
                  with
                  Route.name = "split";
                }
          in
          let disagreements =
            List.filter_map Fun.id
              [
                verdict ~expected:oracle ~actual:planned;
                verdict ~expected:oracle ~actual:generic;
                verdict ~expected:oracle ~actual:split;
              ]
          in
          Fmt.str "%s (%s, %d vector operations%s%s)%s"
            (status_name generic.Route.observation)
            (Ssa_numerics.Precision.name resolved.Ssa_plan.precision)
            (vector_ops lowered)
            (match bf16 with
            | None -> ""
            | Some _ -> Fmt.str ", %d native bf16" (bf16_ops lowered))
            (match resolved.Ssa_plan.contracted with
            | 0 -> ""
            | n -> Fmt.str ", %d contracted" n)
            (match disagreements with
            | [] -> ""
            | d -> " DISAGREE " ^ String.concat "; " d))

(* The bytes of input cells, little-endian, by the buffer's format. *)
let pack_cells (b : Ssa_buffer.t) (cells : Ssa_memory.cells) =
  let each n a f =
    let bytes = Bytes.create (n * Array.length a) in
    Array.iteri (fun i x -> f bytes (n * i) x) a;
    Bytes.to_string bytes
  in
  match (b.Ssa_buffer.format, cells) with
  | Ssa_format.F32, Ssa_memory.Floats a ->
      each 4 a (fun by i x -> Bytes.set_int32_le by i (Int32.bits_of_float x))
  | Ssa_format.F64, Ssa_memory.Floats a ->
      each 8 a (fun by i x -> Bytes.set_int64_le by i (Int64.bits_of_float x))
  | Ssa_format.Bool, Ssa_memory.Floats a ->
      each 1 a (fun by i x -> Bytes.set_uint8 by i (if x <> 0. then 1 else 0))
  | Ssa_format.I64, Ssa_memory.Int64s a ->
      each 8 a (fun by i x -> Bytes.set_int64_le by i x)
  | (Ssa_format.Bf16 | Ssa_format.F16 | Ssa_format.I16 _), Ssa_memory.Ints a ->
      each 2 a (fun by i x -> Bytes.set_uint16_le by i (x land 0xFFFF))
  | Ssa_format.I8 _, Ssa_memory.Ints a ->
      each 1 a (fun by i x -> Bytes.set_uint8 by i (x land 0xFF))
  | Ssa_format.I32, Ssa_memory.Ints a ->
      each 4 a (fun by i x -> Bytes.set_int32_le by i (Int32.of_int x))
  | _ -> invalid_arg "Mir_source.pack_cells: cells that do not match the format"

let ssa_cells (b : Ssa_buffer.t) (c : Ssa_memory.cells) =
  match (b.Ssa_buffer.format, c) with
  | Ssa_format.F32, Ssa_memory.Floats a ->
      Array.map (fun x -> Some (f32_cell x)) a
  | Ssa_format.F64, Ssa_memory.Floats a ->
      Array.map (fun x -> Some (Mir_const.f64 x)) a
  | Ssa_format.Bool, Ssa_memory.Floats a ->
      Array.map
        (fun x ->
          Some (Mir_const.int Mir_width.W8 (if x <> 0. then 1L else 0L)))
        a
  | Ssa_format.I64, Ssa_memory.Int64s a ->
      Array.map (fun x -> Some (Mir_const.i64 x)) a
  | _ -> invalid_arg "Mir_source.ssa_cells: a format this harness does not read"

(* A structured SSA program built directly, its buffers given as SSA cells:
   the structured and CFG interpreters (unfused FMA never: Machine IR's is
   one rounding) against the generic route. *)
let check_program ?mutation ?fuel ?(fma = Mir_planning.Fma.Forbidden)
    ?(precision = Mir_planning.Precision.F64) (p : Ssa_program.t)
    ~(inputs : (int * Ssa_memory.cells) list) =
  let planning =
    Mir_planning.make ~subject:(Mir_lower.subject p) ~policy:"reference_f64"
      ~schedule:"scalar" ~precision ~lanes:(Mir_type.Lanes.of_int 1) ~fma
      ~capabilities:[]
  in
  match
    Err.payload (Mir_lower.program ?mutation ~planning:(Some planning) p)
  with
  | Error r -> Fmt.str "refused: %a" Mir_lower.Refusal.pp r
  | Ok lowered ->
      let copy = function
        | Ssa_memory.Floats a -> Ssa_memory.Floats (Array.copy a)
        | Ssa_memory.Int64s a -> Ssa_memory.Int64s (Array.copy a)
        | Ssa_memory.Ints a -> Ssa_memory.Ints (Array.copy a)
      in
      let memory () =
        List.fold_left
          (fun m (b : Ssa_buffer.t) ->
            let cells =
              match List.assoc_opt (b.Ssa_buffer.id :> int) inputs with
              | Some c -> copy c
              | None -> Ssa_memory.zeroed b
            in
            Ssa_id.Buffer.Map.add b.Ssa_buffer.id cells m)
          Ssa_id.Buffer.Map.empty p.Ssa_program.buffers
      in
      let outputs memory =
        List.filter_map
          (fun (b : Ssa_buffer.t) ->
            match
              (b.Ssa_buffer.role, Ssa_memory.find memory b.Ssa_buffer.id)
            with
            | Ssa_buffer.Output, Some c ->
                Some
                  {
                    Mir_observation.Output.source = Ssa_buffer.source b;
                    cells = ssa_cells b c;
                  }
            | _ -> None)
          p.Ssa_program.buffers
      in
      let route name run =
        let counters = Ssa_interp.Counters.create () in
        let memory = memory () in
        let status, outs =
          match run counters memory with
          | Ok () -> (Mir_observation.Status.Success, outputs memory)
          | Error f -> (Mir_observation.Status.Failure (Mir_ssa_rows.row f), [])
        in
        {
          Route.name;
          observation =
            {
              Mir_observation.status;
              outputs = outs;
              events = ssa_events counters;
            };
        }
      in
      (* the SSA interpreter reports a defect as [Invalid_argument] *)
      let structured =
        match
          route "structured" (fun counters memory ->
              match Err.payload (Ssa_interp.run ~counters p ~memory) with
              | Ok () -> Ok ()
              | Error (#Ssa_interp.failure as f) -> Error f
              | Error (`Invalid_program _) -> invalid_arg "an invalid program")
        with
        | r -> Ok r
        | exception Invalid_argument m -> Error m
      in
      let generic =
        mir_route ?fuel lowered ~input:(fun b ->
            Option.map (pack_cells b)
              (List.assoc_opt (b.Ssa_buffer.id :> int) inputs))
      in
      let values =
        List.concat_map
          (fun (o : Mir_observation.Output.t) ->
            Array.to_list
              (Array.map
                 (function
                   | Some c -> Fmt.str "%a" Mir_const.pp c | None -> "undef")
                 o.Mir_observation.Output.cells))
          generic.Route.observation.Mir_observation.outputs
      in
      Fmt.str "%s%s%s"
        (status_name generic.Route.observation)
        (if values = [] then "" else " [" ^ String.concat " " values ^ "]")
        (match structured with
        | Error m -> (
            (* a defect agrees with nothing, but only the generic route
               missing one is a finding *)
            match generic.Route.observation.Mir_observation.status with
            | Mir_observation.Status.Defect _ -> "; oracle defect: " ^ m
            | _ -> " DISAGREE oracle defect: " ^ m)
        | Ok structured -> (
            match verdict ~expected:structured ~actual:generic with
            | None -> ""
            | Some d -> " DISAGREE " ^ d))

(* One lowered case, for a later stage's harness: the generic program, the
   bytes of its bound regions, and the routes it is compared against. *)
module Case = struct
  type t = {
    lowered : Mir_lower.result;
    bound : Mir_id.Region.t -> string option;
    oracle : Route.t;  (** structured SSA *)
    generic : Route.t;
  }
end

let bound_of (lowered : Mir_lower.result) ~input region =
  List.find_map
    (fun (e : Mir_layout_map.Entry.t) ->
      if not (Mir_id.Region.equal e.Mir_layout_map.Entry.region region) then
        None
      else
        let b = e.Mir_layout_map.Entry.buffer in
        match b.Ssa_buffer.role with
        | Ssa_buffer.Input -> input b
        | Ssa_buffer.Output ->
            Some (String.make (Int64.to_int (Mir_layout_map.size e)) '\000')
        | Ssa_buffer.Scratch -> None)
    lowered.Mir_lower.layout

let case_of_plan plan ~bind =
  match Err.payload (Ssa_lower.Ssa_lower_plan.lower plan) with
  | Error e ->
      Error
        (Fmt.str "refused by source lowering: %a"
           Ssa_lower.Ssa_lower_plan.pp_error e)
  | Ok p -> (
      let resolved = Ssa_plan.resolve ~numerics:Ssa_numerics.Reference_f64 p in
      let p = resolved.Ssa_plan.program in
      match
        Err.payload
          (Mir_lower.program ~planning:(Some (Mir_lower.summary resolved)) p)
      with
      | Error r -> Error (Fmt.str "refused: %a" Mir_lower.Refusal.pp r)
      | Ok lowered ->
          let input b =
            Option.map (pack b)
              (bind (Tensor_id.of_int (b.Ssa_buffer.id :> int)))
          in
          Ok
            {
              Case.lowered;
              bound = bound_of lowered ~input;
              oracle = ssa_route "structured" plan p ~bind;
              generic = mir_route lowered ~input;
            })

(* A plan resolved for a vector target: its oracle is the plan's own, every
   vector spelled out lane by lane. *)
let case_of_planned ~target ~numerics plan ~bind =
  match Err.payload (Ssa_lower.Ssa_lower_plan.lower plan) with
  | Error e ->
      Error
        (Fmt.str "refused by source lowering: %a"
           Ssa_lower.Ssa_lower_plan.pp_error e)
  | Ok p -> (
      let resolved =
        Ssa_plan.resolve ~target ~alias:Ssa_effects.Distinct_buffers ~numerics p
      in
      match
        Err.payload
          (Mir_lower.program
             ~planning:(Some (Mir_lower.summary ~target resolved))
             resolved.Ssa_plan.program)
      with
      | Error r -> Error (Fmt.str "refused: %a" Mir_lower.Refusal.pp r)
      | Ok lowered ->
          let input b =
            Option.map (pack b)
              (bind (Tensor_id.of_int (b.Ssa_buffer.id :> int)))
          in
          Ok
            {
              Case.lowered;
              bound = bound_of lowered ~input;
              oracle = ssa_route "oracle" plan (Ssa_plan.oracle resolved) ~bind;
              generic = mir_route lowered ~input;
            })

(* The failure row a stored model record holds, decoded through the site
   table. *)
let record_row = Mir_record.status

(* The observation of a selected-stage run: status 0 is success with the
   outputs in memory; any other status reads the failure record the program
   stored in [record]. *)
let selected_observation ~(layout : Mir_layout_map.Entry.t list) ~sites ~record
    memory binding (outcome : Mir_interp.Outcome.t) events =
  let status = Mir_record.of_outcome memory binding ~sites ~record outcome in
  {
    Mir_observation.status;
    outputs =
      (match status with
      | Mir_observation.Status.Success -> mir_outputs memory binding layout
      | _ -> []);
    events;
  }

(* [planning], when given, replaces the scalar summary built from [fma] and
   [precision]: a resolved plan's ({!Mir_lower.summary}). *)
let case_of_program (p : Ssa_program.t)
    ~(inputs : (int * Ssa_memory.cells) list)
    ?(fma = Mir_planning.Fma.Forbidden)
    ?(precision = Mir_planning.Precision.F64) ?planning () =
  let planning =
    match planning with
    | Some planning -> planning
    | None ->
        Mir_planning.make ~subject:(Mir_lower.subject p) ~policy:"reference_f64"
          ~schedule:"scalar" ~precision ~lanes:(Mir_type.Lanes.of_int 1) ~fma
          ~capabilities:[]
  in
  match Err.payload (Mir_lower.program ~planning:(Some planning) p) with
  | Error r -> Error (Fmt.str "refused: %a" Mir_lower.Refusal.pp r)
  | Ok lowered ->
      let input b =
        Option.map (pack_cells b)
          (List.assoc_opt (b.Ssa_buffer.id :> int) inputs)
      in
      let copy = function
        | Ssa_memory.Floats a -> Ssa_memory.Floats (Array.copy a)
        | Ssa_memory.Int64s a -> Ssa_memory.Int64s (Array.copy a)
        | Ssa_memory.Ints a -> Ssa_memory.Ints (Array.copy a)
      in
      let memory =
        List.fold_left
          (fun m (b : Ssa_buffer.t) ->
            Ssa_id.Buffer.Map.add b.Ssa_buffer.id
              (match List.assoc_opt (b.Ssa_buffer.id :> int) inputs with
              | Some c -> copy c
              | None -> Ssa_memory.zeroed b)
              m)
          Ssa_id.Buffer.Map.empty p.Ssa_program.buffers
      in
      let counters = Ssa_interp.Counters.create () in
      let status =
        match Err.payload (Ssa_interp.run ~counters p ~memory) with
        | Ok () -> Mir_observation.Status.Success
        | Error (#Ssa_interp.failure as f) ->
            Mir_observation.Status.Failure (Mir_ssa_rows.row f)
        | Error (`Invalid_program _) ->
            Mir_observation.Status.Defect Mir_observation.Defect.Invalid_program
      in
      let outputs =
        List.filter_map
          (fun (b : Ssa_buffer.t) ->
            match
              (b.Ssa_buffer.role, Ssa_memory.find memory b.Ssa_buffer.id)
            with
            | Ssa_buffer.Output, Some c ->
                Some
                  {
                    Mir_observation.Output.source = Ssa_buffer.source b;
                    cells = ssa_cells b c;
                  }
            | _ -> None)
          p.Ssa_program.buffers
      in
      Ok
        {
          Case.lowered;
          bound = bound_of lowered ~input;
          oracle =
            {
              Route.name = "structured";
              observation =
                {
                  Mir_observation.status;
                  outputs =
                    (match status with
                    | Mir_observation.Status.Success -> outputs
                    | _ -> []);
                  events = ssa_events counters;
                };
            };
          generic = mir_route lowered ~input;
        }
