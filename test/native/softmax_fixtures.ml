(* Softmax graphs and inputs for comparing [Reduce.Softmax.Computation]'s two
   definitions on every backend. The graph built under [Kernel.Limits.default]
   takes the reused exponential; under [recompute_limits] the same graph falls
   back to the original form, whose two scalar locals are all two slots hold.

   Shapes are rows x columns on W x C, as the Coral fixtures name them: over C
   a key is one of the rows, over W one of the columns. *)

let recompute_limits =
  let d = Kernel.Limits.default in
  Err.or_raise ~pp_error:Kernel.Limits.pp_error
    (Kernel.Limits.create ~max_size:d.max_size ~max_depth:d.max_depth
       ~max_values:d.max_values ~max_dep_depth:d.max_dep_depth
       ~max_inputs:d.max_inputs ~max_outputs:d.max_outputs
       ~max_extent:d.max_extent ~max_numel:d.max_numel ~max_bytes:d.max_bytes
       ~max_local_slots:2 ~max_scan_state:d.max_scan_state
       ~max_scan_updates_per_key:d.max_scan_updates_per_key
       ~max_scan_updates_total:d.max_scan_updates_total)

type fixture = { name : string; axis : Axis.t; rows : int; columns : int }

let fixture axis rows columns =
  {
    name = Fmt.str "softmax over %a %dx%d" Axis.pp axis rows columns;
    axis;
    rows;
    columns;
  }

(* the Coral sizes, then the singleton axes ([csatv2]'s is C = 1) *)
let fixtures =
  List.concat_map
    (fun axis ->
      List.map (fun (r, c) -> fixture axis r c) [ (16, 16); (16, 64); (16, 67) ])
    [ Axis.C; Axis.W ]
  @ [ fixture Axis.C 16 1; fixture Axis.W 1 16 ]

let graph f () =
  Graph_fixtures.build f.name
    Graph_builder.(
      let* x = input ~shape:(Graph_fixtures.s 1 1 1 1 f.rows f.columns) () in
      softmax { Reduce.Softmax.axis = f.axis } x)

(* A quiet NaN with a payload, of either sign: binary32 bits, so a payload a
   backend preserves survives the f32 input. *)
let nan_payload ~negative =
  Int32.float_of_bits (if negative then 0xFFC0_1234l else 0x7FC5_4321l)

let max_f32 = Int32.float_of_bits 0x7F7F_FFFFl
let min_subnormal = Int32.float_of_bits 1l

(* One row pattern per key, cycling: [k] is the position along the axis, [n]
   its extent. *)
let stress_row key k n =
  match key mod 8 with
  | 0 -> float_of_int ((k mod 9) - 4) /. 2.
  | 1 -> if k mod 3 = 0 then 2. else float_of_int (k mod 3) (* repeated max *)
  | 2 -> [| max_f32; -.max_f32; 88.; -104.; min_subnormal; 1e30 |].(k mod 6)
  | 3 -> if k = n / 2 then infinity else float_of_int k
  | 4 -> if k mod 2 = 0 then neg_infinity else float_of_int (k mod 5)
  | 5 -> if k mod 2 = 0 then 0. else -0.
  | 6 ->
      if k = 0 then nan_payload ~negative:false
      else if k = n - 1 then nan_payload ~negative:true
      else float_of_int k
  | _ -> neg_infinity (* all -inf: every output NaN *)

let stress f (sg : Tensor_sig.t) =
  Tensor.materialize sg.Tensor_sig.shape (fun c ->
      let w = (Vec6.get c Axis.W :> int) and col = (Vec6.get c Axis.C :> int) in
      match f.axis with
      | Axis.C -> stress_row w col f.columns
      | _ -> stress_row col w f.rows)

(* Values that vary in sign and size, as the machine-model suites' own. *)
let ordinary ~salt (sg : Tensor_sig.t) =
  Tensor.materialize sg.Tensor_sig.shape (fun c ->
      let k = (Vec6.offset sg.Tensor_sig.shape c :> int) + salt in
      float_of_int ((k mod 9) - 4) /. 2.)

let inputs f = [ ("ordinary", ordinary ~salt:1); ("stress", stress f) ]

(* Exact binary32 bits, NaN payloads and signs included. *)
let bits (Tensor.Tensor t as packed) =
  List.rev
    (Vec6.fold_coords t.Tensor.shape ~init:[] ~f:(fun acc c ->
         Int32.bits_of_float (Tensor.read packed c) :: acc))

(* The same bits with every NaN one value: for a target whose NaN results are
   its own canonical NaN. *)
let portable_bits t =
  List.map
    (fun b -> if Float.is_nan (Int32.float_of_bits b) then 0x7FC0_0000l else b)
    (bits t)

let inputs_of g input =
  List.map
    (fun id -> (id, input (Tensor_id.Map.find id g.Graph_ir.Graph.tensors)))
    g.Graph_ir.Graph.inputs

(* Every fixture and input through one backend: [run ~limits g ~inputs] is its
   invocation count and outputs from the bundle built under [limits], and
   [expected g ~inputs] the oracle of the original definition. [same] compares
   the two definitions' outputs bit for bit, NaN payloads included; [oracle]
   the reused one's with the oracle, every NaN one value. *)
let check ?(fixtures = fixtures) ~run ~expected label =
  List.iter
    (fun f ->
      List.iter
        (fun (input_name, input) ->
          let g = graph f () in
          let inputs = inputs_of g input in
          match
            ( run ~limits:Kernel.Limits.default g ~inputs,
              run ~limits:recompute_limits g ~inputs )
          with
          | Ok (calls, r), Ok (_, o) ->
              Fmt.pr "%s, %s, %s (%d invocations): same %b, oracle %b@." label
                f.name input_name calls
                (List.map bits r = List.map bits o)
                (List.map portable_bits r
                = List.map portable_bits (expected g ~inputs))
          | Error e, _ | _, Error e ->
              Fmt.pr "%s, %s, %s: %s@." label f.name input_name e)
        (inputs f))
    fixtures
