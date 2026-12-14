(* What a backend can do with a vector, as data: legality and cost kept apart.
   The numbers are the Loop planner's, restated because this library sees no
   Loop type; the bridge suite checks every target, precision and operation
   against {!Loop_ir.Loop_target}. *)

module Op = struct
  type t =
    | Add
    | Bool_store
    | Broadcast_load
    | Const
    | Contiguous_load
    | Contiguous_store
    | Convert_i32_load
    | Div
    | Float_max
    | Fma
    | Index_value
    | Logic
    | Neg_abs
    | Ordered_reduce
        (** a vector's lanes added into a scalar in lane order, each addition
            rounded: the strict reduction ([vfredosum]) *)
    | Round_f32
    | Select
    | Splat
    | Sqrt_trunc
    | Strided_load
    | Strided_store
    | Sub
    | Mul
    | Transcendental
    | Transcendental_sequence
    | Value_compare

  let all =
    [
      Add;
      Bool_store;
      Broadcast_load;
      Const;
      Contiguous_load;
      Contiguous_store;
      Convert_i32_load;
      Div;
      Float_max;
      Fma;
      Index_value;
      Logic;
      Neg_abs;
      Ordered_reduce;
      Round_f32;
      Select;
      Splat;
      Sqrt_trunc;
      Strided_load;
      Strided_store;
      Sub;
      Mul;
      Transcendental;
      Transcendental_sequence;
      Value_compare;
    ]

  let name = function
    | Add -> "add"
    | Bool_store -> "bool_store"
    | Broadcast_load -> "broadcast_load"
    | Const -> "const"
    | Contiguous_load -> "contiguous_load"
    | Contiguous_store -> "contiguous_store"
    | Convert_i32_load -> "convert_i32_load"
    | Div -> "div"
    | Float_max -> "float_max"
    | Fma -> "fma"
    | Index_value -> "index_value"
    | Logic -> "logic"
    | Neg_abs -> "neg_abs"
    | Ordered_reduce -> "ordered_reduce"
    | Round_f32 -> "round_f32"
    | Select -> "select"
    | Splat -> "splat"
    | Sqrt_trunc -> "sqrt_trunc"
    | Strided_load -> "strided_load"
    | Strided_store -> "strided_store"
    | Sub -> "sub"
    | Mul -> "mul"
    | Transcendental -> "transcendental"
    | Transcendental_sequence -> "transcendental_sequence"
    | Value_compare -> "value_compare"
end

type support = Native | Expanded

type t = {
  name : string;
  vector_bits : Ssa_type.Bits.t;
  precision : Ssa_numerics.Precision.t;
  lanes : Ssa_type.Lanes.t;
  inner_loops : bool;
  point_uniform : bool;
  fma : bool;
  relaxed_madd : bool;
  row_block : Ssa_blocking.Rows.t;
  fuse_reductions : bool;
  ordered_lane_combine : bool;
  overlap_tail : int64 option;
  partial_tail : Ssa_type.Lanes.t -> bool;
  row_tail : bool;
  sum_parts : Ssa_blocking.Parts.t;
  unroll : Ssa_blocking.Unroll.t;
  support : Op.t -> support;
  cost : Op.t -> float;
  at : Ssa_numerics.Precision.t -> t;
}

(* The lanes of one register in the working precision, and how many registers a
   logical vector spans. *)
let reg_lanes ~precision bits =
  (bits : Ssa_type.Bits.t :> int)
  / (Ssa_type.bits (Ssa_numerics.Precision.scalar precision) :> int)

(* What one lane costs scalar, in units of one binary64 add. A conversion
   narrows and widens (two instructions); a division or square root is slower
   than an add; a transcendental is a call; a bool store is a compare and a
   conditional. *)
let scalar_cost ~precision = function
  | Op.Add | Op.Sub | Op.Mul | Op.Neg_abs | Op.Logic | Op.Const | Op.Select
  | Op.Float_max | Op.Value_compare | Op.Splat | Op.Index_value ->
      1.
  | Op.Ordered_reduce ->
      (* one ordered add a lane *)
      1.
  | Op.Fma ->
      (* a multiply and an add when there is no fused instruction *)
      2.
  | Op.Round_f32 -> (
      (* the identity in binary32: nothing is emitted *)
      match precision with
      | Ssa_numerics.Precision.F32 -> 0.
      | Ssa_numerics.Precision.F64 -> 2.)
  | Op.Div | Op.Sqrt_trunc | Op.Bool_store -> 2.
  | Op.Broadcast_load | Op.Contiguous_load | Op.Convert_i32_load
  | Op.Strided_load ->
      1.
  | Op.Contiguous_store | Op.Strided_store -> 1.
  | Op.Transcendental | Op.Transcendental_sequence -> 8.

(* Extract a lane, operate on it, put the result back: the overhead an expanded
   lane pays on top of its scalar operation. *)
let expansion_overhead = 1.

(* The logical lanes the vectorizer plans for: four binary64 lanes (two 128-bit
   registers) and, in binary32, [f32_lanes] = 16 (four registers). Sixteen
   independent output cells per block is what hides the latency of each cell's
   own sequential sum: measured on native NEON, eight lanes gave 1.5x over
   scalar binary64 on a dense matvec and sixteen 2.9x (see the fp32 design
   record). *)
let rec make ?(inner_loops = fun _ -> true) ?(point_uniform = false)
    ?(fma = false) ?(fuse_reductions = false) ?(ordered_lane_combine = false)
    ?(relaxed_madd = false) ?overlap_tail ?(partial_tail = fun _ -> false)
    ?(row_block = Ssa_blocking.Rows.of_int 1) ?(row_tail = false)
    ?(sum_parts = Ssa_blocking.Parts.of_int 4)
    ?(unroll = Ssa_blocking.Unroll.of_int 1) ~name ~vector_bits ~f64_lanes
    ~f32_lanes ~native ~native_cost precision =
  let lanes =
    match precision with
    | Ssa_numerics.Precision.F32 -> f32_lanes
    | Ssa_numerics.Precision.F64 -> f64_lanes
  in
  let support op = if native op then Native else Expanded in
  let cost op =
    match support op with
    | Native -> native_cost ~precision ~lanes op
    | Expanded ->
        float_of_int lanes *. (scalar_cost ~precision op +. expansion_overhead)
  in
  let name =
    match precision with
    | Ssa_numerics.Precision.F32 -> name ^ "+f32"
    | Ssa_numerics.Precision.F64 -> name
  in
  {
    name;
    vector_bits;
    precision;
    lanes = Ssa_type.Lanes.of_int lanes;
    inner_loops = inner_loops precision;
    point_uniform;
    fma;
    relaxed_madd;
    fuse_reductions;
    ordered_lane_combine;
    overlap_tail;
    partial_tail;
    row_block;
    row_tail;
    sum_parts;
    unroll;
    support;
    cost;
    at =
      (fun p ->
        make ~inner_loops ~point_uniform ~fma ~fuse_reductions
          ~ordered_lane_combine ~relaxed_madd ?overlap_tail ~partial_tail
          ~row_block ~row_tail ~sum_parts ~unroll
          ~name:
            (match precision with
            | Ssa_numerics.Precision.F32 ->
                String.sub name 0 (String.length name - 4)
            | Ssa_numerics.Precision.F64 -> name)
          ~vector_bits ~f64_lanes ~f32_lanes ~native ~native_cost p);
  }

(* A native operation is one instruction per register a logical vector spans,
   at the unit cost listed (a conversion is two instructions, a division or
   square root slower than an add; a binary32 load or store converts nothing). *)
let native_cost ~vector_bits ~precision ~lanes op =
  let regs = float_of_int (lanes / reg_lanes ~precision vector_bits) in
  let convert =
    match precision with
    | Ssa_numerics.Precision.F32 -> 1.
    | Ssa_numerics.Precision.F64 -> 2.
  in
  match op with
  | Op.Add | Op.Sub | Op.Mul | Op.Neg_abs | Op.Logic | Op.Const | Op.Select
  | Op.Float_max | Op.Value_compare | Op.Fma | Op.Ordered_reduce ->
      regs
  | Op.Div | Op.Sqrt_trunc -> 2. *. regs
  | Op.Round_f32 -> (
      match precision with
      | Ssa_numerics.Precision.F32 -> 0.
      | Ssa_numerics.Precision.F64 -> 2. *. regs)
  | Op.Contiguous_load | Op.Convert_i32_load | Op.Contiguous_store ->
      convert *. regs
  | Op.Broadcast_load | Op.Splat | Op.Index_value -> regs +. 1.
  | Op.Transcendental_sequence ->
      (* the binary32 sequence once per register, at a scalar call's price *)
      8. *. regs
  | Op.Bool_store | Op.Strided_load | Op.Strided_store | Op.Transcendental ->
      (* never native *)
      scalar_cost ~precision op

(* An ordered reduction is a chain of lane extracts and adds unless the target
   reduces in order itself: only Zve32f ([vfredosum.vs], measured on Coral's
   RVV core at 3.2 cycles an element against the scalar chain's 15). *)
let native = function
  | Op.Bool_store | Op.Ordered_reduce | Op.Strided_load | Op.Strided_store
  | Op.Transcendental ->
      false
  | _ -> true

let wasm128 =
  let vector_bits = Ssa_type.Bits.of_int 128 in
  make ~name:"wasm128" ~vector_bits ~f64_lanes:4 ~f32_lanes:16 ~native
    ~native_cost:(fun ~precision ~lanes op ->
      native_cost ~vector_bits ~precision ~lanes op)
    Ssa_numerics.Precision.F64

let wasm128_relaxed =
  let base = wasm128 in
  let rec relaxed (t : t) =
    {
      t with
      name = t.name ^ "+relaxed";
      relaxed_madd = true;
      at = (fun p -> relaxed (t.at p));
    }
  in
  relaxed base

let neon ~f32_lanes ~name =
  let vector_bits = Ssa_type.Bits.of_int 128 in
  (* Nested vector loops lose on native binary64 (measured) and win in
     binary32, where sixteen independent cells hide each sum's latency. *)
  make
    ~inner_loops:(function
      | Ssa_numerics.Precision.F32 -> true | Ssa_numerics.Precision.F64 -> false)
    ~point_uniform:true ~fma:true
    ~row_block:(Ssa_blocking.Rows.of_int 2)
    ~row_tail:true ~name ~vector_bits ~f64_lanes:4 ~f32_lanes ~native
    ~native_cost:(fun ~precision ~lanes op ->
      native_cost ~vector_bits ~precision ~lanes op)
    Ssa_numerics.Precision.F64

(* RISC-V's embedded vector profile with binary32 elements (Zve32f) at VLEN
   128, as on Coral NPU: four binary32 lanes a register, sixteen logical lanes.
   A strided access is one instruction ([vlse32.v], [vsse32.v]), priced at
   twice a contiguous one; a fused multiply-add is guaranteed ([vfmacc]).
   There are no binary64 vector elements, so at binary64 every operation is
   expanded and nothing vectorizes. Not measured: qemu's timing means nothing
   for an RV32 core, so the planning numbers are neon128's binary32 ones until
   the Coral NPU simulators measure them. *)
let zve32f ?(partial = false) ?sum_parts ~f32_lanes ~unroll ~name () =
  let vector_bits = Ssa_type.Bits.of_int 128 in
  let native = function
    | Op.Bool_store | Op.Transcendental -> false
    | _ -> true
  in
  let native_cost ~precision ~lanes op =
    match op with
    | Op.Strided_load | Op.Strided_store ->
        2. *. float_of_int (lanes / reg_lanes ~precision vector_bits)
    | op -> native_cost ~vector_bits ~precision ~lanes op
  in
  let rec binary32_only (t : t) =
    match t.precision with
    | Ssa_numerics.Precision.F32 ->
        { t with at = (fun p -> binary32_only (t.at p)) }
    | Ssa_numerics.Precision.F64 ->
        {
          t with
          inner_loops = false;
          support = (fun _ -> Expanded);
          cost =
            (fun op ->
              float_of_int (Ssa_type.Lanes.to_int t.lanes)
              *. (scalar_cost ~precision:t.precision op +. expansion_overhead));
          at = (fun p -> binary32_only (t.at p));
        }
  in
  binary32_only
    (make
       ~inner_loops:(function
         | Ssa_numerics.Precision.F32 -> true
         | Ssa_numerics.Precision.F64 -> false)
       ~fma:true ~fuse_reductions:true ~ordered_lane_combine:true
       ~overlap_tail:(Int64.of_int (f32_lanes / 8))
       ~partial_tail:(fun rest ->
         let n = Ssa_type.Lanes.to_int rest in
         partial && n >= 2 && not (List.mem n [ 4; 8; 16 ]))
       ~row_block:(Ssa_blocking.Rows.of_int 2)
       ?sum_parts ~unroll ~name ~vector_bits ~f64_lanes:4 ~f32_lanes ~native
       ~native_cost Ssa_numerics.Precision.F64)

let neon128 = neon ~f32_lanes:16 ~name:"neon128"
let neon128_x32 = neon ~f32_lanes:32 ~name:"neon128_x32"

let zve32f128 =
  zve32f ~f32_lanes:16
    ~unroll:(Ssa_blocking.Unroll.of_int 2)
    ~name:"zve32f128" ()

let zve32f128_x32 =
  zve32f ~f32_lanes:32
    ~unroll:(Ssa_blocking.Unroll.of_int 1)
    ~name:"zve32f128_x32" ()

let zve32f128_m8 =
  zve32f ~partial:true
    ~sum_parts:(Ssa_blocking.Parts.of_int 1)
    ~f32_lanes:32
    ~unroll:(Ssa_blocking.Unroll.of_int 1)
    ~name:"zve32f128_m8" ()

let rec scalar =
  {
    name = "scalar";
    vector_bits = Ssa_type.Bits.of_int 64;
    precision = Ssa_numerics.Precision.F64;
    lanes = Ssa_type.Lanes.of_int 1;
    inner_loops = false;
    point_uniform = false;
    fma = false;
    relaxed_madd = false;
    fuse_reductions = false;
    ordered_lane_combine = false;
    overlap_tail = None;
    partial_tail = (fun _ -> false);
    row_block = Ssa_blocking.Rows.of_int 1;
    row_tail = false;
    sum_parts = Ssa_blocking.Parts.of_int 1;
    unroll = Ssa_blocking.Unroll.of_int 1;
    support = (fun _ -> Expanded);
    cost =
      (fun op ->
        scalar_cost ~precision:Ssa_numerics.Precision.F64 op
        +. expansion_overhead);
    at = (fun _ -> scalar);
  }

let rec forced t =
  {
    t with
    name = t.name ^ "+forced";
    cost = (fun _ -> 0.);
    at = (fun p -> forced (t.at p));
  }

let rec with_inner_loops inner_loops t =
  { t with inner_loops; at = (fun p -> with_inner_loops inner_loops (t.at p)) }

let rec with_point_uniform point_uniform t =
  {
    t with
    point_uniform;
    at = (fun p -> with_point_uniform point_uniform (t.at p));
  }

let rec with_row_block row_block t =
  { t with row_block; at = (fun p -> with_row_block row_block (t.at p)) }

let rec with_unroll unroll t =
  { t with unroll; at = (fun p -> with_unroll unroll (t.at p)) }

(* A backend that applies a binary32 transcendental sequence lane by lane, as
   the C emitter does: each lane is moved out, through the scalar sequence and
   back, two moves a lane on top of it, where a native sequence is one per
   register. Measured on softmax's fill loop (exp of each element into a
   scratch row): vectorized under the native price it ran 4-9% slower than
   scalar on C. *)
let rec lanewise_sequences t =
  let lanes = float_of_int (Ssa_type.Lanes.to_int t.lanes) in
  {
    t with
    support =
      (function Op.Transcendental_sequence -> Expanded | op -> t.support op);
    cost =
      (function
      | Op.Transcendental_sequence as op ->
          lanes *. (scalar_cost ~precision:t.precision op +. 2.)
      | op -> t.cost op);
    at = (fun p -> lanewise_sequences (t.at p));
  }

let f32 t = t.at Ssa_numerics.Precision.F32
let all = [ neon128; scalar; wasm128; wasm128_relaxed; zve32f128 ]

let profitable t body =
  let vector =
    List.fold_left
      (fun acc (op, n) -> acc +. (Int64.to_float n *. t.cost op))
      0. body
  in
  let scalar =
    List.fold_left
      (fun acc (op, n) ->
        acc +. (Int64.to_float n *. scalar_cost ~precision:t.precision op))
      0. body
  in
  vector < float_of_int (Ssa_type.Lanes.to_int t.lanes) *. scalar
