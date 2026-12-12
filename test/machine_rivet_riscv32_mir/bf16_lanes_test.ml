(* Every lane of the native bfloat16 store ([Vse_bf16]) through the route's own
   emission under qemu at VLEN 128: a binary32 add of [n] cells stored as
   bfloat16, 32 lanes under groups of eight (m8), 16 under groups of four (m4),
   and 33 under m8 (one full group and a one-element expanded tail), with and
   without the NaN fixup. Every lane's value is distinct, and the output is
   flanked on both sides by sentinel halfwords that must survive. The m8 store
   run at VL 31 leaves its last lane's sentinel, and is caught. *)

module T = Machine_model_test.Model_test
module M = Machine_model.Mir_model
module R = Machine_rivet_riscv32_mir.Rv32_mir_route
module H = Machine_rivet_riscv32.Rv32_harness
module U = Core.Storage_units
module F = Machine_ir.Mir_bf16
module Form = Machine_rivet_riscv32_mir.Rv32_mir_form
module Census = Machine_rivet_riscv32_mir.Rv32_mir_census
module Table = Machine_rivet_common.Rivet_table

let ( let* ) = Result.bind
let sentinel = 0xDEAD

(* the sentinel bytes on each side of the output *)
let guard = 16
let sure r = Err.or_raise ~pp_error:U.pp_error r
let bytes_of (s : H.slot) = Int64.to_int (U.Byte_size.to_int64 s.H.size)

let resize (s : H.slot) n =
  { s with H.size = sure (U.Byte_size.of_int64 (Int64.of_int n)) }

let round16 n = (n + 15) / 16 * 16

(* Cell [e]'s binary32 bits: four bfloat16 steps apart, the low half cycling
   through exact, ties to even (down and up), below and above half. *)
let input_bits e =
  let k, low =
    List.nth
      [
        (0, 0x0000);
        (0, 0x8000);
        (1, 0x8000);
        (0, 0x7FFF);
        (1, 0x8001);
        (0, 0xC000);
      ]
      (e mod 6)
  in
  0x3F80_0000 + (e lsl 18) + (k lsl 16) + low

(* [x + x] rounded to nearest even as bfloat16: twice a normal value is exact,
   one more in the exponent *)
let expected e =
  let r = input_bits e + 0x0080_0000 in
  (r + 0x7FFF + ((r lsr 16) land 1)) lsr 16

let halves n f =
  let b = Bytes.create (2 * n) in
  List.iter (fun e -> Bytes.set_uint16_le b (2 * e) (f e)) (List.init n Fun.id);
  Bytes.to_string b

let inputs n =
  let b = Bytes.create (4 * n) in
  List.iter
    (fun e -> Bytes.set_int32_le b (4 * e) (Int32.of_int (input_bits e)))
    (List.init n Fun.id);
  Bytes.to_string b

let planned target =
  Ssa_backends.Pipeline.Planned
    { numerics = Ssa_ir.Ssa_numerics.Fp32_ordered; target }

let graph n () =
  Machine_model_test.Transformer_fixtures.residual_add ~narrow:true ~rows:1
    ~hidden:n ()

(* The one kernel of [x + x] over [n] cells, published under [registers] with
   [bf16] approved, and the region it stores. *)
let published ~bf16 ~registers ~target n =
  let* m =
    Result.map_error
      (fun _ -> "refused")
      (M.prepare
         ~route:(R.route ~approvals:(R.Approvals.Synthetic bf16) ~registers ())
         ~pipeline:(planned target)
         (T.bundle (graph n ())))
  in
  match M.kernel_views m with
  | [ v ] -> (
      let* p =
        R.publish ~bf16 ~registers ~allocation:R.Allocation.Scanned
          ~sites:(M.sites v.M.Kernel_view.invocation)
          v.M.Kernel_view.program
      in
      match v.M.Kernel_view.outputs with
      | [ out ] -> Ok (p, out)
      | _ -> Error "not one output")
  | _ -> Error "not one kernel"

(* The table's slots, the output's own grown by the after guard and the
   output-file slot before it by the before guard, so both sides come back. *)
let guarded_slots (p : R.published) out =
  let table = Machine_rivet_riscv32_mir.Rv32_mir_module.slots p.R.artifact in
  let* slots = R.harness_slots ~record:p.R.record p.R.artifact in
  let indexed =
    List.mapi (fun k (t, s) -> (k, t, s)) (List.combine table slots)
  in
  let* k_out =
    match
      List.find_opt
        (fun (_, (t : Table.slot), _) ->
          Machine_ir.Mir_id.Region.equal t.Table.region out)
        indexed
    with
    | Some (k, _, _) -> Ok k
    | None -> Error "the output has no slot"
  in
  let* k_before =
    match
      List.rev
        (List.filter
           (fun (k, _, (s : H.slot)) ->
             k < k_out && s.H.placement = H.Placement.Out)
           indexed)
    with
    | (k, _, _) :: _ -> Ok k
    | [] -> Error "nothing precedes the output in the output file"
  in
  let grown =
    List.map
      (fun (k, _, s) ->
        if k = k_out then resize s (bytes_of s + guard)
        else if k = k_before then resize s (round16 (bytes_of s) + guard)
        else s)
      indexed
  in
  (* the before guard must end where the output starts *)
  let* lay = H.layout grown in
  let at k = U.Byte_offset.to_int64 (snd (List.nth lay.H.slots k)) in
  let before_end =
    Int64.add (at k_before) (Int64.of_int (bytes_of (List.nth grown k_before)))
  in
  if before_end <> at k_out then Error "the guard does not reach the output"
  else Ok (k_out, k_before, grown, table)

type verdict = { wrong : (int * int) list; before : bool; after : bool }

(* One run: the inputs [x], the output and both guards sentinels. *)
let run ?mutation ~bf16 ~registers ~target n =
  let* p, out = published ~bf16 ~registers ~target n in
  let* k_out, k_before, slots, table = guarded_slots p out in
  let* m =
    Result.map_error
      (Fmt.str "%a" Form.Refusal.pp)
      (Err.payload
         (Machine_rivet_riscv32_mir.Rv32_mir_module.of_artifact ?mutation
            p.R.artifact))
  in
  let* h = R.helpers ~bf16 p.R.artifact in
  let* prepared =
    H.prepare
      ~profile:(R.image_profile p.R.artifact h)
      ~entry:Table.entry ~kernel:(m :: h.R.Helpers.modules) slots
  in
  let sentinels bytes = halves (bytes / 2) (fun _ -> sentinel) in
  let size k = bytes_of (List.nth slots k) in
  let bound k =
    let k = (k : Core.Table_slot.t :> int) in
    let own =
      match (List.nth table k).Table.section with
      | Machine_model.Mir_artifact.Section.Bound when k <> k_out -> inputs n
      | _ -> ""
    in
    if k = k_out then Some (sentinels (size k))
    else if k = k_before then
      Some
        (own
        ^ String.make (size k - guard - String.length own) '\000'
        ^ sentinels guard)
    else if own = "" then None
    else Some own
  in
  let* o = H.run ~cpu:(Bf16_native_test.cpu 128) prepared ~bound in
  let got k = List.assoc (Core.Table_slot.of_int k) o.H.outputs in
  let output = got k_out and before = got k_before in
  let all_sentinels s = String.equal s (sentinels (String.length s)) in
  Ok
    {
      wrong =
        List.filter_map
          (fun e ->
            let g = String.get_uint16_le output (2 * e) in
            if g = expected e then None else Some (e, g))
          (List.init n Fun.id);
      before =
        all_sentinels (String.sub before (String.length before - guard) guard);
      after = all_sentinels (String.sub output (2 * n) guard);
    }

let pp_verdict fmt = function
  | Error e -> Fmt.string fmt e
  | Ok { wrong; before; after } ->
      Fmt.pf fmt "%s, before %s, after %s"
        (match wrong with
        | [] -> "every lane"
        | w ->
            String.concat ", "
              (List.map
                 (fun (e, g) ->
                   Fmt.str "lane %d %04x (expected %04x)" e g (expected e))
                 w))
        (if before then "kept" else "overwritten")
        (if after then "kept" else "overwritten")

(* The store's native narrowings and halfword stores in the emitted code. *)
let census ~bf16 ~registers ~target n =
  match published ~bf16 ~registers ~target n with
  | Error e -> e
  | Ok (p, _) -> (
      match Err.payload (Census.of_artifact p.R.artifact) with
      | Error r -> Fmt.str "%a" Form.Refusal.pp r
      | Ok c ->
          let count m =
            Option.value ~default:0 (List.assoc_opt m c.Census.Census.vector)
          in
          Fmt.str "%a, vfncvtbf16 %d, vse16 %d" F.Forms.pp
            (R.bf16_forms p.R.artifact)
            (count "vfncvtbf16.f.f.w") (count "vse16.v"))

let cases =
  [
    ("m8, 32 lanes", R.Registers.Grouped8, Ssa_ir.Ssa_target.zve32f128_m8, 32);
    ("m4, 16 lanes", R.Registers.Grouped, Ssa_ir.Ssa_target.zve32f128, 16);
    ("m8, 33 lanes", R.Registers.Grouped8, Ssa_ir.Ssa_target.zve32f128_m8, 33);
    ("m8, 35 lanes", R.Registers.Grouped8, Ssa_ir.Ssa_target.zve32f128_m8, 35);
  ]

let narrowings = [ F.Form.Narrow_v; F.Form.Narrow_v_nan_fixup ]

let%expect_test "every lane of the native bfloat16 store" =
  List.iter
    (fun (name, registers, target, n) ->
      List.iter
        (fun form ->
          let bf16 = F.Forms.of_list [ form ] in
          Fmt.pr "%s, %a: %s@.  %a@." name F.Form.pp form
            (census ~bf16 ~registers ~target n)
            pp_verdict
            (run ~bf16 ~registers ~target n))
        narrowings)
    cases;
  [%expect
    {|
    m8, 32 lanes, narrow_v: [narrow_v], vfncvtbf16 1, vse16 1
      every lane, before kept, after kept
    m8, 32 lanes, narrow_v_nan_fixup: [narrow_v_nan_fixup], vfncvtbf16 1, vse16 1
      every lane, before kept, after kept
    m4, 16 lanes, narrow_v: [narrow_v], vfncvtbf16 1, vse16 1
      every lane, before kept, after kept
    m4, 16 lanes, narrow_v_nan_fixup: [narrow_v_nan_fixup], vfncvtbf16 1, vse16 1
      every lane, before kept, after kept
    m8, 33 lanes, narrow_v: [narrow_v], vfncvtbf16 1, vse16 1
      every lane, before kept, after kept
    m8, 33 lanes, narrow_v_nan_fixup: [narrow_v_nan_fixup], vfncvtbf16 1, vse16 1
      every lane, before kept, after kept
    m8, 35 lanes, narrow_v: [narrow_v], vfncvtbf16 2, vse16 2
      every lane, before kept, after kept
    m8, 35 lanes, narrow_v_nan_fixup: [narrow_v_nan_fixup], vfncvtbf16 2, vse16 2
      every lane, before kept, after kept |}]

let%expect_test "the m8 store at VL 31 is caught" =
  List.iter
    (fun (name, registers, target, n) ->
      Fmt.pr "%s: %a@." name pp_verdict
        (run ~mutation:Form.Mutation.Bf16_short_vl
           ~bf16:(F.Forms.of_list [ F.Form.Narrow_v ])
           ~registers ~target n))
    cases;
  [%expect
    {|
    m8, 32 lanes: lane 31 dead (expected 407c), before kept, after kept
    m4, 16 lanes: every lane, before kept, after kept
    m8, 33 lanes: lane 31 dead (expected 407c), before kept, after kept
    m8, 35 lanes: lane 31 dead (expected 407c), before kept, after kept |}]

(* A partial tail run at the whole group's length: its store writes the cells
   past the output. *)
let%expect_test "a partial tail at VL 32 is caught" =
  List.iter
    (fun (name, registers, target, n) ->
      Fmt.pr "%s: %a@." name pp_verdict
        (run ~mutation:Form.Mutation.Partial_full_vl
           ~bf16:(F.Forms.of_list [ F.Form.Narrow_v ])
           ~registers ~target n))
    cases;
  [%expect
    {|
    m8, 32 lanes: every lane, before kept, after kept
    m4, 16 lanes: every lane, before kept, after kept
    m8, 33 lanes: every lane, before kept, after kept
    m8, 35 lanes: every lane, before kept, after overwritten |}]
