module T = Machine_model_test.Model_test
module Route = Machine_rivet_riscv32_coral.Rv32_mir_coral
module R = Machine_rivet_riscv32_mir.Rv32_mir_route.Registers
module A = Machine_model_test.Approx_fixtures

let dir = Sys.getenv "CORALNPU_DATA"
let configuration = "rvv-core-mini-highmem-axi"
let out = Sys.getenv "OUT"
let file ext = out ^ "/" ^ Sys.argv.(1) ^ ext

let flags =
  [
    "--cycles=50000000";
    "--trace_file=" ^ file ".fst";
    "--trace_select=" ^ out ^ "/plan/select";
  ]

let save bytes =
  Out_channel.with_open_bin (file ".elf") (fun oc -> output_string oc bytes)

(* One fused invocation per shape. The hand-written GELU oracles return
   binary32, so round their output to the graph signature as well. *)
let element kind fmt idx =
  let bf = fmt = "bf16" in
  let module F = Machine_model_test.Transformer_fixtures in
  let rows, hidden = List.nth [ (2, 160); (1, 67); (1, 33) ] idx in
  let fmt = if bf then Some (Payload.Fmt Payload.BF16) else None in
  let m8 = kind <> "gelu" in
  let registers, target =
    if m8 then (R.Grouped8, Ssa_ir.Ssa_target.zve32f128_m8)
    else (R.Grouped, Ssa_ir.Ssa_target.zve32f128)
  in
  let open Ssa_ir.Ssa_numerics in
  let num =
    match kind with
    | "rms" -> Simd_fp32_relaxed
    | "coarse" -> Fp32_relaxed
    | _ -> Fp32_ordered
  in
  let pipeline = A.pipeline num target in
  let build, activation, oracle =
    match kind with
    | "add" -> (F.residual_add, None, T.Fp32)
    | "rms" ->
        ( F.rms_norm_graph,
          None,
          Machine_model_test.Plan_oracle.make ~pipeline () )
    | "strict" -> (F.rms_norm_graph, None, T.Fp32)
    | "coarse" ->
        (F.tanh_gelu_mul, Some Activation_policy.Coarse, A.coarse_relaxed_oracle)
    | "approx" -> (F.tanh_gelu_mul, Some A.activation, A.oracle)
    | "gelu" -> (F.tanh_gelu_mul, None, T.Fp32)
    | _ -> invalid_arg kind
  in
  let g () = build ?fmt ~narrow:bf ~rows ~hidden () in
  let oracle =
    match oracle with
    | T.Custom f when bf && Option.is_some activation ->
        T.Custom
          (fun g c i ->
            Tensor_id.Map.mapi
              (fun id v -> T.in_format (T.sig_of g id) v)
              (f g c i))
    | other -> other
  in
  let config = { Route.Config.dir; configuration; deadline = 600.; flags } in
  T.check
    ~route:(Route.route ~registers ~on_elf:save config)
    ~fuse:true ~pipeline ?activation ~oracle ~constant:T.positive ~calls:1
    Sys.argv.(1) g

module C = Contraction
module L = Coral_layout
module V = Coralnpu_kernels.Rvv_contraction
module Asm = Machine_rivet_riscv32.Rv32_asm

let entry = "matrix_entry"

(* Direct three-pointer call, as in one_row_test. Only the callee is timed. *)
let caller d =
  Asm.module_ "matrix_caller" (fun () ->
      let i = Asm.insn and r = Asm.reg in
      [
        Asm.text;
        Asm.align 4;
        Asm.global entry;
        Asm.label entry;
        i "addi" [ r "sp"; r "sp"; Asm.imm (-16) ];
        i "sw" [ r "ra"; Asm.mem "sp" 12 ];
        i "mv" [ r "t0"; r "a0" ];
        i "lw" [ r "a0"; Asm.mem "t0" 0 ];
        i "lw" [ r "a1"; Asm.mem "t0" 4 ];
        i "lw" [ r "a2"; Asm.mem "t0" 8 ];
        i "call" [ Asm.sym (C.symbol d) ];
        i "lw" [ r "ra"; Asm.mem "sp" 12 ];
        i "addi" [ r "sp"; r "sp"; Asm.imm 16 ];
        i "li" [ r "a0"; Asm.imm 0 ];
        i "ret" [];
      ])

let get = function Ok v -> v | Error e -> failwith e

let matrix fmt shape =
  let m, k, n = Scanf.sscanf shape "%dx%dx%d" (fun m k n -> (m, k, n)) in
  let bf = fmt = "bf16" and int8 = fmt = "int8" in
  let format =
    if bf then C.Element.Bf16
    else if int8 then C.Element.I8 { a = Signed; b = Signed }
    else C.Element.F32
  in
  let d =
    let m, k, n = (Int64.of_int m, Int64.of_int k, Int64.of_int n) in
    Result.get_ok
      (Err.payload
         (C.make ~epilogue:C.Epilogue.Identity ~batch:1L ~m ~n ~k
            ~a:{ C.Operand.batch = 0L; outer = k; k = 1L }
            ~b:{ C.Operand.batch = 0L; outer = 1L; k = n }
            ~c:{ C.Output.batch = 0L; row = n; col = 1L }
            ~format ~seed:C.Seed.Zero
            ~numerics:(if int8 then C.Numerics.Ordered else Fused_sequential)))
  in
  let d =
    if bf then Result.get_ok (Err.payload (C.rebuild ~c_format:Bf16 d)) else d
  in
  let size = Int64.to_int (C.Element.bytes format)
  and width = if bf then 2 else 4 in
  let store buf i v =
    if bf then
      Bytes.set_uint16_le buf (2 * i)
        (Int32.to_int (Int32.shift_right_logical (Int32.bits_of_float v) 16))
    else
      Bytes.set_int32_le buf (4 * i)
        (if int8 then Int32.of_float v else Int32.bits_of_float v)
  in
  let operand count salt =
    let buf = Bytes.create (size * count) in
    let value i = (((i * 37) + salt) mod 17) - 8 in
    for i = 0 to count - 1 do
      if int8 then Bytes.set_int8 buf i (value i)
      else store buf i (float_of_int (value i))
    done;
    (Bytes.to_string buf, fun i -> float_of_int (value (Int64.to_int i)))
  in
  let a, ra = operand (m * k) 1 and b, rb = operand (k * n) 2 in
  (* Include the guard in the byte-for-byte comparison. *)
  let initial = String.make ((width * m * n) + 128) '\x55' in
  let expected = Bytes.of_string initial in
  C.eval d ~a:ra ~b:rb
    ~c:(fun _ -> 0.)
    ~write:(fun i -> store expected (Int64.to_int i));
  let profile =
    Err.or_raise ~pp_error:Coral_profile.pp_error
      (Coral_profile.load ~traced:true ~dir configuration)
  in
  (* Use the same executor-specific forms as the RV32 route. *)
  let allowed form =
    let open Coral_bf16_approval in
    List.exists
      (fun a -> a.Approval.form = form)
      (approvals (Identity.of_profile profile))
  in
  let mac = V.mac ~wmacc:(allowed Wmacc_vf) ~flh:(allowed Flh) d in
  let helper =
    get
      (Result.map_error Coralnpu_kernels.Kernel_refusal.to_string
         (V.module_ ~mac ~narrow_v:(allowed Narrow_v) d))
  in
  (* The package keeps B and C in RAM and only the BF16 A there. *)
  let slot home placement buf =
    {
      L.Slot.align = 16L;
      home;
      placement;
      size = Int64.of_int (String.length buf);
    }
  in
  let image =
    Err.or_raise ~pp_error:Coral_image.pp_error
      (Coral_image.build
         ~rv32_profile:
           (if bf then
              Machine_rivet_riscv32.Rv32_profile.Rv32imf_zve32f_zvfbfwma_ilp32f
            else Rv32imf_zve32f_ilp32f)
         profile ~entry
         ~kernel:[ get (caller d); helper ]
         [
           slot (if bf then Ram else Dtcm) In a;
           slot Ram In b;
           slot Ram In_out initial;
         ])
  in
  save image.Coral_image.elf;
  let result =
    Err.or_raise ~pp_error:Coral_run.Run_error.pp
      (Coral_run.run ~deadline:600. ~flags ~dir image ~bound:(fun i ->
           Some [| a; b; initial |].((i : Core.Table_slot.t :> int))))
  in
  if
    List.assoc (Core.Table_slot.of_int 2) result.Coral_run.outputs
    <> Bytes.to_string expected
  then failwith "mismatch";
  print_endline "bitwise"

let () =
  match String.split_on_char '_' Sys.argv.(1) with
  | [ "mm"; fmt; shape ] -> matrix fmt shape
  | [ kind; fmt; i ] -> element kind fmt (int_of_string i)
  | _ -> assert false
