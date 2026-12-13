(* A contraction function's prologue copy of its staged operands by the
   subsystem DMA, and the integer helpers it shares with the function's body:
   an addition of any 32-bit constant, through s3 (or the temporary [rename]
   places s3 in). *)

module A = Machine_rivet_riscv32_module.Rv32_asm
module C = Contraction
module T = Coral_transfer.Transfer_plan

type items =
  Rivet_riscv32_encode.Instruction.t Rivet_asm_core.Normalized_ast.item list

let i = A.insn
let r = A.reg
let small n = n >= -2048 && n < 2048

(* [rd += n] for any 32-bit [n]: an [addi], or through [s3]; each register
   named as [rename] places it. *)
let add_const ~rename rd n =
  let r n = r (rename n) in
  if n = 0 then []
  else if small n then [ i "addi" [ r rd; r rd; A.imm n ] ]
  else A.load_imm (rename "s3") n @ [ i "add" [ r rd; r rd; r "s3" ] ]

(* [rd = rs + n]. *)
let add_from ~rename rd rs n =
  let r n = r (rename n) in
  if small n then [ i "addi" [ r rd; r rs; A.imm n ] ]
  else A.load_imm (rename "s3") n @ [ i "add" [ r rd; r rs; r "s3" ] ]

(* The subsystem DMA engine's registers ({!Coral_dma}): base, [CTRL], [STATUS]
   and [DESC_ADDR] offsets, start, done and error bits. Restated here, since
   this library stays clear of the simulator libraries. *)
let dma_base = 0x4005_0000
let dma_ctrl = 0x00
let dma_status = 0x04
let dma_desc_addr = 0x08
let dma_start = 3
let dma_done_or_error = 6

(* The staged operands are first copied into the function's own DTCM panels
   by one DMA chain the core starts and waits for, a 16-byte-beat descriptor
   an operand it writes itself from its arguments; the panels then stand for
   the operands. A source not 16-byte aligned, or a chain that ends in error,
   leaves every operand where it is. *)
let staging esc ~share ~await ~rename (d : C.t) ~name (st : T.t) =
  let r n = r (rename n) and load_imm rd v = A.load_imm (rename rd) v in
  let add_const = add_const ~rename and add_from = add_from ~rename in
  let operands =
    List.filter_map Fun.id
      [
        (match st.T.a with
        | T.A.Copied -> Some ("a0", (T.span d `A :> int), name ^ "_a")
        | T.A.In_place | T.A.Streamed _ -> None);
        (match st.T.b with
        | T.B.Copied | T.B.Shared ->
            Some ("a1", (T.span d `B :> int), name ^ "_b")
        | T.B.In_place -> None);
      ]
  in
  (* a shared B: the chain copies its head, the core's RVV copy the rest
     beside it, in 256-byte trips (two e8 m8 groups), three quarters of it *)
  let core_b =
    match st.T.b with
    | T.B.Shared -> (T.span d `B :> int) * 3 / 4 / 256 * 256
    | T.B.Copied | T.B.In_place -> 0
  in
  let dma_size (src, size, _) = if src = "a1" then size - core_b else size in
  if operands = [] then ([], [])
  else (
    List.iter
      (fun (_, size, _) ->
        if size > 0xFF_FFF0 then
          Kernel_refusal.refuse esc Operand_past_dma_transfer)
      operands;
    let la rd sym = i "la" [ r rd; A.sym sym ] in
    let flags len = len lor (4 lsl 24) in
    let skip = name ^ "_unstaged" and wait = name ^ "_wait" in
    let pd = name ^ "_d" in
    let n = List.length operands in
    let aligned =
      match operands with
      | [ (x, _, _) ] -> [ i "andi" [ r "t0"; r x; A.imm 15 ] ]
      | _ ->
          [
            i "or" [ r "t0"; r "a0"; r "a1" ];
            i "andi" [ r "t0"; r "t0"; A.imm 15 ];
          ]
    in
    let descriptors =
      List.concat
        (List.mapi
           (fun j (src, size, panel) ->
             let o = 32 * j in
             [
               i "sw" [ r src; A.mem "t0" o ];
               la "t1" panel;
               i "sw" [ r "t1"; A.mem "t0" (o + 4) ];
             ]
             @ load_imm "t2" (flags (dma_size (src, size, panel)))
             @ [ i "sw" [ r "t2"; A.mem "t0" (o + 8) ] ]
             @
             if j = n - 1 then [ i "sw" [ r "zero"; A.mem "t0" (o + 12) ] ]
             else
               [
                 i "addi" [ r "t3"; r "t0"; A.imm (o + 32) ];
                 i "sw" [ r "t3"; A.mem "t0" (o + 12) ];
               ])
           operands)
    in
    let code =
      aligned
      @ [ i "bnez" [ r "t0"; A.sym skip ]; la "t0" pd ]
      @ descriptors
      @ [ i "fence" [] ]
      @ load_imm "t4" dma_base
      @ [
          i "sw" [ r "t0"; A.mem "t4" dma_desc_addr ];
          i "li" [ r "t5"; A.imm dma_start ];
          i "sw" [ r "t5"; A.mem "t4" dma_ctrl ];
        ]
      @ (if core_b = 0 || not share then []
         else
           let l = name ^ "_share" and head = (T.span d `B :> int) - core_b in
           add_from "t1" "a1" head
           @ [ la "t2" (name ^ "_b") ]
           @ add_const "t2" head
           @ load_imm "t3" (core_b / 256)
           @ [
               i "li" [ r "t5"; A.imm 128 ];
               i "vsetvli"
                 [
                   r "zero";
                   r "t5";
                   A.sym "e8";
                   A.sym "m8";
                   A.sym "ta";
                   A.sym "ma";
                 ];
               A.label l;
               i "vle8.v" [ r "v0"; A.mem "t1" 0 ];
               i "addi" [ r "t1"; r "t1"; A.imm 128 ];
               i "vle8.v" [ r "v8"; A.mem "t1" 0 ];
               i "addi" [ r "t1"; r "t1"; A.imm 128 ];
               i "vse8.v" [ r "v0"; A.mem "t2" 0 ];
               i "addi" [ r "t2"; r "t2"; A.imm 128 ];
               i "vse8.v" [ r "v8"; A.mem "t2" 0 ];
               i "addi" [ r "t2"; r "t2"; A.imm 128 ];
               i "addi" [ r "t3"; r "t3"; A.imm (-1) ];
               i "bnez" [ r "t3"; A.sym l ];
             ])
      @ (if not await then []
         else
           [
             A.label wait;
             i "lw" [ r "t2"; A.mem "t4" dma_status ];
             i "andi" [ r "t3"; r "t2"; A.imm dma_done_or_error ];
             i "beqz" [ r "t3"; A.sym wait ];
             i "andi" [ r "t3"; r "t2"; A.imm 4 ];
             i "bnez" [ r "t3"; A.sym skip ];
           ])
      @ List.map (fun (src, _, panel) -> la src panel) operands
      @ [ A.label skip ]
    and data =
      [ A.bss ]
      @ List.concat_map
          (fun (_, size, panel) -> [ A.align 64; A.label panel; A.zero size ])
          operands
      @ [ A.align 32; A.label pd; A.zero (32 * n) ]
    in
    (code, data))
