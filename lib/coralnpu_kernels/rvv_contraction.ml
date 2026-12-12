module A = Machine_rivet_riscv32_module.Rv32_asm
module C = Contraction

module Mutation = struct
  type t =
    | A_row_stride
    | Aliased_ring
    | Bias_pointer_clobbered
    | Bias_skipped
    | C_current_half
    | No_ring_wait
    | No_share
    | No_wait
    | Pair_skew
    | Pair_tail
    | Seed_zeroed
    | Tail_vl
    | Unboxed_scalar
end

module Mac = struct
  type t = Widened | Wmacc_vf | Wmacc_vf_flh

  let name = function
    | Widened -> "widened"
    | Wmacc_vf -> "wmacc_vf"
    | Wmacc_vf_flh -> "wmacc_vf_flh"
end

let symbol = C.symbol
let i = A.insn
let r = A.reg

(* A byte offset of [n] elements of [size] bytes (binary32 by default) as an
   [int], refused past 31 bits. *)
let bytes esc ?(size = 4L) (n : int64) =
  let b = Int64.mul size n in
  if Int64.compare b 0x7FFF_FFFFL > 0 then
    Kernel_refusal.refuse esc Offset_past_31_bits
  else Int64.to_int b

let small n = n >= -2048 && n < 2048

(* [rd += n] for any 32-bit [n]: an [addi], or through [s3]. *)
let add_const rd n =
  if n = 0 then []
  else if small n then [ i "addi" [ r rd; r rd; A.imm n ] ]
  else A.load_imm "s3" n @ [ i "add" [ r rd; r rd; r "s3" ] ]

(* [rd = rs + n]. *)
let add_from rd rs n =
  if small n then [ i "addi" [ r rd; r rs; A.imm n ] ]
  else A.load_imm "s3" n @ [ i "add" [ r rd; r rs; r "s3" ] ]

let tile = 32

(* The subsystem DMA engine's registers ({!Coral_dma}): base, [CTRL], [STATUS]
   and [DESC_ADDR] offsets, start, done and error bits. Restated here, since
   this library stays clear of the simulator libraries. *)
let dma_base = 0x4005_0000
let dma_ctrl = 0x00
let dma_status = 0x04
let dma_desc_addr = 0x08
let dma_start = 3
let dma_done_or_error = 6

module T = Coral_transfer.Transfer_plan

(* The operands' placement under [plan] (in place without one), its
   descriptor checked. *)
let stage_of esc ?plan (d : C.t) =
  match plan with
  | None -> T.in_place
  | Some w ->
      if C.name (T.Witness.contraction w) <> C.name d then
        Kernel_refusal.refuse esc Transfer_plan_mismatch;
      T.Witness.plan w

(* Zvfbfwma's multiply-add takes a fused bfloat16 product whose A is not
   streamed: the ring owns s5, which holds the NaN box. *)
let wmacc_fits (d : C.t) (stage : T.t) =
  d.C.format = C.Element.Bf16
  && d.C.numerics = C.Numerics.Fused_sequential
  &&
  match stage.T.a with
  | T.A.Copied | T.A.In_place -> true
  | T.A.Streamed _ -> false

let mac ~wmacc ~flh ?plan d =
  match
    Kernel_refusal.generate (fun esc -> wmacc_fits d (stage_of esc ?plan d))
  with
  | Ok true when wmacc -> if flh then Mac.Wmacc_vf_flh else Mac.Wmacc_vf
  | Ok _ | Error _ -> Mac.Widened

(* The staged operands are first copied into the function's own DTCM panels
   by one DMA chain the core starts and waits for, a 16-byte-beat descriptor
   an operand it writes itself from its arguments; the panels then stand for
   the operands. A source not 16-byte aligned, or a chain that ends in error,
   leaves every operand where it is. *)
let staging esc ?mutation (d : C.t) ~name (st : T.t) =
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
             @ A.load_imm "t2" (flags (dma_size (src, size, panel)))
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
      @ A.load_imm "t4" dma_base
      @ [
          i "sw" [ r "t0"; A.mem "t4" dma_desc_addr ];
          i "li" [ r "t5"; A.imm dma_start ];
          i "sw" [ r "t5"; A.mem "t4" dma_ctrl ];
        ]
      @ (if core_b = 0 || mutation = Some Mutation.No_share then []
         else
           let l = name ^ "_share" and head = (T.span d `B :> int) - core_b in
           add_from "t1" "a1" head
           @ [ la "t2" (name ^ "_b") ]
           @ add_const "t2" head
           @ A.load_imm "t3" (core_b / 256)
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
      @ (if mutation = Some Mutation.No_wait then []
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

let items esc ?mutation ?plan ?(narrow_v = false) ~mac (d : C.t) () =
  let stage = stage_of esc ?plan d in
  let wmacc, flh =
    match mac with
    | Mac.Widened -> (false, false)
    | Mac.Wmacc_vf | Mac.Wmacc_vf_flh ->
        if not (wmacc_fits d stage) then
          Kernel_refusal.refuse esc
            (Invariant "Zvfbfwma's multiply-add for a product it does not fit");
        (true, mac = Mac.Wmacc_vf_flh)
  in
  (* a seeded product starts each row from C's cells, loaded where they are:
     the accumulators of a bfloat16 or an integer product are C's 32-bit
     words, or a bfloat16 C's halfwords widened; with C by the DMA the ring's
     chains carry each block's C in too *)
  let seeded = d.C.seed = C.Seed.Tensor in
  let bf16_c = d.C.c_format = C.C_format.Bf16 in
  let c_size = C.c_bytes d in
  (* a bias by row is indexed by the row, which a streamed block restarts *)
  (match (d.C.epilogue, stage.T.a) with
  | C.Epilogue.Bias_row _, T.A.Streamed _ ->
      Kernel_refusal.refuse esc Epilogue_unsupported
  | C.Epilogue.Bias_row _, (T.A.Copied | T.A.In_place)
  | (C.Epilogue.Bias_col _ | C.Epilogue.Identity), _ ->
      ());
  if d.C.numerics = C.Numerics.Paired then
    Kernel_refusal.refuse esc Paired_requirement;
  let n = Int64.to_int d.C.n and m = Int64.to_int d.C.m in
  let k = Int64.to_int d.C.k and batch = Int64.to_int d.C.batch in
  let fused = d.C.numerics = C.Numerics.Fused_sequential in
  let bf16 = d.C.format = C.Element.Bf16 in
  let int8 =
    match d.C.format with
    | C.Element.I8 { a; b } -> Some (a, b)
    | C.Element.Bf16 | C.Element.F32 -> None
  in
  let size = C.Element.bytes d.C.format in
  let rows = T.group_rows d in
  let accs = [ "v8"; "v16"; "v24" ] in
  let fregs = [ "fa0"; "fa1"; "fa2" ] in
  let a_outer =
    bytes esc ~size d.C.a.C.Operand.outer
    + if mutation = Some Mutation.A_row_stride then Int64.to_int size else 0
  and a_k = bytes esc ~size d.C.a.C.Operand.k in
  let b_outer = bytes esc ~size d.C.b.C.Operand.outer
  and b_k = bytes esc ~size d.C.b.C.Operand.k in
  let c_row = bytes esc ~size:c_size d.C.c.C.Output.row
  and c_col = bytes esc ~size:c_size d.C.c.C.Output.col in
  let labels = ref 0 in
  let fresh () =
    incr labels;
    Printf.sprintf ".Lc%d" !labels
  in
  let loop count ~counter body =
    if count <= 0 then []
    else if count = 1 then body
    else
      let l = fresh () in
      A.load_imm counter count
      @ [ A.label l ]
      @ body
      @ [
          i "addi" [ r counter; r counter; A.imm (-1) ];
          i "bnez" [ r counter; A.sym l ];
        ]
  in
  let set_vl vl =
    A.load_imm "s0" vl
    @ [
        i "vsetvli"
          [ r "zero"; r "s0"; A.sym "e32"; A.sym "m8"; A.sym "ta"; A.sym "ma" ];
      ]
  in
  (* The bias's bases live in the frame, below the saved registers, since every
     saved register has a role somewhere here: the batch's, the column tile's
     (a bias by column) and the row group's (by row). Each is reloaded where it
     is used and advanced in memory, so no register carries it across the
     loops. *)
  let slot_batch = 0 and slot_tile = 4 and slot_row = 8 in
  let slots = if d.C.epilogue = C.Epilogue.Identity then 0 else 16 in
  let bias_stride =
    match d.C.epilogue with
    | C.Epilogue.Bias_col { C.Bias.stride; _ }
    | C.Epilogue.Bias_row { C.Bias.stride; _ } ->
        bytes esc stride
    | C.Epilogue.Identity -> 0
  in
  (* [slot := from + n] through t1 *)
  let advance_slot ~from slot n =
    [ i "lw" [ r "t1"; A.mem "sp" from ] ]
    @ add_const "t1" n
    @ [ i "sw" [ r "t1"; A.mem "sp" slot ] ]
  in
  let by_col =
    match d.C.epilogue with
    | C.Epilogue.Bias_col _ -> true
    | C.Epilogue.Bias_row _ | C.Epilogue.Identity -> false
  and by_row =
    match d.C.epilogue with
    | C.Epilogue.Bias_row _ -> true
    | C.Epilogue.Bias_col _ | C.Epilogue.Identity -> false
  in
  (* [rows] rows of C from the group bases (a5: A, a6: C), under the tile's
     configuration; with [pair], one row over two whole column tiles side by
     side, the second's accumulator v16, its B row in v24 (by t1) and its C a
     tile on, both sharing the row's A value *)
  let group ?(pair = false) nrows =
    let accs = List.filteri (fun j _ -> j < if pair then 2 else nrows) accs in
    let fs = List.filteri (fun j _ -> j < nrows) fregs in
    let c_at j = if pair then j * tile * c_col else j * c_row in
    (* B's rows: the register group, its e16 staging register (inside the
       group) and the pointer *)
    let bs =
      if wmacc then
        [ ("v0", "v0", "a7") ] @ if pair then [ ("v4", "v4", "t1") ] else []
      else
        [ ("v0", "v4", "a7") ] @ if pair then [ ("v24", "v28", "t1") ] else []
    in
    (* the rows' A values through one pointer and immediate offsets when the
       last row's fits a load's, else a pointer a row *)
    let shared = small ((nrows - 1) * a_outer) in
    let ptrs =
      if shared then [ "t0" ]
      else List.filteri (fun j _ -> j < nrows) [ "t0"; "t1"; "t2" ]
    in
    let at =
      List.init nrows (fun j ->
          if shared then ("t0", j * a_outer) else (List.nth ptrs j, 0))
    in
    (* an integer A value goes to an integer register: t1, t2 and s4, free
       when the rows share t0 *)
    if Option.is_some int8 && not shared then
      Kernel_refusal.refuse esc Int_rows_too_far_apart;
    let xs = List.filteri (fun j _ -> j < nrows) [ "t1"; "t2"; "s4" ] in
    (* an accumulator's upper half, where a bfloat16 row is staged at EEW 16
       to be widened into the whole group *)
    let upper v =
      List.assoc v [ ("v8", "v12"); ("v16", "v20"); ("v24", "v28") ]
    in
    let zero =
      if (not seeded) || mutation = Some Mutation.Seed_zeroed then
        List.map (fun v -> i "vmv.v.i" [ r v; A.imm 0 ]) accs
      else
        List.concat
          (List.mapi
             (fun j v ->
               add_from "t0" "a6" (c_at j)
               @
               if bf16_c then
                 (if c_col = 2 then
                    [ i "vle16.v" [ r (upper v); A.mem "t0" 0 ] ]
                  else [ i "vlse16.v" [ r (upper v); A.mem "t0" 0; r "s2" ] ])
                 @ [
                     i "vzext.vf2" [ r v; r (upper v) ];
                     i "vsll.vi" [ r v; r v; A.imm 16 ];
                   ]
               else if c_col = 4 then [ i "vle32.v" [ r v; A.mem "t0" 0 ] ]
               else [ i "vlse32.v" [ r v; A.mem "t0" 0; r "s2" ] ])
             accs)
    in
    let start =
      List.concat (List.mapi (fun j p -> add_from p "a5" (j * a_outer)) ptrs)
      @ [ i "mv" [ r "a7"; r "a3" ] ]
      @
      if pair then
        add_from "t1" "a3"
          ((tile * b_outer)
          + if mutation = Some Mutation.Pair_skew then b_outer else 0)
      else []
    in
    (* a bfloat16 is the high half of its binary32: A's scalar shifted into
       place, B's row loaded at EEW 16 into the high half of v0's group (where
       the widening may overlap its source) and widened into it *)
    let int_step (sa, sb) =
      List.map2
        (fun x (p, o) ->
          i
            (match sa with C.Sign.Signed -> "lb" | C.Sign.Unsigned -> "lbu")
            [ r x; A.mem p o ])
        xs at
      (* B's row at EEW 8 into the top quarter of v0's group, widened into it *)
      @ (if b_outer = 1 then [ i "vle8.v" [ r "v6"; A.mem "a7" 0 ] ]
         else [ i "vlse8.v" [ r "v6"; A.mem "a7" 0; r "s1" ] ])
      @ [
          i
            (match sb with
            | C.Sign.Signed -> "vsext.vf4"
            | C.Sign.Unsigned -> "vzext.vf4")
            [ r "v0"; r "v6" ];
        ]
      @ List.map2 (fun v x -> i "vmacc.vx" [ r v; r x; r "v0" ]) accs xs
      @ List.concat_map (fun p -> add_const p a_k) ptrs
      @ add_const "a7" b_k
    in
    (* the rows' A values of the step [extra] bytes ahead into [fs] *)
    let load_a fs ~extra =
      List.concat_map
        (fun (f, (p, o)) ->
          if flh then [ i "flh" [ r f; A.mem p (o + extra) ] ]
          else if wmacc then
            (* NaN-boxed: the upper half all ones, from s5 *)
            [ i "lhu" [ r "s4"; A.mem p (o + extra) ] ]
            @ (if mutation = Some Mutation.Unboxed_scalar then []
               else [ i "or" [ r "s4"; r "s4"; r "s5" ] ])
            @ [ i "fmv.w.x" [ r f; r "s4" ] ]
          else if bf16 then
            [
              i "lhu" [ r "s4"; A.mem p (o + extra) ];
              i "slli" [ r "s4"; r "s4"; A.imm 16 ];
              i "fmv.w.x" [ r f; r "s4" ];
            ]
          else [ i "flw" [ r f; A.mem p (o + extra) ] ])
        (List.combine fs at)
    in
    (* B's rows of the step, the multiply-adds with the A values in [fs], and
       B's pointers to the next step. Ordered, a product goes to v24, or with
       [pair] into its own B row, dead after it: the same rounded product *)
    let compute fs =
      let load (v, stage, p) =
        if wmacc then
          if b_outer = 2 then [ i "vle16.v" [ r v; A.mem p 0 ] ]
          else [ i "vlse16.v" [ r v; A.mem p 0; r "s1" ] ]
        else if bf16 then
          (if b_outer = 2 then [ i "vle16.v" [ r stage; A.mem p 0 ] ]
           else [ i "vlse16.v" [ r stage; A.mem p 0; r "s1" ] ])
          @ [
              i "vzext.vf2" [ r v; r stage ]; i "vsll.vi" [ r v; r v; A.imm 16 ];
            ]
        else if b_outer = 4 then [ i "vle32.v" [ r v; A.mem p 0 ] ]
        else [ i "vlse32.v" [ r v; A.mem p 0; r "s1" ] ]
      in
      (* each accumulator's multiply-add, or its product and its add *)
      let ops =
        List.map2
          (fun v (f, b) ->
            if wmacc then ([ i "vfwmaccbf16.vf" [ r v; r f; r b ] ], [])
            else if fused then ([ i "vfmacc.vf" [ r v; r f; r b ] ], [])
            else
              let t = if pair then b else "v24" in
              ( [ i "vfmul.vf" [ r t; r b; r f ] ],
                [ i "vfadd.vv" [ r v; r v; r t ] ] ))
          accs
          (if pair then
             List.concat_map (fun f -> List.map (fun (b, _, _) -> (f, b)) bs) fs
           else List.map (fun f -> (f, "v0")) fs)
      in
      (* a pair's products both before either add: v24 is not shared *)
      List.concat_map load bs
      @ (if pair then List.concat_map fst ops @ List.concat_map snd ops
         else List.concat_map (fun (x, y) -> x @ y) ops)
      @ List.concat_map (fun (_, _, p) -> add_const p b_k) bs
    in
    let advance n = List.concat_map (fun p -> add_const p (n * a_k)) ptrs in
    (* k steps a pair at a time, software pipelined as the peak kernels are:
       the next step's A values load into the second register set while the
       current step's multiply-adds run, A's pointers advance once a pair,
       and the last one or two steps are peeled so that no load reads past
       A's last step *)
    let fs' = List.filteri (fun j _ -> j < nrows) [ "fa3"; "fa4"; "fa5" ] in
    let pipelined =
      let last = List.fold_left (fun m (_, o) -> max m o) 0 at in
      small (last + (2 * a_k))
    in
    let steps () =
      match int8 with
      | Some signs -> loop k ~counter:"t3" (int_step signs)
      | None when not pipelined ->
          loop k ~counter:"t3" (load_a fs ~extra:0 @ compute fs @ advance 1)
      | None ->
          let pairs = (k - 1) / 2 in
          load_a fs ~extra:0
          @ loop pairs ~counter:"t3"
              (load_a fs' ~extra:a_k @ compute fs
              @ load_a fs ~extra:(2 * a_k)
              @ compute fs' @ advance 2)
          @
          if k - 1 - (2 * pairs) = 1 then
            load_a fs' ~extra:a_k @ compute fs @ compute fs'
          else compute fs
    in
    (* the bias added to each row, before its store: the tile's columns into
       v0 (B's row, free once the steps are done), or each row's value into
       ft0; its base from the frame, t1 and t2 free past the steps *)
    let bias_base slot =
      if mutation = Some Mutation.Bias_pointer_clobbered then
        [ i "mv" [ r "t1"; r "a3" ] ]
      else [ i "lw" [ r "t1"; A.mem "sp" slot ] ]
    in
    let epilogue =
      match d.C.epilogue with
      | _ when mutation = Some Mutation.Bias_skipped -> []
      | C.Epilogue.Identity -> []
      | C.Epilogue.Bias_col { C.Bias.stride; _ } ->
          let sb = bytes esc stride in
          let load =
            if sb = 4 then [ i "vle32.v" [ r "v0"; A.mem "t1" 0 ] ]
            else
              A.load_imm "t2" sb
              @ [ i "vlse32.v" [ r "v0"; A.mem "t1" 0; r "t2" ] ]
          in
          bias_base slot_tile @ load
          @
          if pair then
            [ i "vfadd.vv" [ r "v8"; r "v8"; r "v0" ] ]
            @ add_const "t1" (tile * sb)
            @ load
            @ [ i "vfadd.vv" [ r "v16"; r "v16"; r "v0" ] ]
          else List.map (fun v -> i "vfadd.vv" [ r v; r v; r "v0" ]) accs
      | C.Epilogue.Bias_row { C.Bias.stride; _ } ->
          let sb = bytes esc stride in
          bias_base slot_row
          @ List.concat
              (List.mapi
                 (fun j v ->
                   (* a pair's accumulators are one row's *)
                   let j = if pair then 0 else j in
                   (if small (j * sb) then
                      [ i "flw" [ r "ft0"; A.mem "t1" (j * sb) ] ]
                    else
                      add_from "t2" "t1" (j * sb)
                      @ [ i "flw" [ r "ft0"; A.mem "t2" 0 ] ])
                   @ [ i "vfadd.vf" [ r v; r v; r "ft0" ] ])
                 accs)
    in
    (* Zvfbfwma's steps run at e16 m4, B's element width: the same VL as e32
       m8, whose configuration the zeroing, the epilogue and the stores keep *)
    let vtype sew lmul =
      i "vsetvli"
        [ r "zero"; r "s0"; A.sym sew; A.sym lmul; A.sym "ta"; A.sym "ma" ]
    in
    (* A bfloat16 C: each accumulator rounded to nearest even on its high
       half by integer operations, so any Zve32f core runs it, B's group
       (v0-v7) free past the steps. Its NaN lanes into v0 at e32 first; then,
       at e16 m4 (the same VL), its high halves' last bits plus 0x7FFF (t1)
       added to the whole words, the high halves of those, and t2's 0x7FC0
       merged into the NaN lanes, so that every NaN is canonical *)
    let narrow v =
      [
        i "vmfne.vv" [ r "v0"; r v; r v ];
        vtype "e16" "m4";
        i "vnsrl.wi" [ r "v4"; r v; A.imm 16 ];
        i "vand.vi" [ r "v4"; r "v4"; A.imm 1 ];
        i "vadd.vx" [ r "v4"; r "v4"; r "t1" ];
        i "vwaddu.wv" [ r v; r v; r "v4" ];
        i "vnsrl.wi" [ r "v4"; r v; A.imm 16 ];
        i "vmerge.vxm" [ r "v4"; r "v4"; r "t2"; r "v0" ];
      ]
    in
    (* where the executor is approved for the vector narrowing, which rounds
       to nearest even and makes every NaN 0x7FC0 as the sequence does: one
       [vfncvtbf16] an accumulator, the configuration switched once *)
    let store16 j =
      add_from "t0" "a6" (c_at j)
      @
      if c_col = 2 then [ i "vse16.v" [ r "v4"; A.mem "t0" 0 ] ]
      else [ i "vsse16.v" [ r "v4"; A.mem "t0" 0; r "s2" ] ]
    in
    let native_stores () =
      vtype "e16" "m4"
      :: List.concat
           (List.mapi
              (fun j v -> i "vfncvtbf16.f.f.w" [ r "v4"; r v ] :: store16 j)
              accs)
      @ [ vtype "e32" "m8" ]
    in
    let stores =
      if bf16_c && narrow_v then native_stores ()
      else
        (if bf16_c then A.load_imm "t1" 0x7FFF @ A.load_imm "t2" 0x7FC0 else [])
        @ List.concat
            (List.mapi
               (fun j v ->
                 if bf16_c then narrow v @ store16 j @ [ vtype "e32" "m8" ]
                 else
                   add_from "t0" "a6" (c_at j)
                   @
                   if c_col = 4 then [ i "vse32.v" [ r v; A.mem "t0" 0 ] ]
                   else [ i "vsse32.v" [ r v; A.mem "t0" 0; r "s2" ] ])
               accs)
    in
    let steps () =
      if wmacc then [ vtype "e16" "m4" ] @ steps () @ [ vtype "e32" "m8" ]
      else steps ()
    in
    zero @ (if k > 0 then start @ steps () else []) @ epilogue @ stores
  in
  (* every row group of one tile; then a5 and a6 are past the last row *)
  let tile_body ~m vl =
    set_vl vl
    @ [ i "mv" [ r "a5"; r "a0" ]; i "mv" [ r "a6"; r "a4" ] ]
    @ (if by_row then advance_slot ~from:slot_batch slot_row 0 else [])
    @ loop
        (m / (rows :> int))
        ~counter:"t4"
        (group (rows :> int)
        @ add_const "a5" ((rows :> int) * a_outer)
        @ add_const "a6" ((rows :> int) * c_row)
        @
        if by_row then
          advance_slot ~from:slot_row slot_row ((rows :> int) * bias_stride)
        else [])
    @ if m mod (rows :> int) > 0 then group (m mod (rows :> int)) else []
  in
  let full = n / tile and rest = n mod tile in
  let tail_vl rest =
    if mutation = Some Mutation.Tail_vl then rest - 1 else rest
  in
  (* every tile of [m] rows from A at a0 into C at a2 *)
  let columns ~m =
    [ i "mv" [ r "a3"; r "a1" ]; i "mv" [ r "a4"; r "a2" ] ]
    @ (if by_col then advance_slot ~from:slot_batch slot_tile 0 else [])
    @ loop full ~counter:"t5"
        (tile_body ~m tile
        @ add_const "a3" (tile * b_outer)
        @ add_const "a4" (tile * c_col)
        @
        if by_col then
          advance_slot ~from:slot_tile slot_tile (tile * bias_stride)
        else [])
    @ if rest > 0 then tile_body ~m (tail_vl rest) else []
  in
  (* A last row alone in its group (one row, or one past whole groups) runs
     two whole column tiles at a time, so that consecutive multiply-adds go to
     two accumulators: [full / 2] pairs, then an odd whole tile alone, then
     the tail at its own VL. Every output keeps its sum's order. Rows above it
     run first, over every tile. Without a pair the tiles run as they are, as
     they do for an integer product and under a streamed A, whose blocks only
     the subsystem runs. *)
  let tiles ~m =
    let g = (rows :> int) in
    let full, rest =
      if mutation = Some Mutation.Pair_tail && rest > 0 then (full + 1, 0)
      else (full, rest)
    in
    let pairs =
      match (int8, stage.T.a) with
      | None, (T.A.Copied | T.A.In_place) when m mod g = 1 -> full / 2
      | None, (T.A.Copied | T.A.In_place | T.A.Streamed _) | Some _, _ -> 0
    in
    if pairs = 0 then columns ~m
    else
      (* [count * n] bytes, refused past 31 bits *)
      let times count n =
        bytes esc ~size:(Int64.of_int count) (Int64.of_int n)
      in
      let at_row =
        add_from "a5" "a0" (times (m - 1) a_outer)
        @ add_from "a6" "a4" (times (m - 1) c_row)
      in
      let next count =
        add_const "a3" (times (count * tile) b_outer)
        @ add_const "a4" (times (count * tile) c_col)
        @
        if by_col then
          advance_slot ~from:slot_tile slot_tile
            (times (count * tile) bias_stride)
        else []
      in
      (if m > 1 then columns ~m:(m - 1) else [])
      @ [ i "mv" [ r "a3"; r "a1" ]; i "mv" [ r "a4"; r "a2" ] ]
      @ (if by_col then advance_slot ~from:slot_batch slot_tile 0 else [])
      @ (if by_row then
           advance_slot ~from:slot_batch slot_row (times (m - 1) bias_stride)
         else [])
      @ set_vl tile
      @ loop pairs ~counter:"t5" (at_row @ group ~pair:true 1 @ next 2)
      @ (if full mod 2 = 1 then at_row @ group 1 @ next 1 else [])
      @ if rest > 0 then set_vl (tail_vl rest) @ at_row @ group 1 else []
  in
  let name = symbol d in
  (* A streamed by blocks of [rb] rows through the ring halves: block j + 1's
     chain is started once block j's has arrived, before block j's product,
     into the half block j - 1 used; s5 counts the blocks left, s6 is the
     current half, s7 the next block's source, s8 the current block's C, s9
     and s10 the batch's A and C, s11 the other half *)
  let ring_data, streamed =
    match stage.T.a with
    | T.A.Copied | T.A.In_place -> ([], None)
    | T.A.Streamed { rows = rb } ->
        let la rd sym = i "la" [ r rd; A.sym sym ] in
        let h0 = name ^ "_h0" and h1 = name ^ "_h1" and rd = name ^ "_r" in
        let fail = name ^ "_dma_failed" in
        let blocks = (m + (rb :> int) - 1) / (rb :> int) in
        let last = m - ((blocks - 1) * (rb :> int)) in
        let row = bytes esc ~size d.C.k in
        let flags len = len lor (4 lsl 24) in
        let block_bytes = (rb :> int) * row
        and last_bytes = ((last * row) + 15) land lnot 15 in
        (* with C by the DMA a half holds the block's C after its A, and the
           chain started before block j's product also carries block j - 1's
           C out of the other half (a second descriptor, from the second
           block on); a last chain carries the last two blocks' out *)
        let c_dma = stage.T.out = T.Out.Dma in
        let c_block = (rb :> int) * c_row in
        let half = block_bytes + if c_dma then c_block else 0 in
        let c_out ~at ~src ~dst ~bytes =
          (* descriptor [at] of the chain at t0: [bytes] of C from [src] to
             [dst] (registers), next 0 *)
          [
            i "sw" [ r src; A.mem "t0" at ];
            i "sw" [ r dst; A.mem "t0" (at + 4) ];
          ]
          @ A.load_imm "t2" (flags bytes)
          @ [
              i "sw" [ r "t2"; A.mem "t0" (at + 8) ];
              i "sw" [ r "zero"; A.mem "t0" (at + 12) ];
            ]
        in
        if block_bytes > 0xFF_FFF0 then
          Kernel_refusal.refuse esc Ring_block_past_dma_transfer;
        let go ~src ~dst ~len =
          [
            la "t0" rd;
            i "sw" [ r src; A.mem "t0" 0 ];
            i "sw" [ r dst; A.mem "t0" 4 ];
          ]
          @ len
          @ [
              i "sw" [ r "t1"; A.mem "t0" 8 ];
              i "sw" [ r "zero"; A.mem "t0" 12 ];
              i "fence" [];
            ]
          @ A.load_imm "t4" dma_base
          @ [
              i "sw" [ r "t0"; A.mem "t4" dma_desc_addr ];
              i "li" [ r "t5"; A.imm dma_start ];
              i "sw" [ r "t5"; A.mem "t4" dma_ctrl ];
            ]
        in
        let wait () =
          if mutation = Some Mutation.No_ring_wait then []
          else
            let l = fresh () in
            A.load_imm "t4" dma_base
            @ [
                A.label l;
                i "lw" [ r "t2"; A.mem "t4" dma_status ];
                i "andi" [ r "t3"; r "t2"; A.imm dma_done_or_error ];
                i "beqz" [ r "t3"; A.sym l ];
                i "andi" [ r "t3"; r "t2"; A.imm 4 ];
                i "bnez" [ r "t3"; A.sym fail ];
              ]
        in
        let first =
          A.load_imm "t1"
            (flags (if blocks = 1 then last_bytes else block_bytes))
        in
        let middle =
          if blocks = 1 then []
          else
            let l = fresh () and full_len = fresh () in
            A.load_imm "s5" (blocks - 1)
            @ [ A.label l ]
            @ wait ()
            @ (if mutation = Some Mutation.Aliased_ring then
                 [ i "mv" [ r "s11"; r "s6" ] ]
               else
                 [
                   la "t0" h0;
                   la "t1" h1;
                   i "add" [ r "t1"; r "t0"; r "t1" ];
                   i "sub" [ r "s11"; r "t1"; r "s6" ];
                 ])
            @ add_const "s7" block_bytes
            @ A.load_imm "t1" (flags block_bytes)
            @ [
                i "li" [ r "t3"; A.imm 1 ];
                i "bne" [ r "s5"; r "t3"; A.sym full_len ];
              ]
            @ A.load_imm "t1" (flags last_bytes)
            @ [ A.label full_len ]
            @ (if not c_dma then go ~src:"s7" ~dst:"s11" ~len:[]
               else
                 let no_prev = fresh () and started = fresh () in
                 (* seeded: the block's C comes in after the other half's C
                    has gone out of it (descriptor 2, read only after
                    descriptor 1 has read the half it lands in) *)
                 let c_in =
                   if not seeded then []
                   else
                     let last_c = fresh () in
                     add_from "t3" "s8" c_block
                     @ add_from "t4" "s11" block_bytes
                     @ c_out ~at:64 ~src:"t3" ~dst:"t4" ~bytes:c_block
                     @ [
                         i "li" [ r "t3"; A.imm 1 ];
                         i "bne" [ r "s5"; r "t3"; A.sym last_c ];
                       ]
                     @ A.load_imm "t2" (flags (last * c_row))
                     @ [ i "sw" [ r "t2"; A.mem "t0" 72 ]; A.label last_c ]
                 in
                 [
                   la "t0" rd;
                   i "sw" [ r "s7"; A.mem "t0" 0 ];
                   i "sw" [ r "s11"; A.mem "t0" 4 ];
                   i "sw" [ r "t1"; A.mem "t0" 8 ];
                   i "li" [ r "t3"; A.imm (blocks - 1) ];
                   i "beq" [ r "s5"; r "t3"; A.sym no_prev ];
                   i "addi" [ r "t2"; r "t0"; A.imm 32 ];
                   i "sw" [ r "t2"; A.mem "t0" 12 ];
                 ]
                 @ add_from "t3"
                     (if mutation = Some Mutation.C_current_half then "s6"
                      else "s11")
                     block_bytes
                 @ add_from "t1" "s8" (-c_block)
                 @ c_out ~at:32 ~src:"t3" ~dst:"t1" ~bytes:c_block
                 @ (if seeded then
                      [
                        i "addi" [ r "t2"; r "t0"; A.imm 64 ];
                        i "sw" [ r "t2"; A.mem "t0" 44 ];
                      ]
                    else [])
                 @ [ i "j" [ A.sym started ]; A.label no_prev ]
                 @ (if seeded then
                      [
                        i "addi" [ r "t2"; r "t0"; A.imm 64 ];
                        i "sw" [ r "t2"; A.mem "t0" 12 ];
                      ]
                    else [ i "sw" [ r "zero"; A.mem "t0" 12 ] ])
                 @ [ A.label started ]
                 @ c_in
                 @ [ i "fence" [] ]
                 @ A.load_imm "t4" dma_base
                 @ [
                     i "sw" [ r "t0"; A.mem "t4" dma_desc_addr ];
                     i "li" [ r "t5"; A.imm dma_start ];
                     i "sw" [ r "t5"; A.mem "t4" dma_ctrl ];
                   ])
            @ [ i "mv" [ r "a0"; r "s6" ] ]
            @ (if c_dma then add_from "a2" "s6" block_bytes
               else [ i "mv" [ r "a2"; r "s8" ] ])
            @ tiles ~m:(rb :> int)
            @ add_const "s8" ((rb :> int) * c_row)
            @ [
                i "mv" [ r "s6"; r "s11" ];
                i "addi" [ r "s5"; r "s5"; A.imm (-1) ];
                i "bnez" [ r "s5"; A.sym l ];
              ]
        in
        let code =
          [
            i "andi" [ r "t0"; r "a0"; A.imm 15 ];
            i "bnez" [ r "t0"; A.sym fail ];
            i "mv" [ r "s9"; r "a0" ];
            i "mv" [ r "s10"; r "a2" ];
            i "mv" [ r "s7"; r "a0" ];
            i "mv" [ r "s8"; r "a2" ];
            la "s6" h0;
          ]
          @ (if seeded && c_dma then
               (* the first block's C joins its A in the chain *)
               [
                 la "t0" rd;
                 i "sw" [ r "s7"; A.mem "t0" 0 ];
                 i "sw" [ r "s6"; A.mem "t0" 4 ];
               ]
               @ first
               @ [
                   i "sw" [ r "t1"; A.mem "t0" 8 ];
                   i "addi" [ r "t2"; r "t0"; A.imm 32 ];
                   i "sw" [ r "t2"; A.mem "t0" 12 ];
                 ]
               @ add_from "t4" "s6" block_bytes
               @ c_out ~at:32 ~src:"s8" ~dst:"t4"
                   ~bytes:(if blocks = 1 then last * c_row else c_block)
               @ [ i "fence" [] ]
               @ A.load_imm "t4" dma_base
               @ [
                   i "sw" [ r "t0"; A.mem "t4" dma_desc_addr ];
                   i "li" [ r "t5"; A.imm dma_start ];
                   i "sw" [ r "t5"; A.mem "t4" dma_ctrl ];
                 ]
             else go ~src:"s7" ~dst:"s6" ~len:first)
          @ middle @ wait ()
          @ [ i "mv" [ r "a0"; r "s6" ] ]
          @ (if c_dma then add_from "a2" "s6" block_bytes
             else [ i "mv" [ r "a2"; r "s8" ] ])
          @ tiles ~m:last
          @ (if not c_dma then []
             else
               (* the last two blocks' C out: the other half's, then this one's *)
               [ la "t0" rd ]
               @ (if blocks = 1 then []
                  else
                    [
                      la "t1" h0; la "t2" h1; i "add" [ r "t2"; r "t1"; r "t2" ];
                    ]
                    @ [ i "sub" [ r "t3"; r "t2"; r "s6" ] ]
                    @ add_const "t3" block_bytes
                    @ add_from "t1" "s8" (-c_block)
                    @ c_out ~at:0 ~src:"t3" ~dst:"t1" ~bytes:c_block
                    @ [
                        i "addi" [ r "t2"; r "t0"; A.imm 32 ];
                        i "sw" [ r "t2"; A.mem "t0" 12 ];
                      ])
               @ add_from "t3" "s6" block_bytes
               @ c_out
                   ~at:(if blocks = 1 then 0 else 32)
                   ~src:"t3" ~dst:"s8" ~bytes:(last * c_row)
               @ [ i "fence" [] ]
               @ A.load_imm "t4" dma_base
               @ [
                   i "sw" [ r "t0"; A.mem "t4" dma_desc_addr ];
                   i "li" [ r "t5"; A.imm dma_start ];
                   i "sw" [ r "t5"; A.mem "t4" dma_ctrl ];
                 ]
               @ wait ())
          @ [ i "mv" [ r "a0"; r "s9" ]; i "mv" [ r "a2"; r "s10" ] ]
        in
        ( [
            A.bss;
            A.align 64;
            A.label h0;
            A.zero half;
            A.align 64;
            A.label h1;
            A.zero half;
            A.align 32;
            A.label rd;
            A.zero (if seeded && c_dma then 96 else 64);
          ],
          Some (code, fail) )
  in
  let per_batch =
    (match streamed with Some (code, _) -> code | None -> tiles ~m)
    @ add_const "a0" (bytes esc ~size d.C.a.C.Operand.batch)
    @ add_const "a1" (bytes esc ~size d.C.b.C.Operand.batch)
    @ add_const "a2" (bytes esc ~size:c_size d.C.c.C.Output.batch)
    @
    match d.C.epilogue with
    | C.Epilogue.Identity -> []
    | C.Epilogue.Bias_col { C.Bias.batch; _ }
    | C.Epilogue.Bias_row { C.Bias.batch; _ } ->
        advance_slot ~from:slot_batch slot_batch (bytes esc batch)
  in
  let stage_code, stage_data = staging esc ?mutation d ~name stage in
  (* s0 holds VL, s1 B's and s2 C's strides, s3 a large offset, s4 widens
     A's bfloat16 scalars and s5-s11 run the ring: each saved, and its
     constant loaded, only where the body reads it (a call's fixed cost) *)
  let core = stage_code @ loop batch ~counter:"t6" per_batch in
  let reads = A.registers_read core in
  let constants =
    List.filter
      (fun (s, _) -> List.mem s reads)
      ([ ("s1", b_outer); ("s2", c_col) ]
      @ if wmacc && not flh then [ ("s5", -65536) ] else [])
  in
  let saved = reads in
  let frame = (slots + (4 * List.length saved) + 15) land lnot 15 in
  let adjust by =
    if frame = 0 then [] else [ i "addi" [ r "sp"; r "sp"; A.imm by ] ]
  in
  [ A.text; A.align 4; A.global name; A.label name ]
  @ adjust (-frame)
  @ List.mapi (fun j s -> i "sw" [ r s; A.mem "sp" (slots + (4 * j)) ]) saved
  @ (if slots > 0 then [ i "sw" [ r "a3"; A.mem "sp" slot_batch ] ] else [])
  @ List.concat_map (fun (s, v) -> A.load_imm s v) constants
  @ core
  @ List.mapi (fun j s -> i "lw" [ r s; A.mem "sp" (slots + (4 * j)) ]) saved
  @ adjust frame
  @ [ i "li" [ r "a0"; A.imm 0 ]; i "ret" [] ]
  @ (match streamed with
    | Some (_, fail) -> [ A.label fail; i "unimp" [] ]
    | None -> [])
  @ stage_data @ ring_data

let module_ ?mutation ?plan ?narrow_v ?(mac = Mac.Widened) d =
  Kernel_refusal.generate @@ fun esc ->
  let items = items esc ?mutation ?plan ?narrow_v ~mac d () in
  match A.module_ (symbol d) (fun () -> items) with
  | Ok m -> m
  | Error what -> Kernel_refusal.refuse esc (Assembler what)
