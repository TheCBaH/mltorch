(* An artifact run as a static x86-64 process: directly on an x86-64 host, under
   qemu-user anywhere else. {!runner} says which; only the direct run is
   evidence about an x86-64 CPU (its flags, MXCSR, timing and memory ordering),
   and qemu checks the instruction bytes and the control flow alone.

   The process is built from the artifact's table-bound module and a harness:
   one data block holding every mutable region at its caller's initial bytes,
   the table of their addresses, and a [_start] that calls the image's entry,
   stores the status word at the front of the block and writes the whole block
   to standard output. The runner reads it back. *)

open Machine_ir
module Art = Machine_model.Mir_artifact
module F = Rivet_x64_form
module M = Rivet_x64_module
module N = Rivet_asm_core.Normalized_ast
module D = Rivet_asm_core.Directive
module Fam = Rivet_x86_family_encode
module Table = Machine_rivet_common.Rivet_table
module U = Core.Storage_units

let ( let* ) = Result.bind
let block = "harness_block"
let table = "harness_table"
let origin = F.origin
let insn i = N.Instruction { insn = i; origin }
let dir directive = N.Directive { directive; origin }
let lbl name = N.Label { name; origin }
let const n = Rivet_asm_core.Expr.Const (Rivet_foundation.Bigint.of_int64 n)

(* The probe: the registers the System V ABI makes the callee preserve are set
   to sentinels and MXCSR to a rounding mode, flush-to-zero and denormals-are-
   zero setting the kernel must neither use nor lose, then the image's entry
   is called; the helpers it calls are stubs that record a misaligned stack
   and clobber every register a callee may. *)
module Abi = struct
  type t = {
    callee_saved : (string * int64 * int64) list;  (** name, before, after *)
    rsp_before : int64;
    rsp_after : int64;
    mxcsr_before : int64;
    mxcsr_after : int64;
    misaligned : int64;  (** the OR of every helper entry's [(rsp+8) land 15] *)
  }

  let altered_mxcsr = 0xFFC0L

  let sentinels =
    [
      ("rbx", 0x0B0B_0B0B_0B0B_0B0BL);
      ("rbp", 0x0505_0505_0505_0505L);
      ("r12", 0x1212_1212_1212_1212L);
      ("r13", 0x1313_1313_1313_1313L);
      ("r14", 0x1414_1414_1414_1414L);
      ("r15", 0x1515_1515_1515_1515L);
    ]

  let violations t =
    List.filter_map
      (fun (n, b, a) ->
        if Int64.equal a b then None
        else Some (Fmt.str "%s changed from %Lx to %Lx" n b a))
      t.callee_saved
    @ (if Int64.equal t.rsp_before t.rsp_after then []
       else [ Fmt.str "rsp changed from %Lx to %Lx" t.rsp_before t.rsp_after ])
    @ (if Int64.equal t.mxcsr_before t.mxcsr_after then []
       else
         [
           Fmt.str "mxcsr changed from %Lx to %Lx" t.mxcsr_before t.mxcsr_after;
         ])
    @
    if Int64.equal t.misaligned 0L then []
    else [ "a helper was entered with a misaligned stack" ]
end

type layout = {
  slots : (Table.slot * U.Byte_offset.t) list;
  total : U.Byte_size.t;
}

(* The status word at 0, the ABI probe's record from 8, then each slot at
   [first_slot], 16-byte aligned (or its own alignment, if more). *)
let first_slot = Err.or_raise ~pp_error:U.pp_error (U.Byte_offset.of_int64 128L)
let line = Err.or_raise ~pp_error:U.pp_error (U.Byte_alignment.of_int64 16L)

let layout slots =
  let u r = Result.map_error (Fmt.str "%a" U.pp_error) (Err.payload r) in
  let place (at, placed) (s : Table.slot) =
    let* align = u (U.Byte_alignment.of_int64 s.Table.align) in
    let* size = u (U.Byte_size.of_int64 s.Table.size) in
    let* off =
      u (U.Byte_offset.align_up at (U.Byte_alignment.max line align))
    in
    let* next = u (U.Byte_offset.advance off size) in
    Ok (next, (s, off) :: placed)
  in
  let* at, placed =
    List.fold_left
      (fun acc s ->
        let* acc = acc in
        place acc s)
      (Ok (first_slot, []))
      slots
  in
  let* end_ = u (U.Byte_offset.align_up at line) in
  Ok { slots = List.rev placed; total = U.Byte_offset.to_size end_ }

let harness ?(probe = false) ~helpers { slots; total } =
  Err.Escape.with_escape @@ fun esc ->
  let env =
    {
      F.mutation = None;
      esc;
      reference = (fun _ -> None);
      table_slot = (fun _ -> None);
    }
  in
  let reg n = Fam.Operand.Reg (F.find env n) in
  let i mnemonic ops = insn (F.make env mnemonic ops) in
  let rip name =
    Fam.Operand.Mem
      {
        Fam.Mem.base = Some Fam.rip_reg;
        index = None;
        scale = 1;
        disp = Fam.Disp.Sym (Rivet_asm_core.Expr.Symbol name);
      }
  in
  let rip_at name off =
    Fam.Operand.Mem
      {
        Fam.Mem.base = Some Fam.rip_reg;
        index = None;
        scale = 1;
        disp =
          Fam.Disp.Sym
            (Rivet_asm_core.Expr.Binary
               ( Rivet_asm_core.Expr.Add,
                 Rivet_asm_core.Expr.Symbol name,
                 const (Int64.of_int off) ));
      }
  in
  let data =
    [
      dir
        (D.Section
           { name = ".data"; perms = Rivet_asm_core.Perms.rw; nobits = false });
      dir (D.Align { boundary = 16; fill = None; max_skip = None });
      dir (D.Global { name = block });
      lbl block;
      dir (D.Zero { length = Int64.to_int (U.Byte_size.to_int64 total) });
      dir (D.Align { boundary = 8; fill = None; max_skip = None });
      dir (D.Global { name = table });
      lbl table;
      dir
        (D.Data
           {
             width = 8;
             values =
               List.map
                 (fun (_, off) ->
                   Rivet_asm_core.Expr.Binary
                     ( Rivet_asm_core.Expr.Add,
                       Rivet_asm_core.Expr.Symbol block,
                       const (U.Byte_offset.to_int64 off) ))
                 slots;
           });
    ]
  in
  let probe_regs = [ "rbx"; "rbp"; "r12"; "r13"; "r14"; "r15" ] in
  let prologue =
    if not probe then []
    else
      List.map (fun (n, v) -> i "movq" [ F.imm v; reg n ]) Abi.sentinels
      @ [
          i "subq" [ F.imm 16L; reg "rsp" ];
          i "movl"
            [
              F.imm Abi.altered_mxcsr;
              F.mem_op ~base:(F.find env "rsp") ~disp:0L ();
            ];
          i "ldmxcsr" [ F.mem_op ~base:(F.find env "rsp") ~disp:0L () ];
          i "addq" [ F.imm 16L; reg "rsp" ];
          i "movq" [ reg "rsp"; rip_at block 56 ];
        ]
  in
  let epilogue =
    if not probe then []
    else
      List.mapi
        (fun k n -> i "movq" [ reg n; rip_at block (8 + (8 * k)) ])
        probe_regs
      @ [
          i "movq" [ reg "rsp"; rip_at block 64 ];
          i "subq" [ F.imm 16L; reg "rsp" ];
          i "stmxcsr" [ F.mem_op ~base:(F.find env "rsp") ~disp:0L () ];
          i "movl" [ F.mem_op ~base:(F.find env "rsp") ~disp:0L (); reg "ecx" ];
          i "movq" [ reg "rcx"; rip_at block 72 ];
          i "addq" [ F.imm 16L; reg "rsp" ];
        ]
  in
  let stubs =
    if not probe then []
    else
      List.concat_map
        (fun name ->
          [
            dir (D.Align { boundary = 16; fill = None; max_skip = None });
            dir (D.Global { name });
            lbl name;
            i "leaq"
              [ F.mem_op ~base:(F.find env "rsp") ~disp:8L (); reg "rax" ];
            i "andq" [ F.imm 15L; reg "rax" ];
            i "orq" [ reg "rax"; rip_at block 80 ];
          ]
          @ List.map
              (fun n -> i "movq" [ F.imm 0xDEADL; reg n ])
              [ "rax"; "rcx"; "rdx"; "rsi"; "rdi"; "r8"; "r9"; "r10"; "r11" ]
          @ List.init 16 (fun k ->
              let x = reg (Printf.sprintf "xmm%d" k) in
              i "xorps" [ x; x ])
          @ [ i "ret" [] ])
        helpers
  in
  let text =
    [
      dir
        (D.Section
           { name = ".text"; perms = Rivet_asm_core.Perms.rx; nobits = false });
      dir (D.Align { boundary = 16; fill = None; max_skip = None });
      dir (D.Global { name = "_start" });
      lbl "_start";
      i "leaq" [ rip table; reg "rdi" ];
    ]
    @ prologue
    @ [ i "call" [ Fam.Operand.Sym (Rivet_asm_core.Expr.Symbol Table.entry) ] ]
    @ [ i "movq" [ reg "rax"; rip block ] ]
    @ epilogue
    @ [
        i "movl" [ F.imm 1L; reg "eax" ];
        i "movl" [ F.imm 1L; reg "edi" ];
        i "leaq" [ rip block; reg "rsi" ];
        i "movl" [ F.imm (U.Byte_size.to_int64 total); reg "edx" ];
        i "syscall" [];
        i "movl" [ F.imm 60L; reg "eax" ];
        i "xorl" [ reg "edi"; reg "edi" ];
        i "syscall" [];
      ]
    @ stubs
  in
  {
    N.unit_name = "harness";
    items =
      text @ data @ [ dir (D.Declared_section { name = ".note.GNU-stack" }) ];
  }

let base = 0x400000L

(* Typed modules laid out at {!base}. *)
let image_of ~entry modules =
  let render pp e = Fmt.str "%a" pp e in
  let* laid =
    Result.map_error
      (render Rivet_x64_image.Error.pp)
      (Err.payload (Rivet_x64_image.plan ~entry modules))
  in
  Result.map_error
    (render Rivet_x64_image.Error.pp)
    (Err.payload (Rivet_x64_image.bind ~base laid))

(* ... and written as a static ELF entered at [entry]. *)
let elf_of ~entry modules =
  let* image = image_of ~entry modules in
  Rivet_x64_elf.write image

(* An artifact and its harness laid out once: the code does not change between
   runs, only the bytes of the data block do. *)
type prepared = { image : Rivet_image.t; lay : layout; probe : bool }

let prepare ?(runtime = Machine_rivet_common.Rivet_runtime.Dependency_free)
    ?(probe = false) ?entry_mutation artifact =
  let render pp e = Fmt.str "%a" pp e in
  let* () =
    Result.map_error
      (fun h -> Fmt.str "helper %s has no implementation in this image" h)
      (Machine_rivet_common.Rivet_runtime.admit runtime artifact)
  in
  let slots = Table.of_artifact artifact in
  let* lay = layout slots in
  let* modul =
    Result.map_error
      (render Rivet_x64_refusal.pp)
      (Err.payload (M.of_artifact ?entry_mutation ~binding:M.Table artifact))
  in
  let* host =
    Result.map_error
      (render Rivet_x64_refusal.pp)
      (Err.payload
         (harness ~probe
            ~helpers:(Machine_rivet_common.Rivet_runtime.bound runtime artifact)
            lay))
  in
  let* owned =
    match Machine_rivet_common.Rivet_runtime.carried runtime artifact with
    | [] -> Ok []
    | _ ->
        Result.map
          (fun m -> [ m ])
          (Result.map_error
             (render Rivet_x64_refusal.pp)
             (Err.payload Rivet_x64_exp.module_))
  in
  let* image = image_of ~entry:"_start" ([ modul; host ] @ owned) in
  Ok { image; lay; probe }

(* The image with its data block holding the caller's bytes for every bound
   region. *)
let with_block (p : prepared) ~bound =
  match List.assoc_opt block p.image.Rivet_image.exports with
  | None -> Error "the harness block has no address"
  | Some addr ->
      let patched = ref false in
      let segments =
        List.map
          (fun (s : Rivet_image.segment) ->
            let len = Int64.of_int (String.length s.Rivet_image.bytes) in
            if
              Int64.compare addr s.Rivet_image.address >= 0
              && Int64.compare addr (Int64.add s.Rivet_image.address len) < 0
            then begin
              patched := true;
              let at = Int64.to_int (Int64.sub addr s.Rivet_image.address) in
              let b = Bytes.of_string s.Rivet_image.bytes in
              List.iter
                (fun ((slot : Table.slot), off) ->
                  match (slot.Table.section, bound slot.Table.region) with
                  | Art.Section.Bound, Some bytes ->
                      Bytes.blit_string bytes 0 b
                        (at + Int64.to_int (U.Byte_offset.to_int64 off))
                        (min (String.length bytes)
                           (Int64.to_int slot.Table.size))
                  | _ -> ())
                p.lay.slots;
              { s with Rivet_image.bytes = Bytes.unsafe_to_string b }
            end
            else s)
          p.image.Rivet_image.segments
      in
      if !patched then Ok { p.image with Rivet_image.segments }
      else Error "the harness block is in no segment"

module Runner = struct
  type t = Cpu | Qemu

  let pp fmt = function
    | Cpu -> Fmt.string fmt "x86-64 CPU"
    | Qemu -> Fmt.string fmt "qemu-user (emulation)"
end

let runner =
  match Rivet_native_exec.host_isa with
  | Some "x86_64" -> Runner.Cpu
  | Some _ | None -> Runner.Qemu

type outcome = {
  status : int64;
  regions : (Mir_id.Region.t * string) list;
  abi : Abi.t option;  (** with a probe *)
}

(* Runs the ELF, returning its standard output. *)
let execute ?(timeout = 120) elf =
  let path = Filename.temp_file "mltorch_x64_" ".elf" in
  let out = Filename.temp_file "mltorch_x64_" ".out" in
  Fun.protect
    ~finally:(fun () ->
      (try Sys.remove path with Sys_error _ -> ());
      try Sys.remove out with Sys_error _ -> ())
    (fun () ->
      Out_channel.with_open_bin path (fun oc -> output_string oc elf);
      (* a developer's hook: keep the last process for a disassembler *)
      Option.iter
        (fun keep ->
          Out_channel.with_open_bin keep (fun oc -> output_string oc elf))
        (Sys.getenv_opt "MLTORCH_X64_ELF");
      Unix.chmod path 0o755;
      let fd = Unix.openfile out [ Unix.O_WRONLY; Unix.O_TRUNC ] 0o600 in
      let devnull = Unix.openfile "/dev/null" [ Unix.O_RDONLY ] 0 in
      let command =
        match runner with
        | Runner.Cpu -> [| "timeout"; string_of_int timeout; path |]
        | Runner.Qemu ->
            [| "timeout"; string_of_int timeout; "qemu-x86_64"; path |]
      in
      let pid = Unix.create_process "timeout" command devnull fd Unix.stderr in
      Unix.close fd;
      Unix.close devnull;
      match snd (Unix.waitpid [] pid) with
      | Unix.WEXITED 0 -> Ok (In_channel.with_open_bin out In_channel.input_all)
      | Unix.WEXITED n -> Error (Fmt.str "the process exited %d" n)
      | Unix.WSIGNALED n | Unix.WSTOPPED n ->
          Error (Fmt.str "the process was stopped by signal %d" n))

let decode ?(probe = false) lay out =
  if String.length out <> Int64.to_int (U.Byte_size.to_int64 lay.total) then
    Error
      (Fmt.str "the process wrote %d bytes, expected %a" (String.length out)
         U.Byte_size.pp lay.total)
  else
    let word k = String.get_int64_le out k in
    Ok
      {
        status = word 0;
        abi =
          (if not probe then None
           else
             Some
               {
                 Abi.callee_saved =
                   List.mapi
                     (fun k (n, v) -> (n, v, word (8 + (8 * k))))
                     Abi.sentinels;
                 rsp_before = word 56;
                 rsp_after = word 64;
                 mxcsr_before = Abi.altered_mxcsr;
                 mxcsr_after = word 72;
                 misaligned = word 80;
               });
        regions =
          List.map
            (fun ((s : Table.slot), off) ->
              ( s.Table.region,
                String.sub out
                  (Int64.to_int (U.Byte_offset.to_int64 off))
                  (Int64.to_int s.Table.size) ))
            lay.slots;
      }

(* One run of a prepared process over the caller's bound bytes. *)
let launch ?timeout (p : prepared) ~bound =
  let* image = with_block p ~bound in
  let* elf = Rivet_x64_elf.write image in
  let* out = execute ?timeout elf in
  decode ~probe:p.probe p.lay out

let run ?runtime ?timeout ?probe ?entry_mutation ~bound artifact =
  let* p = prepare ?runtime ?probe ?entry_mutation artifact in
  launch ?timeout p ~bound
