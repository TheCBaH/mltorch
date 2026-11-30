(* A bound image as a static RV32 ELF executable, built by [Elf.Exec]: one
   PT_LOAD per segment, no section headers, flagged with the profile's ABI. Nothing is linked: Rivet has already
   placed every byte. *)

let perms (p : Rivet_asm_core.Perms.t) =
  {
    Elf.Exec.read = p.Rivet_asm_core.Perms.read;
    write = p.Rivet_asm_core.Perms.write;
    execute = p.Rivet_asm_core.Perms.execute;
  }

(* The initialized bytes, then the zero-filled tail at the next address; the
   sections are named [name].data and [name].bss. *)
let segment name (s : Rivet_image.segment) : Elf.Exec.segment =
  let len = String.length s.Rivet_image.bytes in
  let data =
    if len = 0 then []
    else
      [
        {
          Elf.Exec.name = name ^ ".data";
          addr = s.Rivet_image.address;
          align = 1L;
          content = Elf.Exec.Bytes s.Rivet_image.bytes;
        };
      ]
  and bss =
    if s.Rivet_image.zero_fill = 0 then []
    else
      [
        {
          Elf.Exec.name = name ^ ".bss";
          addr = Int64.add s.Rivet_image.address (Int64.of_int len);
          align = 1L;
          content = Elf.Exec.Zero (Int64.of_int s.Rivet_image.zero_fill);
        };
      ]
  in
  {
    Elf.Exec.perms = perms s.Rivet_image.perms;
    paddr = None;
    sections = data @ bss;
  }

let write ?(profile = Rv32_profile.default) (image : Rivet_image.t) :
    (string, string) result =
  match image.Rivet_image.entry with
  | None -> Error "image has no entry"
  | Some entry ->
      let segments =
        List.filter
          (fun (s : Rivet_image.segment) ->
            String.length s.Rivet_image.bytes > 0 || s.Rivet_image.zero_fill > 0)
          image.Rivet_image.segments
      in
      let spec =
        {
          Elf.Exec.target = Elf.Target.riscv (Rv32_profile.elf_abi profile);
          entry;
          segments =
            List.mapi
              (fun i s -> segment (Printf.sprintf ".seg%d" i) s)
              segments;
          headers = Elf.Exec.Unmapped;
          gnu_stack = None;
          section_headers = false;
          symbols = [];
        }
      in
      Result.map_error
        (Fmt.str "%a" Elf.Exec.pp_error)
        (Err.payload (Elf.Exec.build spec))
