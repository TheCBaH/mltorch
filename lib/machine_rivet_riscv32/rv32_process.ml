(* An RV32 ELF run as a static process under qemu-riscv32. There is no RV32
   hardware to run it on, so every run is emulation: it checks instruction
   bytes and control flow, not an RV32 core's timing or memory ordering. A
   missing qemu-riscv32 is an error, never a skip. *)

type outcome = { exit_code : int; stdout : string }

let qemu = "qemu-riscv32"

(* The [qemu-riscv32] a run launches, resolved once: the first executable of
   that name on PATH, as [execvp] would find it, by its real path, with that
   file's SHA-256 and the first line of its [--version]. A bfloat16 approval
   names this binary, so a run given it launches [path], never the name. *)
module Executable = struct
  type t = { path : string; sha256 : string; version : string }

  let sha256_file path =
    In_channel.with_open_bin path (fun ic ->
        let h = Pt2_sha256.create () in
        let buf = Bytes.create 65536 in
        let rec go () =
          match In_channel.input ic buf 0 (Bytes.length buf) with
          | 0 -> Pt2_sha256.Digest.to_hex (Pt2_sha256.finish h)
          | n ->
              Pt2_sha256.add_string h ~len:n (Bytes.unsafe_to_string buf);
              go ()
        in
        go ())

  let version_line path =
    match Unix.open_process_args_in path [| path; "--version" |] with
    | exception Unix.Unix_error (e, _, _) ->
        Error (Fmt.str "cannot start %s: %s" path (Unix.error_message e))
    | ic -> (
        let line = In_channel.input_line ic in
        match (Unix.close_process_in ic, line) with
        | Unix.WEXITED 0, Some line -> Ok line
        | _ -> Error (Fmt.str "%s --version gave no version line" path))

  (* Hashing qemu (some 15 MB) takes a noticeable fraction of a second and a
     test suite builds hundreds of routes, so the digest and version are kept
     per file: keyed by its real path and stat identity (device, inode, size,
     modification time), a replaced binary is read again. *)
  let resolve =
    let known = Hashtbl.create 1 in
    fun () ->
      let dirs =
        String.split_on_char ':'
          (Option.value (Sys.getenv_opt "PATH") ~default:"")
      in
      match
        List.find_map
          (fun d ->
            let p = Filename.concat (if d = "" then "." else d) qemu in
            match Unix.access p [ Unix.X_OK ] with
            | exception Unix.Unix_error _ -> None
            | () -> if Sys.is_directory p then None else Some p)
          dirs
      with
      | None -> Error (Fmt.str "%s is not on PATH" qemu)
      | Some found -> (
          match
            let path = Unix.realpath found in
            (path, Unix.stat path)
          with
          | exception Unix.Unix_error (e, _, _) ->
              Error (Fmt.str "%s: %s" found (Unix.error_message e))
          | path, s -> (
              let key =
                (path, s.Unix.st_dev, s.Unix.st_ino, s.Unix.st_size, s.st_mtime)
              in
              match Hashtbl.find_opt known key with
              | Some (sha256, version) -> Ok { path; sha256; version }
              | None ->
                  Result.map
                    (fun version ->
                      let sha256 = sha256_file path in
                      Hashtbl.replace known key (sha256, version);
                      { path; sha256; version })
                    (version_line path)))

  let pp ppf t = Fmt.pf ppf "%s (%s, sha256 %s)" t.path t.version t.sha256
end

(* Runs [elf] with [args], returning its exit code and standard output.
   [executable] is the qemu to launch (default [qemu-riscv32], found on PATH
   at the launch); [cpu] is qemu's [-cpu], when the default is not the one
   wanted. *)
let execute ?(timeout = 120) ?(executable = qemu) ?cpu ?(args = []) elf =
  let path = Filename.temp_file "mltorch_rv32_" ".elf" in
  let out = Filename.temp_file "mltorch_rv32_" ".out" in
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
        (Sys.getenv_opt "MLTORCH_RV32_ELF");
      Unix.chmod path 0o755;
      let fd = Unix.openfile out [ Unix.O_WRONLY; Unix.O_TRUNC ] 0o600 in
      let devnull = Unix.openfile "/dev/null" [ Unix.O_RDONLY ] 0 in
      let command =
        Array.of_list
          ([ "timeout"; string_of_int timeout; executable ]
          @ (match cpu with None -> [] | Some c -> [ "-cpu"; c ])
          @ (path :: args))
      in
      match Unix.create_process "timeout" command devnull fd Unix.stderr with
      | exception Unix.Unix_error (e, _, _) ->
          Unix.close fd;
          Unix.close devnull;
          Error
            (Fmt.str "cannot start %s: %s" executable (Unix.error_message e))
      | pid -> (
          Unix.close fd;
          Unix.close devnull;
          match snd (Unix.waitpid [] pid) with
          | Unix.WEXITED 127 -> Error (Fmt.str "%s is not installed" executable)
          | Unix.WEXITED 124 -> Error "the process timed out"
          | Unix.WEXITED n ->
              Ok
                {
                  exit_code = n;
                  stdout = In_channel.with_open_bin out In_channel.input_all;
                }
          | Unix.WSIGNALED n | Unix.WSTOPPED n ->
              Error (Fmt.str "the process was stopped by signal %d" n)))
