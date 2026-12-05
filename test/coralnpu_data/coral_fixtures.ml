(* The archive's own guest programs on every MPACT configuration the manifest
   lists them for: the producer's fixtures, run by the profile's launch command,
   each required to exit 0 and print its pass marker. MPACT runs one in
   milliseconds where the RTL testbenches take minutes, so this is the
   functional check of the matrix, vector and bfloat16 extensions and of the
   packaged kernels; the cycle counts of the RTL are for the suites that need
   them. Three fixtures are left out because the archive's own scripts drive
   them rather than the bare launch command: [batch_limits.elf] (the
   simulator's limits), [exit_status.elf] (status modes) and [host_ram.elf]
   (16 bytes of stdin). Each run has a scratch directory of its own as its
   working directory. Exits 1 when any fixture fails. *)

let harness_driven = [ "batch_limits.elf"; "exit_status.elf"; "host_ram.elf" ]

(* The DDR HTIF fixtures read 16 bytes of stdin into DDR and round-trip a
   4 KiB file through the working directory, as [ddr-tests.sh mpact] runs
   them. Without the trailing [B] that asks for the bounds checks: MPACT does
   not refuse a buffer crossing the end of DDR (it reads past it), only the
   RTL does. *)
let ddr_htif = [ "ddr_htif.elf"; "ddr_htif_tcm1m.elf" ]
let ddr_htif_input = "0123456789abcdef"
let ddr_htif_file = ("coral-ddr-io.tmp", 4096)
let dir = Sys.argv.(1)

let or_exit pp = function
  | Ok v -> v
  | Error e ->
      Fmt.epr "%a@." pp e;
      exit 1

let manifest =
  let text =
    In_channel.with_open_bin
      (Filename.concat dir Coral_profile.manifest_file)
      In_channel.input_all
  in
  or_exit Coral_profile.pp_error (Err.payload (Coral_manifest.of_string text))

let contains ~sub s =
  let n = String.length sub and m = String.length s in
  let rec go i = i + n <= m && (String.sub s i n = sub || go (i + 1)) in
  go 0

(* The simulator's output and exit status, killed after a minute, run in the
   scratch directory [cwd] with [input] as its stdin. *)
let run ~cwd ~input argv =
  let out = Filename.temp_file "coral_fixture" ".log" in
  let inp = Filename.temp_file "coral_fixture" ".in" in
  Out_channel.with_open_bin inp (fun oc -> Out_channel.output_string oc input);
  let fd = Unix.openfile out [ Unix.O_WRONLY; Unix.O_TRUNC ] 0o600 in
  let ifd = Unix.openfile inp [ Unix.O_RDONLY ] 0 in
  let pid =
    Unix.create_process "sh"
      (Array.of_list
         ("sh" :: "-c" :: {|cd "$0" && exec "$@"|} :: cwd :: "timeout" :: "60"
        :: argv))
      ifd fd fd
  in
  Unix.close fd;
  Unix.close ifd;
  let _, status = Unix.waitpid [] pid in
  let text = In_channel.with_open_bin out In_channel.input_all in
  Sys.remove out;
  Sys.remove inp;
  (status, text)

(* A fresh, empty working directory; [clean] removes it and what the guest
   left there. *)
let scratch () =
  let d = Filename.temp_file "coral_fixture" ".d" in
  Sys.remove d;
  Sys.mkdir d 0o700;
  d

let clean d =
  Array.iter (fun f -> Sys.remove (Filename.concat d f)) (Sys.readdir d);
  Sys.rmdir d

let file_bytes path =
  if Sys.file_exists path then
    Some (In_channel.with_open_bin path In_channel.length)
  else None

let sha256_file path =
  let h = Pt2_sha256.create () in
  Pt2_sha256.add_string h (In_channel.with_open_bin path In_channel.input_all);
  Pt2_sha256.Digest.to_hex (Pt2_sha256.finish h)

let failed = ref false

let () =
  let mpact =
    List.filter_map
      (fun (c : Coral_manifest.Configuration.t) ->
        if String.equal c.backend "mpact" then Some c.name else None)
      manifest.configurations
  in
  List.iter
    (fun name ->
      let p =
        or_exit Coral_profile.pp_error
          (Err.payload (Coral_profile.load ~dir name))
      in
      List.iter
        (fun (f : Coral_manifest.Fixture.t) ->
          let elf = Filename.concat dir f.path in
          if
            List.mem p.configuration_id f.configuration_ids
            && not (List.mem (Filename.basename f.path) harness_driven)
          then (
            let verdict =
              if not (String.equal (sha256_file elf) f.sha256) then
                "the ELF does not match the manifest's SHA-256"
              else
                let htif = List.mem (Filename.basename f.path) ddr_htif in
                let cwd = scratch () in
                let status, text =
                  run ~cwd
                    ~input:(if htif then ddr_htif_input else "")
                    (Coral_profile.argv ~dir ~elf p)
                in
                let name, bytes = ddr_htif_file in
                let left = file_bytes (Filename.concat cwd name) in
                clean cwd;
                match (status, text) with
                | Unix.WEXITED 0, text
                  when contains ~sub:f.marker text
                       && ((not htif) || left = Some (Int64.of_int bytes)) ->
                    f.marker
                | Unix.WEXITED 0, text when contains ~sub:f.marker text ->
                    Fmt.str "%s without a %d-byte %s" f.marker bytes name
                | Unix.WEXITED 0, _ -> "exit 0 without " ^ f.marker
                | Unix.WEXITED n, _ -> Fmt.str "exit %d" n
                | (Unix.WSIGNALED n | Unix.WSTOPPED n), _ ->
                    Fmt.str "signal %d" n
            in
            if not (String.equal verdict f.marker) then failed := true;
            Fmt.pr "%s %s: %s@." name (Filename.basename f.path) verdict))
        manifest.fixtures)
    mpact;
  if !failed then exit 1
