(* The horizontal combine of a relaxed sum, timed on the RTL core: RMS norm
   under the relaxed policy, its guest ELF built with the marker symbols the
   Machine IR emitter adds around each adjacent-pair lane tree, traced (the
   commits model only) and windowed by coral_window's --pc-range. Operands in
   DTCM, no transfer plan. The probe shapes are the smallest that schedule
   the sum at both widths (at least four full vectors, so 128 lanes at LMUL
   8), a two-row one and the upstream matmul's hidden size; each prints its
   plan's sum decisions and must show one window a row. *)

module T = Machine_model_test.Model_test
module C = Machine_rivet_riscv32_coral.Rv32_mir_coral
module R = Machine_rivet_riscv32_mir.Rv32_mir_route.Registers
module F = Machine_model_test.Transformer_fixtures

let configuration = "rvv-core-mini-highmem-axi"
let numerics = Ssa_ir.Ssa_numerics.Simd_fp32_relaxed

let fresh_dir () =
  let d = Filename.temp_file "combine_window" "" in
  Sys.remove d;
  Sys.mkdir d 0o755;
  d

let run_or_fail cmd =
  match Sys.command cmd with 0 -> () | n -> Fmt.failwith "%s: exit %d" cmd n

(* What [cmd] prints, as lines. *)
let lines_of ~dir cmd =
  let out = Filename.concat dir "out.txt" in
  run_or_fail (cmd ^ " > " ^ Filename.quote out);
  let text = In_channel.with_open_bin out In_channel.input_all in
  Sys.remove out;
  List.filter (fun l -> l <> "") (String.split_on_char '\n' text)

let plan dir =
  let data = Sys.getenv "CORALNPU_DATA" in
  run_or_fail
    (Fmt.str
       "coralview plan -p %s --catalog=%s/catalogs/%s_sim.catalog.fst \
        --model=commits -o %s > /dev/null"
       configuration data
       (String.map (function '-' -> '_' | c -> c) configuration)
       (Filename.quote dir));
  Filename.concat dir "select"

(* Each invocation's relaxed sums, as the plan decided them. *)
let sums ~target g =
  List.concat_map
    (fun inv ->
      match Ssa_backends.plan ~numerics ~target inv with
      | Ok p ->
          List.map
            (fun (d : Ssa_ir.Ssa_vector_sum.Decision.t) ->
              match d.Ssa_ir.Ssa_vector_sum.Decision.outcome with
              | Ssa_ir.Ssa_vector_sum.Decision.Scheduled _ -> "scheduled"
              | Ssa_ir.Ssa_vector_sum.Decision.Kept_sequential r ->
                  "kept " ^ Ssa_ir.Ssa_vector_sum.Reason.name r)
            p.Ssa_ir.Ssa_plan.sums
      | Error e -> [ "refused " ^ e ])
    (T.bundle (g ())).Loop_ir.Loop_bundle.invocations

(* Runs [g] once traced, bitwise against the policy's own schedule on the
   generic route; the ELF and the trace are [dir/tag.elf] and [dir/tag.fst]. *)
let traced ~dir ~select ~markers ~registers ~target tag g =
  let file ext = Filename.concat dir (tag ^ ext) in
  let config =
    {
      C.Config.dir = Sys.getenv "CORALNPU_DATA";
      configuration;
      deadline = Deadline.seconds;
      flags =
        [
          "--cycles=500000000";
          "--trace_file=" ^ file ".fst";
          "--trace_select=" ^ select;
        ];
    }
  in
  let on_elf bytes =
    Out_channel.with_open_bin (file ".elf") (fun oc -> output_string oc bytes)
  in
  let pipeline = Ssa_backends.Pipeline.Planned { numerics; target } in
  T.check
    ~route:(C.route ~markers ~registers ~on_elf config)
    ~pipeline
    ~oracle:(Machine_model_test.Plan_oracle.make ~pipeline ())
    ~constant:T.positive ~calls:1 tag g;
  (file ".elf", file ".fst")

let window ~dir (elf, fst) =
  lines_of ~dir
    (Fmt.str
       "CORAL_WINDOW=../../bin/coral_window.exe ../../scripts/coral-window.sh \
        %s %s %s '^kernel$' --pc-range mlt_mark_0"
       configuration (Filename.quote elf) (Filename.quote fst))

let widths =
  [
    ("m4", R.Grouped, Ssa_ir.Ssa_target.zve32f128);
    ("m8", R.Grouped8, Ssa_ir.Ssa_target.zve32f128_m8);
  ]

let%expect_test "the combine's share of a relaxed RMS norm" =
  let dir = fresh_dir () in
  let select = plan dir in
  List.iter
    (fun (rows, hidden) ->
      List.iter
        (fun (width, registers, target) ->
          let g () = F.rms_norm_graph ~narrow:false ~rows ~hidden () in
          let tag = Fmt.str "rms_%dx%d_%s" rows hidden width in
          Fmt.pr "%s sums: %s@." tag (String.concat ", " (sums ~target g));
          let run =
            traced ~dir ~select ~markers:true ~registers ~target tag g
          in
          let out = window ~dir run in
          (* the per-call row of the range: windows, cycles, share *)
          let row = List.nth out (List.length out - 1) in
          print_endline row;
          match
            List.filter (fun s -> s <> "") (String.split_on_char ' ' row)
          with
          | [ _; _; _; windows; _; _; _; _ ] ->
              if int_of_string windows < rows then
                Fmt.pr "  fewer windows than rows@."
          | _ -> Fmt.pr "  no per-call row@.")
        widths)
    [ (1, 128); (2, 160); (1, 640) ];
  Array.iter (fun f -> Sys.remove (Filename.concat dir f)) (Sys.readdir dir);
  Sys.rmdir dir;
  [%expect
    {|
    rms_1x128_m4 sums: scheduled
    rms_1x128_m4 (1 invocations): bitwise
    mlt_mark_0               kernel                             1340       1        52        3       419   12.4%
    rms_1x128_m8 sums: scheduled
    rms_1x128_m8 (1 invocations): bitwise
    mlt_mark_0               kernel                             1324       1        99        5       359   27.6%
    rms_2x160_m4 sums: scheduled
    rms_2x160_m4 (1 invocations): bitwise
    mlt_mark_0               kernel                             1464       2       102        6       973   10.5%
    rms_2x160_m8 sums: scheduled
    rms_2x160_m8 (1 invocations): bitwise
    mlt_mark_0               kernel                             1432       2       198       10       785   25.2%
    rms_1x640_m4 sums: scheduled
    rms_1x640_m4 (1 invocations): bitwise
    mlt_mark_0               kernel                             1737       1        52        3      1478    3.5%
    rms_1x640_m8 sums: scheduled
    rms_1x640_m8 (1 invocations): bitwise
    mlt_mark_0               kernel                             1721       1        99        5      1050    9.4% |}]

(* The markers are symbols only: with them and without, the same text bytes,
   the same function symbols (value and size) and the same per-function
   profile of the trace; with them, the range is found. *)
let%expect_test "markers change no code" =
  let dir = fresh_dir () in
  let select = plan dir in
  let g () = F.rms_norm_graph ~narrow:false ~rows:2 ~hidden:160 () in
  let registers = R.Grouped8 and target = Ssa_ir.Ssa_target.zve32f128_m8 in
  let off = traced ~dir ~select ~markers:false ~registers ~target "off" g in
  let on = traced ~dir ~select ~markers:true ~registers ~target "on" g in
  let text (elf, _) =
    lines_of ~dir (Fmt.str "readelf -x .text %s" (Filename.quote elf))
    |> List.filter (fun l -> String.starts_with ~prefix:"  0x" l)
  in
  let functions (elf, _) =
    lines_of ~dir (Fmt.str "nm -S %s" (Filename.quote elf))
    |> List.filter (fun l ->
        match String.split_on_char ' ' l with
        | [ _; _; ("T" | "t"); _ ] -> true
        | _ -> false)
  in
  let markers (elf, _) =
    lines_of ~dir (Fmt.str "nm -S %s" (Filename.quote elf))
    |> List.filter (fun l ->
        match String.split_on_char ' ' l with
        | [ _; _; name ] -> String.starts_with ~prefix:"mlt_mark_" name
        | _ -> false)
  in
  let profile (elf, fst) =
    lines_of ~dir
      (Fmt.str
         "coralview commits -p %s --elf=%s --profile=10 --profile-by=function \
          %s"
         configuration (Filename.quote elf) (Filename.quote fst))
    |> List.fold_left
         (fun (inside, acc) l ->
           if String.starts_with ~prefix:"function " l then (true, l :: acc)
           else if inside then (true, l :: acc)
           else (false, acc))
         (false, [])
    |> snd |> List.rev
  in
  let same what f =
    Fmt.pr "%s: %s@." what (if f off = f on then "equal" else "DIFFER")
  in
  same "text" text;
  same "function symbols" functions;
  same "function profile" profile;
  Fmt.pr "markers without: %d, with: %d@."
    (List.length (markers off))
    (List.length (markers on));
  List.iter print_endline (profile on);
  Array.iter (fun f -> Sys.remove (Filename.concat dir f)) (Sys.readdir dir);
  Sys.rmdir dir;
  [%expect
    {|
    off (1 invocations): bitwise
    on (1 invocations): bitwise
    text: equal
    function symbols: equal
    function profile: equal
    markers without: 0, with: 2
    function                  count  cycles  share     d->r
    _start                     1080    2126  64.4%     5.45
    kernel                      282     785  23.8%    25.73
    mir_entry                    10      22   0.7%     5.10 |}]
