(* Per-call windows of a traced RTL run through scripts/coral-window.sh: the
   op (the generated kernel, inclusive of its helper) and the contraction
   helper of a 2x4x1024 bmm, and a leaf kernel (residual add 2x160 at m8).
   Operands in DTCM, no transfer plan. The trace records only the commits
   model, through the selection `coralview plan` writes. *)

module T = Machine_model_test.Model_test
module C = Machine_rivet_riscv32_coral.Rv32_mir_coral
module R = Machine_rivet_riscv32_mir.Rv32_mir_route.Registers

let configuration = "rvv-core-mini-highmem-axi"

let fresh_dir () =
  let d = Filename.temp_file "coral_window" "" in
  Sys.remove d;
  Sys.mkdir d 0o755;
  d

let run_or_fail cmd =
  match Sys.command cmd with 0 -> () | n -> Fmt.failwith "%s: exit %d" cmd n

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

(* Runs [g] once traced, then prints the windows of the functions matching
   [functions]. *)
let windows ~dir ~select ?registers ?(contractions = false) ~numerics ~oracle
    ~target ~functions tag g =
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
  T.check
    ~route:(C.route ?registers ~on_elf config)
    ~contractions
    ~pipeline:(Ssa_backends.Pipeline.Planned { numerics; target })
    ~oracle ~constant:T.positive ~calls:1 tag g;
  run_or_fail
    (Fmt.str
       "CORAL_WINDOW=../../bin/coral_window.exe ../../scripts/coral-window.sh \
        %s %s %s %s"
       configuration
       (Filename.quote (file ".elf"))
       (Filename.quote (file ".fst"))
       (Filename.quote functions))

let%expect_test "op and helper windows on the RTL core" =
  let dir = fresh_dir () in
  let select = plan dir in
  windows ~dir ~select ~contractions:true
    ~numerics:Ssa_ir.Ssa_numerics.Fp32_contracted ~oracle:T.Fp32_contracted
    ~target:Ssa_ir.Ssa_target.zve32f128 ~functions:"^(kernel|mlt_contract_)"
    "bmm_2x4x1024"
    (T.bmm_fixture ~batch:1 ~m:2 ~n:1024 ~k:4);
  let g = List.assoc "residual add 2x160" T.transformer_fixtures in
  windows ~dir ~select ~registers:R.Grouped8
    ~numerics:Ssa_ir.Ssa_numerics.Fp32_ordered ~oracle:T.Fp32
    ~target:Ssa_ir.Ssa_target.zve32f128_x32 ~functions:"^kernel$"
    "residual_add_2x160_m8" g;
  Array.iter (fun f -> Sys.remove (Filename.concat dir f)) (Sys.readdir dir);
  Sys.rmdir dir;
  [%expect
    {|
    bmm_2x4x1024 (1 invocations): bitwise
     call  function                                      start        end    cycles      self   instrs     self
        1  kernel                                         8991      15628      6637      3663     4168     2677
        2    mlt_contract_d52f7fa0572e6983                9018      11992      2974      2974     1491     1491
    function                                   calls     cycles       self    instrs      self
    kernel                                         1       6637       3663      4168      2677
    mlt_contract_d52f7fa0572e6983                  1       2974       2974      1491      1491
    residual_add_2x160_m8 (1 invocations): bitwise
     call  function                                      start        end    cycles      self   instrs     self
        1  kernel                                         1462       1809       347       347      138      138
    function                                   calls     cycles       self    instrs      self
    kernel                                         1        347        347       138       138 |}]
