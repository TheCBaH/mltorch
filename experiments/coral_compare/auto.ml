(* Compare the model driver's vector candidate order with LMUL 4 first.
   Each graph here is a single ordered FP32 invocation. *)
module C = Machine_rivet_riscv32_coral.Rv32_mir_coral
module R = Machine_rivet_riscv32_mir.Rv32_mir_route.Registers
module T = Machine_model_test.Model_test
module F = Native_test.Graph_fixtures

let config =
  {
    C.Config.dir = Sys.getenv "CORALNPU_DATA";
    configuration = "vme-core-mini-axi";
    flags = [ "--cycles=50000000" ];
    deadline = 600.;
  }

let target_of = R.target

let run op width order =
  let height =
    match Sys.getenv_opt "CORAL_PROBE_ROWS" with
    | None -> 16
    | Some n -> int_of_string n
  in
  let graph () =
    F.build "check"
      Graph_builder.(
        let* x = input ~shape:(F.s 1 1 1 1 height width) () in
        match op with
        | "exp" -> exp x
        | "sigmoid" -> sigmoid x
        | "silu" -> silu x
        | "add" -> add x x
        | _ ->
            let axis = if op = "C" then Axis.C else Axis.W in
            softmax { Reduce.Softmax.axis } x)
  in
  let planned target =
    Ssa_backends.Pipeline.Planned
      { numerics = Ssa_ir.Ssa_numerics.Fp32_ordered; target }
  in
  let runs = ref [] in
  let candidate registers =
    let on_elf bytes =
      Option.iter
        (fun path ->
          Out_channel.with_open_bin path (fun oc -> output_string oc bytes))
        (Sys.getenv_opt "CORAL_PROBE_ELF")
    in
    let on_run (o : C.Run.t) = runs := (R.name registers, o.mcycle) :: !runs in
    (C.route ~registers ~on_run ~on_elf config, planned (target_of registers))
  in
  (* the vectorizer's decisions at each width, for the disassembly check *)
  let report inv =
    List.iter
      (fun r ->
        match
          Ssa_backends.plan ~contractions:true
            ~numerics:Ssa_ir.Ssa_numerics.Fp32_ordered ~target:(target_of r) inv
        with
        | Error e -> Printf.eprintf "%s: %s\n%!" (R.name r) e
        | Ok plan ->
            List.iter
              (fun (d : Ssa_ir.Ssa_vectorize.Decision.t) ->
                Printf.eprintf "%s trips=%Ld executions=%Ld %s\n%!" (R.name r)
                  d.trips d.executions
                  (match d.outcome with
                  | Vectorized -> "vectorized"
                  | Kept_scalar why -> Ssa_ir.Ssa_vectorize.Reason.name why))
              plan.vectorized)
      [ R.Grouped8; R.Grouped ]
  in
  let candidates inv =
    if Sys.getenv_opt "CORAL_PROBE_PLAN" = Some "1" then report inv;
    let narrower = [ R.Grouped; R.Grouped8; R.Single ] in
    let widths =
      match order with
      | "m4-first" -> narrower
      | "coverage" -> R.ordered_fp32 ~contractions:true inv
      | _ -> R.auto
    in
    List.map candidate widths
  in
  let passed = ref false in
  let same a b =
    passed := T.bits a = T.bits b;
    !passed
  in
  T.check ~candidates ~same
    ~route:(C.route ~registers:R.Single config)
    ~pipeline:(planned Ssa_ir.Ssa_target.zve32f128)
    ~contractions:true ~oracle:T.Fp32 ~calls:1 op graph;
  match !runs with
  | [ (selected, cycles) ] when !passed ->
      Printf.printf "%s %dx%d %s %s %Ld\n%!" op height width order selected
        cycles
  | _ -> failwith "expected one bitwise-correct invocation"

let () =
  match Array.to_list Sys.argv with
  | [
   _;
   (("exp" | "sigmoid" | "silu" | "add" | "C" | "W") as op);
   width;
   (("auto" | "m4-first" | "coverage") as order);
  ] ->
      run op (int_of_string width) order
  | _ ->
      prerr_endline
        "auto.exe exp|sigmoid|silu|add|C|W WIDTH auto|m4-first|coverage";
      exit 2
