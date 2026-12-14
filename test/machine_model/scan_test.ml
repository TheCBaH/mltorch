(* M10.1: split linear scan against the reference allocator on the model
   kernels of both targets — both pass the same checker, and what each costs
   — and which kernels catch each linear-scan mutation. *)

open Machine_ir
module M = Machine_model.Mir_model
module F = Native_test.Graph_fixtures

(* The structured route is the default; [~frontend] lowers the same graphs
   through another route. The comparison route's kernels keep the shapes the
   scheduling evidence (sink moves, flags-writer motion) was first measured
   on, which the structured route's smaller kernels no longer exercise. *)
let kernels ?frontend () =
  let one name g = (name, g) in
  [
    one "chain" (F.chain ());
    one "bmm"
      (F.build "bmm"
         Graph_builder.(
           let* a = input ~shape:(F.s 1 1 1 2 5 7) () in
           let* b = input ~shape:(F.s 1 1 1 2 7 3) () in
           bmm a b));
    one "softmax"
      (F.build "softmax"
         Graph_builder.(
           let* x = input ~shape:(F.s 1 1 2 3 4 5) () in
           softmax { Reduce.Softmax.axis = Axis.C } x));
    one "sdpa" (Routes_test.sdpa ());
    (* a padded, strided 3x3 convolution: enough loops and addresses to
       exhaust the full x86-64 pools *)
    one "conv"
      (F.build "conv"
         Graph_builder.(
           let* x = input ~shape:(F.s 2 1 1 7 7 3) () in
           let* w = constant ~shape:(F.s 4 1 1 3 3 3) () in
           let* bias = constant ~shape:(F.s1c 4) () in
           let axis = F.conv_axis ~kernel:3 ~stride:2 ~pad:1 in
           conv2d
             {
               Conv.Conv2d.h = axis;
               w = axis;
               in_channels = Dim.extent 3;
               groups = Op_config.Pos.of_int 1;
             }
             ~x ~weight:w ~bias ()));
  ]
  |> List.concat_map (fun (name, g) ->
      let b = Model_test.bundle g in
      let generic =
        match frontend with
        | None ->
            M.generic
              (Result.get_ok
                 (M.prepare ~pipeline:Ssa_backends.Pipeline.Exact b))
        | Some frontend ->
            List.map
              (fun inv ->
                let p =
                  Result.get_ok
                    (Ssa_backends.program ~frontend Ssa_backends.Pipeline.Exact
                       inv)
                in
                let planning =
                  Mir_planning.make
                    ~subject:(Machine_lower.Mir_lower.subject p)
                    ~policy:"reference_f64" ~schedule:"scalar"
                    ~precision:Mir_planning.Precision.F64
                    ~lanes:(Mir_type.Lanes.of_int 1)
                    ~fma:Mir_planning.Fma.Forbidden ~capabilities:[]
                in
                (Result.get_ok
                   (Err.payload
                      (Machine_lower.Mir_lower.program ~planning:(Some planning)
                         p)))
                  .Machine_lower.Mir_lower.program)
              b.Loop_ir.Loop_bundle.invocations
      in
      List.mapi
        (fun k gen ->
          ( Fmt.str "%s/%d" name k,
            gen,
            M.sites (List.nth b.Loop_ir.Loop_bundle.invocations k) ))
        generic)

module Run
    (T : Mir_sel.TARGET)
    (R : Machine_alloc.Mir_linear_scan.POOL)
    (X : sig
      val name : string

      val select :
        sites:Mir_failure.Site_entry.t array ->
        Mir_verify.Generic.t ->
        Mir_sel.Make(T).Verified.t
    end) =
struct
  module A = Machine_alloc.Mir_ref_alloc.Make (T) (R)
  module Ls = Machine_alloc.Mir_linear_scan.Make (T) (R)
  module V = Mir_phys_verify.Make (T)
  module C = Machine_check.Mir_checker.Make (T)

  let verdict v phys =
    match Err.payload (V.verify phys) with
    | Error d -> Fmt.str "physical verifier: %a" Mir_diagnostic.pp d
    | Ok phys -> (
        match Err.payload (C.check v phys) with
        | Error e -> Fmt.str "checker: %a" Machine_check.Mir_checker.pp_error e
        | Ok () -> "checked")

  let compare () =
    List.iter
      (fun (name, gen, sites) ->
        let v = X.select ~sites gen in
        let r = A.allocate v and l = Ls.allocate v in
        Fmt.pr "%s %s:@.  reference %s: %a@.  linear scan %s: %a@." X.name name
          (verdict v r) Machine_alloc.Mir_alloc_stats.pp
          (Machine_alloc.Mir_alloc_stats.of_program r)
          (verdict v l) Machine_alloc.Mir_alloc_stats.pp
          (Machine_alloc.Mir_alloc_stats.of_program l))
      (kernels ())

  (* linear scan alone: its verdict and its costs *)
  let scanned () =
    List.iter
      (fun (name, gen, sites) ->
        let v = X.select ~sites gen in
        let l = Ls.allocate v in
        Fmt.pr "%s %s: %s; %a@." X.name name (verdict v l)
          Machine_alloc.Mir_alloc_stats.pp
          (Machine_alloc.Mir_alloc_stats.of_program l))
      (kernels ())

  let mutations () =
    List.iter
      (fun (label, mutation) ->
        let caught =
          List.filter_map
            (fun (name, gen, sites) ->
              let v = X.select ~sites gen in
              match verdict v (Ls.allocate ~mutation v) with
              | "checked" -> None
              | e -> Some (name ^ ": " ^ e))
            (kernels ())
        in
        Fmt.pr "%s %s: %s@." X.name label
          (match caught with
          | [] -> "NOT CAUGHT"
          | first :: _ ->
              Fmt.str "caught on %d kernels; first %s" (List.length caught)
                first))
      Machine_alloc.Mir_linear_scan.Mutation.
        [
          ("call interval", Call_interval);
          ("hole", Hole);
          ("live tie", Live_tie);
          ("needed eviction", Needed_eviction);
          ("split move", Split_move);
        ]
end

module A64_select_ = struct
  let select ~sites g =
    (Result.get_ok
       (Err.payload
          (Machine_target_aarch64.A64_select.program ~sites
             ~unlisted:Mir_failure.Unlisted.Unreachable g)))
      .Machine_target_aarch64.A64_select.selected
end

module X64_select_ = struct
  let select ~sites g =
    (Result.get_ok
       (Err.payload
          (Machine_target_x86_64.X64_select.program ~sites
             ~unlisted:Mir_failure.Unlisted.Unreachable g)))
      .Machine_target_x86_64.X64_select.selected
end

module A64 =
  Run (Machine_target_aarch64.A64) (Machine_target_aarch64.A64_regs)
    (struct
      let name = "aarch64"

      let select ~sites g =
        (Result.get_ok
           (Err.payload
              (Machine_target_aarch64.A64_select.program ~sites
                 ~unlisted:Mir_failure.Unlisted.Unreachable g)))
          .Machine_target_aarch64.A64_select.selected
    end)

module X64 =
  Run (Machine_target_x86_64.X64) (Machine_target_x86_64.X64_regs)
    (struct
      let name = "x86_64"

      let select ~sites g =
        (Result.get_ok
           (Err.payload
              (Machine_target_x86_64.X64_select.program ~sites
                 ~unlisted:Mir_failure.Unlisted.Unreachable g)))
          .Machine_target_x86_64.X64_select.selected
    end)

(* Three registers a bank: pressure on every kernel, so splitting, spilling,
   eviction and lifetime holes all decide something. *)
let take n l = List.filteri (fun i _ -> i < n) l

module A64_small =
  Run
    (Machine_target_aarch64.A64)
    (struct
      include Machine_target_aarch64.A64_regs

      let allocatable bank = take 3 (allocatable bank)
    end)
    (struct
      include A64_select_

      let name = "aarch64, 3 registers"
    end)

module X64_small =
  Run
    (Machine_target_x86_64.X64)
    (struct
      include Machine_target_x86_64.X64_regs

      let allocatable bank = take 3 (allocatable bank)
    end)
    (struct
      include X64_select_

      let name = "x86_64, 3 registers"
    end)

(* The hole mutation is caught under pressure on both targets, and with full
   pools on x86-64 only by the convolution: its loop exits reload values while
   every other register is taken, into one an interval holds across a lifetime
   hole. AArch64's larger pools always leave one free there. A needed eviction
   is caught under pressure only: with full pools no eviction meets an operand
   of the instruction that evicts. *)
let%expect_test "under pressure: both checked; what each mutation breaks" =
  A64_small.compare ();
  X64_small.compare ();
  A64_small.mutations ();
  X64_small.mutations ();
  [%expect
    {|
    aarch64, 3 registers chain/0:
      reference checked: 91 instructions; 0 register moves, 120 stores, 140 loads, 0 slot moves, 0 rematerialized; 98 slots (632 bytes)
      linear scan checked: 91 instructions; 7 register moves, 61 stores, 49 loads, 0 slot moves, 8 rematerialized; 26 slots (172 bytes)
    aarch64, 3 registers chain/1:
      reference checked: 58 instructions; 0 register moves, 80 stores, 82 loads, 0 slot moves, 0 rematerialized; 67 slots (476 bytes)
      linear scan checked: 58 instructions; 13 register moves, 37 stores, 32 loads, 0 slot moves, 3 rematerialized; 16 slots (116 bytes)
    aarch64, 3 registers chain/2:
      reference checked: 30 instructions; 0 register moves, 42 stores, 46 loads, 0 slot moves, 0 rematerialized; 33 slots (216 bytes)
      linear scan checked: 30 instructions; 6 register moves, 11 stores, 9 loads, 0 slot moves, 2 rematerialized; 7 slots (48 bytes)
    aarch64, 3 registers bmm/0:
      reference checked: 38 instructions; 0 register moves, 61 stores, 64 loads, 0 slot moves, 0 rematerialized; 47 slots (320 bytes)
      linear scan checked: 38 instructions; 9 register moves, 19 stores, 19 loads, 0 slot moves, 5 rematerialized; 11 slots (76 bytes)
    aarch64, 3 registers softmax/0:
      reference checked: 66 instructions; 0 register moves, 92 stores, 106 loads, 0 slot moves, 0 rematerialized; 71 slots (480 bytes)
      linear scan checked: 66 instructions; 15 register moves, 27 stores, 24 loads, 0 slot moves, 8 rematerialized; 15 slots (104 bytes)
    aarch64, 3 registers sdpa/0:
      reference checked: 123 instructions; 0 register moves, 180 stores, 209 loads, 0 slot moves, 0 rematerialized; 140 slots (988 bytes)
      linear scan checked: 123 instructions; 22 register moves, 89 stores, 82 loads, 0 slot moves, 18 rematerialized; 26 slots (188 bytes)
    aarch64, 3 registers conv/0:
      reference checked: 105 instructions; 0 register moves, 139 stores, 161 loads, 0 slot moves, 0 rematerialized; 114 slots (732 bytes)
      linear scan checked: 105 instructions; 7 register moves, 69 stores, 56 loads, 0 slot moves, 11 rematerialized; 30 slots (196 bytes)
    x86_64, 3 registers chain/0:
      reference checked: 92 instructions; 0 register moves, 121 stores, 141 loads, 0 slot moves, 0 rematerialized; 99 slots (632 bytes)
      linear scan checked: 92 instructions; 10 register moves, 56 stores, 48 loads, 0 slot moves, 12 rematerialized; 25 slots (160 bytes)
    x86_64, 3 registers chain/1:
      reference checked: 55 instructions; 0 register moves, 77 stores, 79 loads, 0 slot moves, 0 rematerialized; 64 slots (428 bytes)
      linear scan checked: 55 instructions; 12 register moves, 35 stores, 28 loads, 0 slot moves, 10 rematerialized; 13 slots (92 bytes)
    x86_64, 3 registers chain/2:
      reference checked: 36 instructions; 0 register moves, 48 stores, 53 loads, 0 slot moves, 0 rematerialized; 39 slots (256 bytes)
      linear scan checked: 36 instructions; 9 register moves, 13 stores, 12 loads, 0 slot moves, 2 rematerialized; 9 slots (60 bytes)
    x86_64, 3 registers bmm/0:
      reference checked: 38 instructions; 0 register moves, 61 stores, 64 loads, 0 slot moves, 0 rematerialized; 47 slots (308 bytes)
      linear scan checked: 38 instructions; 9 register moves, 19 stores, 18 loads, 0 slot moves, 5 rematerialized; 12 slots (80 bytes)
    x86_64, 3 registers softmax/0:
      reference checked: 86 instructions; 0 register moves, 112 stores, 135 loads, 0 slot moves, 0 rematerialized; 91 slots (628 bytes)
      linear scan checked: 86 instructions; 21 register moves, 33 stores, 27 loads, 0 slot moves, 17 rematerialized; 15 slots (104 bytes)
    x86_64, 3 registers sdpa/0:
      reference checked: 151 instructions; 0 register moves, 207 stores, 245 loads, 0 slot moves, 0 rematerialized; 167 slots (1184 bytes)
      linear scan checked: 151 instructions; 26 register moves, 88 stores, 76 loads, 0 slot moves, 33 rematerialized; 26 slots (184 bytes)
    x86_64, 3 registers conv/0:
      reference checked: 100 instructions; 0 register moves, 134 stores, 155 loads, 0 slot moves, 0 rematerialized; 109 slots (688 bytes)
      linear scan checked: 100 instructions; 11 register moves, 62 stores, 54 loads, 0 slot moves, 12 rematerialized; 28 slots (180 bytes)
    aarch64, 3 registers call interval: caught on 2 kernels; first softmax/0: checker: fn0 bb6: [slot0:8] does not hold %28
    aarch64, 3 registers hole: NOT CAUGHT
    aarch64, 3 registers live tie: NOT CAUGHT
    aarch64, 3 registers needed eviction: caught on 2 kernels; first chain/0: physical verifier: allocated fn0 bb5 i242: target constraint: an instruction operand in memory
    aarch64, 3 registers split move: caught on 7 kernels; first chain/0: checker: fn0 bb1: [slot1:8] does not hold %231
    x86_64, 3 registers call interval: caught on 2 kernels; first softmax/0: checker: fn0 bb7: rdi does not hold %221
    x86_64, 3 registers hole: NOT CAUGHT
    x86_64, 3 registers live tie: caught on 6 kernels; first chain/0: physical verifier: allocated fn0 bb8 i281: target constraint: an instruction operand in memory
    x86_64, 3 registers needed eviction: caught on 7 kernels; first chain/0: physical verifier: allocated fn0 bb2 i212: target constraint: an instruction operand in memory
    x86_64, 3 registers split move: caught on 7 kernels; first chain/0: checker: fn0 bb1: edi does not hold %26 |}]

let%expect_test "both allocators pass the same checker; what each costs" =
  A64.compare ();
  X64.compare ();
  [%expect
    {|
    aarch64 chain/0:
      reference checked: 91 instructions; 0 register moves, 120 stores, 140 loads, 0 slot moves, 0 rematerialized; 98 slots (632 bytes)
      linear scan checked: 91 instructions; 20 register moves, 2 stores, 4 loads, 0 slot moves, 3 rematerialized; 2 slots (16 bytes)
    aarch64 chain/1:
      reference checked: 58 instructions; 0 register moves, 80 stores, 82 loads, 0 slot moves, 0 rematerialized; 67 slots (476 bytes)
      linear scan checked: 58 instructions; 13 register moves, 0 stores, 0 loads, 0 slot moves, 0 rematerialized; 0 slots (0 bytes)
    aarch64 chain/2:
      reference checked: 30 instructions; 0 register moves, 42 stores, 46 loads, 0 slot moves, 0 rematerialized; 33 slots (216 bytes)
      linear scan checked: 30 instructions; 9 register moves, 0 stores, 0 loads, 0 slot moves, 0 rematerialized; 0 slots (0 bytes)
    aarch64 bmm/0:
      reference checked: 38 instructions; 0 register moves, 61 stores, 64 loads, 0 slot moves, 0 rematerialized; 47 slots (320 bytes)
      linear scan checked: 38 instructions; 14 register moves, 0 stores, 0 loads, 0 slot moves, 0 rematerialized; 0 slots (0 bytes)
    aarch64 softmax/0:
      reference checked: 66 instructions; 0 register moves, 92 stores, 106 loads, 0 slot moves, 0 rematerialized; 71 slots (480 bytes)
      linear scan checked: 66 instructions; 33 register moves, 6 stores, 5 loads, 0 slot moves, 0 rematerialized; 5 slots (36 bytes)
    aarch64 sdpa/0:
      reference checked: 123 instructions; 0 register moves, 180 stores, 209 loads, 0 slot moves, 0 rematerialized; 140 slots (988 bytes)
      linear scan checked: 123 instructions; 60 register moves, 14 stores, 18 loads, 0 slot moves, 0 rematerialized; 12 slots (88 bytes)
    aarch64 conv/0:
      reference checked: 105 instructions; 0 register moves, 139 stores, 161 loads, 0 slot moves, 0 rematerialized; 114 slots (732 bytes)
      linear scan checked: 105 instructions; 24 register moves, 5 stores, 13 loads, 0 slot moves, 10 rematerialized; 5 slots (32 bytes)
    x86_64 chain/0:
      reference checked: 92 instructions; 0 register moves, 121 stores, 141 loads, 0 slot moves, 0 rematerialized; 99 slots (632 bytes)
      linear scan checked: 92 instructions; 26 register moves, 17 stores, 19 loads, 0 slot moves, 9 rematerialized; 14 slots (92 bytes)
    x86_64 chain/1:
      reference checked: 55 instructions; 0 register moves, 77 stores, 79 loads, 0 slot moves, 0 rematerialized; 64 slots (428 bytes)
      linear scan checked: 55 instructions; 11 register moves, 5 stores, 4 loads, 0 slot moves, 10 rematerialized; 4 slots (28 bytes)
    x86_64 chain/2:
      reference checked: 36 instructions; 0 register moves, 48 stores, 53 loads, 0 slot moves, 0 rematerialized; 39 slots (256 bytes)
      linear scan checked: 36 instructions; 10 register moves, 1 stores, 1 loads, 0 slot moves, 2 rematerialized; 1 slots (8 bytes)
    x86_64 bmm/0:
      reference checked: 38 instructions; 0 register moves, 61 stores, 64 loads, 0 slot moves, 0 rematerialized; 47 slots (308 bytes)
      linear scan checked: 38 instructions; 12 register moves, 5 stores, 5 loads, 0 slot moves, 3 rematerialized; 4 slots (28 bytes)
    x86_64 softmax/0:
      reference checked: 86 instructions; 0 register moves, 112 stores, 135 loads, 0 slot moves, 0 rematerialized; 91 slots (628 bytes)
      linear scan checked: 86 instructions; 34 register moves, 15 stores, 17 loads, 0 slot moves, 3 rematerialized; 11 slots (76 bytes)
    x86_64 sdpa/0:
      reference checked: 151 instructions; 0 register moves, 207 stores, 245 loads, 0 slot moves, 0 rematerialized; 167 slots (1184 bytes)
      linear scan checked: 151 instructions; 61 register moves, 30 stores, 30 loads, 0 slot moves, 15 rematerialized; 22 slots (160 bytes)
    x86_64 conv/0:
      reference checked: 100 instructions; 0 register moves, 134 stores, 155 loads, 0 slot moves, 0 rematerialized; 109 slots (688 bytes)
      linear scan checked: 100 instructions; 25 register moves, 21 stores, 22 loads, 0 slot moves, 13 rematerialized; 17 slots (112 bytes) |}]

let%expect_test "linear-scan mutations with full pools" =
  A64.mutations ();
  X64.mutations ();
  [%expect
    {|
    aarch64 call interval: caught on 2 kernels; first softmax/0: checker: fn0 bb2: w1 does not hold %29
    aarch64 hole: NOT CAUGHT
    aarch64 live tie: NOT CAUGHT
    aarch64 needed eviction: NOT CAUGHT
    aarch64 split move: caught on 3 kernels; first softmax/0: checker: fn0 bb7: x24 does not hold %225
    x86_64 call interval: caught on 2 kernels; first softmax/0: checker: fn0 bb2: esi does not hold %29
    x86_64 hole: NOT CAUGHT
    x86_64 live tie: caught on 6 kernels; first chain/0: checker: fn0 bb2: r13d does not hold %34
    x86_64 needed eviction: NOT CAUGHT
    x86_64 split move: caught on 7 kernels; first chain/0: checker: fn0 bb3: edi does not hold %26 |}]

(* Every transfer cycle broken through a frame slot instead of the cycle
   scratch register ({!Machine_alloc.Mir_scan.POOL.cycle_in_frame}, which the
   RV32 LMUL 8 pool takes for its groups), under the same pressure as
   [A64_small]: each kernel still checks, a cycle now a store and a reload
   where it was a move through the scratch. *)
module A64_frame =
  Run
    (Machine_target_aarch64.A64)
    (struct
      include Machine_target_aarch64.A64_regs

      let allocatable bank = take 3 (allocatable bank)
      let cycle_in_frame _ ~bits:_ = true
    end)
    (struct
      include A64_select_

      let name = "aarch64, cycles in the frame"
    end)

let%expect_test "transfer cycles through the frame" =
  A64_small.scanned ();
  A64_frame.scanned ();
  [%expect
    {|
    aarch64, 3 registers chain/0: checked; 91 instructions; 7 register moves, 61 stores, 49 loads, 0 slot moves, 8 rematerialized; 26 slots (172 bytes)
    aarch64, 3 registers chain/1: checked; 58 instructions; 13 register moves, 37 stores, 32 loads, 0 slot moves, 3 rematerialized; 16 slots (116 bytes)
    aarch64, 3 registers chain/2: checked; 30 instructions; 6 register moves, 11 stores, 9 loads, 0 slot moves, 2 rematerialized; 7 slots (48 bytes)
    aarch64, 3 registers bmm/0: checked; 38 instructions; 9 register moves, 19 stores, 19 loads, 0 slot moves, 5 rematerialized; 11 slots (76 bytes)
    aarch64, 3 registers softmax/0: checked; 66 instructions; 15 register moves, 27 stores, 24 loads, 0 slot moves, 8 rematerialized; 15 slots (104 bytes)
    aarch64, 3 registers sdpa/0: checked; 123 instructions; 22 register moves, 89 stores, 82 loads, 0 slot moves, 18 rematerialized; 26 slots (188 bytes)
    aarch64, 3 registers conv/0: checked; 105 instructions; 7 register moves, 69 stores, 56 loads, 0 slot moves, 11 rematerialized; 30 slots (196 bytes)
    aarch64, cycles in the frame chain/0: checked; 91 instructions; 6 register moves, 63 stores, 51 loads, 0 slot moves, 8 rematerialized; 27 slots (180 bytes)
    aarch64, cycles in the frame chain/1: checked; 58 instructions; 9 register moves, 41 stores, 36 loads, 0 slot moves, 3 rematerialized; 17 slots (124 bytes)
    aarch64, cycles in the frame chain/2: checked; 30 instructions; 4 register moves, 12 stores, 10 loads, 0 slot moves, 2 rematerialized; 8 slots (56 bytes)
    aarch64, cycles in the frame bmm/0: checked; 38 instructions; 8 register moves, 20 stores, 20 loads, 0 slot moves, 5 rematerialized; 12 slots (84 bytes)
    aarch64, cycles in the frame softmax/0: checked; 66 instructions; 13 register moves, 28 stores, 25 loads, 0 slot moves, 8 rematerialized; 16 slots (112 bytes)
    aarch64, cycles in the frame sdpa/0: checked; 123 instructions; 18 register moves, 92 stores, 85 loads, 0 slot moves, 18 rematerialized; 27 slots (196 bytes)
    aarch64, cycles in the frame conv/0: checked; 105 instructions; 7 register moves, 69 stores, 56 loads, 0 slot moves, 11 rematerialized; 30 slots (196 bytes) |}]
