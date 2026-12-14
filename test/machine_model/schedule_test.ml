(* M10.2: block-local scheduling of the model kernels' selected programs on
   both targets — every schedule within its source order's dependences and
   reverified, what it moves, what linear scan then costs, and each dropped
   dependence class caught. *)

open Machine_ir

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
  module Sch = Machine_alloc.Mir_schedule.Make (T)
  module Ls = Machine_alloc.Mir_linear_scan.Make (T) (R)
  module Policy = Machine_alloc.Mir_schedule.Policy

  let moved (before : Sch.S.Verified.t) (after : Sch.S.Verified.t) =
    let bodies v =
      List.concat_map
        (fun (f : (_, _) Mir_func.t) ->
          List.map
            (fun (b : (_, _) Mir_block.t) ->
              List.map
                (fun (i : _ Mir_instr.t) -> i.Mir_instr.id)
                b.Mir_block.body)
            f.Mir_func.blocks)
        (Sch.S.Verified.selected v).Sch.S.program.Mir_program.funcs
    in
    List.fold_left2
      (fun n a b ->
        List.fold_left2 (fun n x y -> if x <> y then n + 1 else n) n a b)
      0 (bodies before) (bodies after)

  let compare () =
    List.iter
      (fun (name, gen, sites) ->
        let v = X.select ~sites gen in
        match (Sch.schedule Policy.Sink v, Sch.schedule Policy.Reverse v) with
        | Error r, _ | _, Error r ->
            Fmt.pr "%s %s: %a@." X.name name
              Machine_alloc.Mir_schedule.Refusal.pp r
        | Ok s, Ok r ->
            Fmt.pr
              "%s %s: sink moves %d (%a), reverse %d@.  source: %a@.  sink: \
               %a@."
              X.name name (moved v s) Mir_id.Revision.pp
              (Sch.S.Verified.selected s).Sch.S.program.Mir_program.revision
              (moved v r) Machine_alloc.Mir_alloc_stats.pp
              (Machine_alloc.Mir_alloc_stats.of_program (Ls.allocate v))
              Machine_alloc.Mir_alloc_stats.pp
              (Machine_alloc.Mir_alloc_stats.of_program (Ls.allocate s)))
      (Scan_test.kernels ())

  (* Only what the sink policy moves, on the comparison route's kernels: the
     structured route's softmax and sdpa leave it nothing to move. *)
  let moves ~frontend () =
    List.iter
      (fun (name, gen, sites) ->
        let v = X.select ~sites gen in
        match Sch.schedule Policy.Sink v with
        | Error r ->
            Fmt.pr "%s %s: %a@." X.name name
              Machine_alloc.Mir_schedule.Refusal.pp r
        | Ok s -> Fmt.pr "%s %s: sink moves %d@." X.name name (moved v s))
      (Scan_test.kernels ~frontend ())

  (* Each class dropped from the graph under the reverse order: the check
     refuses, and how often the selected verifier alone rejects the same order.
     The graph keeps a flags writer on the side of a condition range it started
     on, which is stricter than the verifier's rule: on AArch64 every writer the
     reverse order moves lands outside any range, so only the check sees it. *)
  let mutations ?frontend () =
    List.iter
      (fun (label, mutation) ->
        let caught =
          List.filter_map
            (fun (name, gen, sites) ->
              let v = X.select ~sites gen in
              match Sch.schedule ~mutation Policy.Reverse v with
              | Ok _ -> None
              | Error r ->
                  let verifier =
                    Result.is_error
                      (Err.payload
                         (Sch.S.Verified.verify
                            (Sch.reorder ~mutation Policy.Reverse v)))
                  in
                  Some (name, r, verifier))
            (Scan_test.kernels ?frontend ())
        in
        match caught with
        | [] -> Fmt.pr "%s %s: NOT CAUGHT@." X.name label
        | (name, r, _) :: _ ->
            Fmt.pr
              "%s %s: caught on %d kernels (verifier alone: %d); first %s: %a@."
              X.name label (List.length caught)
              (List.length (List.filter (fun (_, _, v) -> v) caught))
              name Machine_alloc.Mir_schedule.Refusal.pp r)
      Machine_alloc.Mir_schedule.Mutation.
        [ ("data", Data); ("flags", Flags); ("order", Order) ]
end

module A64 =
  Run (Machine_target_aarch64.A64) (Machine_target_aarch64.A64_regs)
    (struct
      include Scan_test.A64_select_

      let name = "aarch64"
    end)

module X64 =
  Run (Machine_target_x86_64.X64) (Machine_target_x86_64.X64_regs)
    (struct
      include Scan_test.X64_select_

      let name = "x86_64"
    end)

module A64_small =
  Run
    (Machine_target_aarch64.A64)
    (struct
      include Machine_target_aarch64.A64_regs

      let allocatable bank = Scan_test.take 3 (allocatable bank)
    end)
    (struct
      include Scan_test.A64_select_

      let name = "aarch64, 3 registers"
    end)

module X64_small =
  Run
    (Machine_target_x86_64.X64)
    (struct
      include Machine_target_x86_64.X64_regs

      let allocatable bank = Scan_test.take 3 (allocatable bank)
    end)
    (struct
      include Scan_test.X64_select_

      let name = "x86_64, 3 registers"
    end)

let%expect_test "dropped dependences are caught" =
  A64.mutations ();
  X64.mutations ();
  [%expect
    {|
    aarch64 data: caught on 7 kernels (verifier alone: 7); first chain/0: dependence: bb0: i201 scheduled after i202, which depends on it
    aarch64 flags: caught on 5 kernels (verifier alone: 3); first chain/0: dependence: bb2: i218 scheduled after i224, which depends on it
    aarch64 order: caught on 6 kernels (verifier alone: 6); first chain/0: dependence: bb7: i255 scheduled after i256, which depends on it
    x86_64 data: caught on 7 kernels (verifier alone: 7); first chain/0: dependence: bb1: i205 scheduled after i206, which depends on it
    x86_64 flags: caught on 5 kernels (verifier alone: 3); first chain/0: dependence: bb2: i214 scheduled after i220, which depends on it
    x86_64 order: caught on 6 kernels (verifier alone: 6); first chain/0: dependence: bb7: i255 scheduled after i256, which depends on it |}]

let%expect_test "sink scheduling, then linear scan" =
  A64.compare ();
  X64.compare ();
  A64_small.compare ();
  X64_small.compare ();
  [%expect
    {|
    aarch64 chain/0: sink moves 8 (rev1), reverse 77
      source: 91 instructions; 20 register moves, 2 stores, 4 loads, 0 slot moves, 3 rematerialized; 2 slots (16 bytes)
      sink: 91 instructions; 20 register moves, 2 stores, 4 loads, 0 slot moves, 3 rematerialized; 2 slots (16 bytes)
    aarch64 chain/1: sink moves 0 (rev0), reverse 52
      source: 58 instructions; 13 register moves, 0 stores, 0 loads, 0 slot moves, 0 rematerialized; 0 slots (0 bytes)
      sink: 58 instructions; 13 register moves, 0 stores, 0 loads, 0 slot moves, 0 rematerialized; 0 slots (0 bytes)
    aarch64 chain/2: sink moves 0 (rev0), reverse 25
      source: 30 instructions; 9 register moves, 0 stores, 0 loads, 0 slot moves, 0 rematerialized; 0 slots (0 bytes)
      sink: 30 instructions; 9 register moves, 0 stores, 0 loads, 0 slot moves, 0 rematerialized; 0 slots (0 bytes)
    aarch64 bmm/0: sink moves 0 (rev0), reverse 32
      source: 38 instructions; 14 register moves, 0 stores, 0 loads, 0 slot moves, 0 rematerialized; 0 slots (0 bytes)
      sink: 38 instructions; 14 register moves, 0 stores, 0 loads, 0 slot moves, 0 rematerialized; 0 slots (0 bytes)
    aarch64 softmax/0: sink moves 0 (rev0), reverse 52
      source: 66 instructions; 33 register moves, 6 stores, 5 loads, 0 slot moves, 0 rematerialized; 5 slots (36 bytes)
      sink: 66 instructions; 33 register moves, 6 stores, 5 loads, 0 slot moves, 0 rematerialized; 5 slots (36 bytes)
    aarch64 sdpa/0: sink moves 0 (rev0), reverse 104
      source: 123 instructions; 60 register moves, 14 stores, 18 loads, 0 slot moves, 0 rematerialized; 12 slots (88 bytes)
      sink: 123 instructions; 60 register moves, 14 stores, 18 loads, 0 slot moves, 0 rematerialized; 12 slots (88 bytes)
    aarch64 conv/0: sink moves 8 (rev1), reverse 88
      source: 105 instructions; 24 register moves, 5 stores, 13 loads, 0 slot moves, 10 rematerialized; 5 slots (32 bytes)
      sink: 105 instructions; 24 register moves, 5 stores, 13 loads, 0 slot moves, 10 rematerialized; 5 slots (32 bytes)
    x86_64 chain/0: sink moves 8 (rev1), reverse 67
      source: 92 instructions; 26 register moves, 17 stores, 19 loads, 0 slot moves, 9 rematerialized; 14 slots (92 bytes)
      sink: 92 instructions; 26 register moves, 17 stores, 19 loads, 0 slot moves, 9 rematerialized; 14 slots (92 bytes)
    x86_64 chain/1: sink moves 0 (rev0), reverse 47
      source: 55 instructions; 11 register moves, 5 stores, 4 loads, 0 slot moves, 10 rematerialized; 4 slots (28 bytes)
      sink: 55 instructions; 11 register moves, 5 stores, 4 loads, 0 slot moves, 10 rematerialized; 4 slots (28 bytes)
    x86_64 chain/2: sink moves 0 (rev0), reverse 31
      source: 36 instructions; 10 register moves, 1 stores, 1 loads, 0 slot moves, 2 rematerialized; 1 slots (8 bytes)
      sink: 36 instructions; 10 register moves, 1 stores, 1 loads, 0 slot moves, 2 rematerialized; 1 slots (8 bytes)
    x86_64 bmm/0: sink moves 0 (rev0), reverse 34
      source: 38 instructions; 12 register moves, 5 stores, 5 loads, 0 slot moves, 3 rematerialized; 4 slots (28 bytes)
      sink: 38 instructions; 12 register moves, 5 stores, 5 loads, 0 slot moves, 3 rematerialized; 4 slots (28 bytes)
    x86_64 softmax/0: sink moves 6 (rev1), reverse 73
      source: 86 instructions; 34 register moves, 15 stores, 17 loads, 0 slot moves, 3 rematerialized; 11 slots (76 bytes)
      sink: 86 instructions; 34 register moves, 15 stores, 17 loads, 0 slot moves, 3 rematerialized; 11 slots (76 bytes)
    x86_64 sdpa/0: sink moves 6 (rev1), reverse 132
      source: 151 instructions; 61 register moves, 30 stores, 30 loads, 0 slot moves, 15 rematerialized; 22 slots (160 bytes)
      sink: 151 instructions; 61 register moves, 30 stores, 30 loads, 0 slot moves, 15 rematerialized; 22 slots (160 bytes)
    x86_64 conv/0: sink moves 8 (rev1), reverse 73
      source: 100 instructions; 25 register moves, 21 stores, 22 loads, 0 slot moves, 13 rematerialized; 17 slots (112 bytes)
      sink: 100 instructions; 25 register moves, 21 stores, 22 loads, 0 slot moves, 13 rematerialized; 17 slots (112 bytes)
    aarch64, 3 registers chain/0: sink moves 8 (rev1), reverse 77
      source: 91 instructions; 7 register moves, 61 stores, 49 loads, 0 slot moves, 8 rematerialized; 26 slots (172 bytes)
      sink: 91 instructions; 7 register moves, 61 stores, 49 loads, 0 slot moves, 7 rematerialized; 26 slots (172 bytes)
    aarch64, 3 registers chain/1: sink moves 0 (rev0), reverse 52
      source: 58 instructions; 13 register moves, 37 stores, 32 loads, 0 slot moves, 3 rematerialized; 16 slots (116 bytes)
      sink: 58 instructions; 13 register moves, 37 stores, 32 loads, 0 slot moves, 3 rematerialized; 16 slots (116 bytes)
    aarch64, 3 registers chain/2: sink moves 0 (rev0), reverse 25
      source: 30 instructions; 6 register moves, 11 stores, 9 loads, 0 slot moves, 2 rematerialized; 7 slots (48 bytes)
      sink: 30 instructions; 6 register moves, 11 stores, 9 loads, 0 slot moves, 2 rematerialized; 7 slots (48 bytes)
    aarch64, 3 registers bmm/0: sink moves 0 (rev0), reverse 32
      source: 38 instructions; 9 register moves, 19 stores, 19 loads, 0 slot moves, 5 rematerialized; 11 slots (76 bytes)
      sink: 38 instructions; 9 register moves, 19 stores, 19 loads, 0 slot moves, 5 rematerialized; 11 slots (76 bytes)
    aarch64, 3 registers softmax/0: sink moves 0 (rev0), reverse 52
      source: 66 instructions; 15 register moves, 27 stores, 24 loads, 0 slot moves, 8 rematerialized; 15 slots (104 bytes)
      sink: 66 instructions; 15 register moves, 27 stores, 24 loads, 0 slot moves, 8 rematerialized; 15 slots (104 bytes)
    aarch64, 3 registers sdpa/0: sink moves 0 (rev0), reverse 104
      source: 123 instructions; 22 register moves, 89 stores, 82 loads, 0 slot moves, 18 rematerialized; 26 slots (188 bytes)
      sink: 123 instructions; 22 register moves, 89 stores, 82 loads, 0 slot moves, 18 rematerialized; 26 slots (188 bytes)
    aarch64, 3 registers conv/0: sink moves 8 (rev1), reverse 88
      source: 105 instructions; 7 register moves, 69 stores, 56 loads, 0 slot moves, 11 rematerialized; 30 slots (196 bytes)
      sink: 105 instructions; 7 register moves, 67 stores, 54 loads, 0 slot moves, 11 rematerialized; 30 slots (196 bytes)
    x86_64, 3 registers chain/0: sink moves 8 (rev1), reverse 67
      source: 92 instructions; 10 register moves, 56 stores, 48 loads, 0 slot moves, 12 rematerialized; 25 slots (160 bytes)
      sink: 92 instructions; 10 register moves, 56 stores, 48 loads, 0 slot moves, 11 rematerialized; 25 slots (160 bytes)
    x86_64, 3 registers chain/1: sink moves 0 (rev0), reverse 47
      source: 55 instructions; 12 register moves, 35 stores, 28 loads, 0 slot moves, 10 rematerialized; 13 slots (92 bytes)
      sink: 55 instructions; 12 register moves, 35 stores, 28 loads, 0 slot moves, 10 rematerialized; 13 slots (92 bytes)
    x86_64, 3 registers chain/2: sink moves 0 (rev0), reverse 31
      source: 36 instructions; 9 register moves, 13 stores, 12 loads, 0 slot moves, 2 rematerialized; 9 slots (60 bytes)
      sink: 36 instructions; 9 register moves, 13 stores, 12 loads, 0 slot moves, 2 rematerialized; 9 slots (60 bytes)
    x86_64, 3 registers bmm/0: sink moves 0 (rev0), reverse 34
      source: 38 instructions; 9 register moves, 19 stores, 18 loads, 0 slot moves, 5 rematerialized; 12 slots (80 bytes)
      sink: 38 instructions; 9 register moves, 19 stores, 18 loads, 0 slot moves, 5 rematerialized; 12 slots (80 bytes)
    x86_64, 3 registers softmax/0: sink moves 6 (rev1), reverse 73
      source: 86 instructions; 21 register moves, 33 stores, 27 loads, 0 slot moves, 17 rematerialized; 15 slots (104 bytes)
      sink: 86 instructions; 21 register moves, 35 stores, 30 loads, 0 slot moves, 17 rematerialized; 15 slots (104 bytes)
    x86_64, 3 registers sdpa/0: sink moves 6 (rev1), reverse 132
      source: 151 instructions; 26 register moves, 88 stores, 76 loads, 0 slot moves, 33 rematerialized; 26 slots (184 bytes)
      sink: 151 instructions; 27 register moves, 90 stores, 78 loads, 0 slot moves, 33 rematerialized; 26 slots (184 bytes)
    x86_64, 3 registers conv/0: sink moves 8 (rev1), reverse 73
      source: 100 instructions; 11 register moves, 62 stores, 54 loads, 0 slot moves, 12 rematerialized; 28 slots (180 bytes)
      sink: 100 instructions; 11 register moves, 62 stores, 54 loads, 0 slot moves, 11 rematerialized; 28 slots (180 bytes) |}]

(* The comparison route's kernels: the sink policy moves instructions in
   softmax and sdpa (the structured route's are already compact), and dropping
   the flags class is caught on four kernels, not the structured route's two or
   three. *)
let%expect_test "comparison route: sink moves and dropped dependences" =
  let frontend = Ssa_backends.Frontend.Direct in
  A64.moves ~frontend ();
  X64.moves ~frontend ();
  A64.mutations ~frontend ();
  X64.mutations ~frontend ();
  [%expect
    {|
    aarch64 chain/0: sink moves 8
    aarch64 chain/1: sink moves 0
    aarch64 chain/2: sink moves 0
    aarch64 bmm/0: sink moves 0
    aarch64 softmax/0: sink moves 4
    aarch64 sdpa/0: sink moves 16
    aarch64 conv/0: sink moves 8
    x86_64 chain/0: sink moves 8
    x86_64 chain/1: sink moves 0
    x86_64 chain/2: sink moves 0
    x86_64 bmm/0: sink moves 0
    x86_64 softmax/0: sink moves 6
    x86_64 sdpa/0: sink moves 8
    x86_64 conv/0: sink moves 8
    aarch64 data: caught on 7 kernels (verifier alone: 7); first chain/0: dependence: bb0: i201 scheduled after i202, which depends on it
    aarch64 flags: caught on 4 kernels (verifier alone: 2); first chain/0: dependence: bb2: i218 scheduled after i224, which depends on it
    aarch64 order: caught on 6 kernels (verifier alone: 6); first chain/0: dependence: bb7: i255 scheduled after i256, which depends on it
    x86_64 data: caught on 7 kernels (verifier alone: 7); first chain/0: dependence: bb1: i205 scheduled after i206, which depends on it
    x86_64 flags: caught on 4 kernels (verifier alone: 2); first chain/0: dependence: bb2: i214 scheduled after i220, which depends on it
    x86_64 order: caught on 6 kernels (verifier alone: 6); first chain/0: dependence: bb7: i255 scheduled after i256, which depends on it |}]
