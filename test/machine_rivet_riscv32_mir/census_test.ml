(* The forms each binary32 bundle's published RV32 artifacts emit, summed over
   its invocations: scalar and Zve32f plans under [Fp32_ordered]. A selection
   change moves these counts before any simulator runs. *)

module M = Machine_model.Mir_model
module T = Machine_model_test.Model_test
module R = Machine_rivet_riscv32_mir.Rv32_mir_route
module C = Machine_rivet_riscv32_mir.Rv32_mir_census

let planned target =
  Ssa_backends.Pipeline.Planned
    { numerics = Ssa_ir.Ssa_numerics.Fp32_ordered; target }

let census ?registers pipeline g =
  let b = T.bundle (g ()) in
  match M.prepare ~pipeline b with
  | Error _ -> Error "refused"
  | Ok m ->
      List.fold_left2
        (fun acc inv g ->
          Result.bind acc (fun (acc : C.Census.t) ->
              Result.bind
                (R.publish ?registers ~allocation:R.Allocation.Scanned
                   ~sites:(M.sites inv) g)
                (fun published ->
                  match Err.payload (C.of_artifact published.R.artifact) with
                  | Error r ->
                      Error
                        (Fmt.str "%a"
                           Machine_rivet_riscv32_mir.Rv32_mir_form.Refusal.pp r)
                  | Ok (c : C.Census.t) ->
                      let vector =
                        List.fold_left
                          (fun v (k, n) ->
                            let n' =
                              Option.value ~default:0 (List.assoc_opt k v)
                            in
                            (k, n + n') :: List.remove_assoc k v)
                          acc.vector c.vector
                        |> List.sort (fun (a, _) (b, _) -> String.compare a b)
                      in
                      Ok
                        {
                          C.Census.instructions =
                            acc.instructions + c.instructions;
                          vector;
                          configurations = acc.configurations + c.configurations;
                          grouped = acc.grouped + c.grouped;
                          spills = acc.spills + c.spills;
                          reloads = acc.reloads + c.reloads;
                          remats = acc.remats + c.remats;
                          frame_bytes = Int64.add acc.frame_bytes c.frame_bytes;
                          helper_calls = acc.helper_calls + c.helper_calls;
                        })))
        (Ok
           {
             C.Census.instructions = 0;
             vector = [];
             configurations = 0;
             grouped = 0;
             spills = 0;
             reloads = 0;
             remats = 0;
             frame_bytes = 0L;
             helper_calls = 0;
           })
        b.Loop_ir.Loop_bundle.invocations (M.generic m)

let show fixtures =
  List.iter
    (fun (name, g) ->
      List.iter
        (fun (tname, target) ->
          match census (planned target) g with
          | Error e -> Fmt.pr "%s, %s: %s@." name tname e
          | Ok c -> Fmt.pr "@[<v 2>%s, %s:@,%a@]@." name tname C.Census.pp c)
        [
          ("scalar", Ssa_ir.Ssa_target.scalar);
          ("zve32f128", Ssa_ir.Ssa_target.zve32f128);
        ])
    fixtures

let%expect_test "forms of the vector fixtures" =
  show T.vector_fixtures;
  [%expect
    {|
    relu then add over C=32, scalar:
      instructions 100, configurations 0, spills 0, reloads 0, remats 0, frame 64 bytes, helper calls 0
      vector none
    relu then add over C=32, zve32f128:
      instructions 153, configurations 2, spills 0, reloads 0, remats 0, frame 64 bytes, helper calls 0
      vector vfadd.vv 8, vfmerge.vfm 4, vle32.v 20, vmflt.vf 4, vse32.v 12
    softmax over H, W=32, scalar:
      instructions 283, configurations 0, spills 0, reloads 0, remats 0, frame 32 bytes, helper calls 0
      vector none
    softmax over H, W=32, zve32f128:
      instructions 283, configurations 0, spills 0, reloads 0, remats 0, frame 32 bytes, helper calls 0
      vector none
    layer_norm over H, W=32, scalar:
      instructions 126, configurations 0, spills 0, reloads 0, remats 0, frame 80 bytes, helper calls 0
      vector none
    layer_norm over H, W=32, zve32f128:
      instructions 126, configurations 0, spills 0, reloads 0, remats 0, frame 80 bytes, helper calls 0
      vector none
    conv, batch norm, relu to C=32, scalar:
      instructions 285, configurations 0, spills 4, reloads 8, remats 9, frame 208 bytes, helper calls 0
      vector none
    conv, batch norm, relu to C=32, zve32f128:
      instructions 675, configurations 21, spills 9, reloads 16, remats 15, frame 208 bytes, helper calls 0
      vector vfadd.vf 4, vfadd.vv 52, vfmerge.vfm 4, vfmul.vf 12, vfmul.vv 8, vfmv.v.f 4, vfrdiv.vf 4, vfsqrt.v 4, vfsub.vv 4, vle32.v 32, vlse32.v 12, vmflt.vf 4, vmv.v.v 36, vse32.v 20 |}]

let%expect_test "forms of the matrix products" =
  show T.contraction_fixtures;
  [%expect
    {|
    linear 9x32 k64, scalar:
      instructions 70, configurations 0, spills 0, reloads 0, remats 0, frame 32 bytes, helper calls 0
      vector none
    linear 9x32 k64, zve32f128:
      instructions 209, configurations 7, spills 0, reloads 0, remats 0, frame 64 bytes, helper calls 0
      vector vfadd.vv 24, vfmul.vf 12, vfmv.v.f 4, vlse32.v 8, vmv.v.v 12, vse32.v 12
    linear 9x32 k64 bias, scalar:
      instructions 81, configurations 0, spills 0, reloads 0, remats 0, frame 48 bytes, helper calls 0
      vector none
    linear 9x32 k64 bias, zve32f128:
      instructions 232, configurations 7, spills 0, reloads 0, remats 0, frame 80 bytes, helper calls 0
      vector vfadd.vv 24, vfmul.vf 12, vfmv.v.f 4, vle32.v 8, vlse32.v 8, vmv.v.v 12, vse32.v 12
    linear 7x29 k63 bias, scalar:
      instructions 116, configurations 0, spills 0, reloads 0, remats 0, frame 48 bytes, helper calls 0
      vector none
    linear 7x29 k63 bias, zve32f128:
      instructions 201, configurations 5, spills 0, reloads 0, remats 0, frame 96 bytes, helper calls 0
      vector vfadd.vv 8, vfmul.vf 4, vfmul.vv 4, vfmv.f.s 4, vfmv.s.f 4, vfmv.v.f 4, vfredosum.vs 4, vle32.v 12, vlse32.v 4, vmv.v.v 4, vse32.v 4
    bmm 1x9x32 k64, scalar:
      instructions 66, configurations 0, spills 0, reloads 0, remats 0, frame 32 bytes, helper calls 0
      vector none
    bmm 1x9x32 k64, zve32f128:
      instructions 183, configurations 7, spills 0, reloads 0, remats 0, frame 48 bytes, helper calls 0
      vector vfadd.vv 12, vfmul.vf 12, vfmv.v.f 4, vle32.v 8, vmv.v.v 12, vse32.v 12
    bmm 3x7x29 k63, scalar:
      instructions 116, configurations 0, spills 0, reloads 0, remats 0, frame 64 bytes, helper calls 0
      vector none
    bmm 3x7x29 k63, zve32f128:
      instructions 196, configurations 5, spills 0, reloads 0, remats 0, frame 80 bytes, helper calls 0
      vector vfadd.vv 4, vfmul.vf 4, vfmul.vv 4, vfmv.f.s 4, vfmv.s.f 4, vfmv.v.f 4, vfredosum.vs 4, vle32.v 8, vlse32.v 4, vmv.v.v 4, vse32.v 4 |}]

(* The fused vector multiply-add under each binary32 policy, on the Zve32f
   plans of the matrix products: the ordered policy never fuses; the
   contracted one fuses each single-product sum's accumulation, the
   broadcast operand as its scalar ([vfmacc.vf]). *)
let%expect_test "vfmacc by policy" =
  List.iter
    (fun (name, g) ->
      let count numerics =
        match
          census
            (Ssa_backends.Pipeline.Planned
               { numerics; target = Ssa_ir.Ssa_target.zve32f128 })
            g
        with
        | Error e -> e
        | Ok c ->
            let n m =
              Option.value ~default:0 (List.assoc_opt m c.C.Census.vector)
            in
            Fmt.str "%d (.vf %d)"
              (n "vfmacc.vv" + n "vfmacc.vf")
              (n "vfmacc.vf")
      in
      Fmt.pr "%s: fp32_ordered %s, fp32_contracted %s@." name
        (count Ssa_ir.Ssa_numerics.Fp32_ordered)
        (count Ssa_ir.Ssa_numerics.Fp32_contracted))
    T.contraction_fixtures;
  [%expect
    {|
    linear 9x32 k64: fp32_ordered 0 (.vf 0), fp32_contracted 12 (.vf 12)
    linear 9x32 k64 bias: fp32_ordered 0 (.vf 0), fp32_contracted 12 (.vf 12)
    linear 7x29 k63 bias: fp32_ordered 0 (.vf 0), fp32_contracted 4 (.vf 4)
    bmm 1x9x32 k64: fp32_ordered 0 (.vf 0), fp32_contracted 12 (.vf 12)
    bmm 3x7x29 k63: fp32_ordered 0 (.vf 0), fp32_contracted 4 (.vf 4) |}]

(* The same plans with sixteen-lane vectors in groups of four registers: the
   LMUL 4 configurations, group copies ([vmv4r.v]) and the group spills five
   groups force on the conv chain. *)
let%expect_test "forms with register groups" =
  List.iter
    (fun (name, g) ->
      match
        census ~registers:R.Registers.Grouped
          (planned Ssa_ir.Ssa_target.zve32f128)
          g
      with
      | Error e -> Fmt.pr "%s: %s@." name e
      | Ok c -> Fmt.pr "@[<v 2>%s:@,%a@]@." name C.Census.pp c)
    (T.vector_fixtures @ T.contraction_fixtures);
  [%expect
    {|
    relu then add over C=32:
      instructions 75, configurations 2 (m4 2), spills 0, reloads 0, remats 0, frame 16 bytes, helper calls 0
      vector vfadd.vv 2, vfmerge.vfm 1, vle32.v 5, vmflt.vf 1, vse32.v 3
    softmax over H, W=32:
      instructions 283, configurations 0, spills 0, reloads 0, remats 0, frame 32 bytes, helper calls 0
      vector none
    layer_norm over H, W=32:
      instructions 126, configurations 0, spills 0, reloads 0, remats 0, frame 80 bytes, helper calls 0
      vector none
    conv, batch norm, relu to C=32:
      instructions 468, configurations 21 (m4 21), spills 11, reloads 19, remats 15, frame 288 bytes, helper calls 0
      vector vfadd.vf 1, vfadd.vv 13, vfmerge.vfm 1, vfmul.vf 3, vfmul.vv 2, vfmv.v.f 1, vfrdiv.vf 1, vfsqrt.v 1, vfsub.vv 1, vle32.v 14, vlse32.v 3, vmflt.vf 1, vmv4r.v 14, vse32.v 9
    linear 9x32 k64:
      instructions 114, configurations 5 (m4 5), spills 0, reloads 0, remats 0, frame 48 bytes, helper calls 0
      vector vfadd.vv 6, vfmul.vf 3, vfmv.v.f 1, vlse32.v 2, vmv4r.v 3, vse32.v 3
    linear 9x32 k64 bias:
      instructions 125, configurations 5 (m4 5), spills 0, reloads 0, remats 0, frame 64 bytes, helper calls 0
      vector vfadd.vv 6, vfmul.vf 3, vfmv.v.f 1, vle32.v 2, vlse32.v 2, vmv4r.v 3, vse32.v 3
    linear 7x29 k63 bias:
      instructions 124, configurations 4 (m4 4), spills 0, reloads 0, remats 0, frame 64 bytes, helper calls 0
      vector vfadd.vv 2, vfmul.vf 1, vfmul.vv 1, vfmv.f.s 1, vfmv.s.f 1, vfmv.v.f 1, vfredosum.vs 1, vle32.v 3, vlse32.v 1, vmv4r.v 1, vse32.v 1
    bmm 1x9x32 k64:
      instructions 109, configurations 5 (m4 5), spills 0, reloads 0, remats 0, frame 48 bytes, helper calls 0
      vector vfadd.vv 3, vfmul.vf 3, vfmv.v.f 1, vle32.v 2, vmv4r.v 3, vse32.v 3
    bmm 3x7x29 k63:
      instructions 130, configurations 4 (m4 4), spills 0, reloads 0, remats 0, frame 80 bytes, helper calls 0
      vector vfadd.vv 1, vfmul.vf 1, vfmul.vv 1, vfmv.f.s 1, vfmv.s.f 1, vfmv.v.f 1, vfredosum.vs 1, vle32.v 2, vlse32.v 1, vmv4r.v 1, vse32.v 1 |}]

(* Where a block's items get a configuration: before the first that needs
   one, wherever the need changes, and again after a call; under the stale
   mutation only before the first. *)
let%expect_test "configuration settings" =
  let module V = Machine_rivet_riscv32_mir.Rv32_mir_form.Vconfig in
  let show ?mutation items =
    Fmt.pr "%s@."
      (String.concat " "
         (List.map
            (function
              | Some V.M1 -> "m1"
              | Some V.M4 -> "m4"
              | Some V.M8 -> "m8"
              | Some (V.M8_part n) ->
                  Printf.sprintf "m8/%d" (Machine_ir.Mir_type.Lanes.to_int n)
              | None -> "-")
            (Machine_rivet_riscv32_mir.Rv32_mir_module.configurations ?mutation
               items)))
  in
  let items =
    [
      (None, false);
      (Some V.M4, false);
      (Some V.M4, false);
      (Some V.M1, false);
      (None, true);
      (Some V.M1, false);
      (Some V.M4, false);
    ]
  in
  show items;
  show ~mutation:Machine_rivet_riscv32_mir.Rv32_mir_form.Mutation.Stale_vtype
    items;
  [%expect {|
    - m4 - m1 - m1 m4
    - m4 - - - - - |}]
