(* The model's fastest variants of a problem, shared by the two search tests,
   which are separate files so each stays under the per-file time budget. *)

module G = Dma_gemm
module M = Dma_model

(* DTCM for the kernel's slots: the SoC's, less the stack (2 KiB), the
   mailbox and the alignment the layout gives them. *)
let normal = (32 * 1024) - 3072
let highmem = (1024 * 1024) - 3072
let budget_of = Coral_transfer.Transfer_units.Bytes.of_int
let rows_of = Coral_transfer.Transfer_units.Rows.of_int
let extent = Core.Dim.extent

let report problems =
  List.iter
    (fun (soc, budget, engines, m, width, depth) ->
      Fmt.pr "%s, %d x %d x %d:@." soc m width depth;
      List.concat_map
        (fun engine ->
          match
            M.variants ~budget:(budget_of budget) ~engine ~m:(rows_of m)
              ~width:(extent width) ~depth:(extent depth) ()
          with
          | Ok v -> v
          | Error r ->
              Fmt.pr "  %s: %a@." (G.Engine.name engine) M.Refusal.pp r;
              [])
        engines
      |> List.sort (fun (x, _) (y, _) -> Float.compare x y)
      |> List.iteri (fun k (cycles, t) ->
          if k < 3 then
            Fmt.pr "  %.0f cycles, %.1f ops/cycle: %s@." cycles
              (float_of_int (G.ops t) /. cycles)
              (G.name t)))
    problems
