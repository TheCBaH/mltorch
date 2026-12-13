(* Fitted by test/coral_estimate (NNLS on relative error, the memory classes pulled toward the costs the
   waveforms show) to the VME core's RTL
   calibration data in test/coral_estimate_rtl, v0.0.12 release; the suite
   fails when a fresh fit of that data no longer gives these. Cycles per unit
   of each Coral_model feature; [overlap] is the fraction of the shorter of a
   loop body's vector operations and external vector accesses that the core
   hides under the other. *)

let vme : Coral_model.Rates.t =
  [
    ("attend.dwork.ram", 0.363);
    ("attend.kblocks.ram", 977.821);
    ("attend.out.ram", 70.066);
    ("attend.qblocks.dtcm", 11182.842);
    ("attend.qblocks.ram", 4680.159);
    ("attend.scores", 57.322);
    ("attend.stage_kv.ram", 0.000);
    ("class.bf16_round", 9.498);
    ("class.check_index", 22.355);
    ("class.f32_cos", 270.308);
    ("class.f32_div", 11.464);
    ("class.f32_exp", 143.672);
    ("class.f32_log", 410.760);
    ("class.f32_sin", 265.984);
    ("class.f32_sqrt", 17.320);
    ("class.int_div", 15.471);
    ("class.int_op", 2.418);
    ("class.load_dtcm", 4.059);
    ("class.load_ram", 5.726);
    ("class.local", 4.000);
    ("class.scalar_iteration", 2.527);
    ("class.store_dtcm", 3.086);
    ("class.store_ram", 7.376);
    ("class.vec_cos", 270.343);
    ("class.vec_exp", 112.847);
    ("class.vec_f32_div", 7.061);
    ("class.vec_load_dtcm", 3.538);
    ("class.vec_load_ram", 6.218);
    ("class.vec_load_strided_dtcm", 5.909);
    ("class.vec_load_strided_ram", 8.214);
    ("class.vec_log", 398.093);
    ("class.vec_other", 10.333);
    ("class.vec_sin", 275.843);
    ("class.vec_sqrt", 11.288);
    ("class.vec_store_dtcm", 3.812);
    ("class.vec_store_ram", 7.439);
    ("class.vec_store_strided_dtcm", 6.993);
    ("class.vec_sum_step", 1.191);
    ("overlap", 0.561);
    ("zvt.bf16.cols_k.ram", 1.371);
    ("zvt.bf16.packed.call", 3136.168);
    ("zvt.bf16.packed.cols_k.dtcm", 0.000);
    ("zvt.bf16.packed.rows_k.dtcm", 0.488);
    ("zvt.bf16.packed.rows_k.ram", 0.550);
    ("zvt.bf16.packed.tiles.ram", 162.429);
    ("zvt.bf16.rows_k.dtcm", 1.028);
    ("zvt.bf16.rows_k.ram", 1.177);
    ("zvt.bf16.tiles.ram", 160.431);
    ("zvt.f32.cols_k.dtcm", 1.446);
    ("zvt.f32.cols_k.ram", 1.550);
    ("zvt.f32.rows_k.dtcm", 0.830);
    ("zvt.f32.rows_k.ram", 0.980);
    ("zvt.f32.tiles.dtcm", 124.441);
    ("zvt.f32.tiles.ram", 203.788);
    ("zvt.f32.view.cols_k.dtcm", 3.032);
    ("zvt.f32.view.rows_k.dtcm", 0.235);
    ("zvt.f32.view.tiles.dtcm", 102.886);
  ]
