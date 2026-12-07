(* Fitted by test/coral_estimate (NNLS on relative error, the memory classes pulled toward the costs the
   waveforms show) to the VME core's RTL
   calibration data in test/coral_estimate_rtl, v0.0.12 release; the suite
   fails when a fresh fit of that data no longer gives these. Cycles per unit
   of each Coral_model feature; [overlap] is the fraction of the shorter of a
   loop body's vector operations and external vector accesses that the core
   hides under the other. *)

let vme : Coral_model.Rates.t =
  [
    ("attend.dwork.ram", 0.367);
    ("attend.kblocks.ram", 876.349);
    ("attend.out.ram", 70.548);
    ("attend.qblocks.dtcm", 11225.702);
    ("attend.qblocks.ram", 4750.765);
    ("attend.scores", 57.216);
    ("class.bf16_round", 8.039);
    ("class.check_index", 21.767);
    ("class.f32_cos", 271.473);
    ("class.f32_div", 11.609);
    ("class.f32_exp", 144.810);
    ("class.f32_log", 411.928);
    ("class.f32_sin", 267.152);
    ("class.f32_sqrt", 18.488);
    ("class.int_div", 9.394);
    ("class.int_op", 5.166);
    ("class.load_dtcm", 4.109);
    ("class.load_ram", 5.673);
    ("class.local", 4.000);
    ("class.scalar_iteration", 5.409);
    ("class.store_dtcm", 3.107);
    ("class.store_ram", 7.231);
    ("class.vec_cos", 270.866);
    ("class.vec_exp", 112.296);
    ("class.vec_f32_div", 6.711);
    ("class.vec_load_dtcm", 3.473);
    ("class.vec_load_ram", 6.167);
    ("class.vec_load_strided_dtcm", 5.885);
    ("class.vec_load_strided_ram", 8.192);
    ("class.vec_log", 398.616);
    ("class.vec_other", 11.506);
    ("class.vec_sin", 276.366);
    ("class.vec_sqrt", 11.575);
    ("class.vec_store_dtcm", 3.830);
    ("class.vec_store_ram", 7.492);
    ("class.vec_store_strided_dtcm", 6.993);
    ("class.vec_sum_step", 2.068);
    ("overlap", 0.466);
    ("zvt.bf16.cols_k.ram", 1.361);
    ("zvt.bf16.packed.call", 3125.763);
    ("zvt.bf16.packed.cols_k.dtcm", 0.015);
    ("zvt.bf16.packed.rows_k.dtcm", 0.531);
    ("zvt.bf16.packed.rows_k.ram", 0.593);
    ("zvt.bf16.packed.tiles.ram", 137.804);
    ("zvt.bf16.rows_k.dtcm", 1.045);
    ("zvt.bf16.rows_k.ram", 1.188);
    ("zvt.bf16.tiles.ram", 146.591);
    ("zvt.f32.cols_k.dtcm", 1.456);
    ("zvt.f32.cols_k.ram", 1.565);
    ("zvt.f32.rows_k.dtcm", 0.854);
    ("zvt.f32.rows_k.ram", 1.035);
    ("zvt.f32.tiles.dtcm", 134.791);
    ("zvt.f32.tiles.ram", 190.209);
    ("zvt.f32.view.cols_k.dtcm", 3.029);
    ("zvt.f32.view.rows_k.dtcm", 0.216);
    ("zvt.f32.view.tiles.dtcm", 105.522);
  ]
