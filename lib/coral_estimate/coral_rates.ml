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
    ("attend.stage_kv.ram", 0.000);
    ("class.bf16_round", 8.504);
    ("class.check_index", 21.681);
    ("class.f32_cos", 271.473);
    ("class.f32_div", 11.609);
    ("class.f32_exp", 144.810);
    ("class.f32_log", 411.928);
    ("class.f32_sin", 267.152);
    ("class.f32_sqrt", 18.488);
    ("class.int_div", 10.768);
    ("class.int_op", 4.585);
    ("class.load_dtcm", 4.109);
    ("class.load_ram", 5.673);
    ("class.local", 4.000);
    ("class.scalar_iteration", 5.409);
    ("class.store_dtcm", 3.107);
    ("class.store_ram", 7.231);
    ("class.vec_cos", 270.866);
    ("class.vec_exp", 112.448);
    ("class.vec_f32_div", 6.928);
    ("class.vec_load_dtcm", 3.529);
    ("class.vec_load_ram", 6.157);
    ("class.vec_load_strided_dtcm", 5.900);
    ("class.vec_load_strided_ram", 8.203);
    ("class.vec_log", 398.616);
    ("class.vec_other", 11.452);
    ("class.vec_sin", 276.366);
    ("class.vec_sqrt", 11.519);
    ("class.vec_store_dtcm", 3.831);
    ("class.vec_store_ram", 7.528);
    ("class.vec_store_strided_dtcm", 6.993);
    ("class.vec_sum_step", 2.041);
    ("overlap", 0.509);
    ("zvt.bf16.cols_k.ram", 1.347);
    ("zvt.bf16.packed.call", 3129.975);
    ("zvt.bf16.packed.cols_k.dtcm", 0.014);
    ("zvt.bf16.packed.rows_k.dtcm", 0.531);
    ("zvt.bf16.packed.rows_k.ram", 0.593);
    ("zvt.bf16.packed.tiles.ram", 141.724);
    ("zvt.bf16.rows_k.dtcm", 1.056);
    ("zvt.bf16.rows_k.ram", 1.198);
    ("zvt.bf16.tiles.ram", 153.887);
    ("zvt.f32.cols_k.dtcm", 1.454);
    ("zvt.f32.cols_k.ram", 1.563);
    ("zvt.f32.rows_k.dtcm", 0.858);
    ("zvt.f32.rows_k.ram", 1.039);
    ("zvt.f32.tiles.dtcm", 135.757);
    ("zvt.f32.tiles.ram", 192.502);
    ("zvt.f32.view.cols_k.dtcm", 3.036);
    ("zvt.f32.view.rows_k.dtcm", 0.213);
    ("zvt.f32.view.tiles.dtcm", 105.377);
  ]
