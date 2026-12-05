(* Fitted by test/coral_estimate (NNLS on relative error, the memory classes pulled toward the costs the
   waveforms show) to the VME core's RTL
   calibration data in test/coral_estimate_rtl, v0.0.10 release; the suite
   fails when a fresh fit of that data no longer gives these. Cycles per unit
   of each Coral_model feature; [overlap] is the fraction of the shorter of a
   loop body's vector operations and external vector accesses that the core
   hides under the other. *)

let vme : Coral_model.Rates.t =
  [
    ("attend.dwork.ram", 0.367);
    ("attend.kblocks.ram", 877.060);
    ("attend.out.ram", 70.536);
    ("attend.qblocks.dtcm", 11227.118);
    ("attend.qblocks.ram", 4749.911);
    ("attend.scores", 57.193);
    ("class.bf16_round", 8.077);
    ("class.check_index", 21.627);
    ("class.f32_cos", 271.474);
    ("class.f32_div", 11.609);
    ("class.f32_exp", 176.840);
    ("class.f32_log", 411.928);
    ("class.f32_sin", 267.152);
    ("class.f32_sqrt", 18.488);
    ("class.int_div", 9.504);
    ("class.int_op", 5.120);
    ("class.load_dtcm", 4.109);
    ("class.load_ram", 5.673);
    ("class.local", 4.000);
    ("class.scalar_iteration", 5.409);
    ("class.store_dtcm", 3.107);
    ("class.store_ram", 7.231);
    ("class.vec_cos", 352.621);
    ("class.vec_exp", 195.648);
    ("class.vec_f32_div", 6.749);
    ("class.vec_load_dtcm", 3.473);
    ("class.vec_load_ram", 6.174);
    ("class.vec_load_strided_dtcm", 5.884);
    ("class.vec_load_strided_ram", 8.192);
    ("class.vec_log", 427.371);
    ("class.vec_other", 10.004);
    ("class.vec_sin", 347.121);
    ("class.vec_sqrt", 11.577);
    ("class.vec_store_dtcm", 3.829);
    ("class.vec_store_ram", 7.491);
    ("class.vec_store_strided_dtcm", 6.993);
    ("class.vec_sum_step", 2.093);
    ("overlap", 0.470);
    ("zvt.bf16.cols_k.ram", 1.359);
    ("zvt.bf16.packed.call", 3120.381);
    ("zvt.bf16.packed.cols_k.dtcm", 0.015);
    ("zvt.bf16.packed.rows_k.dtcm", 0.531);
    ("zvt.bf16.packed.rows_k.ram", 0.593);
    ("zvt.bf16.packed.tiles.ram", 138.516);
    ("zvt.bf16.rows_k.dtcm", 1.046);
    ("zvt.bf16.rows_k.ram", 1.190);
    ("zvt.bf16.tiles.ram", 146.764);
    ("zvt.f32.cols_k.dtcm", 1.461);
    ("zvt.f32.cols_k.ram", 1.568);
    ("zvt.f32.rows_k.dtcm", 0.851);
    ("zvt.f32.rows_k.ram", 1.033);
    ("zvt.f32.tiles.dtcm", 130.268);
    ("zvt.f32.tiles.ram", 190.444);
    ("zvt.f32.view.cols_k.dtcm", 3.042);
    ("zvt.f32.view.rows_k.dtcm", 0.204);
    ("zvt.f32.view.tiles.dtcm", 107.419);
  ]
