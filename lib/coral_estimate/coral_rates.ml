(* Fitted by test/coral_estimate (NNLS on relative error, the memory classes pulled toward the costs the
   waveforms show) to the VME core's RTL
   calibration data in test/coral_estimate_rtl, v0.0.12 release; the suite
   fails when a fresh fit of that data no longer gives these. Cycles per unit
   of each Coral_model feature; [overlap] is the fraction of the shorter of a
   loop body's vector operations and external vector accesses that the core
   hides under the other. *)

let vme : Coral_model.Rates.t =
  [
    ("attend.dwork.dtcm", 0.027);
    ("attend.dwork.ram", 0.081);
    ("attend.kblocks.ram", 2111.182);
    ("attend.out.ram", 20.676);
    ("attend.qblocks.dtcm", 5042.182);
    ("attend.qblocks.ram", 0.000);
    ("attend.scores", 17.649);
    ("attend.stage_kv.dtcm", 0.218);
    ("attend.stage_kv.ram", 0.650);
    ("attend.stage_q.dtcm", 3.217);
    ("attend.stage_q.ram", 5.908);
    ("class.bf16_round", 9.821);
    ("class.check_index", 22.355);
    ("class.f32_cos", 270.326);
    ("class.f32_div", 11.480);
    ("class.f32_exp", 143.690);
    ("class.f32_log", 410.778);
    ("class.f32_sin", 266.002);
    ("class.f32_sqrt", 17.339);
    ("class.int_div", 17.206);
    ("class.int_op", 1.685);
    ("class.load_dtcm", 4.063);
    ("class.load_ram", 5.723);
    ("class.local", 4.000);
    ("class.scalar_iteration", 2.502);
    ("class.store_dtcm", 3.086);
    ("class.store_ram", 7.384);
    ("class.vec_cos", 270.278);
    ("class.vec_exp", 111.397);
    ("class.vec_f32_div", 7.177);
    ("class.vec_load_dtcm", 3.607);
    ("class.vec_load_ram", 6.190);
    ("class.vec_load_strided_dtcm", 5.867);
    ("class.vec_load_strided_ram", 8.110);
    ("class.vec_log", 398.028);
    ("class.vec_other", 12.128);
    ("class.vec_sin", 275.778);
    ("class.vec_sqrt", 11.224);
    ("class.vec_store_dtcm", 3.807);
    ("class.vec_store_ram", 7.461);
    ("class.vec_store_strided_dtcm", 6.997);
    ("class.vec_sum_step", 0.665);
    ("class.vec_sum_term", 5.450);
    ("overlap", 0.515);
    ("zvt.bf16.cols_k.ram", 1.358);
    ("zvt.bf16.packed.call", 3134.102);
    ("zvt.bf16.packed.cols_k.dtcm", 0.000);
    ("zvt.bf16.packed.rows_k.dtcm", 0.487);
    ("zvt.bf16.packed.rows_k.ram", 0.550);
    ("zvt.bf16.packed.tiles.ram", 169.148);
    ("zvt.bf16.rows_k.dtcm", 1.040);
    ("zvt.bf16.rows_k.ram", 1.187);
    ("zvt.bf16.tiles.ram", 169.535);
    ("zvt.f32.cols_k.dtcm", 1.435);
    ("zvt.f32.cols_k.ram", 1.540);
    ("zvt.f32.rows_k.dtcm", 0.841);
    ("zvt.f32.rows_k.ram", 0.990);
    ("zvt.f32.tiles.dtcm", 127.862);
    ("zvt.f32.tiles.ram", 209.198);
    ("zvt.f32.view.cols_k.dtcm", 3.033);
    ("zvt.f32.view.rows_k.dtcm", 0.235);
    ("zvt.f32.view.tiles.dtcm", 102.886);
  ]
