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
    ("attend.kblocks.ram", 2111.301);
    ("attend.out.ram", 20.676);
    ("attend.qblocks.dtcm", 5042.291);
    ("attend.qblocks.ram", 0.000);
    ("attend.scores", 17.648);
    ("attend.stage_kv.dtcm", 0.218);
    ("attend.stage_kv.ram", 0.650);
    ("attend.stage_q.dtcm", 3.217);
    ("attend.stage_q.ram", 5.907);
    ("class.bf16_round", 9.834);
    ("class.check_index", 22.355);
    ("class.f32_cos", 270.308);
    ("class.f32_div", 11.480);
    ("class.f32_exp", 143.672);
    ("class.f32_log", 410.760);
    ("class.f32_sin", 265.984);
    ("class.f32_sqrt", 17.338);
    ("class.int_div", 17.250);
    ("class.int_op", 1.667);
    ("class.load_dtcm", 4.063);
    ("class.load_ram", 5.726);
    ("class.local", 4.000);
    ("class.scalar_iteration", 2.503);
    ("class.store_dtcm", 3.086);
    ("class.store_ram", 7.384);
    ("class.vec_cos", 270.343);
    ("class.vec_exp", 111.766);
    ("class.vec_f32_div", 7.181);
    ("class.vec_load_dtcm", 3.607);
    ("class.vec_load_ram", 6.191);
    ("class.vec_load_strided_dtcm", 5.866);
    ("class.vec_load_strided_ram", 8.111);
    ("class.vec_log", 398.093);
    ("class.vec_other", 11.619);
    ("class.vec_sin", 275.843);
    ("class.vec_sqrt", 11.222);
    ("class.vec_store_dtcm", 3.808);
    ("class.vec_store_ram", 7.461);
    ("class.vec_store_strided_dtcm", 6.993);
    ("class.vec_sum_step", 0.672);
    ("class.vec_sum_term", 5.455);
    ("overlap", 0.515);
    ("zvt.bf16.cols_k.ram", 1.357);
    ("zvt.bf16.packed.call", 3136.168);
    ("zvt.bf16.packed.cols_k.dtcm", 0.000);
    ("zvt.bf16.packed.rows_k.dtcm", 0.487);
    ("zvt.bf16.packed.rows_k.ram", 0.550);
    ("zvt.bf16.packed.tiles.ram", 169.130);
    ("zvt.bf16.rows_k.dtcm", 1.040);
    ("zvt.bf16.rows_k.ram", 1.187);
    ("zvt.bf16.tiles.ram", 169.693);
    ("zvt.f32.cols_k.dtcm", 1.437);
    ("zvt.f32.cols_k.ram", 1.542);
    ("zvt.f32.rows_k.dtcm", 0.839);
    ("zvt.f32.rows_k.ram", 0.989);
    ("zvt.f32.tiles.dtcm", 127.568);
    ("zvt.f32.tiles.ram", 209.053);
    ("zvt.f32.view.cols_k.dtcm", 3.032);
    ("zvt.f32.view.rows_k.dtcm", 0.235);
    ("zvt.f32.view.tiles.dtcm", 102.886);
  ]
