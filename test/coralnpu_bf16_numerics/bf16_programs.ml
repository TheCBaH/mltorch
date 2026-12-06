(* The probe programs, one per instruction form, each [peak_entry(table)]
   under the Table ABI: the In slots in order, then one Out slot. Each loop
   runs a fixed count with a fixed [vl] (8 bfloat16 lanes at e16 m1, which
   any VLEN from 128 holds; 1 for the [.vf] rows), so no pointer step depends
   on the core. Results leave through integer stores only: [vse16]/[vse32] of
   the destination, or [fmv.x.w] then [sw]. *)

open Coralnpu_kernels.Peak_kernels
module Fpr = Reg.Fpr
module Form = Coral_bf16_approval.Form
module R = Bf16_rows

let i x = Item.insn x

let le16 ws =
  let b = Bytes.create (2 * List.length ws) in
  List.iteri (fun k w -> Bytes.set_uint16_le b (2 * k) w) ws;
  Bytes.to_string b

let le32 ws =
  let b = Bytes.create (4 * List.length ws) in
  List.iteri
    (fun k w -> Bytes.set_int32_le b (4 * k) (Int32.of_int (R.w32 w)))
    ws;
  Bytes.to_string b

(* [xs] padded to a multiple of 8 with [pad]. *)
let pad8 pad xs =
  let n = List.length xs in
  xs @ List.init ((8 - (n mod 8)) mod 8) (fun _ -> pad)

type t = {
  name : string;
  form : Form.t option;  (** None for the capture control. *)
  items : unit -> (Item.t list, error) Err.t;
  inputs : string list;  (** One [In] slot each. *)
  out_bytes : int;
  iterations : int;  (** Loop trips, for the simulators' budgets. *)
  check : string -> string list * (R.C.t * bool) list;
      (** The golden lines and the class results, from the Out bytes. *)
}

let ( let* ) = Err.bind

(* Table slot [k]'s address into [dst]. *)
let slot dst k = lw dst Gpr.a0 (4 * k)

(* [count] trips of [body], counted down in a6; [count] may exceed 12 bits. *)
let counted name count body =
  let l = Label.named name in
  let* set = Insn.load_imm Gpr.a6 count in
  Ok
    (List.map i set
    @ [ Item.label l ]
    @ body
    @ [ addi Gpr.a6 Gpr.a6 (-1); bnez Gpr.a6 l ])

let finish = [ li Gpr.a0 0; i Insn.Ret ]
let e16 = Vtype.Sew.E16
let e32 = Vtype.Sew.E32
let m1 = Vtype.Lmul.M1

(* vl = [n] at [sew], LMUL 1. *)
let vl n sew = [ li Gpr.t1 n; vset_item ~avl:Gpr.t1 sew m1 ]
let all16 = List.init 0x10000 Fun.id

(* {1 Widen} *)

let widen_report rows =
  let tallies = R.tally rows in
  let nans = List.filter (fun (c, _, _, _) -> c = R.C.Nan) rows in
  let count f = List.length (List.filter f nans) in
  let lines =
    R.class_lines tallies
    @ [
        Fmt.str "  info nan results: payload kept %d, canonical %d, other %d"
          (count (fun (_, _, g, w) -> g = w))
          (count (fun (_, _, g, _) -> g = R.canonical32))
          (count (fun (_, _, g, w) -> g <> w && g <> R.canonical32));
      ]
  in
  (lines, R.results tallies)

let widen_v =
  {
    name = "widen_v";
    form = Some Form.Widen_v;
    items =
      (fun () ->
        let* loop =
          counted "widen" (0x10000 / 8)
            [
              vle e16 Vreg.v8 Gpr.a1;
              i (Insn.Vfwcvtbf16 { dst = Vreg.v16; src = Vreg.v8 });
              vse e32 Vreg.v16 Gpr.a2;
              addi Gpr.a1 Gpr.a1 16;
              addi Gpr.a2 Gpr.a2 32;
            ]
        in
        Ok
          (start_items
          @ [ slot Gpr.a1 0; slot Gpr.a2 1 ]
          @ vl 8 e16 @ loop @ finish));
    inputs = [ le16 all16 ];
    out_bytes = 4 * 0x10000;
    iterations = 0x10000 / 8;
    check =
      (fun out ->
        widen_report
          (List.map
             (fun b -> (R.class16 b, R.hex b, R.word32 out b, R.widen b))
             all16));
  }

let scalar_widen =
  let boxed = List.map (fun b -> 0xFFFF_0000 lor b) all16 in
  let n = 0x10000 + List.length R.unboxed_widen in
  {
    name = "scalar_widen";
    form = Some Form.Scalar_widen;
    items =
      (fun () ->
        let* loop =
          counted "swiden" n
            [
              flw Fpr.ft0 Gpr.a1 0;
              i (Insn.Fcvt_s_bf16 { dst = Fpr.ft1; src = Fpr.ft0 });
              i (Insn.Fmv_x_w { dst = Gpr.t2; src = Fpr.ft1 });
              sw Gpr.t2 Gpr.a2 0;
              addi Gpr.a1 Gpr.a1 4;
              addi Gpr.a2 Gpr.a2 4;
            ]
        in
        Ok (start_items @ [ slot Gpr.a1 0; slot Gpr.a2 1 ] @ loop @ finish));
    inputs = [ le32 (boxed @ R.unboxed_widen) ];
    out_bytes = 4 * n;
    iterations = n;
    check =
      (fun out ->
        let lines, results =
          widen_report
            (List.map
               (fun b -> (R.class16 b, R.hex b, R.word32 out b, R.widen b))
               all16)
        in
        let unboxed =
          List.mapi (fun k w -> (w, R.word32 out (0x10000 + k))) R.unboxed_widen
        in
        ( lines
          @ [
              Fmt.str
                "  info unboxed operands read as the canonical NaN: %d/%d%a"
                (List.length
                   (List.filter (fun (_, g) -> g = R.canonical32) unboxed))
                (List.length unboxed)
                Fmt.(
                  list ~sep:nop (fun ppf (w, g) ->
                      if g <> R.canonical32 then pf ppf " %#x -> %#x" w g))
                unboxed;
            ],
          results ));
  }

let flh =
  {
    name = "flh";
    form = Some Form.Flh;
    items =
      (fun () ->
        let* loop =
          counted "flh" 0x10000
            [
              flh Fpr.ft0 Gpr.a1 0;
              i (Insn.Fmv_x_w { dst = Gpr.t2; src = Fpr.ft0 });
              sw Gpr.t2 Gpr.a2 0;
              addi Gpr.a1 Gpr.a1 2;
              addi Gpr.a2 Gpr.a2 4;
            ]
        in
        Ok (start_items @ [ slot Gpr.a1 0; slot Gpr.a2 1 ] @ loop @ finish));
    inputs = [ le16 all16 ];
    out_bytes = 4 * 0x10000;
    iterations = 0x10000;
    check =
      (fun out ->
        let tallies =
          R.tally
            (List.map
               (fun b ->
                 (R.class16 b, R.hex b, R.word32 out b, 0xFFFF_0000 lor b))
               all16)
        in
        (R.class_lines tallies, R.results tallies));
  }

(* {1 Narrow} *)

(* Every row under each [frm] in turn, [frm] restored to RNE after. [step]
   converts one chunk (8 words at a3, vector) or one word (scalar) and
   advances a3 and a2. *)
let narrow_items ~name ~count step () =
  let outer = Label.named (name ^ "_frm") in
  let* inner = counted name count step in
  Ok
    (start_items
    @ [ slot Gpr.a1 0; slot Gpr.a2 1 ]
    @ vl 8 e16
    @ [ li Gpr.t3 0; li Gpr.t4 (List.length R.Mode.all); Item.label outer ]
    @ [ i (Insn.Csrw { csr = Insn.Csr.Frm; src = Gpr.t3 }); mv Gpr.a3 Gpr.a1 ]
    @ inner
    @ [
        addi Gpr.t3 Gpr.t3 1;
        addi Gpr.t4 Gpr.t4 (-1);
        bnez Gpr.t4 outer;
        i (Insn.Csrw { csr = Insn.Csr.Frm; src = Gpr.zero });
      ]
    @ finish)

(* The RNE rows against [Encode.Bf16_round], then per [frm] which mode's
   rounding the results follow. [result k mode] is row [k]'s bfloat16 under
   [mode]'s pass, and [boxed] whether its high half was all ones. *)
let narrow_report rows ~result =
  let indexed = List.mapi (fun k (c, w) -> (k, c, w)) rows in
  let tallies =
    R.tally
      (List.map
         (fun (k, c, w) -> (c, R.hex w, result k R.Mode.Rne, R.narrow_ours w))
         indexed)
  in
  let frm =
    List.map
      (fun mode ->
        let follows m =
          List.length
            (List.filter
               (fun (k, _, w) -> result k mode = R.narrow_mode m w)
               indexed)
        in
        Fmt.str "  info frm %s: follows %s %d/%d, rne %d/%d"
          (R.Mode.to_string mode) (R.Mode.to_string mode) (follows mode)
          (List.length indexed) (follows R.Mode.Rne) (List.length indexed))
      R.Mode.all
  in
  (R.class_lines tallies @ frm, R.results tallies)

let mode_index m =
  let rec go k = function
    | [] -> assert false
    | x :: rest -> if x = m then k else go (k + 1) rest
  in
  go 0 R.Mode.all

let narrow_v =
  let rows = pad8 (R.C.Signed_zero, 0) R.narrow_rows in
  let n = List.length rows in
  {
    name = "narrow_v";
    form = Some Form.Narrow_v;
    items =
      narrow_items ~name:"narrow" ~count:(n / 8)
        [
          vle e32 Vreg.v16 Gpr.a3;
          i (Insn.Vfncvtbf16 { dst = Vreg.v8; src = Vreg.v16 });
          vse e16 Vreg.v8 Gpr.a2;
          addi Gpr.a3 Gpr.a3 32;
          addi Gpr.a2 Gpr.a2 16;
        ];
    inputs = [ le32 (List.map snd rows) ];
    out_bytes = 2 * n * List.length R.Mode.all;
    iterations = n / 8 * List.length R.Mode.all;
    check =
      (fun out ->
        narrow_report rows ~result:(fun k mode ->
            R.half16 out ((mode_index mode * n) + k)));
  }

let scalar_narrow =
  let rows = R.narrow_rows in
  let n = List.length rows in
  {
    name = "scalar_narrow";
    form = Some Form.Scalar_narrow;
    items =
      narrow_items ~name:"snarrow" ~count:n
        [
          flw Fpr.ft0 Gpr.a3 0;
          i (Insn.Fcvt_bf16_s { dst = Fpr.ft1; src = Fpr.ft0 });
          i (Insn.Fmv_x_w { dst = Gpr.t2; src = Fpr.ft1 });
          sw Gpr.t2 Gpr.a2 0;
          addi Gpr.a3 Gpr.a3 4;
          addi Gpr.a2 Gpr.a2 4;
        ];
    inputs = [ le32 (List.map snd rows) ];
    out_bytes = 4 * n * List.length R.Mode.all;
    iterations = n * List.length R.Mode.all;
    check =
      (fun out ->
        (* the NaN-boxed result: all ones above the bfloat16 *)
        let at k mode = R.word32 out ((mode_index mode * n) + k) in
        let unboxed =
          List.length
            (List.filter
               (fun k -> at k R.Mode.Rne lsr 16 <> 0xFFFF)
               (List.init n Fun.id))
        in
        let lines, results =
          narrow_report rows ~result:(fun k mode ->
              let w = at k mode in
              if w lsr 16 = 0xFFFF then w land 0xFFFF else -1)
        in
        ( lines @ [ Fmt.str "  info results not NaN-boxed: %d/%d" unboxed n ],
          results ));
  }

(* {1 Widening multiply-add} *)

let mac_report rows results =
  let tallies =
    R.tally
      (List.mapi
         (fun k (c, a, b, cc) ->
           (c, Fmt.str "%#x*%#x+%#x" a b cc, results k, R.mac a b cc))
         rows)
  in
  (R.class_lines tallies, R.results tallies)

let wmacc_vv =
  let rows = pad8 (R.C.Signed_zero, 0, 0, 0) R.mac_rows in
  let n = List.length rows in
  {
    name = "wmacc_vv";
    form = Some Form.Wmacc_vv;
    items =
      (fun () ->
        let* loop =
          counted "wmacc" (n / 8)
            [
              vle e16 Vreg.v8 Gpr.a1;
              vle e16 Vreg.v9 Gpr.a2;
              vle e32 Vreg.v16 Gpr.a3;
              i
                (Insn.Vv
                   {
                     op = Insn.Vv_op.Vfwmaccbf16;
                     dst = Vreg.v16;
                     a = Vreg.v8;
                     b = Vreg.v9;
                   });
              vse e32 Vreg.v16 Gpr.a4;
              addi Gpr.a1 Gpr.a1 16;
              addi Gpr.a2 Gpr.a2 16;
              addi Gpr.a3 Gpr.a3 32;
              addi Gpr.a4 Gpr.a4 32;
            ]
        in
        Ok
          (start_items
          @ [ slot Gpr.a1 0; slot Gpr.a2 1; slot Gpr.a3 2; slot Gpr.a4 3 ]
          @ vl 8 e16 @ loop @ finish));
    inputs =
      [
        le16 (List.map (fun (_, a, _, _) -> a) rows);
        le16 (List.map (fun (_, _, b, _) -> b) rows);
        le32 (List.map (fun (_, _, _, c) -> c) rows);
      ];
    out_bytes = 4 * n;
    iterations = n / 8;
    check = (fun out -> mac_report rows (R.word32 out));
  }

let wmacc_vf =
  let rows = R.mac_rows in
  let n = List.length rows in
  let one16 = R.p16 0 and one32 = R.p32 0 in
  let scalars =
    List.map (fun (_, a, _, _) -> 0xFFFF_0000 lor a) rows @ R.unboxed_scalars
  in
  let bs =
    List.map (fun (_, _, b, _) -> b) rows
    @ List.map (fun _ -> one16) R.unboxed_scalars
  in
  let cs =
    List.map (fun (_, _, _, c) -> c) rows
    @ List.map (fun _ -> one32) R.unboxed_scalars
  in
  let total = List.length scalars in
  {
    name = "wmacc_vf";
    form = Some Form.Wmacc_vf;
    items =
      (fun () ->
        let* loop =
          counted "wmaccf" total
            [
              flw Fpr.ft0 Gpr.a1 0;
              vle e16 Vreg.v8 Gpr.a2;
              vle e32 Vreg.v16 Gpr.a3;
              i
                (Insn.Vfwmaccbf16_vf
                   { acc = Vreg.v16; scalar = Fpr.ft0; src = Vreg.v8 });
              vse e32 Vreg.v16 Gpr.a4;
              addi Gpr.a1 Gpr.a1 4;
              addi Gpr.a2 Gpr.a2 2;
              addi Gpr.a3 Gpr.a3 4;
              addi Gpr.a4 Gpr.a4 4;
            ]
        in
        Ok
          (start_items
          @ [ slot Gpr.a1 0; slot Gpr.a2 1; slot Gpr.a3 2; slot Gpr.a4 3 ]
          @ vl 1 e16 @ loop @ finish));
    inputs = [ le32 scalars; le16 bs; le32 cs ];
    out_bytes = 4 * total;
    iterations = total;
    check =
      (fun out ->
        let lines, results = mac_report rows (R.word32 out) in
        let unboxed =
          List.mapi (fun k s -> (s, R.word32 out (n + k))) R.unboxed_scalars
        in
        ( lines
          @ [
              Fmt.str
                "  info unboxed scalars read as the canonical NaN: %d/%d%a"
                (List.length
                   (List.filter (fun (_, g) -> g = R.canonical32) unboxed))
                (List.length unboxed)
                Fmt.(
                  list ~sep:nop (fun ppf (s, g) ->
                      if g <> R.canonical32 then pf ppf " %#x -> %#x" s g))
                unboxed;
            ],
          results ));
  }

(* {1 The capture path}

   Signaling NaNs through [flw]/[fmv.x.w]/[sw] and [vle32]/[vse32] unchanged:
   the control that the probe's results are the core's bits. *)
let capture =
  let ws = R.capture_words in
  let n = List.length ws in
  {
    name = "capture";
    form = None;
    items =
      (fun () ->
        let* scalar =
          counted "cap_s" n
            [
              flw Fpr.ft0 Gpr.a1 0;
              i (Insn.Fmv_x_w { dst = Gpr.t2; src = Fpr.ft0 });
              sw Gpr.t2 Gpr.a2 0;
              addi Gpr.a1 Gpr.a1 4;
              addi Gpr.a2 Gpr.a2 4;
            ]
        in
        let* vector =
          counted "cap_v" (n / 4)
            [
              vle e32 Vreg.v8 Gpr.a3;
              vse e32 Vreg.v8 Gpr.a2;
              addi Gpr.a3 Gpr.a3 16;
              addi Gpr.a2 Gpr.a2 16;
            ]
        in
        Ok
          (start_items
          @ [ slot Gpr.a1 0; slot Gpr.a2 1; mv Gpr.a3 Gpr.a1 ]
          @ scalar @ vl 4 e32 @ vector @ finish));
    inputs = [ le32 ws ];
    out_bytes = 8 * n;
    iterations = n;
    check =
      (fun out ->
        let path name off =
          let kept =
            List.length
              (List.filter
                 (fun (k, w) -> R.word32 out (off + k) = w)
                 (List.mapi (fun k w -> (k, w)) ws))
          in
          Fmt.str "  info %s: %d/%d words unchanged%a" name kept n
            Fmt.(
              list ~sep:nop (fun ppf (k, w) ->
                  let g = R.word32 out (off + k) in
                  if g <> w then pf ppf " %#x -> %#x" w g))
            (List.mapi (fun k w -> (k, w)) ws)
        in
        ([ path "fmv.x.w then sw" 0; path "vle32 then vse32" n ], []));
  }

let all =
  [
    capture;
    flh;
    narrow_v;
    scalar_narrow;
    scalar_widen;
    widen_v;
    wmacc_vf;
    wmacc_vv;
  ]
