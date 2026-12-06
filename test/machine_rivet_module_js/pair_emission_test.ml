(* A one-row product's column tiles as the RVV function emits them: the paired
   k step, two whole tiles side by side on accumulators v8 and v16, and how
   many paired, unpaired whole and tail bodies run at N around two tiles. The
   counts are dynamic: each store weighs the trip counts of the counter loops
   around it, and its VL is the one the last [vsetvli] set. *)

module C = Contraction
module Gnu = Rivet_asm_core.Gnu_module

let descriptor format numerics ~m ~n ~k =
  Result.get_ok
    (Err.payload
       (C.make ~epilogue:C.Epilogue.Identity ~batch:1L ~m ~n ~k
          ~a:{ C.Operand.batch = 0L; outer = k; k = 1L }
          ~b:{ C.Operand.batch = 0L; outer = 1L; k = n }
          ~c:{ C.Output.batch = 0L; row = n; col = 1L }
          ~format ~seed:C.Seed.Zero ~numerics))

let lines d =
  match Coralnpu_kernels.Rvv_contraction.module_ d with
  | Error r -> Fmt.failwith "%s" (Coralnpu_kernels.Kernel_refusal.to_string r)
  | Ok m ->
      List.filter_map
        (fun l -> match String.trim l with "" -> None | l -> Some l)
        (String.split_on_char '\n'
           (Fmt.str "%a"
              (Gnu.pp { Gnu.type_char = '@' }
                 ~instruction:Rivet_riscv32_encode.Instruction.pp)
              m))

let words l =
  List.filter (( <> ) "")
    (String.split_on_char ' '
       (String.map (function ',' | '\t' -> ' ' | c -> c) l))

let starts p l =
  String.length l >= String.length p && String.sub l 0 (String.length p) = p

(* the value the last [li rd, n] before line [upto] gave [rd] *)
let li_before ls ~upto rd =
  List.fold_left
    (fun acc (j, l) ->
      match words l with
      | [ "li"; x; v ] when j < upto && x = rd -> Some (int_of_string v)
      | _ -> acc)
    None
    (List.mapi (fun j l -> (j, l)) ls)

(* every counter loop as (label line, branch line, trips) *)
let loops ls =
  let indexed = List.mapi (fun j l -> (j, l)) ls in
  List.filter_map
    (fun (e, l) ->
      match words l with
      | [ "bnez"; x; target ] ->
          let s = fst (List.find (fun (_, l) -> l = target ^ ":") indexed) in
          Option.map (fun trips -> (s, e, trips)) (li_before ls ~upto:s x)
      | _ -> None)
    indexed

(* (accumulator, VL, times) of every [vse32.v] *)
let stores ls =
  let ls_loops = loops ls in
  List.filter_map Fun.id
    (List.mapi
       (fun j l ->
         match words l with
         | "vse32.v" :: v :: _ ->
             let times =
               List.fold_left
                 (fun acc (s, e, trips) ->
                   if s < j && j < e then acc * trips else acc)
                 1 ls_loops
             in
             let vl =
               List.fold_left
                 (fun acc (i, l) ->
                   if i < j && starts "vsetvli" l then
                     li_before ls ~upto:i (List.nth (words l) 2)
                   else acc)
                 None
                 (List.mapi (fun i l -> (i, l)) ls)
             in
             Some (v, vl, times)
         | _ -> None)
       ls)

(* the first k step that reaches v16: from its first B load to the op *)
let paired_step ls =
  let is_op l =
    match words l with
    | ("vfmacc.vf" | "vfadd.vv") :: "v16" :: _ -> true
    | _ -> false
  and is_load l = starts "vle32.v v0" l || starts "vle16.v v4" l in
  let rec go acc = function
    | l :: rest when is_load l -> go [ l ] rest
    | l :: _ when is_op l && acc <> [] -> List.rev (l :: acc)
    | l :: rest -> go (if acc = [] then [] else l :: acc) rest
    | [] -> []
  in
  go [] ls

let%expect_test "one-row column tiles: the paired step and the bodies" =
  List.iter
    (fun (format, numerics) ->
      let d n = descriptor format numerics ~m:1L ~n ~k:7L in
      Fmt.pr "%s %s:@." (C.Element.name format) (C.Numerics.name numerics);
      List.iter (Fmt.pr "  %s@.") (paired_step (lines (d 64L)));
      List.iter
        (fun n ->
          let count p =
            List.fold_left
              (fun acc (v, vl, times) -> if p v vl then acc + times else acc)
              0
              (stores (lines (d n)))
          in
          let paired = count (fun v _ -> v = "v16") in
          let whole = count (fun v vl -> v = "v8" && vl = Some 32) in
          let tail = count (fun v vl -> v = "v8" && vl <> Some 32) in
          Fmt.pr "  N=%Ld: paired %d, unpaired %d, tail %d@." n paired
            (whole - paired) tail)
        [ 33L; 63L; 64L; 65L; 96L; 129L ])
    C.
      [
        (Element.F32, Numerics.Fused_sequential);
        (Element.F32, Numerics.Ordered);
        (Element.Bf16, Numerics.Fused_sequential);
        (Element.Bf16, Numerics.Ordered);
      ];
  [%expect
    {|
    f32 fused_sequential:
      vle32.v v0, 0(x17)
      vle32.v v24, 0(x6)
      vfmacc.vf v8, f10, v0
      vfmacc.vf v16, f10, v24
      N=33: paired 0, unpaired 1, tail 1
      N=63: paired 0, unpaired 1, tail 1
      N=64: paired 1, unpaired 0, tail 0
      N=65: paired 1, unpaired 0, tail 1
      N=96: paired 1, unpaired 1, tail 0
      N=129: paired 2, unpaired 0, tail 1
    f32 ordered:
      vle32.v v0, 0(x17)
      vle32.v v24, 0(x6)
      vfmul.vf v0, v0, f10
      vfmul.vf v24, v24, f10
      vfadd.vv v8, v8, v0
      vfadd.vv v16, v16, v24
      N=33: paired 0, unpaired 1, tail 1
      N=63: paired 0, unpaired 1, tail 1
      N=64: paired 1, unpaired 0, tail 0
      N=65: paired 1, unpaired 0, tail 1
      N=96: paired 1, unpaired 1, tail 0
      N=129: paired 2, unpaired 0, tail 1
    bf16 fused_sequential:
      vle16.v v4, 0(x17)
      vzext.vf2 v0, v4
      vsll.vi v0, v0, 16
      vle16.v v28, 0(x6)
      vzext.vf2 v24, v28
      vsll.vi v24, v24, 16
      vfmacc.vf v8, f10, v0
      vfmacc.vf v16, f10, v24
      N=33: paired 0, unpaired 1, tail 1
      N=63: paired 0, unpaired 1, tail 1
      N=64: paired 1, unpaired 0, tail 0
      N=65: paired 1, unpaired 0, tail 1
      N=96: paired 1, unpaired 1, tail 0
      N=129: paired 2, unpaired 0, tail 1
    bf16 ordered:
      vle16.v v4, 0(x17)
      vzext.vf2 v0, v4
      vsll.vi v0, v0, 16
      vle16.v v28, 0(x6)
      vzext.vf2 v24, v28
      vsll.vi v24, v24, 16
      vfmul.vf v0, v0, f10
      vfmul.vf v24, v24, f10
      vfadd.vv v8, v8, v0
      vfadd.vv v16, v16, v24
      N=33: paired 0, unpaired 1, tail 1
      N=63: paired 0, unpaired 1, tail 1
      N=64: paired 1, unpaired 0, tail 0
      N=65: paired 1, unpaired 0, tail 1
      N=96: paired 1, unpaired 1, tail 0
      N=129: paired 2, unpaired 0, tail 1 |}]
