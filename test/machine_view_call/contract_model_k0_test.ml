(* The contraction model at K = 0 with C's own seed and no epilogue: no
   arithmetic touches C, so every binary32 pattern comes back as it was, a
   signaling NaN, a payload NaN and -0 included. Reading through a host float
   would quiet the signaling one. *)

open Machine_ir
open Machine_interp
module C = Contraction

let seeds = [ 0x7f810000l; 0x7fc10000l; 0x80000000l; 0x3fc00000l ]

let descriptor =
  Result.get_ok
    (Err.payload
       (C.make ~batch:1L ~m:1L ~n:4L ~k:0L
          ~a:{ C.Operand.batch = 0L; outer = 0L; k = 1L }
          ~b:{ C.Operand.batch = 0L; outer = 1L; k = 4L }
          ~c:{ C.Output.batch = 0L; row = 4L; col = 1L }
          ~format:C.Element.F32 ~seed:C.Seed.Tensor ~numerics:C.Numerics.Ordered
          ~epilogue:C.Epilogue.Identity))

let run d =
  let model =
    Option.get
      (Mir_contract_model.model
         (Mir_contract.descriptor ~index:(Mir_contract.Index.of_int 0) d))
  in
  let memory = Mir_memory.create () in
  let buffer cells =
    let key = Option.get (Mir_memory.alloc memory ~size:16L ~align:16L ()) in
    Mir_memory.write_string memory key ~offset:0L
      (String.concat ""
         (List.map
            (fun w ->
              let b = Bytes.create 4 in
              Bytes.set_int32_le b 0 w;
              Bytes.to_string b)
            cells));
    Mir_memory.pointer memory key ~lo:0L ~hi:16L
  in
  let a = buffer [ 0l; 0l; 0l; 0l ] and b = buffer [ 0l; 0l; 0l; 0l ] in
  let c = buffer seeds in
  (match
     model.Mir_helper_model.run memory
       [ Mir_datum.Ptr a; Mir_datum.Ptr b; Mir_datum.Ptr c ]
   with
  | Mir_helper_model.Returns [] -> ()
  | _ -> Fmt.pr "unexpected result@.");
  List.init 4 (fun i ->
      match
        Mir_memory.load memory
          (Option.get (Mir_memory.offset_by c (Int64.of_int (4 * i))))
          ~bytes:4L ~align:4L
      with
      | Ok bits -> Printf.sprintf "%08Lx" bits
      | Error _ -> "unreadable")

let%expect_test "an untouched seed moves bit for bit" =
  Fmt.pr "seed in   %s@."
    (String.concat " " (List.map (Printf.sprintf "%08lx") seeds));
  Fmt.pr "K = 0     %s@." (String.concat " " (run descriptor));
  [%expect
    {|
    seed in   7f810000 7fc10000 80000000 3fc00000
    K = 0     7f810000 7fc10000 80000000 3fc00000 |}]
