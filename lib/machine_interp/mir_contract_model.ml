(* The interpreters' model of a contraction helper ({!Mir_contract}): the
   reference evaluator over the cells the three pointer arguments address, A
   and B binary32 or bfloat16 (its bits the high half of a binary32), C
   binary32 or, by the descriptor's C format, bfloat16, and a fourth, the
   epilogue's binary32 bias, when it has one. A cell outside its object or
   never written is a defect of the program, as it would be for the generated
   code. *)

open Machine_ir

let model (h : Mir_helper.t) =
  Option.map
    (fun d ->
      {
        Mir_helper_model.name = h.Mir_helper.name;
        version = h.Mir_helper.version;
        run =
          (fun memory -> function
            | Mir_datum.Ptr a :: Mir_datum.Ptr b :: Mir_datum.Ptr c :: rest
              when List.length rest
                   =
                   match d.Contraction.epilogue with
                   | Contraction.Epilogue.Identity -> 0
                   | Contraction.Epilogue.Bias_col _
                   | Contraction.Epilogue.Bias_row _ ->
                       1 ->
                let at ~bytes p off =
                  match Mir_memory.offset_by p (Int64.mul bytes off) with
                  | Some q -> q
                  | None -> invalid_arg "Mir_contract_model: an element outside"
                in
                let read ~bytes p off =
                  match
                    Mir_memory.load memory (at ~bytes p off) ~bytes ~align:bytes
                  with
                  | Ok bits ->
                      Int32.float_of_bits
                        (Int64.to_int32
                           (Int64.shift_left bits
                              (8 * (4 - Int64.to_int bytes))))
                  | Error _ ->
                      invalid_arg "Mir_contract_model: an unreadable element"
                in
                (* an 8-bit integer as itself, its sign extended or not; C
                   then a 32-bit integer *)
                let int8 sign p off =
                  match
                    Mir_memory.load memory (at ~bytes:1L p off) ~bytes:1L
                      ~align:1L
                  with
                  | Ok bits ->
                      let v = Int64.to_int bits land 0xFF in
                      float_of_int
                        (match sign with
                        | Contraction.Sign.Signed when v >= 128 -> v - 256
                        | Contraction.Sign.Signed | Contraction.Sign.Unsigned ->
                            v)
                  | Error _ ->
                      invalid_arg "Mir_contract_model: an unreadable element"
                in
                let c_bytes = Contraction.c_bytes d in
                let operand_a, operand_b, read_c, bits_of =
                  match d.Contraction.format with
                  | Contraction.Element.I8 { a = sa; b = sb } ->
                      ( int8 sa,
                        int8 sb,
                        (fun p off ->
                          match
                            Mir_memory.load memory (at ~bytes:4L p off)
                              ~bytes:4L ~align:4L
                          with
                          | Ok bits -> Int32.to_float (Int64.to_int32 bits)
                          | Error _ ->
                              invalid_arg
                                "Mir_contract_model: an unreadable element"),
                        fun x -> Int32.of_float x )
                  | Contraction.Element.Bf16 | Contraction.Element.F32 ->
                      let r =
                        read
                          ~bytes:
                            (Contraction.Element.bytes d.Contraction.format)
                      in
                      (* a bfloat16 result is its binary32's high half:
                         the evaluator has narrowed it already *)
                      ( r,
                        r,
                        read ~bytes:c_bytes,
                        fun x ->
                          Int32.shift_right_logical (Int32.bits_of_float x)
                            (8 * (4 - Int64.to_int c_bytes)) )
                in
                let bias =
                  match rest with
                  | [ Mir_datum.Ptr p ] -> Some (read ~bytes:4L p)
                  | _ -> None
                in
                Contraction.eval ?bias d ~a:(operand_a a) ~b:(operand_b b)
                  ~c:(read_c c) ~write:(fun off x ->
                    match
                      Mir_memory.store memory (at ~bytes:c_bytes c off)
                        ~bytes:c_bytes ~align:c_bytes
                        (Int64.logand (Int64.of_int32 (bits_of x)) 0xFFFF_FFFFL)
                    with
                    | Ok () -> ()
                    | Error _ ->
                        invalid_arg "Mir_contract_model: an unwritable element");
                Mir_helper_model.Returns []
            | _ ->
                invalid_arg
                  "Mir_contract_model: an argument the descriptor's signature \
                   rejects");
      })
    (Mir_contract.of_helper h)

(* The models a program's contraction helpers need. *)
let models (helpers : Mir_helper.t list) = List.filter_map model helpers
