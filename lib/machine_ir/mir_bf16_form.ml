(* A bfloat16 instruction form a lowering may emit natively ({!Mir_bf16}). *)

(* @alphabetical *)
type t =
  | Flh  (** a bfloat16 scalar load, NaN-boxed *)
  | Narrow_v  (** the vector narrowing, bitwise on every class *)
  | Narrow_v_nan_fixup
      (** the vector narrowing, bitwise but on NaN, which a fixup rewrites to
          the canonical [0x7FC0] *)
  | Scalar_narrow
  | Scalar_widen
  | Widen_v  (** the vector widening, every NaN's bits kept *)
  | Widen_v_nan_canonical
      (** the vector widening, bitwise but on NaN, which it makes the canonical
          [0x7FC00000]: emitted only under a policy that leaves NaN bits
          unspecified *)
  | Wmacc_vf  (** the widening multiply-add, a scalar operand *)
  | Wmacc_vv  (** the widening multiply-add, two vectors *)

let all =
  [
    Flh;
    Narrow_v;
    Narrow_v_nan_fixup;
    Scalar_narrow;
    Scalar_widen;
    Widen_v;
    Widen_v_nan_canonical;
    Wmacc_vf;
    Wmacc_vv;
  ]

let to_string = function
  | Flh -> "flh"
  | Narrow_v -> "narrow_v"
  | Narrow_v_nan_fixup -> "narrow_v_nan_fixup"
  | Scalar_narrow -> "scalar_narrow"
  | Scalar_widen -> "scalar_widen"
  | Widen_v -> "widen_v"
  | Widen_v_nan_canonical -> "widen_v_nan_canonical"
  | Wmacc_vf -> "wmacc_vf"
  | Wmacc_vv -> "wmacc_vv"

let of_string s = List.find_opt (fun f -> String.equal (to_string f) s) all
let pp = Fmt.of_to_string to_string
