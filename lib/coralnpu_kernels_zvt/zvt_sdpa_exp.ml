(* The online softmax's exp routine: [exp (a - b)] over two vector registers
   at LMUL 4, emitted once and called wherever the function needs it. *)

module R = Machine_rivet_riscv32_module
module Vtype = R.Rv32_kernel_vtype
module Gpr = R.Rv32_kernel_reg.Gpr
module Fpr = R.Rv32_kernel_reg.Fpr
module M = F32_math.Make (Vexpr.Ops)
module M_fast = F32_math.Make_fast (Vexpr.Ops) (Vexpr.Fast)

type t = Fast | Reference

(* the caller-saved binary32 registers *)
let temporaries =
  Fpr.[ ft0; ft1; ft2; ft3; ft4; ft5; ft6; ft7; ft8; ft9; ft10; ft11 ]
  @ Fpr.[ fa0; fa1; fa2; fa3; fa4; fa5; fa6; fa7 ]

let plan form ~free ~a ~b =
  let emit ?scalars exp =
    Vexpr.emit ~lmul:Vtype.Lmul.M4 ~scratch:Gpr.t0 ?scalars ~free
      ~inputs:[| (a, `Consumed); (b, `Consumed) |]
      (exp
         (Vexpr.Ops.sub
            (Vexpr.input (Vexpr.Input.of_int 0))
            (Vexpr.input (Vexpr.Input.of_int 1))))
  in
  (* the fast pieces have the sequences' bits; the sequences stay where the
     fast emission refuses. Its constants are [.vf] scalars, else rebuilt at
     each use *)
  let fast =
    match form with
    | Fast -> (
        match emit ~scalars:temporaries M_fast.exp with
        | Ok p -> Some p
        | Error _ -> Result.to_option (emit M_fast.exp))
    | Reference -> None
  in
  match fast with Some p -> Ok p | None -> emit M.exp
