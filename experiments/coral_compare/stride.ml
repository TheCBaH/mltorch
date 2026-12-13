(* Same arithmetic and fixed placement for all four input/output pitches.
   The unused half of each slot checks that strided writes stay in bounds. *)
module R = Machine_rivet_riscv32
module Item = R.Rv32_kernel_item
module I = R.Rv32_kernel_insn
module V = R.Rv32_kernel_vtype
module Imm = R.Rv32_kernel_imm
module Label = R.Rv32_kernel_label
module G = R.Rv32_kernel_reg.Gpr
module Reg = R.Rv32_kernel_reg.Vreg
module Z = Coralnpu_kernels_zvt
module M = F32_math.Make (Z.Vexpr.Ops)
module H = Machine_rivet_riscv32_coral_test.Kernel_harness

let n = 1024

type op = Exp | Divide

let name = function Exp -> "slot_exp" | Divide -> "slot_div"

let expr op x =
  match op with
  | Exp -> M.exp x
  | Divide -> Z.Vexpr.Ops.div x (Z.Vexpr.Ops.const 17.)

let expected_value op x =
  match op with Exp -> F32_math.Value.exp x | Divide -> x /. 17.

let reg i = Result.get_ok (Reg.of_index i)
let i = Item.insn
let li dst k = i (I.Li { dst; imm = Imm.Li.of_int k })
let step dst k = i (I.Addi { dst; src = dst; imm = Imm.Imm12.of_int k })

let kernel op read write =
  let name = name op in
  let eew = V.Sew.E32 and loop = Label.named "loop" in
  let x = Z.Vexpr.input (Z.Vexpr.Input.of_int 0) in
  let dst = reg 4 in
  let plan =
    Result.get_ok
      (Z.Vexpr.emit ~lmul:V.Lmul.M4 ~scratch:G.t0
         ~free:(List.map reg [ 8; 12; 16; 20; 24; 28 ])
         ~inputs:[| (dst, `Consumed) |]
         (expr op x))
  in
  let src = plan.Z.Vexpr.Plan.result in
  let load =
    if read = 4 then I.Vle { eew; dst; base = G.a0 }
    else I.Vlse { eew; dst; base = G.a0; stride = G.a3 }
  in
  let store =
    if write = 4 then I.Vse { eew; src; base = G.a1 }
    else I.Vsse { eew; src; base = G.a1; stride = G.a3 }
  in
  let items =
    [
      Item.text;
      Item.align 4;
      Item.export ~name (Label.named name);
      Item.label (Label.named name);
      li G.a2 n;
      li G.a3 8;
      li G.t3 16;
      i
        (I.Vsetvli
           {
             avl = V.Avl.Reg G.t3;
             vtype =
               {
                 V.sew = eew;
                 lmul = V.Lmul.M4;
                 tail = V.Policy.Agnostic;
                 mask = V.Policy.Agnostic;
               };
           });
      Item.label loop;
      i load;
    ]
    @ plan.Z.Vexpr.Plan.items
    @ [
        i store;
        step G.a0 (16 * read);
        step G.a1 (16 * write);
        step G.a2 (-16);
        i (I.Bnez { src = G.a2; target = loop });
        i I.Ret;
      ]
  in
  Result.get_ok (Z.Kernel_module.of_items ~zvt:false ~name items)

let run op (read, write) =
  let name = name op in
  let input = Bytes.make (8 * n) '\165'
  and expected = Bytes.make (8 * n) '\000' in
  for k = 0 to n - 1 do
    let x = Float.of_int ((k * 37 mod 257) - 128) /. 16. in
    Bytes.set_int32_le input (k * read) (Int32.bits_of_float x);
    Bytes.set_int32_le expected (k * write)
      (Int32.bits_of_float (expected_value op x))
  done;
  match
    H.run ~symbol:name
      ~modules:[ kernel op read write ]
      ~inputs:[ Bytes.to_string input ]
      ~outputs:[ 8 * n ]
      ()
  with
  | Error e -> failwith e
  | Ok { outputs = [ out ]; cycles; retired; _ }
    when out = Bytes.to_string expected ->
      Printf.printf "%s %d -> %d bytes: %Ld cycles, %Ld retired, bitwise\n%!"
        name read write cycles retired
  | Ok _ -> failwith "wrong result or overwritten padding"

let () =
  List.iter (run Exp) [ (4, 4); (4, 8); (8, 4); (8, 8) ];
  List.iter (run Divide) [ (4, 4); (8, 4) ]
