(* Typed RV32 instructions and directives for hand-built modules, made through
   the encoder's surface constructor (a mnemonic and typed operands, never
   assembly text). *)

module N = Rivet_asm_core.Normalized_ast
module D = Rivet_asm_core.Directive
module E = Rivet_riscv32_encode

let origin =
  Rivet_foundation.Origin.synthesized ~pass:"machine_rivet_riscv32" ()

exception Refused of string

let reg name =
  match E.Reg.find name with
  | Some r -> E.Operand.Reg r
  | None -> raise (Refused ("register " ^ name))

let imm n = E.Operand.Imm (Rivet_foundation.Bigint.of_int n)
let const n = Rivet_asm_core.Expr.Const (Rivet_foundation.Bigint.of_int n)
let sym name = E.Operand.Sym (Rivet_asm_core.Expr.Symbol name)

let sym_at name off =
  E.Operand.Sym
    (Rivet_asm_core.Expr.Binary
       (Rivet_asm_core.Expr.Add, Rivet_asm_core.Expr.Symbol name, const off))

(* [off(base)]. *)
let mem base off =
  match reg base with
  | E.Operand.Reg b -> E.Operand.Mem { E.Mem.offset = const off; base = b }
  | _ -> assert false

let insn mnemonic ops =
  match E.make_surface_instruction ~mnemonic ~origin ops with
  | Error _ -> raise (Refused mnemonic)
  | Ok s -> (
      match E.simplify_instruction E.default_state s with
      | Ok i -> N.Instruction { insn = i; origin }
      | Error _ -> raise (Refused mnemonic))

let dir directive = N.Directive { directive; origin }
let label name = N.Label { name; origin }
let global name = dir (D.Global { name })
let align boundary = dir (D.Align { boundary; fill = None; max_skip = None })
let section name perms nobits = dir (D.Section { name; perms; nobits })
let text = section ".text" Rivet_asm_core.Perms.rx false
let data = section ".data" Rivet_asm_core.Perms.rw false
let bss = section ".bss" Rivet_asm_core.Perms.rw true
let zero length = dir (D.Zero { length })
let words values = dir (D.Data { width = 4; values = List.map const values })

(* A module of [items]; a refused form is the [Error]. *)
let module_ unit_name items =
  match items () with
  | items -> Ok { N.unit_name; items }
  | exception Refused what -> Error what

(* [rd = v] for any 32-bit [v]. Rivet's [li] covers a signed 12-bit constant or
   one whose low 12 bits are zero; the rest is [lui] of the high part, adjusted
   for the sign of the low part, then [addi]. *)
let load_imm rd v =
  if v >= -2048 && v < 2048 then [ insn "li" [ reg rd; imm v ] ]
  else
    let lo = (v land 0xFFF lxor 0x800) - 0x800 in
    let hi = ((v - lo) asr 12) land 0xFFFFF in
    insn "lui" [ reg rd; imm hi ]
    :: (if lo = 0 then [] else [ insn "addi" [ reg rd; reg rd; imm lo ] ])

(* The integer registers [items] read or write, by ABI name in register order:
   from each instruction's printed operands, which name registers [xN]. *)
let registers items =
  let abi_name = function
    | 0 -> "zero"
    | 1 -> "ra"
    | 2 -> "sp"
    | 3 -> "gp"
    | 4 -> "tp"
    | (5 | 6 | 7) as n -> Printf.sprintf "t%d" (n - 5)
    | (8 | 9) as n -> Printf.sprintf "s%d" (n - 8)
    | n when n <= 17 -> Printf.sprintf "a%d" (n - 10)
    | n when n <= 27 -> Printf.sprintf "s%d" (n - 16)
    | n -> Printf.sprintf "t%d" (n - 25)
  in
  List.map abi_name
  @@ List.sort_uniq Int.compare
       (List.concat_map
          (function
            | N.Instruction { insn; _ } ->
                List.filter_map
                  (fun tok ->
                    if String.length tok > 1 && tok.[0] = 'x' then
                      int_of_string_opt
                        (String.sub tok 1 (String.length tok - 1))
                    else None)
                  (String.split_on_char ' '
                     (String.map
                        (function ',' | '(' | ')' -> ' ' | c -> c)
                        (Fmt.str "%a" E.Instruction.pp insn)))
            | _ -> [])
          items)

(* The callee-saved ones of them (s0, s1, then s2-s11). *)
let registers_read items =
  List.filter (fun s -> s.[0] = 's' && s <> "sp") (registers items)
