(** A contraction function's prologue copy of its staged operands by the
    subsystem DMA, and the integer helpers it shares with the function's body.
    Each register a helper names goes through [rename] (a callee-saved register
    moved to a free temporary). *)

type items =
  Rivet_riscv32_encode.Instruction.t Rivet_asm_core.Normalized_ast.item list

val small : int -> bool
(** a signed 12-bit immediate *)

val add_const : rename:(string -> string) -> string -> int -> items
(** [rd += n] for any 32-bit [n]: an [addi], or through s3 *)

val add_from : rename:(string -> string) -> string -> string -> int -> items
(** [rd = rs + n] *)

(** The subsystem DMA engine's registers ({!Coral_dma}): base, [CTRL], [STATUS]
    and [DESC_ADDR] offsets, start, done and error bits. Restated here, since
    this library stays clear of the simulator libraries. *)

val dma_base : int
val dma_ctrl : int
val dma_status : int
val dma_desc_addr : int
val dma_start : int
val dma_done_or_error : int

val staging :
  Kernel_refusal.escape ->
  share:bool ->
  await:bool ->
  rename:(string -> string) ->
  Contraction.t ->
  name:string ->
  Coral_transfer.Transfer_plan.t ->
  items * items
(** The staged operands are first copied into the function's own DTCM panels by
    one DMA chain the core starts and waits for, a 16-byte-beat descriptor an
    operand it writes itself from its arguments; the panels then stand for the
    operands. A source not 16-byte aligned, or a chain that ends in error,
    leaves every operand where it is. The code and the panels' data; without
    [share] a shared B is copied whole by the chain, without [await] the core
    does not wait for the chain (both mutations). *)
