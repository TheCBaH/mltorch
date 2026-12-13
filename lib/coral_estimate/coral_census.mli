(** What an invocation's planned SSA program executes, counted by what costs
    differently on a Coral core: every operation of a body multiplied by its
    loops' trip counts, which are evaluated from the program's own index
    constants and induction values (a loop whose bounds depend on data is
    counted once and reported). The hand kernels a program calls ([Contract],
    [Attend]) are kept as their descriptors, priced by their own models. A view
    call is the helper calls it lowers to: one per row of each axis that has a
    base per row, with its address arithmetic counted as [View_address]. *)

(** Where a buffer's cells live. Alphabetical. *)
module Region : sig
  type t = Dtcm | Ram | Sram

  val name : t -> string
end

(** A cost class. Vector classes count 128-bit register groups, so a vector of
    eight binary32 lanes counts two. Alphabetical. *)
module Class : sig
  type t =
    | Bf16_round
        (** a store that rounds binary32 to bfloat16: the rounding and the
            canonical NaN, beyond the store itself *)
    | Branch  (** a structured [if] taken or not *)
    | Check_access
        (** a range guard on one axis of a checked coordinate access that the
            program still carries: a [Check_access], or a [Load] the range
            analysis did not prove in bounds (a constant coordinate is folded
            away) *)
    | Check_index
        (** an index add or scale the range analysis did not keep in the index
            domain, lowered with an overflow guard *)
    | F32_div
    | F32_fma
    | F32_math of Expr.Value.unary_op
        (** exp, log, sin, cos, erf, trunc: a call *)
    | F32_op  (** add, sub, mul, max, compare, select on binary32 *)
    | F32_sqrt
    | F64_op  (** any binary64 arithmetic *)
    | Int_div
        (** an index division by a literal, lowered to a 64-bit divide and
            remainder and an adjustment *)
    | Int_op  (** index and int64 arithmetic, conversions, checks *)
    | Iteration
        (** one trip of a loop with vector work or another loop inside *)
    | Load of Region.t
    | Local  (** a scratch cell read or written *)
    | Scalar_iteration
        (** one trip of an innermost loop with no vector work, whose index
            arithmetic and branch nothing hides *)
    | Store of Region.t
    | Vec_f32_div
    | Vec_f32_fma
    | Vec_f32_op
    | Vec_load of Region.t  (** unit stride *)
    | Vec_load_strided of Region.t
    | Vec_math of Expr.Value.unary_op
    | Vec_other  (** splat, extract, insert, iota, masks *)
    | Vec_store of Region.t
    | Vec_store_strided of Region.t
    | Vec_sum_step
        (** a vector ordered sum's accumulate, one a trip and register group:
            each waits on the one before it, so a window's sum runs at the add's
            latency however fast its loads are *)
    | Vec_sum_term
        (** a vector operation of an ordered sum's term (a window's multiply),
            one a trip and register group: it waits on the term's load *)
    | View_address
        (** the integer operations that place a view call's operands: the
            address arithmetic, apart from a loop's own index arithmetic *)

  val compare : t -> t -> int
  val name : t -> string
end

(** A contraction call and where its operands live. *)
module Contract_call : sig
  type t = {
    desc : Contraction.t;
    engine : Contraction.Select.Engine.t option;
        (** The implementation selected in final SSA. [None] is a legacy,
            unfinalized program whose engine the cost model still chooses. *)
    view : bool;
        (** One of the helper calls a view call lowers to: a small product on
            offset rows, priced apart from a whole-buffer contraction's. *)
    a : Region.t;
    b : Region.t;
    c : Region.t;
  }
end

(** An attention call and where its operands live ([kv]: K's, V's alike in every
    route so far). *)
module Attend_call : sig
  type t = {
    desc : Attention_block.t;
    q : Region.t;
    kv : Region.t;
    o : Region.t;
  }
end

type t = {
  counts : (Class.t * float) list;  (** by {!Class.compare}, none zero *)
  contracts : (Contract_call.t * float) list;  (** each call, how many times *)
  attends : (Attend_call.t * float) list;
  bodies : (Class.t * float) list list;
      (** the counts of each innermost loop body (a loop of instructions alone),
          trips included and one entry per distinct body: what runs in one
          pipeline, so what can overlap *)
  unknown : int;
      (** loops with a data-dependent bound counted once, and ifs with a
          data-dependent condition counted at half each branch *)
}

val program :
  ?region:(Ssa_ir.Ssa_id.Buffer.t -> Region.t) -> Ssa_ir.Ssa_program.t -> t
(** [region] defaults to [Dtcm] for every buffer. *)

val count : t -> Class.t -> float
val add : t -> t -> t
val pp : t Fmt.t
