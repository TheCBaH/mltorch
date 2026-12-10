(** [C[b, i, j] = seed + sum over k of A[b, i, k] * B[b, k, j]] for every batch
    [b < batch], row [i < m], column [j < n], [k] ascending from 0 to [k - 1].
    Each operand is addressed by element strides from its own base, so a
    transposed or batched operand is a choice of strides; every extent and
    stride is an [int64]. The descriptor holds no buffer: the operation that
    carries it names A, B and C, and C is disjoint from both. *)

(** An integer element's signedness. *)
module Sign : sig
  type t = Signed | Unsigned
end

(** The element format of A and B. A floating format's C is binary32 and every
    sum is accumulated in binary32 under the numerical requirement; an integer
    format's C is a 32-bit signed integer and every sum is exact (so any order
    computes it, and the requirement does not apply). *)
module Element : sig
  type t =
    | Bf16  (** bfloat16, each element widened exactly to binary32 *)
    | F32  (** binary32 *)
    | I8 of { a : Sign.t; b : Sign.t }
        (** 8-bit integers, each operand signed or not *)

  val name : t -> string
  (** [bf16], [f32], or [i8] and a letter an operand ([s], [u]). *)

  val bytes : t -> int64
  (** One element's bytes: 1, 2 or 4. *)

  val integer : t -> bool
  val all : t list
end

(** The element format of C. *)
module C_format : sig
  type t =
    | Accumulator
        (** the sum's own: binary32 over floating operands, a 32-bit signed
            integer over integer ones *)
    | Bf16
        (** bfloat16, over floating operands only: each result (the sum after
            the epilogue) rounded to binary32, then to nearest even on the high
            half of its bit pattern, a NaN the canonical quiet [0x7FC0]; a
            [Tensor] seed read widened exactly. Every result is narrowed, so an
            untouched seed ([k = 0]) is moved bit for bit except a NaN *)

  val name : t -> string
end

(** What each output starts from. *)
module Seed : sig
  type t =
    | Tensor  (** C's own value before the operation *)
    | Zero  (** positive zero *)

  val name : t -> string
end

(** How each output's sum is rounded. *)
module Numerics : sig
  type t =
    | Fused_sequential
        (** [acc <- fmaf (a, b, acc)], k ascending from the seed: each step
            rounded once *)
    | Ordered
        (** [acc <- acc + a * b] with the product and the sum each rounded, k
            ascending from the seed *)
    | Paired
        (** bfloat16 operands only: k ascending two steps at a time,
            [acc <- acc + (a0 * b0 + a1 * b1)] where the pair's sum of exact
            products is rounded to odd in binary32 (truncated, its last bit set
            when anything was cut off) and then added to the accumulator, again
            rounded to odd (as released from Coral NPU v0.0.8; v0.0.5 to v0.0.7
            added to nearest); a last odd step adds one product. A sum that is
            zero is positive zero, so a result is never negative zero: a seed of
            negative zero survives only a sum it does not meet. The matrix
            engine's bfloat16 tile multiply, as measured on its RTL *)

  val name : t -> string
end

(** An input's element strides: per batch, per output row or column (A's [i],
    B's [j]), and per [k]. *)
module Operand : sig
  type t = { batch : int64; outer : int64; k : int64 }
end

(** The output's element strides: per batch, row and column. *)
module Output : sig
  type t = { batch : int64; row : int64; col : int64 }
end

(** A bias's element strides: per batch, and along the axis it is indexed by
    (C's column for [Bias_col], its row for [Bias_row]). *)
module Bias : sig
  type t = { batch : int64; stride : int64 }
end

(** What is applied to each sum before it is stored. *)
module Epilogue : sig
  type t =
    | Bias_col of Bias.t
        (** [C[b, i, j] = sum + bias[b, j]]: one binary32 add, rounded once,
            after the last [k] step *)
    | Bias_row of Bias.t  (** the same with [bias[b, i]] *)
    | Identity  (** the sum is stored as it is *)
end

type t = private {
  batch : int64;
  m : int64;
  n : int64;
  k : int64;
  a : Operand.t;
  b : Operand.t;
  c : Output.t;
  format : Element.t;
  c_format : C_format.t;
  seed : Seed.t;
  numerics : Numerics.t;
  epilogue : Epilogue.t;
}

(** Why a descriptor is refused. *)
module Invalid : sig
  type t =
    | C_format of Element.t
        (** a bfloat16 C over integer operands, whose sum is an integer *)
    | Epilogue_format of Element.t
        (** an epilogue over integer operands, whose C is not binary32 *)
    | Epilogue_seed
        (** an epilogue over a [Tensor] seed: the helper would read C and add
            the bias to it, which no lowering has *)
    | Extent of { name : string; value : int64 }
        (** a batch, row or column extent below 1, or [k] below 0 *)
    | Overflow of { k : int64 }
        (** an integer [k] at which the largest products' sum passes 2^31 - 1 *)
    | Paired_format of Element.t
        (** [Paired] numerics over operands that are not bfloat16 *)
    | Stride of { name : string; value : int64 }  (** a negative stride *)
end

val make :
  batch:int64 ->
  m:int64 ->
  n:int64 ->
  k:int64 ->
  a:Operand.t ->
  b:Operand.t ->
  c:Output.t ->
  format:Element.t ->
  seed:Seed.t ->
  numerics:Numerics.t ->
  epilogue:Epilogue.t ->
  (t, [> `Invalid_contraction of Invalid.t ]) Err.t
(** A descriptor whose C is the accumulator's ({!C_format.Accumulator}); a
    bfloat16 C is a {!rebuild} of one. *)

val rebuild :
  ?batch:int64 ->
  ?m:int64 ->
  ?n:int64 ->
  ?k:int64 ->
  ?a:Operand.t ->
  ?b:Operand.t ->
  ?c:Output.t ->
  ?c_format:C_format.t ->
  ?epilogue:Epilogue.t ->
  t ->
  (t, [> `Invalid_contraction of Invalid.t ]) Err.t
(** The descriptor with the named fields replaced and every other one (format,
    seed, numerics) kept, validated as {!make} does. A site that derives one
    descriptor from another names exactly what it changes, so a field added
    later is carried by construction. *)

val c_bytes : t -> int64
(** One element of C's bytes: 4, or 2 for a bfloat16 C. [Output]'s strides stay
    in elements; a byte offset into C is one of them times this. *)

val pp : t Fmt.t

val pp_error :
  Format.formatter -> [< `Invalid_contraction of Invalid.t ] -> unit

val name : t -> string
(** A canonical text naming every field, from which {!of_name} rebuilds the
    descriptor:
    [contract.f32.b<batch>.m<m>.n<n>.k<k>.a<batch>_<outer>_<k>.
     b<...>.c<batch>_<row>_<col>.<seed>.<numerics>], then
    [.ecol<batch>_<stride>] or [.erow<batch>_<stride>] for a bias epilogue (a
    descriptor without one keeps the name it had before epilogues), then
    [.cbf16] for a bfloat16 C (one whose C is the accumulator's keeps the name
    it had before). *)

val of_name : string -> t option

val symbol : t -> string
(** An assembler symbol unique to the descriptor: [mlt_contract_] and a digest
    of {!name}. *)

val transpose : t -> t
(** [C^T = B^T A^T]: the same products with the operands exchanged, M and N
    exchanged, C's row and column strides exchanged and a column bias made a row
    bias (and back), so that each output writes where the original's did. A
    product's operands commute under every numerics, so evaluating the result
    with A and B exchanged writes the same bits at the same offsets: a
    contraction whose C is stored transposed (its rows one element apart) is the
    swapped one with C's columns contiguous. *)

val macs : t -> int64
(** [batch * m * n * k]. *)

val eval :
  ?bias:(int64 -> float) ->
  t ->
  a:(int64 -> float) ->
  b:(int64 -> float) ->
  c:(int64 -> float) ->
  write:(int64 -> float -> unit) ->
  unit
(** The reference: every output in batch, row, column order, each its own sum
    under [numerics]; [a], [b] read an element at an offset from their base
    (binary32 values, a bfloat16 one widened, an integer one exactly), [c] reads
    the seed when it is [Tensor] (a bfloat16 C's widened), [bias] reads the
    epilogue's bias (required when there is one: [Invalid_argument] otherwise),
    [write] stores the result: an integer sum is exact and the requirement does
    not apply; a bfloat16 C's is narrowed as {!C_format.Bf16} says and given
    widened, so its high half is the cell's bits. *)

(** Which unit realizes a contraction, from the descriptor and what the core
    has. The rules, in order: the matrix engine for a [Paired] product, which
    only it computes (none without it: the product stays in the planned loops);
    the matrix engine for an [Ordered] binary32 product when the core has one
    ([vtfmm] rounds each product, so it cannot compute a fused chain; a bfloat16
    product under either requirement stays on the vector unit, the engine's form
    summing two k steps first); the matrix engine for an integer product, whose
    exact sum any order computes; else the vector unit when the core has one;
    else none, and the product stays in the planned loops. The matrix engine
    stores no bfloat16 C: [supports] refuses it there, and a route with the
    engine keeps the separate narrowing. *)
module Select : sig
  module Engine : sig
    type t = Loops | Rvv | Zvt

    val name : t -> string
    val of_name : string -> t option
  end

  (** Why the engine was chosen. *)
  module Reason : sig
    type t =
      | Format_off_matrix
          (** the core has the matrix engine, but the operands are bfloat16 *)
      | Fused_off_matrix
          (** the core has the matrix engine, but the product is fused *)
      | Integer_on_matrix  (** an exact integer sum: any order is the same *)
      | No_vector_unit
      | Ordered_on_matrix
      | Paired_needs_matrix
          (** the product rounds pairs, and the core has no matrix engine *)
      | Paired_on_matrix
          (** the engine's bfloat16 tile multiply sums two k steps first *)
      | Vector_unit  (** the core has no matrix engine *)

    val name : t -> string
  end

  module Capabilities : sig
    type t = { matrix : bool; vector : bool }
  end

  val choose : Capabilities.t -> t -> Engine.t * Reason.t

  val supports : Capabilities.t -> t -> Engine.t -> bool
  (** Whether an engine preserves the descriptor's numerical contract on these
      capabilities, independently of which engine [choose] prefers. *)
end
