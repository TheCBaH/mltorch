(* The recognizer's vocabulary: why an ordered sum is not a product, why a
   found product keeps its scratch buffer, what a route's helpers realize in
   place, and a found product. {!Ssa_contract} includes it. *)

module Refusal = struct
  type t =
    | Batch_loops  (** more than one loop indexes both operands *)
    | Binary64  (** the sum is not binary32 *)
    | Bounds  (** a range not from constant 0 by 1 to a constant *)
    | Format  (** the operands' loads are not both binary32 or both bfloat16 *)
    | Guarded  (** a checked access inside the reduction *)
    | Non_affine
        (** a coordinate neither zero nor a loop variable, or a variable on two
            axes of one operand *)
    | Not_product  (** the term is not one product of two loads *)
    | Operand_written  (** A or B is stored inside the loops around the sum *)
    | Seed  (** the sum starts from something other than positive zero *)
    | Shape
        (** the sum's variable not on exactly one axis of each operand, or more
            than one row or column loop *)

  let name = function
    | Batch_loops -> "batch_loops"
    | Binary64 -> "binary64"
    | Bounds -> "bounds"
    | Format -> "format"
    | Guarded -> "guarded"
    | Non_affine -> "non_affine"
    | Not_product -> "not_product"
    | Operand_written -> "operand_written"
    | Seed -> "seed"
    | Shape -> "shape"

  let pp fmt r = Fmt.string fmt (name r)
end

(* Why a found product keeps its scratch buffer rather than writing C in place.
   In place, the contraction replaces the whole nest it sits in, so the nest
   must do nothing else: compute the sum, perhaps add one bias, and store each
   output cell once, unconditionally. *)
module Scratch = struct
  type t =
    | Epilogue_row_streamable
        (** a bias by row, on a route whose helpers may stream A in blocks of
            rows *)
    | Epilogue_unsupported
        (** a bias the route's helpers do not add, or one indexed by neither the
            column nor a single row variable *)
    | Guarded_store  (** a conditional inside the nest *)
    | Live_result  (** a value a loop of the nest carries out is used later *)
    | No_nest  (** no loop around the sum: a single cell *)
    | Not_asked  (** the caller did not ask for outputs in place *)
    | Output_format
        (** the store's cell is not binary32, nor bfloat16 where the route's
            helpers write that: the kept loops narrow it *)
    | Output_map
        (** the store is not one binary32 cell per batch, row and column at
            strides a descriptor carries, its columns contiguous *)
    | Retained_access
        (** the nest does more than the sum, one bias and one store of it *)

  let name = function
    | Epilogue_row_streamable -> "epilogue_row_streamable"
    | Epilogue_unsupported -> "epilogue_unsupported"
    | Guarded_store -> "guarded_store"
    | Live_result -> "live_result"
    | No_nest -> "no_nest"
    | Not_asked -> "not_asked"
    | Output_format -> "output_format"
    | Output_map -> "output_map"
    | Retained_access -> "retained_access"

  let pp fmt r = Fmt.string fmt (name r)
end

(* What the helpers of a route realize of a contraction written in place. *)
module Capability = struct
  type t = {
    bf16_c : bool;  (** they write a bfloat16 C *)
    epilogue : bool;  (** they add a bias epilogue *)
    may_stream_a : bool;
        (** they may stream A in blocks of rows, restarting the row index per
            block, so a bias by row is not added in place *)
  }
end

module Placement = struct
  type t =
    | In_place of {
        desc : Contraction.t;  (** C's own strides, and the epilogue *)
        c : Ssa_id.Buffer.t;
        bias : Ssa_id.Buffer.t option;
      }
    | Scratch of Scratch.t

  let name = function
    | In_place _ -> "in_place"
    | Scratch s -> "scratch " ^ Scratch.name s
end

(* A recognized product: its descriptor, its operand buffers, and the loop
   variables it is indexed by (batch, row, column), as the rewrite needs. *)
module Found = struct
  type t = {
    desc : Contraction.t;
    a : Ssa_id.Buffer.t;
    b : Ssa_id.Buffer.t;
    sum : Ssa_value.t;  (** the sum's result *)
    batch : Ssa_value.t option;
    rows : (Ssa_value.t * int64) list;
        (** the row loops, outer first, with their extents: none, one, or two
            that flatten into one *)
    col : Ssa_value.t option;
    top : Ssa_value.t option;
        (** the induction value of the outermost loop the product's variables
            belong to: the contraction goes just before it ([None]: before the
            sum itself) *)
    placement : Placement.t;
  }
end

module Outcome = struct
  type t = Found of Found.t | Refused of Refusal.t
end
