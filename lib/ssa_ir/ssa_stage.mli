(** Staged inputs: a binary32 input buffer that the program reads many times per
    element is copied once, at entry, into a scratch buffer of its own, and
    every read of it reads the copy instead. On a target whose memory layout
    puts small scratch objects in fast memory and bound tensors in slow memory
    (the Coral cores' DTCM and RAM), each later read is a fast one, for the
    price of one slow read and one fast write per element.

    The copy moves binary32 cells exactly (an exact decode then an exact
    encode), and the program reads the same values in the same order, so the
    staged program is bitwise the unstaged one. That holds only if nothing
    writes the source while the program runs, which is checked, not assumed: the
    source is an input no operation writes, under
    {!Ssa_effects.Distinct_buffers} (an output written through a buffer that
    overlaps it would leave the copy stale, so {!Ssa_effects.Conservative}
    stages nothing). Only scalar and vector loads and bounds checks may name the
    source; any other operation that names it (a contraction, a view call, an
    attention) leaves it unstaged.

    Reads are counted statically: each load weighted by the trip counts of the
    loops around it, exact where the bounds are constants and otherwise the most
    their ranges ({!Ssa_range}) allow, one where a bound is unbounded; each
    branch of an [if] counts half, and a vector load counts its lanes. *)

(** One staged input. *)
module Stage : sig
  type t = {
    source : Ssa_id.Buffer.t;
    target : Ssa_id.Buffer.t;  (** the scratch copy *)
    bytes : int64;
    reads : float;  (** reads of the source, counted as above *)
  }

  val pp : t Fmt.t
end

val program :
  budget:int64 ->
  reuse:float ->
  policy:Ssa_effects.policy ->
  Ssa_program.t ->
  Ssa_program.t * Stage.t list
(** Stages each eligible input read at least [reuse] times per element, most
    reads per element first, while the copies' bytes stay within [budget]; a
    candidate that would pass it is skipped and smaller ones still taken. The
    copies are made in the order staged. No candidate leaves the program as it
    was, revision included. *)
