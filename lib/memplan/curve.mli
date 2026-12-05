(** A node's cost as a function of its scratch budget, for one residency of its
    operands: the corners of the running minimum of the cost model over the
    node's candidate budgets.

    A node given more scratch can always use less, so a larger budget never
    costs more; keeping only the budgets whose cost is strictly below every
    smaller one's is therefore exact, not an approximation. A stepwise model
    keeps only the left corner of each step. *)

type t
(** Budgets rising, costs strictly falling and finite. *)

val of_samples : (Units.Size.t * float) list -> t
(** [samples] in ascending budget order; an infinite cost is never a corner. The
    caller rules out NaN. *)

val corners : t -> (Units.Size.t * float) list
val is_empty : t -> bool

val cost_at : t -> Units.Size.t -> float
(** The cost of the largest corner not above the budget, [infinity] below the
    first corner. That corner is also the cheapest one at or below it. *)

val best :
  fits:(Units.Size.t -> bool) ->
  price:float ->
  t ->
  (Units.Size.t * float) option
(** The corner minimising [cost + price * budget] among those that [fits]; the
    smaller budget on a tie. At [price = 0.] that is the largest fitting corner.
*)
