# Two-level memory planner (`lib/memplan`)

Libraries: memplan
Status: 2026-12-03 — cost curves, packing, pricing at a fixed order and the checker implemented and tested natively and under node; no client yet, no order search

For one run of a dataflow graph in a fixed order, `memplan` chooses which
buffers stay in a small fast memory, how much fast scratch each node gets, and
the address of every buffer in fast and in slow memory, against a black-box
cost model. Fast memory has a hard capacity; slow memory may have one. A
checker re-derives every invariant of a plan, so a bug in packing or pricing
cannot hide. Coral's DTCM against its SRAM is the motivating pair (the
estimator and codegen records name residency and shared DTCM budgets as
unplanned choices), but nothing here is Coral's: memories, budgets and costs
are data.

## Extraction boundary

The library is meant to move to a repository of its own. It depends on
`err_trace` and `fmt` (opam packages) and on no library of this repo: it
defines its own units (`Units.Size`, `Offset`, `Alignment`, and the
`Node_id`/`Buffer_id`/`Step` ids) rather than borrowing `Core.Storage_units`
or `Core.Tagged_int`, and its own best-fit packer rather than
`Interval_alloc`, whose pool has no per-block ceiling. Its tests
(`test/memplan`) depend on the same two packages. A client in this repo
adapts to it, never the reverse.

## Problem model

- A node runs for one step of the order. Its `operands` are the buffers whose
  memory changes its cost (at most 30, so a residency is a bit mask a 32-bit
  `int` holds); its `budgets` are candidate scratch sizes, strictly
  ascending, the first the least it can run with.
- A buffer has a size, one producer, consumers, and `live_out` /
  `mandatory` flags. It lives from its producer's step to its last
  consumer's (the last step if `live_out`; its producer's step alone with no
  consumer). A mandatory buffer with no consumer that is not an output is a
  *temporary*: it lives in its producer's reservation, not in either
  placement.
- While node `v` runs, the top of fast memory holds its reservation: its
  budget rounded up to the alignment, then its temporaries, each aligned.
  Resident buffers pack upward from zero and must end below the reservation
  at every step of their life. Offsets are aligned; sizes are not rounded
  (as in `Interval_alloc`).
- The cost model is `node -> budget -> resident -> float`, finite or
  `infinity`; NaN and `neg_infinity` are errors. It is asked only at
  candidate budgets, and its answers are cached per node and residency.
- `Problem.validate` bounds the sum of all sizes, budgets and capacities
  (each with an alignment of padding) to a quarter of `Int64.max_int`, so
  the `int64` arithmetic after it cannot wrap; ids are bounded by list
  lengths.

## Layers

1. **Curves.** Per (node, residency), the running minimum of the cost model
   over the candidates, keeping only strictly falling corners. Exact: more
   scratch can always be left unused. `cost_at b` is the largest corner not
   above `b`; `best ~fits ~price` minimises `cost + price * budget`.
2. **Packing.** Best fit in the (step x address) plane: among the gaps left
   by rectangles live with the item, the smallest that fits under the item's
   limit, the lowest on a tie; the open space above counts as the largest. A
   resident buffer's limit is the lowest reservation over its life. Slow
   memory packs in three orders (size, life, size x life) and keeps the
   smallest footprint.
3. **Pricing** (`Planner.plan`). A Lagrangian relaxation of the capacity: a
   price per step; budgets minimise `cost + price * budget`; an optional
   buffer is wanted when its *penalty* (what its users lose with it slow,
   others' residency fixed) exceeds its rent `size * sum of prices over its
   life`. Realize: mandatory multi-step buffers largest first (retried at
   least budgets, else infeasible), wanted buffers by penalty per byte-step
   at the life's mean price, then any other buffer with a positive penalty,
   then each node's budget grown into the room left at its step. Prices move
   by `sigma / sqrt k * (load - C) / C`, never below zero; `sigma` is the
   mean slope of the all-slow curves.
4. **Order search.** Not implemented. The caller passes an order, default
   Kahn with the smallest ready node first. `Arena_schedule`'s evidence
   (constructive orders matter, beam search past them adds little) argues
   for seeding from a scheduler before any search.
5. **Check** (`Plan.check`). The witness pattern of `Interval_alloc`:
   `Plan.Witness.t` is abstract and only `check` builds one; the planner
   checks its own result and reports a failure as `Invalid_plan`, a defect.
   Cost figures are compared exactly, which holds because the check
   recomputes them through the same curve cache in the same summation order.

Guarantees: deterministic (no clock, no randomness; the price loop is a pure
function of the problem and order), never worse than the naive plan (least
budgets, nothing optional resident, the first incumbent), and more
iterations never worse than fewer (the loop's prefix is the same).

## Departures from the source design

The design this follows was written outside the repo; these changes were
made against it:

- A step's load in the price update counts the mandatory multi-step buffers
  as well as the wanted ones and the reservation. Without them a three-node
  case kept a budget that left no room for its best resident buffer and
  settled 33% above the plan the corrected load finds (`planner_test`).
- Slow memory may have a capacity; a plan over it is infeasible, not priced.
- Errors are typed variants through `Err`, not strings, and the curve's
  failure escapes the price loop through `Err.Escape`.
- Sizes keep their real length; only offsets are aligned.
- No simulated annealing (it used float `exp` for acceptance, which can
  differ between native libm and JavaScript).

## Evidence

`test/memplan` runs under `dune runtest` and `@runtest-js` with the same
goldens: curve and packing cases, validation and order errors, a hand-sized
plan, a checker refusal for each of sixteen mutations of a valid plan, and
seeded workloads shaped like the source design's demo (stepwise,
non-additive cost from weight chunks and input re-reads). On the 80-node
workload at 1 MiB the naive total is 9,466,182 and the priced one 111,748
(85x lower; 65 of 80 outputs resident). On 24 random workloads of 4 to 40
nodes at 128 KiB to 1 MiB every plan checks, every one improves on naive,
and none is worse at 30 iterations than at 3.

## Open

- A client: a Coral adapter whose nodes are generated functions, whose
  budgets are `Transfer_plan` staging spans, and whose costs come from
  `Transfer_model`/`Coral_estimate`; it needs the codegen to take a shared
  scratch base instead of a per-function `.bss`.
- The prize, estimated (2026-12-04, `Coral_rates.vme`, every invocation of
  test_convnext2, regnetx_002 and mobilenetv2_050 counted with
  `Coral_census.program ~region`): all-RAM is 1.19x to 1.45x all-DTCM, but
  at a 24 KiB share of the 32 KiB DTCM, adding the smallest inputs that fit
  to each invocation's scratch saves 2.8% to 12.5%, and its outputs 0.02%
  at most. The win is per-invocation input staging (each node's own budget),
  not residency across steps, which is what pricing decides. At the 1 MiB
  high-memory DTCM outputs start to count (0.7% to 2.6%; both 16% to 22%).
  Optimistic: staging copies are free, capacity is per invocation only, and
  the rates are the standalone core's RAM, not the subsystem's SRAM, which
  has none fitted. A Coral client is worth building for high-memory
  configurations first.
- Where the input gain lies, and what RTL says of it: nearly all of it is the
  depthwise `Conv2d` kernels (not contractions, so no transfer plan stages
  their weights): 16.4 M of mobilenetv2's 18.3 M estimated cycles, 6.0 M of
  test_convnext2's 6.9 M. One depthwise 3x3 convolution on the VME core's
  RTL, its weight and bias in DTCM against every bound tensor in RAM, both
  bitwise: 1,903,635 to 1,730,499 cycles at 28 x 28 x 48 and 911,497 to
  828,817 at 14 x 14 x 96, 9.1% each, where the estimate says 21.6% (and
  puts the kernel 19% low); convnext's 7 x 7 at 14 x 14 x 64 (a 12.5 KiB
  weight), 2,270,015 to 2,029,423, 10.6% against an estimated 22.0%. So the whole-model figure is nearer 5% than
  12.5% on mobilenetv2. The host's input frame fills a bound slot before
  the cycle counter starts, so the in-kernel copy a deployment would pay
  (a few KiB) is not in these figures. Paid in-kernel by the Coral route's
  opt-in staging (a scalar copy, see the Coral codegen record): 7.6%, 5.3%
  and 8.5% at 3x3 14x14x32, 7x7 10x10x32 and 3x3 28x28x48; on the whole of
  test_convnext2 (high-memory core) 4.4%, 5.0% once the threshold stopped
  staging 7 x 7 windows' activations.
- Whole-lifetime residency only; use windows with prefetch and evict copies
  would fit DMA staging better.
- No comparison yet against a price-free greedy plan, the source design's
  fairer baseline.
