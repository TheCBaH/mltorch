# Coral cycle estimate and emulator model

Predicts what a graph costs on a Coral core in the core's own clocks (mcycle
around each kernel call, the unit the route measures), from the computation,
without running it; and what running it on an emulator would cost in host
time. The point: a large graph's cycles are predicted from small measured
kernels, and whether to run it on RTL is a computed answer.

## The estimate

- **Granularity.** One invocation is one planned SSA program, exactly the one
  the route lowers (`Mir_model.prepare ~on_program`). A bundle is the sum of
  its invocations, each its own image and run, so a graph's prediction is the
  sum of its parts' — composability is a property checked, not assumed.
- **Census** (`Coral_estimate.Coral_census`). Every operation of a body is
  multiplied by its loops' trip counts, evaluated from the program's own index
  constants and induction values; a loop or `if` that depends on data is
  counted once (half per branch) and reported. Classes are what costs
  differently: scalar and vector binary32 operations, divides, each math
  function separately (a vector exp is 192 cycles a register group, a vector
  sqrt 11), loads and stores by memory region and stride, scratch cells, loop
  trips, int and index work. Vector classes count 128-bit register groups.
- **Placement is the route's, not assumed.** The DTCM is filled first-fit in
  slot order after the runtime's own data and the rest goes to RAM
  (`Coral_layout`), so the same program costs differently with a big operand.
  The route reports each image's placement (`Rv32_mir_coral.route
  ~on_image`: Machine IR region → memory role) and `on_program` gives each SSA
  buffer's Machine IR region; the census prices every load, store and kernel
  operand by where it actually is. Measured: a vector add costs 3,127 cycles
  in DTCM and 5,671 in testbench RAM; ignoring it put the f32 contractions
  whose operands overflow the 32 KiB DTCM 30% low.
- **Hand kernels** are priced by their own features (`Coral_model`): the
  matrix engine's contraction by 16 x 16 tiles (C's region), A rows times k
  (A's) and B columns times k (B's), split by format and by plain or packed
  function (the route's rule, `Zvt_packed_contraction.fast`, supplied by the
  caller so the estimate does not depend on the kernels); the fused attention
  by query blocks, key blocks, padded score cells and those times d, by
  operand region.
- **Rates** are cycles per unit of feature, fitted by non-negative least
  squares on relative error (`Coral_fit`, Lawson-Hanson), so a 2,000-cycle
  kernel weighs as much as a 4 M one. The memory classes rise together in
  every case, so the fit alone cannot tell them apart; each is pulled toward
  the cost the waveforms show (a prior row of weight two: loads 4 cycles from
  the TCM and 6 from the testbench RAM, stores 3 and 8, vector loads 4 and 7,
  vector stores 4 and 8, read with `coralview commits --profile`).
- **Vector operations overlap external vector accesses.** The vector unit
  runs an operation while earlier loads and stores are in flight, so in one
  innermost loop body the shorter of the operations' cycles and the
  RAM/SRAM accesses' cycles is partly hidden by the longer. The census keeps
  each such body's counts (`Coral_census.t.bodies`, trips included, one entry
  per distinct body); `Coral_model.features ~rates` adds `overlap`, minus
  `sum_bodies min(compute, memory)` priced at those rates, and its rate is
  the hidden fraction (0.72). Because the feature is made from rates the fit is
  a fixed point (fit without it, make it from those rates, refit). Only
  accesses outside the DTCM count: `coralview cost` on `div` against `add` of
  the same kernel shows the divider's extra cycles taken out of the external
  loads' stall by about three fifths and out of the DTCM loads' by about an
  eighth, and a flat per-operation rate had left the vector divide 13% under
  in DTCM and 13% over from RAM. The scalar divide shows no overlap (11.9
  cycles an element at both sizes). The in-order scalar core is not modelled
  this way, and only innermost bodies are paired, so work split across
  loops of one nest is not.
- **The fused attention stages its rows.** Q, K and V are copied into the
  DTCM before they are packed; from RAM that is strided vector loads of about
  140 cycles each (`vlse32.v` in the profile), so the attention's features
  include the staged Q and K, V elements by region.

## Data and validation

`test/coral_estimate_rtl` (gated, `make coral.estimate.calibrate`) runs the
cases of `test/coral_estimate_cases` on the VME core's RTL simulator and
records each invocation's cycles, instructions retired and the buffers placed
outside the DTCM; its golden is the dataset. The cases run as parallel forked
workers under the CPU pool (below): about 120 runs in under 7 minutes.
`test/coral_estimate` (hermetic) re-plans every case, counts it with the
recorded placement, fits on the fit set and reports each case's prediction.
Cycle counts are reproducible: 28 of 28 cases gave identical cycles run
sequentially and seven in parallel; wall times differed by 5–20%.

First results on the VME core (fit set: ~110 kernels; check set held out):

| | error |
|---|---|
| math, elementwise, reductions, transposes | mostly within 1–4% |
| f32 matrix-engine contractions (incl. held-out 32x96x48) | within 0.3% |
| bf16 paired contractions | within 9% (21% one RAM case) |
| fused attention (incl. held-out 41x61) | within 10% |
| decomposed attention layer: 14 invocations summed | +1.4% |
| fused attention layers (norms, RoPE, flags) | −6.3% to +15.4% (Pre LN + RoPE the outlier) |
| fastvit's layer shape (49 x 512, 16 heads; measured by the manual target) | +0.5% |

The rates the estimate uses are committed (`Coral_rates.vme`) and the suite
fails when a fresh fit of the data no longer gives them. fastvit's shape was
first predicted 64% low: the route takes the packed bfloat16 contraction only
when its panels also fit the five eighths of the DTCM all functions' panels
share (20 KiB), so fastvit's 512 x 512 weights run on the plain function,
which the fit had no case of; with that rule and four plain-function cases
the prediction is within 0.2%. One of those cases (49 x 512, k 64) shares
fastvit's rows and columns, so this is an extrapolation in k, not in shape.

Validation strengthened 2026-11-08, after the transformer kernel changes:

- The rates/fit comparison is an inline unit assertion, not an expect snapshot
  whose promoted output can accept a mismatch. All committed rates were
  synchronized with the current fit; `class.iteration` had remained 0.948 when
  its fit was zero. This is consistency repair, not improved model accuracy.
- The per-case diagnostic reports the committed rates, including their use to
  calculate the overlap feature, rather than an uncommitted fresh fit.
- `test/coral_estimate/validation_test.ml` asserts per-case error limits on
  eight measured held-out cases (2--30%, stated individually). Zeroing the
  vector-exp cost is caught by the held-out gate. These limits describe coarse
  cycle estimation; they do not validate ranking close optimization variants.
- Every calibration/check case must have a positive measurement for each
  planned invocation or an explicitly inventoried RTL refusal. Three softmax
  cases exceed the VME core's 8 KiB ITCM (11,352 bytes required). They are not
  silently missing samples or accuracy successes.
- The layer/RMS norm cases are outside the accuracy gate: ordered reduction
  lane extracts remain expensive SSA features although RV32 recognizes their
  chain as `vfredosum`; committed predictions err by +590.6%/+507.2%.
  The decomposed layer also stays outside it: 1,024 data-dependent decisions
  are counted heuristically. Its diagnostic error is -22.2%.

Recalibrated 2026-11-08 when Machine IR's binary32 `exp` became the fast form
only. `class.vec_exp` 583.5 -> 192.0, `class.f32_exp` 453.7 -> 181.1 and
`class.vec_other` 58.4 -> 13.1; the `exp` cases predict within 0.3%. The three
softmax-over-C cases now fit the ITCM and are measured, so no refusal
remains; the held-out one predicts +0.6% (limit 2%). The norm cases improve
to +120.6%/+108.0% and stay outside the gate. Four limits were widened, each
stated beside the list: `exp 64x64` and `softmax over W` by the fast form's
cost (-2.0%, -5.3%), and the two attention layers because a bfloat16 store's
canonical-NaN select (the bfloat16 result change) costs them about 7% of
cycles and 34% more instructions, which the census does not price (-14.3%,
-8.4%). That data had been stale since that change: without the select the
layers measure their earlier cycles. Pricing the select is open.

The table above records the original investigation, not current accuracy.
Current committed-rate held-out errors include -9.6% for SDPA, +25.2% for the
pre-LayerNorm/RoPE layer, and +0.6% for the separately measured fastvit shape.
No new RTL measurements or rate tuning to the held-out set were used for this
validation repair. Next, freeze predictions for matched configuration kernel
pairs before running RTL; use their discrepancies to identify missing cost
information rather than immediately refitting rates.

Paired validation added 2026-11-08 (`test/coral_estimate_validation/probe.ml`,
manual, outside `runtest`). It prepares every image and writes every prediction
before any simulator run. Each case records the actual placement's census and
features, rates, configuration/artifact identity, synthetic input bits, and the
entry-call measurement; each output is checked against the binary32 oracle.
Existing evidence directories/files are never overwritten. Both pairs use
`vme-core-mini-axi`, single registers, and ordered f32: the configuration and
register route the existing rates were calibrated for. No refit is performed.

The first eight runs (two shapes, unroll 1/2 and Reference/Fast sequences) were
all bitwise. Predictions preceded the measurements:

| pair | predicted speedup | measured speedup | measured cycles |
|---|---:|---:|---:|
| add 2x160, unroll 1 -> 2 | 0.847x | 1.046x | 909 -> 869 |
| add 1x67, unroll 1 -> 2 | 0.879x | 1.026x | 311 -> 303 |
| GELU/mul 2x160, Reference -> Fast | 1.000x | 2.485x | 54,156 -> 21,796 |
| GELU/mul 1x67, Reference -> Fast | 1.000x | 2.376x | 12,612 -> 5,308 |

For add 2x160 the two censuses differ by ten extra `int_op` and ten fewer
iterations; all vector compute/memory counts are identical. The fitted
iteration cost is zero and int_op is 14.456, so the prediction rises by exactly
144.56 cycles. This does not account for later pointer simplification or the
interleave's overlap benefit. Reference/Fast have byte-identical feature files:
the changed math sequence is a choice made after the counted SSA. Absolute
errors for Fast are +134.8% (2x160) and +146.0% (1x67). These pairs are evidence
of model gaps, not new accuracy successes or training samples.

The math-sequence gap is closed by removing the choice rather than recording
it: the fast form has the reference's bits for every input, so Machine IR
lowers only it, and the calibration data, the `exp` rates and the held-out
gates now describe that form. The probe keeps the unroll pairs and reports
tanh GELU mul's own prediction error instead of a Reference/Fast pair.

Reproduce with `CORALNPU_DATA=<archive> opam exec -- dune exec
test/coral_estimate_validation/probe.exe -- --output <new-directory>
--revision <source-label> --run`. Omit `--run` to freeze predictions without
simulation. Research artifacts are under
`ai/coral_estimator_validation/pairs_2026-11-08_vme/`.
The eight measurements reproduced exactly after improving artifact
serialization (`pairs_2026-11-08_vme_serialized/`); the replay tests the recorder,
not independent model accuracy.

bfloat16 storage pairs (`--experiment bf16`, 2026-11-08, after the vector
bfloat16 store): bf16 inputs with binary32 results, then the same with
bfloat16 results, residual add and RMS norm at 2x160 and 1x67, all bitwise,
predictions frozen first:

| case | predicted | measured | error |
|---|---:|---:|---:|
| add 2x160, bf16 in | 821 | 1,451 | -43.4% |
| add 2x160, bf16 in and out | 1,385 | 3,698 | -62.5% |
| RMS 2x160, bf16 in | 7,738 | 4,751 | +62.9% |
| RMS 2x160, bf16 in and out | 8,302 | 6,998 | +18.6% |
| add 1x67, bf16 in | 214 | 439 | -51.1% |
| add 1x67, bf16 in and out | 352 | 1,041 | -66.2% |
| RMS 1x67, bf16 in | 1,706 | 1,230 | +38.7% |
| RMS 1x67, bf16 in and out | 1,844 | 1,832 | +0.6% |

The bfloat16 result adds one invocation (the narrowing `To_copy`), and it
measures the same for both operations: 2,247 cycles at 2x160 and 602 at 1x67
(7.0 and 9.0 an element at LMUL 1), against a predicted 564 and 138. The
census prices a vector access by the binary32 value's register groups and
ignores the encode and the decode: a bfloat16 store (int32 rounding, the
canonical-NaN compare and merge through v0, two narrowings joined by a slide,
and the `vsetivli` changes around each e16 form) counts as one binary32
store, and a bfloat16 load (an e16 load, `vzext`, `vsll`, with their
configuration changes) as one binary32 load, which is most of the bf16-input
add's -43%. RMS norm's overprediction is the ordered-reduction gap above (the
extract chain priced, one `vfredosum` emitted); its +0.6% at 1x67 is two
errors cancelling, not accuracy. The repair this asks for is counting, not
rates: the census should count an access's encode and decode as the vector
operations and configuration changes they lower to, then be validated on
held-out shapes (1x33, GELU) rather than these pairs. Evidence:
`ai/coral_estimator_validation/bf16_2026-11-08_vme/`.

Pipeline audit: the observed SSA is after `Ssa_plan` vectorization, ordered-sum
scheduling, row collapse, unroll/interleave, and prepacking. There is no separate
Coral-only loop vectorizer after that observation. Substantial transformations
do remain after it:

- `Mir_lower.program`: optional generic dot fusion and Reference/Fast math
  expansion. The public `on_program` callback runs after compilation but its
  payload is the SSA saved before this lowering, not a later representation.
- `Rv32_select.program`: generic MIR vector splitting, address hoisting/carried
  pointers (`Mir_offsets`), index narrowing, CSE, and RV32 recognition of a full
  ordered extract/add chain as one `Vfredosum`. These also serve the RV32/qemu
  route; they are target-specific, not Coral-only.
- `Rv32_mir_route.publish`: selected-instruction sink scheduling, allocation,
  spill/copy/frame realization. Emission also inserts vector configurations and
  expands forms and far branches.
- `Rv32_mir_coral.image`: Coral-specific vector/matrix-engine helper selection,
  packed/plain and staged-B choices using the shared DTCM budget, optional DMA
  transfer plans, and subsystem-only ITCM overflow outlining/overlays. The
  standalone VME experiments above do not enable DMA or subsystem overlays.

An SSA estimator remains viable, but a census alone cannot price all of these
choices. The existing contraction/attention descriptor models already cover
some late helper realization. Prefer a shared read-only realization summary
from the compiler/route for remaining choices over duplicating backend
recognition logic in the estimator. Moving the census to generic MIR alone
would still miss RV32 recognition, allocation, and Coral helper selection.

Proposed next boundary: finalize all cost-relevant SSA transformations before
estimation. Keep generic `Contract`/`Attend` semantics but make their selected
execution plan explicit at that stage: vector/matrix engine, kernel variant,
tiles, packing, scratch/staging and transfer decisions. An explicit ordered
vector-reduction operation and recorded math sequence/grouping would eliminate
the concrete hidden choices found in the paired experiments. Reuse compiler
selection rather than duplicate it inside the estimator. Numerical policies
still constrain which choices are legal; a cheaper implementation cannot
silently change the contraction or reduction contract.

Backend bookkeeping is deterministic and must be priced systematically:
allocation's spill/reload traffic, save/restore, offset materialization,
alignment, stack placement/footprint, vector configuration and final form
expansion. Frame layout does not justify unexplained error. Use a read-only
backend cost summary for effects not yet derivable from final SSA. If physical
resource checks force another high-level implementation, refuse or replan and
invalidate the old estimate; do not silently replace the selected plan. These
SSA/API changes are proposed work, not part of the initial validation commits.

## Emulator model

Per simulator binary: `wall = start + cycles / rate`, and the CPUs one run
keeps busy — the Verilator build's `--threads` from the manifest
(`Coral_profile.threads`: 4 for the subsystems, 1 for the standalone cores
and MPACT). Measured on the VME core RTL: start about 1 s, 15,100 cycles/s
alone and 14,300 with seven or eight runs in parallel, individual runs within
about 35% of the line. The manifests give no core frequency (the standalone
cores' clock is a simulation time base; the subsystems record a 30 or 50 MHz
build setting, not a measured one), so a slowdown is stated against a
frequency the caller assumes: 15,100 cycles/s is about 2,000 times slower than
30 MHz.

**The CPU pool** (`Coral_cpus`): every simulator run holds as many slots of a
host-wide pool (lock files under `/tmp/mltorch-coral-cpus-<uid>`, one per CPU,
`MLTORCH_CORAL_CPUS` to override) as its threads, for as long as it runs, so
parallel test runners and builds cannot oversubscribe the host: on eight CPUs,
two subsystem simulators or eight standalone cores at once. A slot is a POSIX
record lock, released when its process dies.

## Waveforms

`coralview` (devcontainer pin a746f9ae) reads the VME core's RTL traces:
`coralview plan --platform vme-core-mini-axi --model commits --model stalls
--model memory --model tiles --catalog <release>/catalogs/
vme_core_mini_axi_sim.catalog.fst` selects 118 signals, and the calibration
suite traces one case with `CORAL_ESTIMATE_ONLY=<case>
CORAL_ESTIMATE_FLAGS="--trace_file=<dir>/{case}.fst --trace_select=<plan>/select"`
(88 KB for a 7.5 k-cycle run, 3.4 MB for a fused layer). `commits
--format=jsonl` gives every retired instruction's word and the cycles charged
to it; summed between the runtime's two `mcycle` reads around the kernel call
they are exactly the measured kernel cycles (3,127; 5,671; 436,619 checked),
so a case's cycles split by instruction class on the hardware itself.
Measured per instruction: vle32.v 3.3 cycles from the TCM and 6.3 from the
testbench RAM, vse32.v 2.3 and 6.3, vector arithmetic 1.8, vfdiv 59, fdiv 17,
fsqrt 18, scalar stores to RAM 8.8, the attention's strided staging loads from
RAM 95. The installed `rivet` must stay pinned to `vendored/rivet`
(`make rivet.install` after installing coralview, whose opam file re-pins it).

## Open

- Overlap on the subsystem cores and for other operations: only the vector divide and exp from RAM calibrate it so far.
- Subsystem calibration (its own rates, DMA and overlay costs, its emulator
  speed with 4 threads).
- Per-class comparison: the census's predicted cycles per class against the
  trace's per-instruction-class cycles for each case (the Pre-LN + RoPE layer,
  15% over, first), then priors or features from the measured costs.
- Whole-model prediction through the route without simulation (`prepare`
  builds the images, so placements are real) and its emulator hours.
- A bfloat16 store's rounding and canonical-NaN select are not priced: the
  attention layers' held-out limits were widened for it.

**First SSA planning increment implemented (2026-11-08).** Contraction
engines are now selected in `Ssa_contract_plan`, after SSA prepacking and before
MIR lowering, via a custom route's final planning callback. The estimator's
`Contract_call` census retains the recorded engine; its cost model prices that
choice and only uses `Core` to choose for legacy unfinalized SSA. Hermetic
calibration/check planning uses the same final SSA pass with VME capabilities.
No estimator rates or calibration/held-out datasets were changed for this
increment.

The selected engine is part of canonical SSA text and the checked compilation
summary. RV32 helper construction honors it, refusing an unavailable matrix
realization, and Coral validates it against the image's capabilities. Generic
SSA/MIR and qemu tests cover the plan; focused VME matrix/vector and MPACT
vector runs are bitwise. Four mutations were seen red: SSA reselection,
estimator reselection, backend loss of the selected engine, and omission of
the SSA/summary agreement check.

This is engine selection, not complete kernel realization planning. Packed
versus plain, staging and shared DTCM budgets are still late choices. Nor does
this claim to fix the paired experiments' Fast math and unroll accuracy gaps.
Those remain recorded validation failures for subsequent increments.

Engine-planning performance check: the retained legacy route (SSA finalizer
set to identity) and the recorded-choice route were compared on all five
contraction fixtures with both vector and matrix implementations. All twenty
RTL runs were bitwise; each of the ten pairs had byte-identical ELFs and
identical entry-call cycles. This is a hard inline-unit invariant, not a
promotable cycle snapshot. The old VME fixture golden was stale (for example,
linear 9x32 k64 recorded 13,694/4,895 while both paths now measure
13,643/4,844). Five rows in that golden were refreshed after the counterfactual
comparison. This is baseline maintenance, not a performance gain from moving
the engine choice. Full repository and JavaScript inline checks also pass.

## Release v0.0.10: external-RAM vector and tile traffic got cheaper

The release's RTL (upstream coralnpu `1fbd7be6`, `7708a86b`) put the LSU and
the fetch unit on TileLink-UL, joined to the external AXI port by an arbiter
(`ExtArbiter`) and `TLUL2Axi`. The same programs retire the same instructions
(every case's `instret` is identical) but external-RAM cycles fell, and the
committed rates, fitted to v0.0.9, over-predicted a held-out matrix-engine
contraction in RAM by 90% until refitted.

Read with the old and new coralview on `vme_external_matmul.elf`
(`coralview commits --profile-by=class`, `coralview axi`):

| | v0.0.9 | v0.0.10 |
|---|---:|---:|
| `vle32.v` (m4) from RAM, dispatch to retire | 91.6 | 37.4 |
| `vtle32` tile load, same | 56.3 | 26.7 |
| `vtse32` tile store, same | 43.8 | 25.8 |
| `flw` from RAM | 7.0 | 6.0 |
| `fsw` to RAM | 4.0 | 4.0 |

On the bus the cause is visible. Before, the LSU's external port was
`DBus2AxiV2`, one request in flight with one ID: a 64-byte vector access went
out as 16-byte beats starting every 4 cycles (3581, 3585, 3589, ...). Now the
LSU issues TileLink requests from its slots under distinct source IDs (eight
in the trace), and the beats start every cycle (3562, 3563, 3564, ...) with
several outstanding. Scalar accesses are a single request either way, so they
did not move (`flw` 7 -> 6). So a cost that is per
128-bit beat in a stream fell from about 4 to about 1, and a cost that is per
isolated access did not. Whole cases show it: DTCM-resident cases are within
1.3% of before, cases that place a buffer in RAM have a median of 0.94 and a
low of 0.38 (SRAM-resident GEMM).

Refit (`Coral_rates.vme`, v0.0.10): `zvt.f32.rows_k.ram` 4.16 -> 1.00,
`zvt.f32.cols_k.ram` 4.17 -> 1.58, `zvt.f32.tiles.ram` 334 -> 166,
`zvt.bf16.tiles.ram` 271 -> 76, `class.vec_load_strided_ram` 19.1 -> 9.5;
`class.load_ram`, `class.store_ram`, `class.vec_load_ram` and
`class.vec_store_ram` moved under 6%. The prior for `class.load_ram` is 6
(measured `flw`), the others are as before. The held-out limits did not change
and all hold (`linear 32x96 k48` +1.5%, limit 2%); the pre-LayerNorm/RoPE
layer moved +12.1% -> +17.9%, `post rms` +0.4% -> +4.5%, `bare` -14.3% ->
-10.3%, `all flags` -8.4% -> -4.9%.

What the model still does not represent: outstanding-request overlap as such.
The memory classes charge a per-access cost, and the tile and strided classes
absorb the pipelining through their fitted rates. A cost per outstanding
request (up to eight sources) would need traces that vary the number in flight
within one instruction, which these cases do not.

## Release v0.0.12: a refit, not a change of model

v0.0.12 (upstream coralnpu `2ad41bc9`, which holds `rd = x0` loads in the ROB,
plus simulated DDR the estimate does not use) leaves every calibration case's
`instret` unchanged. Its cycles move by under 1%. Refitting `Coral_rates.vme`
moved 13 rates past the fit check's tolerance. The largest moves are
`zvt.f32.view.rows_k.dtcm` 0.204 -> 0.216, `zvt.f32.view.tiles.dtcm`
107.4 -> 105.5 and `class.check_index` 21.6 -> 21.8. Every held-out limit
holds, and no held-out error moved by more than 0.5 points (`layer, all
flags` -6.9% -> -6.5%). The transfer model's CI cut moved by at most two
cycles a plan, but its full grid did not: a strided B read in place from SRAM
runs about three times faster, so the transfer model was refitted to the full
grid (see the codegen design doc, `coralnpu_codegen_design.md`).

Recalibrated when the structured Loop-to-SSA route became the default
backend route: the dataset is the structured-route kernels' (cycles equal or
lower on every row; the decomposed layer's large invocation -16.6%, norms
-4% to -6%). The rates were refit with no limit changed; the held-out linear
32x96 k48 is +1.5% (limit 2%), and the decomposed layer's out-of-gate error is
-12.4%.

## Band-driven view-call kernels

`Coral_census` prices an `Ssa_op.View_call` as the helper calls it lowers to
(one per row of each axis with a base per row), each a `Contract_call` marked
`view`, plus its address arithmetic as the class `View_address`. They are
priced apart from whole-buffer contractions because a call on a few rows of a
band is small: the matrix-engine features fitted to large products (`tiles`,
`rows_k`, `cols_k`) over-predicted these kernels by about 2x, and refitting the
shared rates to them moved `softmax over W` past its limit. Features
`zvt.f32.view.{tiles,rows_k,cols_k}.<region>` are fitted to
`Coral_estimate_cases.View` (pointwise and single-stage 3x3 `Band_driver`
chains, looped form, run on the VME RTL and bitwise the SSA interpreter's
output); the shared rates move by up to 0.25 cycles and every held-out limit
holds. Two view-call cases are held out (limit 10% each: -4.6% pointwise, -4.2%
window). A window's rows after the first are seeded from the output
(`Seed.Tensor`); the matrix engine's binary32 function loads its tile from C
for them. Adding the windows took the fit's `view.rows_k` to zero and
`view.cols_k` from 0.65 to 3.5, and the fit cases to within about 10%
(pointwise cases were within 5%). Order matters for a two-stage chain: a
window then a pointwise stage fits the ITCM and runs on the RTL (held out, limit
10%, -7.9%, no refit). A pointwise stage then a window needs 24,416 bytes of
code at block 2 and 46,756 at block 4 against 8,192, and the cause is not the
helpers (three contraction helpers, about 280 bytes each) but the kernel: its
ring arithmetic (`index.scale`, `index.add`, `index.floor_div` per ring base) is
checked 64-bit index arithmetic, an overflow guard and failure path apiece, and
the unrolled prologue and epilogue repeat it (the kernel's size does not move
with the row count, the loop is kept). `Rv32_mir_coral.finalize ~prove` runs
`Ssa_opt_guards` first, which removes what the range analysis proves cannot
fire: the kernels become about 1.4 and 2.7 KB, run bitwise on the VME core, and
are held out at -8.2% and -7.7% (limit 10%) with no refit, the census pricing
the proven program (`Cases.View.prove`). It is off by default because it also
speeds every existing fit kernel by 5 to 33% of cycles, which the fitted rates
were measured on; the unproven chains stay pinned as refused
(`Coral_estimate_cases.View.refused`, and `Coral_capacity.Capacity.admit`
rejects such an image by code size). Making it the default is a refit.
Unrolled chains past about 8 KiB of code (block
3, three stages) exceed the ITCM; the cases use blocks that loop.

## Census after the modulus range rule

A modulus rule in the range analysis proves the ring and reshape access checks
of the head-split kernels in bounds, so their `Check_access` operations and
the guard of every `Load` are gone from the planned program and the lowering
emits no guards for them: the RTL cycles fell 2.2x (`head split 16x64`
173,009 -> 77,696, instructions retired 108,328 -> 45,811) with the outputs
still bitwise. The census was not at fault for the guards (the program it
counts carries none), but it priced what is left wrongly, and a refit to the
cheaper kernels put the fused layers, whose cycles did not change, 10 to 20%
under. What the program still pays per element, and the census now separates:

- `Int_div`: an index `floor_div`/`ceil_div` by a literal, lowered to a 64-bit
  divide and remainder and an adjustment. Three per element are what the
  head-split kernels pay (about 22 cycles each); counted as `int_op` they made
  every other index operation look expensive.
- `Check_access`: one range guard per axis of a `Check_access` or of a
  `Load` the analysis did not prove in bounds (`Load_in_bounds` and a flat
  access carry none; an axis whose coordinate is a `Const` is folded away).
  It is zero on the head-split and layer programs, and is priced by its own
  rate once a fit case carries it.
- `Check_index`: an `Index_add`/`Index_scale` the analysis did not keep in the
  index domain, lowered with an overflow guard (about 21.5 cycles).
- `Bf16_round`: a scalar store that rounds to bfloat16, about 14 machine
  operations beyond the store (bit pattern, rounding add, NaN test, select).
  A layer has one per element of each projection (5120 in the 16x64 layer),
  which the old `int_op` rate (14.2, fitted to the head-split guards) had been
  standing in for.

No fit case stored a bfloat16 rounding, so two layers joined the fit set
(`layer, bare 16x32` and `layer, bare 32x64`, other sizes than the held-out
layers) to identify its rate (17.0). The strided vector store had no data
either (its fitted rate was zero, under-predicting the W-axis kernels), so it
has a prior of 7 cycles, the strided load's ratio to a unit-stride one applied
to the store; it is an estimate, not read from a waveform. Both choices were
made with the held-out softmax over W (-6.6% without them) in view, and its
margin under its limit is small.

## Depthwise convolutions and placement (2026-12-04)

Six held-out cases (`depthwise_pair` in `test/coral_estimate_cases`): a
depthwise convolution at 3x3 14x14x32, 7x7 10x10x32 and 3x3 28x28x48, each
with every tensor in RAM and with its weight and bias staged into DTCM by the
route's `stage` option (`Ssa_stage`; home `Bound_ram`: bound tensors pinned
to RAM, the copies placed by the layout). All twelve RTL runs are bitwise.

| case | in RAM | staged | measured gain | estimated gain |
|---|---:|---:|---:|---:|
| 3x3 14x14x32 | 304,001 | 280,957 | 7.6% | 20.0% |
| 7x7 10x10x32 | 520,423 | 492,583 | 5.3% | 17.9% |
| 3x3 28x28x48 | 1,903,635 | 1,741,299 | 8.5% | 21.2% |

The estimate puts the kernels 8% to 19% low in RAM and 20% to 30% low
staged: it prices a strided vector load 10.1 cycles a register group from RAM
and 6.3 from DTCM, where these kernels show about 2 cycles between them, and
their vector arithmetic (rated 0) hides nothing in the overlap feature. The
cases stay out of the fit: with them in it (with or without a 1.8-cycle prior
on vector arithmetic, the waveforms' figure) the predicted gain does not
fall, and unrelated rates move (`zvt.f32.call` 20 to 60-88,
`class.local` 0 to 12-23, the elementwise fit cases 7 points worse). A
placement decision priced by this estimate overstated DTCM by about three
times for strided-weight kernels.

The waveforms (`coralview commits --profile-by=pc` on the 3x3 14x14x32 pair)
say why. A `vlse32.v` retires every 8.0 cycles a register group from RAM and
6.0 from DTCM, in the depthwise kernel and in "transpose 32x32, in RAM"
alike; the fit had drifted to 10.1 from RAM because the strided class rises
with the others in every case. Both are now priors (as the other memory
classes are), and the refit gives 8.1 and 6.0: the predicted staging gain
falls to 11.8%, 8.6% and 13.2% (measured 7.6%, 5.3%, 8.5%), and two softmax
limits widen by half a point. Other rates that moved more than 5%:
`class.f32_op` 1.98 to 1.32, `class.iteration` 3.35 to 4.00, and the
per-call `zvt.f32.call` 21 to 49. What is left is the arithmetic: each term of
the kernel's vector ordered sum waits on the load before it, so its `vfmul`
and `vfadd` cost about 6 cycles each (86.8 k of the RAM case's 306.6 k
cycles), where the census prices vector arithmetic at nothing and an ordered
sum's accumulate not at all. A class for the accumulate, tried, fits at 0.7
to 1.7 cycles and, with the depthwise cases in the fit, pushes `class.local`
to 61 and `softmax over C 64x64` past its limit: the fit set has almost no
vector reductions to separate a dependent chain from independent
arithmetic, so the cases stay held out.

Window sums (2026-12-05). Ten fitted cases now supply those reductions. Depthwise
3 x 3 and 7 x 7 at 8 x 8 x 32 in RAM, staged and all in DTCM, and the same
windows as average pools with no weight, in DTCM and in RAM. They show a
window's sum running at its accumulate chain's pace. An average pool's
load and add cost about 7.1 cycles a tap from RAM and still 6.3 from
DTCM, where the loads' rates say 6.2 and 3.5. All in DTCM, the 7 x 7
depthwise kernel is 18% faster than all in RAM, where the old rates said
31%. Three changes price it:

- `Vec_sum_step`: a vector ordered sum's trip adds one step per register
  group for the accumulate and one for each lanewise operation of its term
  (a depthwise tap is two: multiply, then add). It is vector compute in the
  overlap, so the RAM loads hide under it and the DTCM ones do not. It fits
  at 2.1, the overlap at 0.47 (from 0.79).
- `Scalar_iteration`: a trip of an innermost loop with no vector work. Inside
  a vector loop the core hides the index arithmetic and branch (113 k ALU
  instructions cost 8.2 k cycles in the depthwise waveform), and with the
  window sums in the fit `class.iteration` falls to 0. A scalar loop's trip
  (staging's copy, a softmax's lane fold) is not hidden, and fits at 5.4.
  Without the split, the copy that staging adds was priced too cheaply.
- A prior of 4 for `class.local` (a stack word in DTCM, like lw/sw): only
  the softmax cases carry it, and unanchored it drifted to 60.

Errors, fresh fit against the old rates: the 7 x 7 kernels are within 6%
(from 17 to 32% low). The 3 x 3 ones are about 10 to 14% low (from 26 to
40%); the rest is their per-pixel window bounds. The pools are within 10%.
The held-out depthwise pairs are now gated, not named gaps. The predicted
staging gain is still high: 10.7%, 8.1% and 12.1% against 7.6%, 5.3% and
8.5% measured, and 6.9% and 4.9% against 3.2% and 1.4% at 8 x 8. So a
staging decision taken from the estimate still needs a margin.

Rates that moved more than 5% from the previous fit:

- `class.iteration` 4.0 to 0, `class.int_op` 0 to 5.1.
- `class.f32_op` 1.3 to 0, `class.vec_other` 13.3 to 10.0.
- `class.int_div` 22 to 9.5, `class.bf16_round` 13.1 to 8.1.
- `zvt.f32.call` 49 to 0.

Softmax alone carries `vec_other` and the scalar lane folds, so it lost
about 5%. Its two limits widen: 64 x 64 to 5, W 16 x 16 to 7.

The same work found the fit reading the calibration golden wrongly: the last
line of each expect block ends in its closing delimiter, which the parser
kept, so the last case of a block lost its recorded placement. "layer, bare
32x64" (the fit set's last case, fifteen buffers in RAM) had been fitted as
all DTCM. With it read correctly the refit moves the attention and packed
bfloat16 rates (`attend.kblocks.ram` 291 to 879, `zvt.bf16.packed.call`
2,663 to 3,142) and little else; fit-set mean error 4.1% to 4.0%, and the
held-out `sdpa bf16 41x61 d32` from -10.0% to -10.4%, its limit widened to
11%.

Refit 2026-12-06, when Machine IR's fast `exp` lost its second clamp and its
second truncation. Its cases measure about 30% fewer cycles. The rates moved
as follows:

- `class.vec_exp` went from 195.6 to 134.0, and `class.f32_exp` from 176.8 to
  144.8.
- `class.vec_other` went from 10.0 to 11.3. Softmax's splats and extracts now
  carry more of its cost.
- Everything else is within 1%.

`softmax over W 16x16` goes from -6.7% to -7.9%, so its limit widens from 7 to
8. The other held-out limits are unchanged.

Window sum terms (2026-12-13). When loops whose bounds prove a trip came to
test at the bottom, the reductions with a loop-carried vector sum (sum over C
and W, the norms' sums) ran faster, and the refit lowered `Vec_sum_step`
from 2.04 to 1.19. The depthwise windows share that class and did not get
faster: in the waveform of "depthwise 3x3 8x8x32, in DTCM" vector memory takes
39.1 k cycles (priced 39.4 k) and vector arithmetic 24.5 k, of which the
census priced 10.9 k, each tap's `vfmul` waiting about 6 cycles on its strided
load. So a sum's term operations are now their own class, `Vec_sum_term`
(one per lanewise operation of the term, a trip and register group), and
`Vec_sum_step` is the accumulate alone. The term fits at 5.46, the
accumulate at 0.67. Fit-set mean error falls from 5.96% to 5.38%; held-out
depthwise errors from -12.9 to -18.0% (3x3) and -5.3, -7.5% (7x7) to -6.8 to
-10.8% and +2.9, +1.8%, and their limits tighten. Sums over C come from +15 to
+18% to +7 to +9%. The average pools in DTCM go from -3% to -13 and -14%: a
pool's term is its load alone, so its add, which also waits on the load, is
now priced at the accumulate's rate. Counting that add as a term instead
drove the term's rate to 0 and the fit-set mean to 6.22%.

Streaming attention's fast `exp` (2026-12-14). The fused attention function
took `exp` with the fast pieces and its constants as `.vf` scalars, and its
calls measure 55 to 63% fewer cycles (64 x 64 d64 373,849 to 161,371). The
committed rates predicted them 120 to 170% high. The refit moves the
attention rates alone, beyond the third decimal of three packed bfloat16
ones: `attend.scores` 57.3 to 17.6, `attend.qblocks.dtcm` 11,183 to 5,042,
`attend.qblocks.ram` 4,680 to 0, `attend.out.ram` 70.1 to 20.7,
`attend.kblocks.ram` 976 to 2,111, and the staging features, zero before,
now carry a little (`attend.stage_q` 3.2 and 5.9 a word). Every attention case
of the fit set is within 4%; the held-out `sdpa bf16 41x61 d32` goes from
-10.3% to -8.5% and the layers from -3.4..-9.5% to -4.8..-10.9%, inside
their limits.

Softmax's exponential row (2026-12-14). Softmax now computes each shifted
`exp` once per element into a vector local, and the vectorizer takes the
loop that fills it, so its calibration cases measure 29 to 70% fewer cycles
(`softmax over C 16x16` 22,482 to 15,982, `softmax over W 16x16` 54,663 to
16,275). The refit moves `class.vec_other` 11.6 to 12.1 and `class.vec_exp` 111.8 to 111.4 and leaves
the attention key/value staging (`attend.stage_kv`, 0.2 and 0.65 a word) and `attend.dwork` (0.03 and 0.08) where they were;
the rest moves by at most 1.1% (`class.int_op` 1.667 to 1.685). Every
attention case stays within 0.1% of its previous prediction. The fit-set softmax cases are within 1.4%; the
held-out `softmax over C 64x64` goes from -5.0% to -2.2% and `softmax over W
16x16` from -8.1% to +0.0%, limits unchanged. The norms over C, outside the
gate, go from +67.7% and +61.4% to +73.5% and +66.6% with `vec_other`.
The vectorizer change before it, which took SDPA's vector locals too, had
already moved `layer decomposed, bare` from 1,175,220 to 816,131 cycles
(-26.8% to -9.8%, outside the gate, no refit).

The fit's arithmetic is explicit about fusion. Its system is ill-conditioned
(`attend.stage_kv` and `attend.dwork` trade against each other at almost equal
residual), and the arm64 backend fuses a bare `a *. b +. c` where x86-64 does
not, so the same data gave `stage_kv` 0 on one and 0.218 on the other. Every
multiply-add in `Coral_fit` is now `Float.fma`, which rounds once on both, and
`the committed rates are the fit` holds on either architecture.
