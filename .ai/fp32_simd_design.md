# Binary32 kernels for SIMD inference; binary64 for general compute

Libraries: f32_math
Status: 2026-11-12 — ownership recorded; the body was not re-audited against the code

Status: implemented on native C and direct Wasm, promoted to the default of the
generated C/Wasm inference executables. The binary64 reference remains the
default everywhere else and an explicit option (`--reference`) for C and Wasm.

## Contract

Working precision is chosen by role.

- **General compute stays binary64**: the OCaml evaluators, the Loop interpreter,
  generated JavaScript, and every C/Wasm kernel the planner does not vectorize.
  This is the strict contract of the older C, Wasm and vector records,
  unchanged, and it stays under their bitwise shadows.
- **A kernel the planner vectorizes in binary32 computes entirely in binary32**,
  scalar tails and non-vector statements included. Matching the reference's bits
  or its reduction order inside such a kernel is not a requirement; matching its
  *own* oracle bit for bit is, and matching the reference within a frozen
  tolerance.

- **Every kernel binary32 (`Fp32_ordered`)**: a fourth policy, opt-in, under which
  no kernel is left in binary64. Each output's operation order is the scalar
  program's, contraction is off, and vectorization happens only where that order
  is kept. Its oracle is `Loop_bundle_oracle.run` (the Loop interpreter at
  binary32 over a bundle), and every engine that runs it — gcc C, the embedded
  CompCert, Rivet AArch64, Wasm, generic Machine IR — is bitwise equal to it. The
  rest of this record's "other kernels stay binary64" does not apply to it.

Precision and schedule are separate axes. A kernel is *ordered* (each output's
operation sequence unchanged) or *relaxed* (reordered sums, fused multiply-add).
Memory safety, exact integer and index arithmetic, shapes, ownership, declared
storage and cast behavior and control dependencies are unaffected: an LSTM
recurrence is not a sum and is never reordered.

## Policy and plan

`Loop_numerics` names three presets and records the permissions each grants.

| Preset | Vectorized kernels | Other kernels | Sums | Contraction |
|---|---|---|---|---|
| `Reference_f64` | f64 | f64 | source order | no |
| `Simd_fp32_ordered` | f32 | f64 | each output's source order | no |
| `Simd_fp32_relaxed` | f32 | f64 | scheduled along their own axis | where the target has it |
| `Fp32_ordered` | f32 | f32 | each output's source order | no |
| `Fp32_relaxed` | f32 | f32 | scheduled along their own axis | where the target has it |

Generated C, Wasm and the Machine IR route accept an fp32 policy
(`Loop_numerics.check` is a typed refusal for the interpreter and JavaScript).
Under `Fp32_ordered` `Loop_plan.resolve` and `Ssa_plan.resolve` make every kernel
binary32 whether or not anything vectorizes, and a kernel admission refuses is a
typed error (`Loop_plan.admitted`), never a binary64 kernel. `Loop_plan.resolve` makes the per-kernel decision:
a kernel is binary32 iff the f32 target vectorizes at least one loop (or
schedules one sum) in it and `Loop_numerics.admit` admits it; otherwise it is
planned and emitted exactly as under `Reference_f64`. The policy and the
per-precision kernel and invocation counts (with refusals by reason) are part of
the artifact: `Loop_bundle_c` and `Loop_bundle_wasm` record them, a host prints
them, and the Wasm manifest names the policy and the working precisions.

Admission: every float read of a payload with a decode (`f32`, `f16`, `bf16`,
`bool`, and `f64`, `i32`, `i64` rounded once), an int64 or an index converted to a
float once. Nothing in the CI models is refused.

## The binary32 oracle

`Loop_interp.run ~precision:F32` evaluates every float operation in binary64 and
rounds once to binary32 (`+ - * /` and `sqrt` of binary32 operands are then
correctly rounded: binary64 has more than `2p+2` bits). Constants are pre-rounded;
conversions from int64 go through `Loop_numerics.round32_of_i64` (a sticky bit
keeps a single rounding); `exp`, `log`, `sin`, `cos` and `erf` are the project's
own sequences of binary32 operations (`lib/f32_math`, specified once over an
abstract arithmetic so the oracle and every engine instantiate the same
operations): Cephes single-precision polynomials with staged range reduction
by comparisons against powers of two, `trunc` by add and subtract of 2^23, and
no bit reinterpretation, libm call or non-finite constant anywhere. `exp` is
within 1 ulp of the correctly rounded libm result over every finite binary32
input; `log` and `cos` (to 8192) and `sin` (to 100) within 1 ulp on the sampled
ranges, `sin` within 8 ulp to 8192 and degrading beyond. The bounds are frozen
in `test/f32_math`. This meaning applies to every binary32 kernel, the
`Simd_fp32_*` ones included: the earlier `(float)exp((double)x)` is gone. A
binary32 kernel therefore calls no libm function, and a Wasm module built from
one imports nothing. A fused multiply-add is `Loop_numerics.fma32` (exact product,
TwoSum, round to odd), checked bit for bit against the host's `fmaf` over a
large generated sample that includes constructed double-rounding cases and shown
able to fail (the `round32 (Float.fma ..)` shortcut differs on the same sample).

`exp` has a second, faster form with the same bits (`F32_math.Make_fast`, an
instance's `FAST` pieces): `pow2_int` for an integer `|n| <= 126` and
`trunc_small` for `|x| < 2^23` (a zero result may be `-0`) replace the 2^n
ladder (about 40 operations and a division per factor) and the add/subtract
truncation. The call sites prove the contracts. For every non-NaN `x`,
`|t +- 0.5| < 151`. The fast form splits `k` differently: `k1` is `k / 2`
rounded to an integer by adding and subtracting `1.5 * 2^23` (no second
truncation), `k2 = k - k1`, both in [-75, 64]; `y * 2^k1` is exact under
either split (`y` in [0.7, 1.42]), so the last product rounds the same
`y * 2^k`. A NaN `x` takes no second clamp: whatever a piece returns for a NaN
`t` (outside its contract a piece may return anything but must not fail), the
NaN reaches the result through `xc`, `r` and `y`. Both were the clamp and the
second `trunc_small` the fast form had at first; on the Coral RTL at LMUL 4
they were 11.5% of tanh GELU's kernel (18,493 to 16,363 cycles, 2x160 / 1x67 /
1x33 summed). Rounding `t` itself to nearest the same way is not the same
function: at a `t` an integer and a half it takes the even neighbour where the
reference goes away from zero, and the exhaustive run differs on ten inputs.
A `-0` from `trunc_small` arises only for an argument in (-1, 0), where `xc`
is nonzero and the powers are 1, so the bits are unchanged. `log`, `sin` and
`cos` keep the reference truncation: their arguments have no bounding clamp.
The reference construction of `pow2_int` is
`F32_math.pow2_int32`: `n + 1.5 * 2^23 + 127` holds `n + 127` in its low nine
bits, and a shift left by 23 puts them in the exponent field (no integer add,
so no target needs a vector add of i32 lanes). `test/f32_math` checks it over
all 253 integers of its contract, and `Value_fast` against `Value` bit for bit
on 5.3 million inputs: a 1021-stride of the line, every pattern near each
point where `k` steps, the clamps, the `-0` region and NaN payloads. A bias of
128 instead of 127 fails both. `make f32.exhaustive` (manual, about a minute)
prints both forms as C (`truncf` and the bit construction as the pieces),
compiles them natively and compares `exp` and `erf` over all 2^32 inputs, NaNs
by their bits: no difference; the bias-128 build differs on 3,258,020,377
inputs, and the target runs it as a must-fail step. Splitting `k` with
`2^23` in place of `1.5 * 2^23` (not an integer below zero) differs on
58,663,846. `tanh`, GELU and softmax
reach the fast form only through `exp`. Machine IR lowers only the fast form
(see the Machine IR design record); C, Wasm and JavaScript keep the
reference.

For a vector kernel the oracle is the plan's vector program expanded lane by lane
and run by the interpreter (`Loop_plan.oracle`): independent of both backends.
`Loop_interp.run ~fused:false` is the unfused reading a relaxed madd also admits.

## Vector layer in binary32

`Loop_target.f32` plans sixteen logical lanes (four 128-bit registers); C uses
GCC/Clang `v16sf`, Wasm four `f32x4` registers. Sixteen was measured: eight lanes
leave the latency of each cell's own sequential sum exposed (native: 1.5x over
scalar binary64 on a dense matvec against 2.9x at sixteen), thirty-two gives
nothing more (mobilenetv2_050, native C warm: 8 lanes 42 ms, 16 lanes 28 ms,
32 lanes 30 ms; Wasm: 8 and 16 equal, 32 slower). Nested vector loops (an inner
reduction per lane) are allowed at binary32 on NEON and not at binary64, where
they lose.

Small helpers are forced inline (`always_inline`): without it the compiler left
the fused-multiply-add helper as a call passing 64-byte vectors through memory
across 49 sites, which cost 40% on a real model.

## Sums

`Loop_stmt.Reduce_sum` keeps a float sum as one operation (seed, bounds,
accumulator, body, term); `Loop_sum.expand` is exactly the loop the lowering has
always produced, and every consumer reads the expansion. The optimizer runs on
expanded programs; the planner then *recovers* sums from the optimized shape
(`Loop_sum.recover`: a loop opening with a `Reduction` mark and ending with
`acc <- acc + e`, seeded just before it), because guards and index collapsing
must run first for bodies to be admissible. Recovery is checked for every plan of
every suite: the structured lowering expands to the plain one, and a recovered
program expands back to its source exactly.

Under `Simd_fp32_relaxed`, a recovered sum no enclosing loop's lanes took is
scheduled along its own axis (`Loop_vector.Reduction`) when its body is empty, its
bounds constant, its term has a contiguous load and it holds at least four
vectors: `parts` accumulator vectors, rounds of `parts` vectors, leftover
vectors, a fixed adjacent-pair tree over accumulators then lanes, a sequential
tail, and the seed (the definition is in the type's documentation, and
`Loop_vector_expand` spells it out as scalar statements). Verification: bitwise
against the oracle on specials and on moderate values, exact on small integers
against the plain sequential sum (so no term is lost or repeated whatever the
tree), and mutations (a dropped tail, a duplicated leftover vector, a different
lane tree, a dropped Wasm tail) each turn a suite red.

## Contraction

`Loop_expr.Fma` is a guaranteed fused operation; `Loop_contract` rewrites
`a + x * y` on the vector program after sums are scheduled, only where the target
has it (`Loop_target.fma`: native NEON yes, standard Wasm SIMD no). C emits
straight-line `fmaf` per lane, which the compiler turns into `fmla` with the
vector in registers (a rolled loop or a union of NEON quarters round-tripped
through the stack and measured slower). Fusing a scheduled sum's accumulate is a
separate permission (`fuse_reductions`) that measured slower and is off; the
SSA planner's same schedule is on for the Zve32f targets, where it measured
faster (see the SSA design record). Those targets also add the lanes in order (one
`vfredosum`) instead of the lane tree, a further SSA-only schedule choice.


Relaxed SIMD (`f32x4.relaxed_madd`, feature `relaxed-simd`, off by default in
node 20) is a separate target, `Loop_target.wasm128_relaxed`, planned only when
`Wasm_node.supports Relaxed_simd` validates the real probe module (a host that
cannot plans standard SIMD). Its results are the fused or the unfused answer, so
its check is cell-wise membership in the two oracles, not equality.

## Measured results

Native C (aarch64 NEON, gcc 14.2 `-O2 -ffp-contract=off`, one thread), warm
latency, binary64 vector baseline against the default policy, every output within
tolerance of the binary64 reference and the release ranking intact:

| model | f64 ms | fp32 ms | speedup | binary32 kernels |
|---|---:|---:|---:|---:|
| test_convnext2 | 24.3 | 12.4 | 2.0x | 56/69 |
| mobilenetv3_small_050 | 13.9 | 7.4 | 1.9x | 108/147 |
| mobilenetv2_050 | 58.8 | 28.2 | 2.1x | 85/123 |
| regnetx_002 | 115.0 | 57.9 | 2.0x | 47/77 |
| efficientnet_b0 | 239.1 | 111.2 | 2.1x | 144/204 |
| edgenext_xx_small | 91.2 | 50.5 | 1.8x | 133/185 |
| csatv2 | 116.0 | 53.6 | 2.2x | 140/206 |
| fastvit_sa12 | 937 | 368 | 2.5x | 97/132 |
| mvitv2_tiny | 2543 | 1053 | 2.4x | 160/299 |

Direct Wasm under node 20 (warm run): mobilenetv2_050 55.5 ms strict f64 SIMD to
38.0 ms; fastvit_sa12 706 ms to 532 ms. Relaxed `madd` matches standard SIMD
there (V8 fuses; no latency change).

Dense microkernels (`make fp32.bench`, native, against scalar binary64): matvec
and 1x1-convolution shapes 2.0-2.9x ordered, the same relaxed; a 4096-term dot
6.3x relaxed (error against binary64 6e-5, the sequential binary32 sum 6.7e-4).
Pointwise loops are a loss for vector code in both precisions on this host.

The same programs on direct Wasm (node 20, aarch64, `make fp32.bench.wasm`, against
scalar binary64): 1x1-convolution, matvec and matmul shapes 7.0-8.4x with
binary32 SIMD against 2.4-3.1x for strict binary64 SIMD; a 4096-term dot 6.4x
relaxed (binary64 SIMD cannot vectorize it, 1.0x); pointwise 4.6x; weights in
`[N, K]` layout 2.7x. Relaxed madd is within 5% of standard SIMD. The whole-model
gains are smaller than these kernels' (1.3-1.45x) because most of a model's time is
not in vectorized dense loops.

Numerical acceptance, frozen from the table above and the sweeps: every graph
output satisfies `|actual - reference| <= 1e-4 + 1e-4 |reference|`, nonfinite
cells match by kind, ranking is the release's; observed worst normalized error
(max abs over the output's scale) is 1.9e-6 and worst absolute error 2.8e-5.
The reference path is the binary64 per-node evaluator.

## Register blocking over rows

`Loop_block` unroll-and-jams a scalar loop with constant bounds that directly
holds a vector loop whose body carries an accumulator (a dense kernel: rows
around output channels around a sum). `Loop_target.row_block` rows run in one
vector iteration; an inner loop all rows have becomes one loop whose body holds
each row's statements in turn, so the rows' multiply-add chains overlap and a
load they share is issued once. Rows left over run unblocked. Each output cell
keeps its own operation order, so the pass is legal under every policy and the
blocked kernel is bitwise the unblocked one (tested: C and Wasm equal the plan's
oracle, and the blocked oracle equals the unblocked plan's).

Independence of the rows is proved, not assumed: the blocked vector loop goes
through `Loop_vector_check`, whose store rules now accept two accesses to one
buffer when they have the same stride and offsets differing by a constant `d`
with `d` not a multiple of the stride within the iteration count (their cells
never meet; an offset mentioning an inner loop's variable is not proved). Rows
whose stores overlap fail it and the loop stays as it was (a test turns red when
that proof is weakened).

Measured, aarch64 NEON, default relaxed policy: a 196x96x96 pointwise convolution
2.9 -> 0.96 ms, a 16-row matmul 3.1x, a convolution in `[N,K]` weight layout
1.3-1.4x; whole models (two rows, native C) 28.2 -> 25.4 ms (mobilenetv2_050),
7.3 -> 6.8 (mobilenetv3_small_050), 55 -> 48 (regnetx_002); two and four rows are
equal on models. `neon128` blocks two rows. `wasm128` plans none: dense kernels
gain about 20% under V8 (`make fp32.bench.wasm`, `--row-block=N` on the model
runners) but whole models did not move, so the default stays off.

Two measured limits. First, GCC's SLP vectorizer, given sixteen scalar `fmaf`
per `v16sf`, stops vectorizing once several accumulators are live (four rows of a
96x96 shape fell to scalar code, 3x slower); a NEON `vfmaq_f32` per quarter
through a union fixed a micro kernel but made whole models 1.4x slower, so
`vs_fma` is unchanged. Second, the headroom this leaves is in the C vector type
itself: a hand-written matmul on native `float32x4_t` quarters runs 17 GMAC/s
unblocked and about 50 blocked, against 5 and 8 for generic 64-byte vectors, so
representing the sixteen lanes as four native vectors in the emitted C is the
next lever (not done: it touches every vector helper and operator).

## Decisions taken on measurement

- Sixteen lanes; unfused sum accumulates; contraction on.
- **No weight packing.** A convolution's own weight layout (`[N, K]`, contiguous
  along the sum) makes an output-axis vector gather; under the ordered policy that
  costs a 1x1-convolution shape 1.32x against 2.11x for the layout the vector
  likes, but under the relaxed policy the planner already schedules the sum along
  K and the gap is 6% (1.98x against 2.10x). Not worth setup time and storage.
- Partial scalar accumulators were not built: they would change an unvectorized
  kernel's arithmetic, which the policy keeps binary64.
- Constant folding runs before precision is resolved and evaluates in binary64;
  the folded constant rounds once at emission.
- Local arrays of a binary32 C kernel are floats, two to a scratch double.

## Commands

| Command | What |
|---|---|
| `make runtest` | the unit suites: oracle, C corpus, op sweep, structured sums |
| `make wasm.runtest` | the Wasm op table (173 ops against JS references, plus relaxed SIMD), the Wasm binary32 corpus under node |
| `make jsoo.inline-runtest` | the same expect suites under node (the numerics, oracle and sums are js_of_ocaml-reachable) |
| `make fp32.bench`, `make fp32.bench.wasm` | binary64 against binary32 dense kernels on native C and on direct Wasm under node, raw samples as JSON (`_build/fp32-bench-*.jsonl`, kept as CI artifacts), results verified at their own precision (the relaxed madd as the fused or unfused answer), `--selftest` proves the check can fail; the exit status never depends on timing |
| `make c.pt2.perf`, `make wasm.pt2.perf` | the default policy on every CI model within the frozen tolerance, coverage printed |
| `make c.pt2.runtest`, `make wasm.pt2.runtest` | the strict bitwise gates, on `--reference` |

`loop_c_pt2` and `loop_wasm_pt2` default to the performance path; `--reference`
selects the binary64 scalar reference, `--numerics=NAME` any policy,
`--shadow-numeric` the tolerance check, `--row-block=N` the rows per blocked iteration, and `--shadow` (bitwise) is refused for a
binary32 policy.

## Binary32 end to end (`Fp32_ordered`)

What the policy removes from the instruction stream is measured, not assumed:
three censuses count binary64 instructions by role (arithmetic, conversion,
move, helper call) for a verified generic Machine IR program
(`Machine_ir.Mir_f64_census`), assembly text (`Asm_census`, AArch64 and x86-64;
an unknown floating-point mnemonic is an error) and a Wasm module before
encoding (`Wasm_census`, with its imports). Under the policy:

- a generic Machine IR program from the Loop-made or SSA-made kernels of chain,
  softmax and layer_norm holds no binary64 instruction;
- both Wasm emitters' modules hold none and import nothing;
- CompCert's assembly for the same bundles has no binary64 arithmetic or
  conversion; its remaining `fcsel d` select moves are CompCert's own choice of
  register class, a width effect.

Three mechanisms make that so. A binary32 cell is read and written as binary32
(`Decode.F32_exact`, `Encode.F32_exact`), not widened and narrowed around the
access, by a scalar and a vectorized kernel alike. With a vector target the
SSA planner vectorizes the exact form (`Ssa_plan.fp32_vector`) and admits only
binary32 vectors: a loop whose vector form would hold any other element (a
`bf16`, `f16`, `bool`, `i32`, `i64` or `f64` decode, a binary64 iota) stays
scalar with `Element_not_admitted`, never vectorized with conversions. The
backends load and store binary32 vectors directly (`v128.load`/`store` and
`load32_splat` in SSA Wasm; `vload`/`vstore` of `F32` in Machine IR). The SSA
planner's `Simd_fp32_*` kernels use the exact form too (every element
admitted, since a kernel those policies leave binary64 is planned binary64
anyway): their values are those of the widening form bit for bit, with fewer
instructions; the widening vector forms remain for binary64 vectors over
binary32 storage. A scratch
cell is read at the type it was written at (`Ssa_op.Cell`): a binary32 value
occupies the low four bytes of its eight-byte slot, and zeroing a slot is an
integer store. And the C dialects spell their NaN, infinity and sign tests with
`f`-suffixed literals for binary32 (`Loop_c_dialect.nan_f32`, `signbit_f32`),
because CompCert, unlike gcc with `FLT_EVAL_METHOD`, does not widen a `float`
operand to meet a `double` literal and would otherwise compute in binary64.

What stays binary64 under the policy: decode of `f64` and `i64` storage (one
rounding through binary64, the oracle's definition), and CompCert's
register-class choices. `f16`, `bf16`, `bool` and `i32` cells are read straight
to binary32 in the SSA backends (`Decode.F16_to_f32`, `Bf16_to_f32`,
`Bool_to_f32`, `I32_to_f32`: exact, or for `i32` one rounding), scalar or
vectorized. A binary32 dequantizing read vectorizes too (per tensor, or per
channel with one channel per vector), in Wasm, C and Machine IR through integer
lanes (on AArch64 `SXTL`/`SCVTF`, on x86-64 SSE2 unpacks, `PSRAD` and
`CVTDQ2PS`) when the cells are contiguous and fill whole registers, and
elsewhere lane by lane. Contiguous `f16`/`bf16` reads are integer lanes in
every vector backend (Wasm, Machine IR on AArch64 and x86-64), never
`FCVTL`/F16C: a native half conversion quiets a signalling NaN, which the
binary16 decode keeps. With vectors on, the generic Machine IR
and the Rivet AArch64 assembly (`machine_model_census --ssa=fp32 --f64`,
`machine_rivet_a64_census --planned=fp32 --asm`) count zero in every role on
every CI model. The comparison tool exposes the policy as the
`fp32` word (`loop-c,fp32`), and two fp32 engines are compared exactly by
default.

## An approximate activation (`act=approx`)

A second axis beside the policy, `Activation_policy.t` (`Approximate |
Coarse | Reference`, re-exported as `Loop_numerics.Activation` and restated as
`Ssa_numerics.Activation`), selects tanh GELU's inner tanh. `Reference`, the
default, is the expression every engine computed before the axis existed, so no
bit, identity or golden changes. `Approximate` replaces only that tanh with
`F32_math.tanh_approx`: clamp to `[-c, c]` (`c = 0x1.4e317p+2`, about 5.22),
then `y * p(y^2) / q(y^2)`, both quadratic in `y^2` with binary32 coefficients
(fitted by Lawson-weighted least squares on relative error, the range chosen
by the binary32 sequence's error). About 15 operations and one division where
the reference takes the fast `exp`, a reciprocal and its own division. The
cubic pair it replaced (1.6e-6, 19 operations) was more accurate than tanh
GELU needs: tanh GELU is itself up to 4.7e-4 from exact GELU, and a tanh error
`d` moves GELU by `0.5 |x| d`, under 2e-4 at this fit's 7.4e-5. Standalone `Tanh`, exact GELU and every other
op keep their formulas: their Loop programs are identical under both
activations (`test/machine_model`).

The clamp is minimumNumber then maximumNumber against the bounds
(`y < c ? y : c`, then `-c < u ? u : -c`), the orientation in which a NaN takes
the bound, so `tanh_approx` of a NaN is 1. That is RISC-V's `vfmin.vf` and
`vfmax.vf` exactly, and RV32 selection takes a select of that shape against a
binary32 constant that is not a NaN as one of them, where the other
orientation (which keeps a NaN, as a model's clamp must) is a compare and a
merge; the `Nan_clamp` mutation, which takes both, is caught on the NaN lane.
Tanh GELU's bits are unchanged: its NaN comes from the outer `x`. On the RTL
core the approximate GELU rows went 5,947 to 5,677 cycles over the three
shapes.

The axis is admitted only where every kernel is binary32: `Fp32_ordered` and
`Fp32_contracted` (`Loop_numerics.check_activation`, typed
`Unsupported_activation`). A mixed policy would round the approximation's
operations at binary64 in its scalar kernels and binary32 in its vector ones,
two functions under one name. The bundle carries the activation
(`Loop_bundle.t.activation`, chosen at `Loop_bundle.build`); `Loop_bundle_c`,
`Loop_bundle_wasm` and `Mir_model.prepare` refuse a bundle whose activation its
policy does not admit, and the run identity gains `act=approx` (absent for the
reference, so existing identities are unchanged), as does the Wasm manifest's
policy line. In a lowering key it is the `approx` segment of a Loop or SSA spec
(`c:loop/fp32_ordered/approx`). The CLI is `--activation=approx` on
`loop_c_pt2`, `loop_wasm_pt2`, `machine_rivet_coral_model` and
`native_graph lower`.

There is no expression primitive. GELU's `Compute` picks the tanh when the
expression is built, and the approximation is written over `F32_math.OPS` with
ordinary constants, arithmetic and `select`, so every engine (the Loop
interpreter, C, Wasm, JavaScript, SSA, Machine IR) computes the same binary32
sequence with no emitter change, and the reference expression is untouched by
construction. The cost: with no binding in the expression language, the
clamped argument's subtree is repeated at each use (about forty copies), each
over its own loads. A C compiler's CSE folds them. The SSA plan once shared
only scalar loads, so the copies reached Machine IR intact (78,013 RTL cycles
at 2x160 against the reference's 11,901), and `Mir_model` shared an
approximate bundle's loads before planning. The plan now shares repeated
vector loads after vectorizing (`Ssa_opt_share`), and the pure CSE then folds
the copies on every SSA route (Machine IR, C, Wasm, JavaScript), so that
pre-pass was removed: it left the selected RV32 code of every approximate
fixture unchanged, scalar and Zve32f. The Loop Wasm and JavaScript emitters
still repeat the subtree.

Bounds, exhaustive over all 2^32 inputs (`make f32.exhaustive`, which prints
the approximation as C and checks every input, about 40 s): within 7.409e-5
(2^-13.72) absolute, 7.425e-5 relative; odd bitwise; never above 1 in
magnitude, exactly +-1 from the clamp on; NaN to NaN. It is not monotone:
6,091,858 adjacent decreases, the largest 4.172e-7 (7 ulps below 1, near
2.74). The reference path is monotone and within 1.786e-7 absolute (its
relative error is large only near zero, 1.667 at 0x1.800002p-25, where `2 *
sigmoid(2y) - 1` cancels). Frozen as 7.5e-5 and 4.2e-7; `test/f32_math`
samples them on every run (a stride of the line, the clamp, the worst
decrease) and its special values (`-0`, the smallest subnormal, the clamp's
predecessor, infinities, NaN). Plain `tanh` without the clamp fails both.

Checked bitwise against a policy oracle written by hand from
`F32_math.Value.tanh_approx` and GELU's operation order (so a bundle that kept
the reference tanh, or an engine that reordered the sequence, differs): generic
Machine IR, AArch64 and x86-64 processes, RV32 under qemu (scalar and Zve32f),
MPACT and the Coral RTL core, ordered and contracted. The same check against
the reference meaning differs, in the suite. On the fixtures' inputs (-12 to 12)
tanh GELU times a second input (|up| <= 12) moves by at most 2.29e-5 from the
binary32 reference activation.

No model this repo has data for exercises the policy: every GELU in the
released transformers cohort and the timm models is the exact (erf) form, and
the only tanh GELUs in the producer's graphs are SmolVLM's vision tower, whose
reference artifacts are not released and whose tiny ones keep their weights
out of the checkout. Under the policy those models lower to the same Loop
programs as under the reference (`test/machine_model/approx_test.ml`), so a
per-model acceptance run would measure nothing; it waits for a released
artifact with a tanh GELU.

## A coarse activation (`act=coarse`)

`Coarse`, the axis's third value, is the looser contract of Coral's released
Gemma GELU kernel, computed bitwise rather than approximated again:
`F32_math.tanh_coarse` clamps as `tanh_approx` does but at `+-3`, then takes
the `[3/2]` Padé form `y (27 + y^2) / (27 + 9 y^2)` in the kernel's own
operation order (eight operations and one division against `tanh_approx`'s
twelve). The form is exactly 1 at the clamp (`f y - 1 = (y - 3)^3 / (27 +
9 y^2)`). Around it, GELU takes the kernel's own form too: `h + h * tanh z`
with `h = x / 2` and `z = x (CA + CB x^2)` in its binary32 constants (two
operations fewer than the reference form's inner cubic and outer `0.5 x (1 +
t)`). The kernel fuses both adds; of the binary32 policies only `Fp32_relaxed`
does (`Fp32_contracted` contracts dots only), so elsewhere they stay two
roundings each. On the RTL core, fused bf16 GELU times up at LMUL 8 is 3,657
cycles over the three shapes against Coral's 3,316 (f32 3,423 against
3,192). Everything else is `Approximate`'s: the same admission
(`Fp32_ordered`, `Fp32_contracted`), the identity's `act=coarse`, the key's
`coarse` segment, `--activation=coarse`.

It is a different function, chosen to compute what that kernel computes, not a
faster equivalent. Exhaustively: within 0.02352 of `tanh` (near 1.566, frozen
as 0.0236), odd bitwise, exactly `+-1` from the clamp on, 1 for a NaN, and up
to one unit above 1 (`1 + 2^-23`: the quotient rounds up just below the
clamp, 20,440 inputs) where `tanh_approx` never exceeds 1; not monotone, the
largest decrease 2.384e-7 (frozen as 2.4e-7). On the fixtures the GELU-times-up
output moves by up to 0.243 from the reference activation, against 1.32e-3
under `Approximate`. Checked bitwise against its own hand-written oracle on
the generic routes, ordered and contracted (the oracle writes the kernel's
form out, so the inner tanh alone in the reference form differs), and
different from `Approximate`'s (`test/machine_model/approx_test.ml`).

On the Coral RTL core (Zve32f, LMUL 4, `rtl_test.ml`) tanh GELU's kernel goes
from 11,901 / 3,098 / 1,517 cycles (2x160 / 1x67 / 1x33) to 7,366 / 1,870 /
992: 16,516 to 10,228 summed, 1.6x. Profiled by instruction (`coralview
disasm` and the commits' charged cycles), the 2x160 kernel spent 36% of its
7,314 cycles reloading and storing back the coefficients' splats, held as
vector groups, and 8% on its two clamp selects at five instructions each.
Two RV32 selection rules, general to every kernel (see the Machine IR design
record), removed both: a splatted constant is the scalar operand of the `.vf`
forms, and a compare read only by one select compares straight into v0. With
them the kernel is 13,452 under the reference activation and 6,759 under the
approximate one (4,789 / 1,301 / 669), within the 7,000 it was meant to
reach; the 2x160 trip is its arithmetic, one load and one store. The
quadratic pair (four fewer operations) took it to 5,966 (4,208 / 1,159 /
599), against 12,126 under the reference activation measured alongside.
Fusing the approximation's multiply-adds does not pay on RVV: `vfmacc` takes
its addend in a vector, so each constant term costs a splat and a copy, and
the extra live groups spill (7,613 against 6,535 cycles for GELU and its
`mul`, LMUL 4, measured with the relaxed policy admitting the activation).

## Binary32, relaxed (`Fp32_relaxed`)

`Fp32_relaxed` grants `Simd_fp32_relaxed`'s permissions with `Fp32_ordered`'s
precision: every kernel binary32 (a kernel admission refuses is a typed
error, never a binary64 kernel), a multiply feeding an add contracted where
the target guarantees a fused operation (`Ssa_opt_contract`, scalar and
vector), sums reassociated into the relaxed schedule (`Ssa_vector_sum`, with
its fused lane accumulation and ordered lane combine), recognized matrix
products fused as under `Fp32_contracted`, the approximate and coarse
activations admitted, and a NaN's sign and payload unspecified
(`Ssa_numerics.canonical_nan_permitted`): an operation that would carry a
NaN's bits may give the executor's canonical NaN instead. Arithmetic on a
NaN gives the executor's own NaN under every policy, and the route checks
compare NaNs as one value, so what this grants is a widening (RVV's
`vfwcvtbf16`, which canonicalizes) where the other policies need the integer
sequence that keeps the bits. On the RTL core (m8, the three shapes summed) it took
bfloat16 RMS norm 1,960 to 1,866 cycles (Coral 1,627) and residual add 701 to
674 (Coral 701); GELU is unchanged. It exists because `Simd_fp32_relaxed` plans every
kernel that does not vectorize in binary64, which is soft-float on an FPU
without D (Coral), and refuses the activations for that reason; and because
Coral's released GELU fuses both of its adds, which no other policy does in
binary32. `Ssa_plan.fp32_vector ~relaxed` and the `Simd_fp32_*` plan share
the one step (`scheduled_sums`). Only the Machine IR route runs it
(`check ~backend`); the Loop planner plans it as `Fp32_ordered`, as it does
`Fp32_contracted`.

Its oracle is its own plan (the plan oracle on the generic route, given the
bundle's activation), not the binary32 oracle, and the contracted coarse
GELU is also checked bitwise against a hand-written oracle that places every
fused operation by the contraction rule (any add with a product operand, the
right operand first): generic, AArch64 and RV32 routes, on the quarter-step
inputs and on dense inputs over `[-3, 3]`, where the squares are inexact. On
the quarter steps, unfusing one inner add changes no output; on the dense
inputs it does (8 and 12 outputs). On the scalar target, which guarantees no
fused operation, nothing is contracted.

On the RTL core at LMUL 8 (fused GELU times up, coarse, cycles over 2x160,
1x67 and 1x33): binary32 3,318 under `Fp32_ordered`, 3,207 under
`Fp32_relaxed`, against Coral's 3,192; bfloat16 3,512 and 3,378 against
3,316. The gain needs the RV32 fused multiply-add to take a constant as its
scalar (see the Machine IR record): with every constant held as a group it
was slower than `Fp32_ordered`.

## Limits

GPU execution, threading, dynamic shapes and general scan parallelization are
out of scope. The browser host keeps its own defaults until its checks are run
with the new policy. Wasm gains are smaller than native (V8 does not fuse across
the engine's tiers the way the C compiler does). Models with many small or
layout-bound loops (mvitv2_tiny: 160 of 299 kernels vectorize) gain less.
