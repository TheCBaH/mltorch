# Coral kernel optimization study

Trying LMUL 4 first cuts guest cycles by about 44% on four of six
softmax fixtures. The remaining two already use LMUL 4. The exp reuse
experiment compares both graphs at LMUL 4. Softmax's shared definition now
computes each exponential once, which cuts its single call by 3.6× to 3.9×
under the `coverage` order. INT8 and window results are microbenchmarks awaiting
model consumers.

[Trial measurements](trials.csv) give cycles and speedup (baseline divided
by trial). These are experiments on mltorch `f95b93ae`, CoralNPU v0.0.12
RTL, aarch64 host. Production dispatch is unchanged. The [package comparison](README.md)
covers all nine reference programs. The other operations below use mltorch
baselines. They have no corresponding program in the package kernel manifest.

- **RVV windows** measure call through return on `rvv-core-mini-highmem-axi`.
  The three-shape sums use 2×160, 1×67 and 1×33. Matrix dimensions are M×K×N.
- **VME invocations** use guest cycle counters on `vme-core-mini-axi`.
  This core has both RVV and matrix instructions. The exp, norm, softmax and
  window trials use its vector unit. Counts include each invocation's
  guest overhead. Host dispatch, transfers between simulator processes
  and compilation are excluded.
- Compare within a row. Register grouping (LMUL) changes the number of
  lanes and the available temporaries. A different arithmetic policy can
  also change the result. Instruction charges below are gaps between
  retirements and include stalls from earlier instructions.

## Automatic width selection

[The order probe](auto.ml) compares `Registers.auto` with LMUL 4 first
and a third order, `coverage`, which is the library rule
`Registers.ordered_fp32` the model driver now uses. It tries LMUL 4 first only when the
LMUL 8 plan vectorizes nothing, reports a loop too short for its FP32
width but long enough for LMUL 4, and LMUL 4 vectorizes at least one
loop. The bounds come from `Ssa_target.f32` on each target, which
currently gives 16 ≤ trips < 32. The probe uses ordered FP32.
The [trial rows](trials.csv) record the selected group and cycles. Across
19 fixtures all three orders matched the oracle bitwise. The rule improved
nine cases against `auto`, with ten unchanged. Host planning time is
excluded. The rows were measured with the probe's own copy of the rule,
before it moved into the library.

On a whole model the rule matters more than on any probe here.
mobilenetv3_small_050 on `rvv-core-mini-highmem-axi` (contractions and
prepacking on) runs in 47,731,295 guest cycles under the rule and
210,924,805 with groups of eight first (`--registers=widest`), 4.42×; both
match the oracle bitwise. Nine of 159 invocations move to groups of four;
invocation 1 (n387) alone goes from 163,221,302 to 14,114,548, invocation 3
from 14,973,918 to 1,387,100 and invocation 6 from 561,430 to 63,635. The
eight-first run needed a deadline above an hour for invocation 1.

| Shape | Kernel | Current | LMUL 4 first | Coverage |
|---|---|---:|---:|---:|
| 16×16 | Softmax C | 91,672 | 51,672 | 51,672 |
| 16×16 | Softmax W | 91,672 | 51,880 | 51,880 |
| 16×64 | Softmax W | 366,465 | 207,236 | 207,236 |
| 16×67 | Softmax W | 383,634 | 216,944 | 216,944 |
| 1×16 | Sigmoid | 2,901 | 423 | 423 |
| 1×16 | SiLU | 2,836 | 427 | 427 |
| 1×4 | Add x+x | 116 | 116 | 116 |
| 1×8 | Add x+x | 160 | 160 | 160 |
| 1×15 | Add x+x | 237 | 237 | 237 |
| 1×16 | Add x+x | 248 | 84 | 84 |
| 1×17 | Add x+x | 259 | 103 | 103 |
| 1×31 | Add x+x | 413 | 105 | 105 |
| 1×32 | Add x+x | 88 | 94 | 88 |
| 1×33 | Add x+x | 107 | 114 | 107 |

At 4, 8 and 15 trips the add loop stays scalar. Both `Single` and
`Grouped` plan with `zve32f128`, which requires a full 16-lane vector
before considering tails. `Grouped8` requires 32. Reordering cannot
recover these shorter loops. At 32 and 33 the wider group wins.

At 16×64, sigmoid and SiLU already end up at LMUL 4 (22,536 and 22,792
cycles). Their 1×16 variants compile at LMUL 8 but the only loop stays
scalar. The add controls show the same effect without an exponential.

```sh
export CORALNPU_DATA="$PWD/data/coralnpu/v0.0.12/coralnpu-emulators-linux-$(uname -m)"
opam exec -- dune build experiments/coral_compare/auto.exe
probe=_build/default/experiments/coral_compare/auto.exe
for order in auto m4-first coverage; do
  for axis in C W; do
    for width in 16 64 67; do
      "$probe" "$axis" "$width" "$order"
    done
  done
  for op in exp sigmoid silu; do "$probe" "$op" 64 "$order"; done
  for op in sigmoid silu; do CORAL_PROBE_ROWS=1 "$probe" "$op" 16 "$order"; done
  for width in 4 8 15 16 17 31 32 33; do CORAL_PROBE_ROWS=1 "$probe" add "$width" "$order"; done
done
```

**Check the cause.** In the 16×16 C kernel, the LMUL 8 candidate has
scalar `fcvt.w.s` at 0x5a8 and 0x770 inside two separate exp loops, then
`fdiv.s` at 0x878. LMUL 4 has scalar exp in the denominator, followed by
`vsetivli zero,16,e32,m4` at 0x6f4, `vfcvt.rtz.x.f.v` at 0x760 and
`vfdiv.vf` at 0x888 in the output. W at 16×64 shows the same split.
The SSA report identifies `too_short` at 16 trips for the LMUL 8 output
loop. The W outer loop at 64 trips also hits `no_vector_form:local.write`.
Use the following after the setup above. The temporary object gives GNU
objdump the RVV architecture attributes for decoding the original text.

```sh
out=$(mktemp -d)
for order in auto coverage; do
  file="$out/$order"
  CORAL_PROBE_PLAN=1 CORAL_PROBE_ELF="$file.elf" "$probe" C 16 "$order"
  riscv32-linux-gnu-objcopy -O binary -j .text "$file.elf" "$file.bin"
  printf '.text\n.incbin "%s"\n' "$file.bin" |
    riscv32-linux-gnu-as -march=rv32gcv -mabi=ilp32f -o "$file.o"
  riscv32-linux-gnu-objdump -D -j .text "$file.o" > "$file.dis"
  grep -E 'vset|fcvt.w.s|vfcvt|fdiv' "$file.dis"
done
```

## Slot stride and host coverage

[The stride test](stride.ml) holds the LMUL 4 Vexpr exp body, alignment,
two 8 KiB buffers and 1,024 inputs fixed. All four runs on
`vme-core-mini-axi` retired 22,949 instructions and matched the full
expected output buffer, including all padding. Inputs ranged from −8 to 8.

| Input stride | Output stride | Cycles | Extra cycles per element |
|---:|---:|---:|---:|
| 4 | 4 | 67,388 | 0 |
| 4 | 8 | 67,644 | 0.250 |
| 8 | 4 | 67,642 | 0.248 |
| 8 | 8 | 67,898 | 0.498 |

The 8-byte variants use `vlse32.v` and/or `vsse32.v`. Each 1,024-element
pass has 64 vector accesses per operand. Striding both costs 510 cycles
across 128 accesses, about 4 cycles per 16-lane instruction in this loop.
The long exp chain may hide some latency. Applying that average to 64
stores and 64 loads projects 510 cycles, 1.8% of the 27,782-cycle C-axis
prototype. The ordered sum has its own access pattern.

The division control computes `x / 17` via Vexpr `vfdiv.vv`, with dense
output. It took 4,348 cycles at input stride 4 and 4,411 at stride 8.
Both retired 613 instructions and passed the full buffer comparison.
The difference was about one cycle per vector load. Combining the
exp store delta (256) and division load delta (63) projects 319 cycles
for those two passes. Verify the actual generated division, ordered sum
and full invocation before drawing conclusions about B2.

[The host census](coverage.ml) checks the reduction extent after PT2
lowering. None of the seven CI models has an ordinary softmax axis longer
than one. The six `PT2_MODELS_CRAM` classifiers have no ordinary softmax.
`csatv2` has 14 instances, all C=1, and four separate SDPA nodes. Keep
`csatv2` for singleton correctness. Use non-singleton graphs for timing.

```sh
# With CORALNPU_DATA set as above and the PT2 archives present
opam exec -- dune build experiments/coral_compare/stride.exe experiments/coral_compare/coverage.exe
_build/default/experiments/coral_compare/stride.exe
_build/default/experiments/coral_compare/coverage.exe data/pt2-functional/*/*.pt2
```

## Host timing baseline

[The host probe](host_rows.ml) runs one invocation of each graph with
ordered FP32 through the Loop and planned SSA emitters. The baseline
uses AArch64, GCC 14.2.0 and Node v20.19.2. Times are microseconds per
warm call. Each cell is the median across five fresh processes, with
2,000 repeats per process. The C runner reports the warm mean, with
extra decimal places in its temporary timing output. The Wasm runner
reports the warm median. Compare changes within a column using the
[samples](host_rows.csv). Compilation, startup and buffer transfers
are outside the timer. All 40 cases matched the FP32 oracle on finite
fixture inputs. The timings after exp reuse are under
[Exp reuse in the shared definition](#exp-reuse-in-the-shared-definition).

| Fixture | C Loop | C SSA | Wasm Loop | Wasm SSA |
|---|---:|---:|---:|---:|
| softmax C 16×16 | 5.774 | 6.334 | 9.709 | 5.917 |
| softmax W 16×16 | 5.784 | 5.741 | 9.958 | 6.042 |
| softmax C 16×64 | 22.515 | 21.838 | 38.376 | 23.167 |
| softmax W 16×64 | 23.276 | 21.980 | 39.459 | 23.958 |
| softmax C 16×67 | 24.376 | 23.568 | 40.250 | 25.626 |
| softmax W 16×67 | 23.573 | 23.480 | 41.250 | 25.625 |
| layer norm H 5×3×32 | 0.630 | 0.627 | 1.542 | 1.250 |
| layer norm W 3×5×32 | 0.644 | 0.623 | 1.542 | 1.250 |
| layer norm H 32×1×32 | 1.351 | 1.297 | 2.292 | 1.917 |
| layer norm W 1×32×32 | 1.350 | 1.238 | 2.291 | 1.917 |

Softmax uses W×C. LayerNorm uses H×W×C. Both target reports show a
`no_vector_form:local.write` refusal on the short-axis LayerNorm cases
and one vectorized loop on each length-32 case. Use the former to
track B1 and the latter as regression controls. Each softmax graph has
one vectorized loop and a loop that carries values. Inspect the reports
again after B2 changes the loop structure.

```sh
opam exec -- dune build experiments/coral_compare/host_rows.exe
out=$(mktemp -d)
_build/default/experiments/coral_compare/host_rows.exe > "$out/host_rows.csv" 2> "$out/plans.log"
echo "$out"
```

## Softmax and exp

In [the graph definition](../../lib/native/ops/reduce.ml), the denominator
and the output both use exp(x − max). Disassembly of the 16×16 C-axis kernel
at LMUL 4 shows a scalar exponential in the denominator loop and a vector
exponential in the output loop. Making the latter wider leaves the former.

[The probe](softmax.ml) builds max, subtract, exp, sum and divide as graph
operations. Fusion combines subtract and exp. The sum and division read
the same intermediate. All six fixtures matched the original ordered FP32
softmax oracle bitwise. Six further stress cases passed with NaNs compared
as equivalent. The C axis is contiguous and W runs across rows.

| Shape | Axis | Original LMUL 4 | Reuse exp LMUL 4 | Speedup |
|---|---|---:|---:|---:|
| 16×16 | C | 51,672 | 7,382 | 7.00× |
| 16×16 | W | 51,880 | 7,287 | 7.12× |
| 16×64 | C | 204,548 | 27,782 | 7.36× |
| 16×64 | W | 207,236 | 27,876 | 7.43× |
| 16×67 | C | 218,759 | 34,001 | 6.43× |
| 16×67 | W | 216,944 | 35,454 | 6.12× |

At 16×64 over C, the four calls cost 3,369 for max, 18,744 for shifted
exp, 1,233 for sum and 4,436 for division. With fusion disabled the five
calls still took only 28,556 cycles. Reuse and vectorizing exp explain
most of the gain. The experimental graph needs a 4 KiB FP32 exponential
tensor at this size. A 64-element C row has 256 bytes of logical
payload. Machine IR uses eight-byte local slots. Budget 512 bytes for
the vector and 16 more for max and denominator. Vectorize the local
accesses before measuring the single-call version. Preserve sum order,
division and NaN behavior. Ordinary softmax and attention's safe softmax
differ on all-negative-infinity rows.

Run from the repository root after the [comparison setup](README.md).

```sh
export CORALNPU_DATA="$PWD/data/coralnpu/v0.0.12/coralnpu-emulators-linux-$(uname -m)"
opam exec -- dune build experiments/coral_compare/softmax.exe
for axis in C W; do
  for width in 16 64 67; do
    for mode in original reuse; do
      _build/default/experiments/coral_compare/softmax.exe "$axis" "$width" "$mode" fixture
    done
    _build/default/experiments/coral_compare/softmax.exe "$axis" "$width" reuse stress
  done
done
```

**Choose LMUL by operation.** Standalone 16×64 exp improved from 29,831
cycles at LMUL 1 to 18,440 at LMUL 4. The original softmax over C improved
only from 215,813 to 204,548. LMUL 8 failed register verification for exp
and the 16×64 C softmax. Even when it compiled, 16×16 C softmax regressed
from 51,672 at LMUL 4 to 91,672 at LMUL 8. Keep a verified narrower
candidate and include spills and short rows in selection.

## Exp reuse in the shared definition

The softmax definition in [the operation](../../lib/native/ops/reduce.ml)
now keeps each key's shifted exponentials in a vector local. The
denominator sums that row in the original order and the output divides
its own cell, so one call computes each exponential once. A row needs one
local slot per element, and when the slot limit refuses that the original
form is built instead. The SSA vectorizer had kept the fill loop scalar
because the row shares its scratch object with the maximum it reads. It
now compares the two accesses' index intervals, so the fill loop gets
vector exp with an overlapping tail.

Cycles are guest counters for one call on `vme-core-mini-axi`, with
ordered FP32 under `Registers.auto` (Auto) and the `coverage` order
(`Registers.ordered_fp32`, which the model driver uses). Every row matched
the oracle bitwise.

| Shape | Axis | Auto before | Coverage before | Auto after | Coverage after | Speedup |
|---|---|---:|---:|---:|---:|---:|
| 16×16 | C | 91,672 | 51,672 | 56,921 | 13,433 | 3.85× |
| 16×16 | W | 91,672 | 51,880 | 56,921 | 13,736 | 3.78× |
| 16×64 | C | 204,548 | 204,548 | 52,352 | 52,352 | 3.91× |
| 16×64 | W | 366,465 | 207,236 | 227,465 | 54,670 | 3.79× |
| 16×67 | C | 218,759 | 218,759 | 59,909 | 59,909 | 3.65× |
| 16×67 | W | 383,634 | 216,944 | 238,121 | 57,499 | 3.77× |

Speedup compares coverage before and after. At LMUL 1 the
generated softmax at 16×16 falls from 54,484 to 16,553 cycles over C and
from 54,663 to 16,848 over W. The four-call probe above is still 1.6× to
1.9× faster. Its max and sum run vectorized across rows, while the single
call keeps both scalar within a row.

Host times are microseconds per warm call. Each is the median of four
interleaved runs of the host probe against the build before the change,
and each run is the median of five processes. The layer norm controls
are unchanged within 1%.

| Fixture | C Loop | C SSA | Wasm Loop | Wasm SSA |
|---|---:|---:|---:|---:|
| softmax C 16×16 | 6.040 → 3.086 | 5.988 → 3.212 | 10.875 → 6.083 | 6.625 → 1.541 |
| softmax W 16×16 | 6.088 → 3.014 | 6.051 → 3.250 | 11.084 → 6.126 | 6.750 → 1.625 |
| softmax C 16×64 | 23.770 → 13.346 | 23.481 → 13.168 | 42.958 → 23.125 | 25.855 → 5.417 |
| softmax W 16×64 | 23.954 → 12.061 | 23.596 → 12.713 | 44.125 → 24.291 | 26.709 → 6.104 |
| softmax C 16×67 | 24.772 → 13.252 | 24.380 → 14.018 | 45.000 → 24.333 | 28.167 → 6.542 |
| softmax W 16×67 | 25.435 → 12.562 | 24.961 → 13.471 | 46.084 → 25.438 | 28.062 → 6.375 |

The C SSA column was first measured with the fill loop vectorized, which
the C emitter does lane by lane (one scalar exp a lane and strided packing):
4% to 9% slower than the same definition's fill loop kept scalar. The C
backend now prices a binary32 sequence lane by lane, so the loop stays
scalar there. In three interleaved runs against that pricing switched off,
C SSA went from 3.06–3.08 to 2.85–2.96 µs at C 16×16, 12.04–12.79 to
11.44–11.60 at C 16×64, 13.03–13.27 to 11.85–12.64 at C 16×67, 3.05–3.09 to
2.77–2.81 at W 16×16, 11.60–12.06 to 10.89–10.99 at W 16×64 and 12.40–12.53
to 11.32–11.59 at W 16×67. The Wasm and Machine IR targets have a real
vector exp and keep the vectorized loop.

## Matrix kernels

**INT8.** The [current RVV loop](../../lib/coralnpu_kernels/rvv_contraction.ml)
revisits K for every 32 columns, sign-extends B to INT32 and uses
`vmacc.vx`. On 1×640×65 the two full tiles cost about ten cycles each per
K step. The last column takes another eight. Four-way unrolling cut retired
instructions from 15,403 to 11,083 but left cycles at 17,925.

The successful prototype took 64 adjacent bytes at e8,m4, made 64 signed
INT16 products with `vwmul.vx`, then switched to e16,m4 and issued two
`vwadd.wv` into separate INT32 accumulators. Each product widens before
accumulation, so two products of −128 × −128 cannot overflow an INT16
partial sum. Keep the existing loop for the remainder. Six one-row cases
also passed a stress pattern using −128 and 127, including odd K and
partial tiles. Outputs and the trailing guard were checked.

| M×K×N | Current | Trial | Coral |
|---|---:|---:|---:|
| 1×4×64 | 140 | 113 | 106 |
| 1×5×65 | 223 | 184 | 207 |
| 1×640×65 | 17,925 | 14,156 | 15,247 |
| 2×4×512 | 1,688 | 1,648 | 1,492 |

If a quantized consumer appears, start with signed, unit-stride,
zero-seeded one-row products and contiguous columns. Keep the multirow
path for weight reuse. At 2×64×128 the new loop saved just four cycles
out of 3,668. Applying only the three measured
one-row replacements to the nine-case total projects 17,348 cycles, down
from 21,183 and below Coral's 19,284. This projection excludes dispatch.
Test mixed signs, seed and stride variants before broadening eligibility.
An experimental vector tail merged into the main loop failed correctness
checks, so its results are excluded. A separate scalar tail also lost time.

**FP32 and BF16.** The current one-row path already shares A across two
tiles. Interleaving the two loads and MACs gave identical 1×640×65 cycles.
Changing only B's layout or placement helped more. Padding rounds B's
physical row stride to 16 bytes while keeping 65 logical outputs.

| B storage, 1×640×65 | FP32 | BF16 | INT8 trial |
|---|---:|---:|---:|
| External, dense | 23,433 | 21,033 | 14,156 |
| External, padded | 22,473 | 19,913 | 13,836 |
| DTCM, dense | 20,233 | 17,195 | 12,662 |
| DTCM, padded | 19,273 | 16,075 | 12,342 |

32- and 64-byte alignment gave no further gain. Compare 16-byte packing
with dense storage at the same placement before selecting a layout. The padded FP32 and BF16 matrices
occupy 174,080 and 92,160 bytes. The measured high-memory core has 1 MiB
of DTCM. Neither matrix fits a 32 KiB DTCM. For a one-time
pack and copy costing P cycles, reuse count R must satisfy R × 4,160 > P
for FP32 or R × 4,958 > P for BF16 to beat dense external loads. These
kernel measurements assume B is already placed.

## Elementwise kernels and normalization

| Kernel | Evidence | Next step |
|---|---|---|
| Residual add FP32 | 214 of 347 cycles on 2×160 charged to input loads. The three-shape total is 521 against Coral's 516. | Fuse the add into an adjacent producer or consumer when legal. The standalone gap offers little return. |
| Residual add BF16 | LMUL 4 to 8 cuts 896 to 671. Native widening under `Fp32_relaxed` gives 644. | Keep LMUL 8 when it fits. Use native widening only where canonical NaNs are admitted. |
| RMSNorm FP32 | Ordered reduction accounts for 958 of 1,574 cycles at 2×160. Relaxed SIMD reduces ten ordered reductions to two, 194 charged cycles. | Keep the ordered path for strict models. For relaxed models try LMUL 4 on short rows, where 1×33 took 245 versus 256 at LMUL 8. |
| RMSNorm BF16 | Three shapes take 1,679 under SIMD relaxed and 1,618 under FP32 relaxed. Ordered 2×160 alone spends 960 cycles in reduction. | Use approved native conversion where allowed. Retain the generic weight convention. Coral applies 1 + weight. |
| LayerNorm and RMSNorm FP32 | On VME 16×64, ordered LMUL 1 to 8 cuts LayerNorm from 19,796 to 10,590 and RMSNorm from 10,715 to 5,633. | Prefer wide groups for these rows. Test affine operands, reduction order and tails independently. |
| Gated GELU FP32 and BF16 | The coarse fused path is within 1.4% of Coral. Ten vector divides account for 1,100 cycles on each 2×160 case. | Keep fusion. Try overlapping independent loads with divide. Reciprocal approximations require a separately approved error budget. |
| Approximate GELU | LMUL 4 to 8 cuts FP32 from 5,743 to 3,899 and BF16 from 6,148 to 4,113. With relaxed arithmetic they reach 3,753 and 3,968. | Vector width is the larger lever. Test the output error before permitting contraction. |
| Reference GELU | LMUL 8 failed verification. LMUL 4 uses 11,955 FP32 and 12,360 BF16 cycles. Relaxation alone saves under 2%. | Shorten live ranges inside exp, investigate spill costs and retain the LMUL 4 fallback. Changing tanh approximations changes the function. |

The comparison policies in the CSV are ordered FP32 for add and GELU,
SIMD relaxed for RMSNorm. Trials using `Fp32_relaxed` were checked against
their own generic plan oracle. They do not prove equivalence to the stricter
policies. See [numerics](../../lib/ssa_ir/ssa_numerics.ml) and the
[executor approvals](../../lib/coralnpu/coral_bf16_approval.ml).

## Window convolutions

The [RVV window kernel](../../lib/coralnpu_kernels/rvv_window.ml) computes
one kernel row at a time. A temporary variant packed weights by input
channel, kernel column, kernel row and output channel. For each column it
loaded independent rows, multiplied and accumulated into one vector per
row. Folding those sums in the original row order preserved the nested
FP32 oracle on all five [window fixtures](../../test/machine_rivet_riscv32_coral/window_test.ml),
including the rounding counterexample.

| Window | Current | Parallel rows |
|---|---:|---:|
| 1×1 stride 2 | 924 | 924 |
| 2×2 stride 2 | 3,025 | 2,524 |
| 3×3 stride 3 | 3,318 | 2,787 |
| 2×3 stride 3×4 | 1,072 | 906 |

Only the test currently calls this kernel. When a model route consumes
it, first try one pointer per row with the original packing. At 16 output
channels, three row sums, three tap vectors and two outer accumulators
use all eight LMUL 4 groups. Keep the one-tap path. Packing time is
excluded. Hoisting the bias load alone did not help.

## Attention, matrix engine and DMA

These findings use existing checked-in RTL results, separate from the
new trials. They identify what to measure next.

- **Streaming SDPA.** The [phase-removal test](../../test/machine_rivet_riscv32_coral/sdpa_test.ml)
  attributes 293,680 of 373,821 cycles to the exp pass at 64×64 d64.
  Even halving that phase would give about 1.65× overall if the other
  costs stayed fixed. The four-call softmax result does not apply directly
  to online attention. [Zvt_sdpa](../../lib/coralnpu_kernels_zvt/zvt_sdpa.ml)
  uses `F32_math.Make` over [Vexpr](../../lib/coralnpu_kernels_zvt/vexpr.ml).
  Prototype the exact integer exponent construction and truncation from
  [Make_fast](../../lib/f32_math/f32_math.ml) there. Check subnormals,
  masks, all-masked rows and block-dependent rounding. Preserve the shared
  routine to fit instruction memory.
- **Whole attention layers.** For the 16-token, two-head all-flags layer
  [the resident test](../../test/machine_rivet_riscv32_coral_vme/attention_layer_test.ml)
  reports 260,924 cycles with paired BF16 and 2,821,597 for decomposed
  FP32. The change combines precision and fusion. Enable the fused route
  only when paired rounding is permitted. Price overlay loads separately
  on the subsystem.
- **Zvt FP32, INT8 and 1×1 convolution.** The [VME tests](../../test/machine_rivet_riscv32_coral_vme/vme_test.ml)
  show ordered 9×64×32 BMM at 7,569 RVV versus 2,823 matrix cycles.
  The 7×7 C32→48 pointwise convolution takes 53,449 versus 22,650.
  [Signed INT8](../../test/machine_rivet_riscv32_coral/int8_test.ml)
  at 32×64×32 takes 12,830 on the vector core and 5,938 on the matrix
  core. Prefer the engine on sufficiently full tiles when semantics permit.
  Its FP32 order cannot replace a required fused MAC.
- **Paired BF16.** [Packing tests](../../test/machine_rivet_riscv32_coral/bf16_pair_test.ml)
  show 6,195 to 3,019 cycles at 32×64×32, but 4,531 to 4,694 at
  19×61×29. Include packing, partial tiles and operand layout in selection.
  Paired rounding changes 892 of 1,024 outputs on the first fixture
  compared with rounding at every step.
- **DMA.** [Generated RVV FP32](../../test/machine_rivet_riscv32_coral_soc/kernel_test.ml)
  already reaches 170,634 cycles versus 526,546 in place at 192×128×32.
  For matrix-engine BF16 at 256×256×128, [shared B loading and core C stores](../../test/coralnpu_dma/gemm_zvt_bf16.t)
  take 153,892 cycles versus 262,233 with both moved by DMA. [Split-K INT8](../../test/coralnpu_dma/gemm_split_k.t)
  spends 6,935 cycles waiting at startup and 540,254 thereafter on the
  matrix subsystem, totaling 547,189 of 651,982. Include startup, waits
  and output traffic in every comparison. Use peak arithmetic loops as
  ceilings.

The softmax, order, stride, coverage and host probes are included for reproduction.
The INT8, layout and window trials have measured rows in the CSV only.
Production kernels, precision defaults and planner choices are unchanged.
