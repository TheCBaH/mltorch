# CoralNPU Gemma RVV kernel comparison

Measured on 2026-12-14 with mltorch `f95b93ae` and the v0.0.12 aarch64
emulator package pinned in `coralnpu.lock`. On the high-memory RVV RTL core,
mltorch used fewer cycles for **all 18 floating-point matrix products**.
The largest opportunity in this set is the long INT8 matrix-vector product.

## Kernel cycles

Each row sums one call per package shape. See the [per-shape results](cycles.csv). The change is
`100 × (mltorch / Coral − 1)`, so a negative number favors mltorch.
These are selected kernel configurations. A model's choice of precision,
fusion, vector width and shape mix affects its results.

| Operation and mltorch policy | Coral FP32 | mltorch FP32 | Change | Coral BF16 | mltorch BF16 | Change |
|---|---:|---:|---:|---:|---:|---:|
| Matrix product | 36,404 | 29,062 | −20.2% | 34,234 | 26,474 | −22.7% |
| Residual add | 516 | 521 | +1.0% | 686 | 671 | −2.2% |
| RMSNorm, relaxed | 1,452 | 1,380 | −5.0% | 1,594 | 1,679 | +5.3% |
| RMSNorm, ordered | 1,452 | 2,255 | +55.3% | 1,594 | 2,513 | +57.7% |
| GELU × up, coarse | 3,165 | 3,152 | −0.4% | 3,286 | 3,331 | +1.4% |
| GELU × up, approximate | 3,165 | 3,899 | +23.2% | 3,286 | 4,113 | +25.2% |
| GELU × up, reference tanh | 3,165 | 11,955 | +277.7% | 3,286 | 12,360 | +276.1% |

**Signed INT8 with INT32 output** took 19,284 cycles for Coral and 21,183
for mltorch (+9.8%). mltorch won five of nine shapes. The 1×640×65 case
alone cost 2,678 extra cycles, more than the total gap of 1,899. It retired
15,403 instructions against Coral's 10,923. The generated INT8 loop in
[`Rvv_contraction`](../../lib/coralnpu_kernels/rvv_contraction.ml) widens
each row of B to 32 bits and processes one K step at a time. This is the
first loop to profile for workloads dominated by long INT8 reductions.

### Matrix products by shape

Each cell gives **Coral / mltorch** cycles. The 1×640×65 case accounts for
about 78–79% of each Coral total, so the percentages above depend heavily
on this shape. The INT8 program actually prints 512 columns in its wide
case despite the shared shape list in `kernels/kernels.json`.

| M×K×N | FP32 | BF16 | INT8 |
|---|---:|---:|---:|
| 1×4×64 | 202 / 162 | 174 / 131 | 106 / 140 |
| 1×5×65 | 316 / 254 | 301 / 236 | 207 / 223 |
| 1×7×33 | 384 / 217 | 410 / 228 | 271 / 180 |
| 2×8×32 | 327 / 201 | 304 / 195 | 377 / 167 |
| 3×7×35 | 826 / 381 | 858 / 433 | 883 / 359 |
| 3×4×96 | 1,030 / 501 | 985 / 488 | 655 / 468 |
| 1×640×65 | 28,574 / 23,433 | 26,813 / 21,033 | 15,247 / 17,925 |
| 2×4×1024 | 4,699 / 3,880 | 4,335 / 3,688 | — |
| 2×4×512 | — | — | 1,492 / 1,688 |
| 1×1×1 | 46 / 33 | 54 / 42 | 46 / 33 |

## Scope and checks

- All nine self-checking programs in the package's `kernels/kernels.json`
  passed. All 63 generated cases matched their own policy oracles bitwise.
  The harnesses use different deterministic inputs. These checks establish
  correctness against each harness's own contract, without establishing
  bitwise equivalence between implementations.
- Both sides run on `rvv-core-mini-highmem-axi` with 128-bit vectors.
  [coral-window.sh](../../scripts/coral-window.sh) measures from retirement
  of the call to retirement of the return, including nested work once.
  This excludes host transfers, validation and caller setup. Coral's printed
  cycle counters include some surrounding instructions. For example, FP32
  residual add prints 531 cycles and measures 516 with the common boundaries.
- Matrix products use row-major buffers with B and C in external RAM.
  A is in DTCM for FP32 and INT8 and in external RAM for BF16. Base addresses
  and offsets can differ. mltorch calls its shape-specialized RVV helper
  directly, with sequential fused accumulation for floating point, BF16
  output for BF16 and a checked 128-byte output guard. Coral's functions
  accept dimensions at runtime. Graph dispatch and compilation are excluded.
- The other graphs use DTCM and shapes 2×160, 1×67 and 1×33. The
  [transformer fixtures](../../test/machine_model/transformer_fixtures.ml)
  run through the planned RV32 Coral route with fusion enabled and LMUL 8.
  Reference tanh uses LMUL 4 because the register verifier rejected LMUL 8.
  BF16 includes output narrowing.
- Coral RMSNorm applies `1 + weight` and mltorch applies `weight` directly.
  Both use epsilon 1e−6. Relaxed reduction permits a different addition
  order. Coral uses a clamped rational tanh. The closest mltorch option is
  coarse GELU with relaxed arithmetic. Approximate and reference tanh use
  ordered arithmetic and different formulas. Choosing a faster policy can
  change model outputs.

## Reproduce

From the repository root with the RV32 Rivet toolchain, coralview and GNU
nm available, run the following. Skip the download if already installed.

```sh
make coralnpu.download
opam exec -- experiments/coral_compare/run.sh > /tmp/coral-cycles.csv
```

The script writes one CSV row per shape and policy, prints the temporary
directory to stderr and retains the logs, generated ELFs, traces and
function windows there. The reference and generated programs run serially.
The CSV labels `mm`, `add`, `rms`, `strict`, `coarse`, `approx` and `gelu`
follow the row order of the first table.

See the [optimization study](PERFORMANCE.md) for per-kernel trials and the softmax experiment.
