# Coral NPU code generation — design record

Libraries: contraction, coral_capacity, coral_transfer, coralnpu_kernels, coralnpu_kernels_zvt
Status: 2026-11-12 — ownership recorded; the body was not re-audited against the code

How the RV32 Machine IR route selects Coral-specific code, and under which
numerical contract. Measurements of the simulators themselves (peak bursts,
DMA, subsystem) are in `coralnpu_simulators_design.md`; this record holds the
compiler's rules. Related: `machine_ir_design.md`, `fp32_simd_design.md`,
`riscv32_process_design.md`.

## Numerical policy: `Fp32_contracted`

The Coral cores have no D extension, so binary64 work is soft-float, and the
fast GEMM forms (`vfmacc`, `.vf` MACs, Zvt tiles) fuse multiply and add. The
policy for them is `Fp32_contracted` (`Ssa_numerics` and `Loop_numerics`,
kept in parity by the bridge suite):

- every kernel binary32, planned exactly as `Fp32_ordered` (same loops, same
  vectorization, same blocking);
- an ordered sum whose term is one product accumulates it with a fused
  multiply-add, in source order from the seed:
  `acc <- fmaf(x, y, acc)`, k ascending, each step rounded once;
- nothing else is fused (no pointwise `a*b + c`), and no sum is reordered.

Contraction scope is a closed variant, `Contraction.t = Dots | Everywhere |
Forbidden`, separate from reassociation (`reassociation_permitted`, only
`Simd_fp32_relaxed`). `contraction_permitted` means `Everywhere` (the
pointwise passes `Ssa_opt_contract`/`Loop_contract`); `Dots` is consumed only
by the Machine IR lowering. The identity string spells it `fma=dots`;
existing policies' identities are unchanged.

Only the Machine IR route runs the policy: `check` refuses it for C, Wasm,
the interpreter and JavaScript, which would compute the ordered sums. The
Loop planner plans it as `Fp32_ordered`.

### Where the fusion happens

`Mir_lower.summary` gives the policy `Mir_planning.Fma.Dots` on any target
(the lowering fuses, so the target's own `fma` flag is irrelevant), with the
`Fused_multiply_add` capability. Under `Dots`, `Mir_lower.program`:

1. runs `Ssa_fuse_dots` over the structured program: a reduction loop (its
   body marks a reduction) carrying an accumulator used once, in
   `acc + x*y` with the product made in the same body, yields
   `fma(x, y, acc)` instead. Blocking and vectorization rewrite an ordered sum
   into such a `for` carrying several accumulators, so fusing only
   `Ordered_sum` misses most of them;
2. lowers with `Ssa_cfg_lower.Accumulate.Fuse_products`: an `Ordered_sum`
   whose term the body defines as one product gets `fma(x, y, acc)` on its
   back edge.

The product instruction stays (dead unless used elsewhere). A target without
an exact fused operation in its selected features refuses (x86-64 at its
default SSE2 feature set: "needs fma").

### The oracle

`Loop_bundle_oracle.run ~accumulate:Loop_sum.Accumulate.Fuse_products`: the
Loop interpreter at binary32 with each single-product sum fused. A bundle's
programs hold expanded sums, so the oracle first recovers them
(`Loop_sum.recover`); without that step nothing fuses. It is cross-checked on
the matrix-product fixtures against `Direct` under `Binary32_sequential`, an
independent evaluator, bitwise, with and without bias.

### Exact binary32 fma

`F32_math.fma32` is the one implementation (Loop, SSA and `Direct` share it):
the binary32 product is exact in binary64, TwoSum splits `p + c` exactly, and
the binary64 sum is rounded to odd before the final rounding to binary32
(53 >= 2 x 24 + 2 bits). Only `Int64` bit operations, so js_of_ocaml gives the
same bits. `Direct.Binary32_sequential` used to round twice (binary64 `fma`,
then binary32), wrong where the binary64 result lands on a binary32 midpoint;
`test/f32_math/fma32_test.ml` holds such triples and an independent
midpoint-decision oracle.

## Calibration

`Rv32_mir_census` counts what a published RV32 artifact emits, statically:
vector instructions by mnemonic, vector configurations, spills, reloads,
rematerializations, frame bytes, helper calls. Its goldens
(`test/machine_rivet_riscv32_mir/census_test.ml`) show a selection change
without a simulator.

`test/machine_rivet_riscv32_coral/rtl_test.ml` measures the matrix-product
fixtures (`Model_test.contraction_fixtures`: Linear and Bmm at the peak RVV
FP32 kernel's C[9,32], K=64, and with M/N/K tails 7/29/63) on the RTL vector
core. Under `Fp32_ordered` the generated Zve32f GEMMs reach 0.3-1.3
operations a cycle (two per multiply-add), against the peak suite's 9.9 burst
at the same shape: the gap register groups and generated microkernels close.

## Register groups

A `Mir_target.View` has a `span` (`Span.t = One | Two | Four | Eight`, RVV's
integer LMUL in `vtype.vlmul` encoding order): a view whose span is not `One`
is a register group, `unit` its lowest member, covering `Span.count`
consecutive units whole (`lo = 0`, `bits` the members' total). A
sub-register view (AArch64 `s`/`d`, x86-64 `xmm` of `ymm`, RVV fractional
LMUL) stays `One` with fewer `bits`. Base alignment is the target's rule on
its register number, not on unit ids (v4 is unit 69).

`View.units` lists the members; `View.overlap` is a shared member unit, and,
between two single-unit views, intersecting bit ranges; `View.same_register`
(base, span and bit range alike) is what a tied operand must be, since a
shared unit alone would make v4 the v4m4 group. The physical verifier's tied
check and the frame's callee-saved write detection use these
(`test/machine_ir/mir_view_test.ml` runs its checks against the base-unit
overlap and the unit-only identity, which fail them). The AArch64 and x86-64
emitters refuse a group.

The physical interpreter keeps state per unit and reads or writes a group
member by member: lane `i` of an `n`-lane group lives in member
`i / (n / count)` at lane `i mod (n / count)`, the lane map `Mir_vsplit`
slices by; a group's frame memory is moved a lane at a time. The checker
keeps a group's holder on its base unit with the number of units it covers,
and any write to a member forgets it.

### Allocating groups (RV32, LMUL 4)

`Rv32.shape` gives sixteen binary32/int32 lanes, or a sixteen-lane mask, the
vector bank at 512 bits; `Rv32_reg.group` builds the view, refusing an
unaligned base. `Mir_scan` takes, for a value wider than one unit, only bases
that are a multiple of its unit count and whose members are all allocatable,
and decides interference by view overlap rather than register-number
equality, so a group and its members exclude each other. Selection makes
such values only when asked (`Rv32_select.program ~register_bytes:64L`); the
portable route keeps sixteen bytes, and its code is unchanged.

The grouped choice has its own pool, `Rv32_regs.Grouped`: a group's copy and
cycle scratch must be groups (v24m4, v28m4), so v24-v31 are not allocated, and
the single-register scratch stays v5 and v6. That leaves five groups (v0, v8,
v12, v16, v20). The reference allocator refuses grouped programs (D12); the
interpreted route is `Mir_model_route.Route.Riscv32_grouped`.

### v0

RVV's mask operand is always v0, so RV32 used to reserve it bank-wide, which
forfeits an m8 group and the peak kernels' B buffer. Now v0 is an ordinary
allocatable register (first in the vector preference order), and the forms
whose sequence writes it in passing (`Rv32_op.vector_scratch`: a compare,
`Vmerge`, `Vinsert`, `Vext` and `Vfmv_f_s` off lane 0) declare it twice: as a
clobber (no value survives them there) and as a
`Mir_target.Constraint.Scratch` (no use or result of the form may be there,
since the sequence overwrites v0 before reading its operands). A clobber alone
is not enough: its fixed interval opens after the uses, so the allocator would
place an operand in v0, which the checker and interpreter accept (they model
the form, not its sequence) and the hardware gets wrong; under qemu that
mutation crashes most Zve32f bundles. Linear scan blocks a scratch view over
the use and result positions; the physical verifier rejects an operand in it.
Masks stay four-lane all-ones/all-zeros vectors, so no form needs a value
fixed in v0.

### Emitting groups (RV32)

Each vector item states the configuration it runs under
(`Rv32_mir_form.requirement`): SEW 32, tail and mask agnostic, `M1` (LMUL 1,
vl 4) for four lanes, `M4` (LMUL 4, vl 16) for sixteen. The module writer
(`Rv32_mir_module.configurations`, a pure function of a block's requirements
and calls) emits `vsetivli` before an item whose requirement is not known to
hold; the state is unknown at a block's start and after a call, and a form
that changes it on its way restores LMUL 1, its own. Portable code needs only
`M1`, so its output is the old one byte for byte. A group's register copy is
`vmv4r.v` (whole registers, no configuration); its spill and reload are
`vse32.v`/`vle32.v` of 64 bytes under `M4`, so they do not depend on VLEN.
The grouped route (`Rv32_mir_route.Registers.Grouped`, also on the Coral
route) is bitwise under qemu at VLEN 128 and 1024 and on MPACT and the RTL
core; a group copy of its first register alone and a group spilled into half
its bytes are caught. No form mixes the two widths in one block today, so the
stale-configuration mutation is checked on `configurations` itself.

Measured on the RTL vector core (`rtl_test.ml`, v0.0.4), LMUL 4 against
LMUL 1, the same plan: relu-then-add 1915 -> 1152 cycles (1.66x), the conv
chain 23903 -> 20966 (1.14x), the matrix products 1.07-1.66x under
`Fp32_ordered`, and 0.92-1.32x under `Fp32_contracted`. The stop rule (under
10% on the pointwise and conv chains: stop at m4) does not trigger. The one
slowdown, linear 9x32 K=64 contracted (34910 -> 38079), is register pressure:
with v24-v31 held as group scratch only five groups are allocatable, and the
kernel spills two groups and copies five inside its loop, where LMUL 1 spills
nothing. Freeing that scratch (a frame slot for the cycle scratch, say) is the
next lever.

## Contractions

`lib/contraction` describes a matrix product as data: batch, M, N, K
(`int64`), each operand's element strides from its first cell (A: batch,
row, k; B: batch, column, k; C: batch, row, column), the element format
(binary32 only so far), C's element format (the accumulator's, or bfloat16:
see below), the seed (`Zero` or the output's own value) and the
numerical requirement: `Ordered` (product and sum each rounded, k ascending)
or `Fused_sequential` (`fmaf` per step, k ascending). `Contraction.eval` is the
reference for both; it has no SSA, Rivet or tensor dependency.

`Ssa_contract` recognizes products in the scalar binary32 form a plan starts
from (`Ssa_plan.binary32_scalar`: the common passes, guards proved away, then
the exact narrowing), before vectorization and blocking reshape the loops: an
ordered sum from 0 to a constant, seeded with +0, whose body multiplies one
in-bounds binary32 load of A by one of B, each indexed by zeros, the sum's
variable and the variables of the enclosing unit-step loops. A variable on A
only is the row, on B only the column, on both the batch (at most one each);
strides come from the buffers' row-major extents. Every other ordered sum is
refused with a reason (`not_product` for softmax and norms, `bounds` for a
convolution's window), and `--contractions` in the RV32 census binary lists
both per model.

The rewrite (`Ssa_contract.program`) puts each product into a fresh binary32
scratch buffer `[1, 1, 1, batch, m, n]` through one `Ssa_op.Contract`, placed
just before the outermost loop its variables belong to and threaded on that
loop's effect, and replaces the sum by an in-bounds load of the scratch;
whatever the loops did with the sum (a bias, the store) stays. The SSA
verifier checks the operands' formats and that every element a descriptor
names lies inside its buffer; the SSA interpreters run it through
`Contraction.eval`. On the matrix-product fixtures the rewritten programs are
bitwise the originals under `Ordered` on both interpreters, and under
`Fused_sequential` equal the contracted oracle; a transposed A, a K one short
and the wrong requirement are caught. The C, Wasm and JavaScript emitters
refuse a `Contract`, and so does the Machine IR lowering until the helper
call exists.

Since 2026-12 a product whose nest only stores its sum (at most plus one
binary32 bias) writes C in place: the `Contract` replaces the whole nest, at
the store's strides, the bias its epilogue, and there is no scratch or copy
(the SSA IR record has the legality rules and the census reasons). The route
says what its helpers realize (`Mir_model_route.Custom.in_place`): RVV and
the scalar expansion add a bias, Zvt does not, so a configuration with the
matrix engine keeps a biased product's scratch; a bias by row is refused
where A may stream, since a streamed block restarts the row index. On the
RTL vector core bmm 2x4x1024 went from 6,637 cycles to 3,004, the 3,663 the
kernel spent copying gone; every Coral suite's products got cheaper and
stayed bitwise, the subsystem's SRAM-output ones included (the in-place
penalty recorded below for the matrix engine's strided tile stores did not
appear in any suite). The transfer model's rates were fitted with the copy
inside each measured invocation, so its predictions now run high (worst
22.5% on the reduced grid, from 9.8%); its choices did not change, and the
rates were kept after a full-grid refit chose worse plans (below).

The RVV helper's epilogue: the bias base arrives in `a3`, which the tile
loop reuses for B, and every saved register has a role somewhere in the
helper, so the base is kept in a frame slot below the saved registers,
with the column tile's (by column) or row group's (by row) base beside it,
each reloaded where it is used and advanced in memory. Before a group's
stores the tile's bias loads into v0 (B's row, free after the steps; by
`vle32.v`, or `vlse32.v` at another stride) and each accumulator gets one
`vfadd.vv`, or each row's value loads into ft0 for `vfadd.vf`. A golden of
the epilogue's instructions pins its temporaries; under qemu five
epilogues (three column tiles, stride 2, per batch, by row, by row at
stride 3 per batch) match the oracle, and skipping the add or reading the
bias from `a3` is caught.

## Contractions as helper calls

With `Mir_model.prepare ~contractions:true` (`Ssa_plan.resolve
~contractions`), a binary32 plan rewrites each recognized product into a
`Contract` on the narrowed scalar form, before vectorization: ordered under
`Fp32_ordered`, `Fused_sequential` under `Fp32_contracted`. Everything else
in the kernel (a bias, the store) is planned as before, vectorized where it
was.

`Mir_lower` lowers a `Contract` to a call of a helper `Mir_contract`
declares: its name is the descriptor (`Contraction.name`, from which every
consumer rebuilds it), its arguments the addresses of A, B and C, no result,
`Reads_writes`, version 1, ids from 16. The interpreters' model
(`Mir_contract_model`) runs `Contraction.eval` on the cells the pointers
address, so the generic and physical routes need nothing else. The artifact
binds such a helper to a `Generated_function` symbol
(`Contraction.symbol`, a digest of the name); the RV32 qemu and Coral routes
generate it (`lib/coralnpu_kernels`, `Rvv_contraction`) and link it beside
the program's module, and an artifact that calls one takes the vector
profile. AArch64 and x86-64 have no generator.

The generated function (ILP32F; `a0`-`a2` the operand addresses, `0` in
`a0`) is specialized to its descriptor: batch, then 32-column tiles under
e32 m8 (the last one narrower), then row groups, each output's sum k
ascending from +0. Fused: three rows in v8, v16, v24 with `vfmacc.vf`;
ordered: two rows with `vfmul.vf` into v24 then `vfadd.vv`. Per k step the
rows' A values load by `flw` before B's row (`vle32.v` contiguous, else
`vlse32.v`); C stores by `vse32.v`/`vsse32.v`. It saves `s0`-`s3`, uses only
caller-saved registers otherwise, and leaves the vector configuration
undefined, which the module writer already assumes after a call. A seed from
the output loads each row group's accumulators from C's own 32-bit words
(binary32, bfloat16 and integer products alike: the accumulator is C's
element), so the sum continues in the reference's rounding order. The matrix
engine's function does the same: the tile is loaded under the binary32
configuration, then the compute configuration is set over it, as the stores
do in reverse. With C by the DMA each ring chain also carries the incoming
block's C into the half, after the other half's C has gone out of it (one
descriptor chain, in that order, since both use the same half). Under qemu at VLEN 128
and 1024 every matrix-product fixture is bitwise against its policy's
oracle; A's row stride off by one element and a last tile one lane short are
caught.

On the RTL vector core (`rtl_test.ml`, v0.0.4), under `Fp32_contracted`,
the generated functions against the planned Zve32f loops: linear 9x32 K=64
34910 -> 9281 cycles (3.76x, 3.97 operations a cycle), with bias 3.66x,
linear 7x29 K=63 5.62x (2.55), bmm 9x32 K=64 4.97x (7.56), bmm 3x7x29 K=63
10.22x (4.90). The peak suite's FP32 burst at C[9,32], K=64 is 9.9; Linear's
B is the weight [N, K], read by `vlse32.v` at a stride of K, which is what
holds it at four. Packing B (stage 5's prepacked weights) is the lever.

### One-row groups: two column tiles at a time

A row alone in its group (a one-row product such as a GEMV, or one row past
whole groups: M mod 3 = 1 fused, M odd ordered) puts every k step's
multiply-adds on one accumulator, each waiting for the one before. When N
holds two whole tiles, that row runs two of them side by side, the way
Coral's own GEMV hides the latency: accumulators v8 and v16, B's rows in v0
and v24 (the second through `t1`, a tile on from `a3`), the row's A value
shared. Ordered, each product goes into its own B row, dead after it,
instead of v24, which now holds the second row, and both products come
before both adds; a bfloat16 row stages in v4 and v28, each inside the group
it widens into. Only whole tiles pair: `full / 2` pairs at VL 32, then an odd
whole tile alone, then the tail at its own VL, so a pair never has unequal
tiles and needs no mask. The rows above that row run first, over every tile.
Each output's sum keeps its order, so the result stays bitwise. Integer
products do not pair, nor does a streamed A, whose blocks only the subsystem
runs (no qemu or core run reaches them); without a pair (N < 64) the code is
unchanged. Two
rows by two tiles at m8 would need four accumulator groups plus B, more than
the 32 registers; a two-row variant at m4 is a separate experiment. The
native bfloat16 contraction (Zvfbfwma) has no paired form yet.

The evidence: an emission test (`test/machine_rivet_module_js`, native and
under node) matches the paired step on both accumulators for binary32 and
bfloat16, fused and ordered, and counts paired, unpaired whole and tail
bodies at N = 33, 63, 64, 65, 96 and 129. Under qemu at VLEN 128 and 1024,
83 fixtures (fused M = 1, 4, 5 and ordered M = 1, 3 at N around two tiles, K
= 1, 64 and 640, bfloat16 at 1x65), seeded and biased one-row products, each
with C followed by sentinel words, are bitwise `Contraction.eval`'s; the
same fixtures run on MPACT and the RTL. The second tile's B one column on is
caught in each variant, and the tail paired as a whole tile is caught in the
pad.

On the RTL vector core (`rvv-core-mini-highmem-axi`), cycles of the call
(`mcycle`), no transfer plan, operands in DTCM / in RAM, before -> after:

| shape | DTCM | RAM |
|---|---|---|
| 1x64 K=640 fused | 16749 -> 14827 (-11.5%) | 21891 -> 18689 (-14.6%) |
| 1x65 K=640 fused | 22204 -> 20282 (-8.7%) | 29270 -> 26068 (-10.9%) |
| 1x96 K=640 fused | 25082 -> 23160 (-7.7%) | 32795 -> 29593 (-9.8%) |
| 1x256 K=256 fused | 26811 -> 23731 (-11.5%) | 35091 -> 29963 (-14.6%) |
| 1x64 K=640 ordered | 18053 -> 15476 (-14.3%) | 21915 -> 18698 (-14.7%) |
| 1x256 K=256 bf16 fused | 26944 -> 24812 (-7.9%) | 33168 -> 25952 (-21.8%) |
| 4x96 K=640 fused | 61719 -> 59806 (-3.1%) | 84885 -> 81692 (-3.8%) |
| 3x96 K=640 ordered | 75162 -> 72596 (-3.4%) | 81051 -> 77845 (-4.0%) |

A pair's k step at 1x64 fused in DTCM is about 23 cycles for two tiles,
from 26. Ordered with each product followed by its add, the pair was 1.7%
slower in DTCM than one tile at a time; products first made it 14.3% faster.
Loading the second B row after the first multiply-add instead of before it
measured the same. The transfer model still prices a one-row group as one
tile at a time.

### The matrix engine's binary32 rounding

`make coralnpu.zvt.numerics.runtest` (`test/coralnpu_zvt_numerics`, the VME
core, v0.0.4) runs two `vtfmm.tvv` steps of tk = 1 into one 16x16 binary32
tile from zero and compares every element with a fused step
(`fmaf (a2, b2, c)`) and a separately rounded one (`c + round (a2 b2)`), with
elements built to tell them apart. No element matches the fused step alone;
73 match only the separate one and the rest both, with the tile's rows
indexed by A's elements. A subnormal product survives (no flush to zero).
So a k-ordered chain of `vtfmm` steps is the `Ordered` requirement, bitwise,
and never `Fused_sequential`: Zvt can realize an `Fp32_ordered` contraction,
not an `Fp32_contracted` one. NaN propagation was not probed.

### On the matrix engine

On a Coral configuration whose extensions list `zvt` (the VME core), the
Coral route realizes an `Ordered` contraction with
`lib/coralnpu_kernels_zvt` (`Zvt_contraction`, through coral-isa's Rivet
extension; the qemu route never depends on it) and builds the image with the
matrix unit on; `Fused_sequential` ones stay on the vector unit, since the
engine rounds each product. The function computes each 16x16 block of C in
tile `mt0` from zero: per k step `msettn tm` and A's column slice
(`vle32.v`, or `vlse32.v` at A's row stride; the kernel DSL gained `Vlse`),
`msettn tn` and B's row slice, one `vtfmm.tvv`; then the block's `tm` rows go
to C by `vtse32`. A partial block narrows `tm` (in `mtype`) and `tn`; no
operand is packed or padded, since each slice loads only its own elements.
It refuses non-contiguous C columns and more than 256 output tiles.

On the VME core (`vme_test.ml`, v0.0.4), `Fp32_ordered`, against the vector
unit's function on the same core, bitwise both: linear 9x32 K=64 13694 ->
4870 cycles (2.81x, 7.57 operations a cycle), with bias 2.70x, linear tails
1.98x, bmm 9x32 K=64 2.36x (10.54), bmm tails 2.21x. A partial last tile
written 16 columns wide and A and B exchanged in the tile multiply are
caught. One accumulator tile and unpacked strided slices leave the engine
far below its 86.8 operations a cycle at the engine shape: four tiles and
packed panels are the next levers.

### Which unit

`Contraction.Select.choose` decides from the core's capabilities (matrix
engine, vector unit) and the descriptor, with the reason as data: the matrix
engine for an `Ordered` product on a core that has it, else the vector unit,
else the planned loops. The Coral route asks it per generated function. The
loops choice is not yet acted on: contractions are rewritten at planning,
which does not know the core, so on a core without Zve32f the vector
function is refused at admission rather than replaced.

## Operands in SRAM: staging by DMA

On the subsystem the tensors of a large model live in SRAM. Read in place,
the generated functions slow down 2.7-3.9x against DTCM (linear 9x32 K=64
9281 -> 36505 cycles, bmm 9x32 K=64 4872 -> 13376). The first transfer
schedule is the simplest: resident operands. With `Rvv_contraction ~stage`
the function owns DTCM panels (a `.bss` of each staged operand's span, which
the Coral image places in DTCM), writes one 16-byte-beat descriptor per
staged operand from its own arguments, fences, starts the chain, polls
`STATUS` until done or error and then computes from the panels; an operand
not 16-byte aligned or a chain ending in error leaves the operands in place.
The DMA registers are restated in the generator, which stays clear of the
simulator libraries.

What to stage was measured (`subsystem-vector-normal`, v0.0.4): staging A
saves little (it is read by scalar loads either way); staging B halves a
Linear (its weight's columns are strided, each `vlse32.v` element its own
SRAM access) and costs 8% on a Bmm, whose contiguous rows stream from SRAM
faster than the DMA's 1.14 bytes a cycle copies them. `in_sram` encodes that:
A always, B when strided. With it (`soc_test.ml`): linear 36505 -> 18912
(1.93x), linear tails 34417 -> 18785 (1.83x), bmm 13376 -> 13153 (1.02x),
bitwise; a chain started and not waited for is caught. The Coral route takes
the staging per descriptor (`~stage`); nothing chooses it from the slots'
homes yet. Overlapping transfer with compute (resident A with streamed B
panels, split K) is the next schedule; the copy now runs alone.

## Model census (stage 7)

`machine_rivet_rv32_census <model.pt2> --contractions` over the downloaded
models (`data/pt2-functional`): every CNN yields one product, its classifier
(mobilenetv2_050 m=1 n=1000 k=1280; efficientnet_b0, mobilenetv3_small_050,
regnetx_002, test_convnext2 likewise), and refuses its convolutions
(`bounds`: 106 in mobilenetv2_050). fastvit_sa12 adds its attention-free
MLP Linears (m=49, n=512/1536, k=512); csatv2 yields 87, among them
k=1 outer products and m=1/n=1 vector products. A convolution sums Cin
outermost, then kh and kw over clamped window bounds: not one chain unless
the window is 1x1, where each inner sum holds one product (exactly its
rounded value) and the outer one adds them in Cin order. A 1x1 convolution
is therefore an `Ordered` product even under `Fp32_contracted`; its rows
are two loops (h, w), which flatten when they cover their extents.

The recognizer now takes that form. Bounds and indices are known through
`Ssa_range` as well as constants; a term that is itself a sum over [0, 1)
from +0 is walked into (index additions of a proven zero stand for their
other operand), and its presence makes the product `Ordered` whatever the
policy: the inner sum rounds its one product, and +0 plus a product is the
product (a -0 product becomes +0 in both forms, and an accumulator from +0
never becomes -0). Two row variables flatten when the outer one's A stride
is the inner one's extent times its own; the scratch is then
[1, 1, batch, h, w, n], the same bytes. A sum's own index or a loop's is
kept as an axis even when its range is one value, else a k=1 product loses
its k axis (`conv1x1 3x5 c1 to 4` is the regression). A padded or strided
1x1 window is refused (`bounds`, `non_affine`). Found products: csatv2 118,
efficientnet_b0 65, mobilenetv3_small_050 42, mobilenetv2_050 35,
fastvit_sa12 35, regnetx_002 27, test_convnext2 9. On the VME core
(`vme_test.ml`, contracted policy, so ordered products on the engine): a
1x1 convolution 7x7 C 32 -> 48 runs 426616 cycles as loops, 67686 as the
RVV function, 26195 on the matrix engine (5.75 ops/cycle; 16.3x the loops,
2.58x the RVV function), bitwise all three.

## bfloat16 operands (stage 6.1-6.2)

`Contraction.Element` gains `Bf16`: A and B are bfloat16, widened exactly
to binary32; C stays binary32 and every sum is accumulated there, under
either numerical requirement unchanged (a product of two bfloat16 values is
exact in binary32 except where it overflows or leaves the normal range, so
`Ordered` and `Fused_sequential` still differ only in those cases and both
stay specified). The recognizer accepts two `Bf16_to_f32` loads as it
accepts two `F32_exact` ones and refuses a mix (`format`); the SSA
interpreter, the verifiers (`Ssa_op.contract_operands`) and the helper
model read the operands at their format.

The RVV function widens without Zvfbfwma under `Ordered` (`vfwmaccbf16`
would fuse a product the ordered requirement rounds); under
`Fused_sequential` it takes `vfwmaccbf16.vf` where the executor is approved
for it (below, "Zvfbfwma's multiply-add, by approval"). From v0.0.12 the manifest declares
Zvfbfwma and Zvfbfmin on the RVV and VME RTL and on MPACT m3 and m4, and
Zfbfmin on the RTL only; a declaration is necessary, not sufficient: a
bfloat16 form is used only where `Coral_bf16_approval` approves it for the
executor's identity (configuration ID and artifact digest), from the raw-bit
probe the Coral simulators record describes. A's scalar is `lhu`, `slli 16`,
`fmv.w.x`; B's row is `vle16.v`/`vlse16.v` into v4 (EMUL 4 under the
tile's e32 m8, the high half of v0's group, where a widening may overlap its
source), then `vzext.vf2 v0, v4` and `vsll.vi v0, v0, 16`. The rest of the
function is the binary32 one; `s4` is saved only for bfloat16, so the
binary32 kernels are unchanged byte for byte. The selection sends a
bfloat16 product to the vector unit even on a core with the matrix engine
(`format_off_matrix`, and the Zvt generator refuses one). The reason is
numerical, measured on the VME core with the v0.0.5 release
(`zvt_numerics_test.ml`, `vtfmm.alt bfloat16 accumulation`): at tk = 2 the
engine adds both k steps' products to the accumulator with one rounding.
From an accumulator of 1, two products of 2^-24 reach 1 + 2^-23 (each
requirement ties twice back to 1), and 2^-24 with 2^-48 passes the midpoint
(each requirement, and summing the pair first, stays at 1); every random
element agrees with all four candidates. Neither `Ordered` nor
`Fused_sequential` rounds two steps at once, so a bfloat16 product on the
engine would need a third requirement of its own. The tile's slices are
2 x LMUL groups apart (four registers at e16 m2), as the peak kernels place
them; a probe with them two apart reads the wrong pairs and matched the
sequential candidates on the uniform elements only, so a probe needs
non-uniform elements to show its layout is right. Evidence: qemu at VLEN 128 over bmm and linear
fixtures (contiguous and strided B), both policies, bitwise, with A's row
stride mutation caught; on the VME core RTL against the loops, bmm 3x7x29
K=63 12.1x (ordered) and 13.0x (contracted), linear 9x32 K=64 12.2x and
14.5x, bitwise. No model in the census has bfloat16 tensors, and none is
quantized, so INT8 (6.4) has no consumer yet and waits for one.

### Native bfloat16 stores and loads, by approval (2026-12-06)

The route resolves its executor once (`Rv32_mir_coral.executor`): the
configuration's traced artifact when the flags ask for a trace, else its fast
one. The lowering's offered forms (`approved_forms`) and the image's
admission (`admit_bf16`) both read that one binary, so they cannot disagree.
The offered forms are that identity's `Coral_bf16_approval` approvals, mapped
into Machine IR's vocabulary (`Mir_bf16.Form`). The same set reaches RV32
selection, where legalization expands whatever no native shape takes. A binary
the table does not know is offered nothing, whatever extensions its manifest
lists. The RTL cores' traced builds are probed as executors of their own
(`bf16_probe.exe CONFIGURATION traced`); their rows are the fast builds' bit for
bit, so they carry the same approvals and a traced run measures the native
code a fast run executes.

Admission compares the artifact's selected forms (`Rv32_mir_route.bf16_forms`,
read back from its code) with the executor's approvals, never with its
extensions. A form missing there refuses the image ("bf16 form not approved:
narrow_v"). An artifact built for one binary is therefore refused on another
with the same configuration name and extensions but another artifact digest.

The qemu route has an executor of the same kind (`Rv32_mir_route.Executor`),
resolved once when the route is built: the first `qemu-riscv32` on PATH by its
real path, that file's SHA-256 and `--version` line
(`Rv32_process.Executable`, which the probe uses too), and the exact `-cpu`.
That is the table's `Qemu` key; without a `-cpu` there is no identity, since
the launch would then take the profile's, which the chosen forms decide. The
route offers the identity's approvals by default (`Approvals.Executor`),
`prepare` admits the artifact's and the helpers' forms against them, and every
run launches the resolved path, which the harness's outcome records beside the
`-cpu`. Only the table's `-cpu` (the BF16 vector profile's, VLEN 128) has rows,
so suites that pass `rvv_ta_all_1s`, VLEN 1024 or no `-cpu` are offered nothing,
as before. Tests of forms no row approves (VLEN 1024, widening) pass
`Approvals.Synthetic forms`, an override that names itself as one. The digest
is kept per file (real path, device, inode, size, modification time): hashing
qemu costs a noticeable fraction of a second, and suites build hundreds of
routes. Evidence: `qemu_approval_test.ml`. The devcontainer's qemu at the
table's `-cpu` gets its row's forms and runs a native narrowing bitwise,
launching the hashed path; the same version and `-cpu` with another digest,
the same binary at VLEN 1024, and no `-cpu` get none, and an artifact with
`narrow_v` is refused on the first two. Approving by version and `-cpu` alone
admits the other digest; ignoring the `-cpu` offers Zvfbfwma forms to suites
whose `-cpu` lacks the extension, which then trap; launching by name records
`qemu-riscv32` instead of the hashed path.

The encoder profile is derived from the same forms: the Zvfbfwma profile only
when a selected form needs Zvfbfmin. An approved form at a shape no native
form takes (a single register's lanes, a tail) stays expanded, records
nothing, and leaves the profile alone. The profile is for encoding only: the
qemu route launches on the executor's exact `-cpu` as given, never the
profile's (`Rv32_profile.qemu_cpu`, VLEN 128), and the harness records the
`-cpu` each process ran on (`qemu_cpu_test.ml`: at VLEN 1024, with and
without a native form; deriving it from the profile turns both into VLEN 128).
Widening is approved nowhere, so loads
stay expanded; the RVV and VME RTL and MPACT m3/m4 approve `narrow_v`.
Approvals name a binary, so each host's archive needs its own rows: the RTL
cores and qemu give the same probe golden on aarch64 and x86-64 and have rows
for both, while MPACT's x86-64 build computes with the host's floating point
(a negative NaN for an invalid operation) and is approved for nothing. A test
that prints forms per configuration therefore names the RTL cores, not
MPACT.

Measured on the RVV RTL core (`rtl_test.ml`): residual add bf16->bf16 2x160
under register groups of four went from 1,916 to 1,135 cycles over its two
invocations. The change is all in the narrowing kernel, which drops from about
1,174 to about 393. The 1x67 case went from 686 to 530 and the 1x33 case from
402 to 324. The single-register runs are unchanged to the cycle, since
legalization expands exactly the sequence the lowering would have emitted.

With the narrowing copy folded into the add, the bfloat16 residual add is one
kernel. Its windows, traced on the RTL core under the approved native forms
(the traced build has the fast build's approvals), were 739 / 294 / 146
cycles (2x160 / 1x67 / 1x33): a trip was the serial chain of two `vle16.v`,
the widening `vzext.vf2` and `vsll.vi` each, `vfadd.vv`,
`vfncvtbf16.f.f.w` and `vse16.v`. The widening stays integer: no executor
is approved for `vfwcvtbf16`, and it would cost no less. Admitting bfloat16
accesses to the unroll's light bodies interleaves two trips: 599 / 266 / 132,
997 summed, every bitwise run and every other Coral figure unchanged or
lower.

Evidence: `bf16_admission_test.ml` covers each configuration's offered forms,
an unqualified binary's empty set and refusal, and a native narrowing through
the standard image path under the derived profile on adversarial inputs,
bitwise. The mutation that admits by extensions instead of approvals lets the
unqualified binary through. Under qemu, `bf16_lanes_test.ml` stores every lane
of the m8 (32) and m4 (16) narrowing, and a 33-element output (a group and an
expanded tail), through the route's emission into a buffer flanked by sentinel
halfwords; the `Bf16_short_vl` mutation (the m8 store at VL 31) leaves lane
31's sentinel.

### Zvfbfwma's multiply-add, by approval (2026-12-06)

`Rvv_contraction.Mac` names the bfloat16 multiply-add: `Widened` (the
integer widening above and `vfmacc.vf`), `Wmacc_vf` (`vfwmaccbf16.vf` on B's
row as loaded, A's scalar `lhu`, `or` with 0xFFFF0000 held in `s5`,
`fmv.w.x`) and `Wmacc_vf_flh` (the same, A's scalar by Zfbfmin's `flh`,
which NaN-boxes it). `Rvv_contraction.mac` picks one per product: a Zvfbfwma
form only for bfloat16 operands under `Fused_sequential` with A not streamed
(the ring owns `s5`), and only where the forms the route was given hold
`Wmacc_vf` (and `Flh` for the third). The k steps run at e16 m4, B's element
width, whose VL equals e32 m8's at every VLEN (the same SEW/LMUL ratio); the
zeroing, the epilogue and the stores keep e32 m8. B's rows load into v0 (a
pair's second into v4), outside every accumulator's group.

The three store the same bytes: a bfloat16 product is exact in binary32 and
each is added to the accumulator with one rounding, so the fused widened step
and the Zvfbfwma one are the same operation; every NaN they produce is the
canonical 0x7FC00000, and a product of no k steps moves C's words bit for bit
(a payload NaN, a signaling NaN, -0). So does the interpreters' model of a
helper (`Mir_contract_model`) for a binary32 C seeded by itself with no
epilogue: it copies the words rather than reading them through a host float,
which quiets a signaling NaN (`test/machine_view_call/contract_model_k0_test.ml`).

The choice is made where the helpers are generated
(`Rv32_mir_route.helpers`), from the executor's approved forms, not recorded
in the descriptor: helpers are regenerated for each image, so a product
replayed on an unapproved executor gets the widened function rather than a
refusal. The forms a helper uses are returned beside the modules
(`Helpers.bf16`), once the function's text is checked to hold exactly the
forms its variant predicts (`emitted_bf16`, read from the mnemonics). They
are admitted against the approvals with the artifact's own (`admit_bf16`)
and select the encoder profile (`image_profile`: the Zvfbfwma one when any
is used). The figures below were taken before the
traced builds had rows, so they are `mcycle` across the call.

Measured on the RVV RTL core (bmm, `Fp32_contracted`, `mcycle` across the
call, operands in DTCM; RAM in brackets): 1x640x65 binary32 20,313 [26,099],
bfloat16 widened 22,260, `Wmacc_vf_flh` 15,358 [21,144]; 2x4x1024 3,058
[4,498], 4,151, 2,647 [4,055]; 3x4x96 489 [678], 623, 457 [646].
`Wmacc_vf` without `flh` reaches 18,888 / 3,452 / 568: at a small K the
three-instruction box of A's scalar, repeated per column tile, costs more
than the multiply-add saves. MPACT m3 is approved for `wmacc_vf` but not
`flh`; the RTL for both. On the VME RTL core, contracted, against the
widened function: bmm 3x7x29 K=63 13,667 to 8,356 cycles, linear 9x32 K=64
11,079 to 9,238, and the same linear with B prepacked 6,300 to 3,883
(`vme_test.ml`).

Evidence: `test/machine_rivet_riscv32_mir/wmacc_test.ml` (qemu at VLEN 128
and 1024: the selection; 108 products, row and column tails, pairs, B by
rows and by columns, batched, seeded, biased by row and by column, each
bitwise `Contraction.eval` under all three variants with the same bytes; raw
NaN rows; K = 0 seeds; the unboxed-scalar mutation caught, and `flw` in place
of `flh` fails every product) and
`test/machine_rivet_riscv32_coral/wmacc_route_test.ml` (the forms and profile
per configuration and policy, bitwise on MPACT m3 and the RTL).

### A bfloat16 C (2026-12-08)

A descriptor whose `c_format` is `Bf16` (a Linear or bmm whose narrowing
copy was folded into it) has the RVV function write C's halfwords directly.
C's strides stay in elements and every byte offset takes `Contraction.c_bytes`
(two): the rows and columns, the batch advance, the ring's C blocks and
`Transfer_plan.c_row_bytes`, which the DMA beat checks read. A seed loads at
EEW 16 into the upper half of its accumulator's group (`vle16.v`, or
`vlse16.v` at a column stride) and widens into the group (`vzext.vf2`,
`vsll.vi` by 16), as B's bfloat16 rows do. Before each store, after the
epilogue, the accumulator narrows by integer operations alone, so any Zve32f
core runs it and no approval is needed:

1. `vmfne.vv` marks its NaN lanes in v0, at e32 m8;
2. at e16 m4 (the same VL), `vnsrl.wi` takes the high halves into v4, `vand.vi`
   keeps their last bits, and `vadd.vx` adds 0x7FFF;
3. `vwaddu.wv` adds those to the whole words, and `vnsrl.wi` takes the high
   halves again: round to nearest even;
4. `vmerge.vxm` puts 0x7FC0 in the NaN lanes;
5. `vse16.v` (or `vsse16.v`) stores them, and e32 m8 is restored.

Where the executor is approved for `Narrow_v`, the function narrows with it
instead (`Rvv_contraction.module_ ~narrow_v`): e16 m4 once, then per
accumulator `vfncvtbf16.f.f.w` into v4 and the store, then e32 m8. The probe
found it bitwise on every class, NaNs canonical as above, so the bits are the
same; the route adds `Narrow_v` to the forms it predicts and admits. On the
RTL core bfloat16 2x4x1024 went 4,929 to 3,745 cycles with operands in RAM
(Coral's kernel 4,335) and every bfloat16 shape measured 10-30% faster. The
function also saves, and loads constants into, only the callee-saved
registers its body names (10-15 cycles a call), and it first moves each of
those to a caller-saved temporary (t0-t6, then a0-a7) the body never names:
generated once to see which registers it uses, then again renamed, so a
small product saves none. On the RTL core every measured matmul shape got
7-13 cycles a call faster, bitwise (bfloat16 1x1x1 99 to 86 in the DTCM,
binary32 85 to 73).

B's group (v0-v7) is free once the steps are done, and the constants live in
t1 and t2, free past the epilogue. The fixup matters only for a NaN the core
did not compute: arithmetic gives the canonical binary32 NaN, whose rounded
high half is already 0x7FC0, while an untouched seed's payload NaN may round
into another value (0x7FFFFFFF would give -0). The matrix engine's functions
refuse a bfloat16 C (`Kernel_refusal.Bf16_c`), `Select.supports` refuses it
for Zvt, and `Rv32_mir_coral.route` offers `bf16_c` only on a configuration
without the matrix engine, as it does the epilogue. On the scalar core the
expansion writes C, rounded to binary32 and then to bfloat16. A fused
bfloat16 product has no expansion there, so it is refused as before. The
expansion is narrowed to binary32 again afterwards, which a plan holding
vectors cannot be (precision is chosen before vectorizing), so such a plan on
the scalar core is refused (`Ssa_precision.vectorized`), not raised.

Evidence: `test/machine_rivet_riscv32_mir/bf16_c_test.ml` (qemu, raw
halfwords with sentinels: both operand formats, both numerics, zero and
widened seeds, padded rows, columns two apart, batches, a bias by column and
by row, a one-row pair and paired tiles, `k = 0` with a payload NaN seed, and
the linear and bmm bundles in place) catches C's rows in four-byte elements,
the batch advance in four-byte elements, a seed not widened, a truncating
narrowing and a missing NaN fixup.
`test/machine_rivet_riscv32_coral/bf16_c_route_test.ml` runs the same bundles
on the vector, matrix and scalar cores, bitwise, and the scalar core's
fused-versus-ordered discriminator. Writing C in place rather than through a
binary32 scratch and a narrowing loop (RTL cycles, the route's capability
switched off to measure the scratch path): on rvv-core-mini-highmem-axi,
fused 10,551 -> 8,757 (binary32 linear 9x32 with bias), 11,444 -> 7,618
(bfloat16 linear 7x29 with bias), 18,634 -> 8,792 (bfloat16 bmm 3x7x29);
ordered 14,965 -> 13,187, 14,801 -> 10,973, 31,563 -> 21,736. On the scalar
core, about 1% less (8,680,101 -> 8,633,515 for the ordered bmm). The matrix
core is unchanged.

## A whole model on the RTL (stage 7)

`bin/machine_rivet_coral_model` (manual, built where the RV32 encoder is)
runs every invocation of a `.pt2` as one image on a Coral configuration,
tensors in the configuration's RAM, outputs bitwise against the binary32
oracle, cycles per invocation. test_convnext2 is the downloaded model whose
tensors fit; on `rvv-core-mini-highmem-axi` (Fp32_ordered, Zve32f,
`--contractions`) its 106 invocations take 285.8 M cycles, bitwise, in 3.7
hours of simulation; the loops-only run did not finish in four hours. The 9
products (37.0 M multiply-adds) take 85.1 M cycles, 30%: 0.87 ops/cycle,
against 4-7.5 for the same functions over DTCM, so operand placement, not
the kernel, bounds them there (the DMA staging of stage 5 is the subsystem's
answer; this core has no DMA). The other 70% is invocations with no
product: the depthwise 7x7 convolutions, the norms and GELU. The next gain
is there, not in more matrix-engine work; tile residency across operations
and epilogue fusion wait until a product dominates a profile.

## Prepacked weights (stage 5.3)

A Linear's (or a 1x1 convolution's) weight is B with strided columns: each
`vlse32.v`/`vlse16.v` element is its own access, which is why a linear runs
at half a bmm's rate. `Ssa_prepack` rewrites, after planning, every
`Contract` whose B is a bundle constant with strided columns to read a new
input buffer, B packed as [batches, k, n] with contiguous columns (one
batch when B's batch stride is 0), and drops the source buffer when nothing
else reads it, so the weight is not bound twice. `Mir_model.prepare
~prepack` (default off) names each packed copy an edge past every edge of
the bundle, one per source and packing whatever buffer ids the kernels
used, and `Context.create` builds it once from the source constant's bytes,
before any invocation; the planning summary is taken over the packed
program, whose digest it binds. The packing is keyed by source edge,
format, batches, k, n and the source strides; the target (Zve32f) and
numerics are the model's, so they need no key of their own. A wrong
packing order goes red on the interpreters (`prepacked weights`). Evidence,
all bitwise: qemu over binary32, bfloat16 and 1x1-convolution weights; the
VME core, contracted (RVV function), linear 9x32 K=64 9281 -> 4961 cycles
(1.87x), tails 1.58x, bfloat16 1.73x; the subsystem with tensors in SRAM
under the staging rule (which, B now contiguous, stages only A) 18912 ->
13242 (1.43x) and 1.29x, so 36505 -> 13242 (2.76x) against reading the
strided weight in place. Activations are not packed: an input B (a bmm's)
stays as it is.

Staging is bounded by DTCM. A staged panel is `.bss` of the function, which
the image places in DTCM, so an operand larger than DTCM would make the
image fail. The Coral image therefore gives all of its generated functions
five eighths of the DTCM for panels (the stack, the staging area and the
program's data keep the rest), shared in the order the image builds them,
and `Rvv_contraction.within` cuts each function's staging to what fits, B
before A; with the budget lifted, a Linear of 200 rows at K=64 makes the
image refuse (55360 bytes of DTCM needed, 28608 available).

A is then streamed rather than copied whenever its rows are contiguous
(`Stage.Mode.Streamed`): blocks of rows through two DTCM halves, the chain
of block j + 1 started once block j has arrived and before block j's
product, into the half block j - 1 used, so the copy runs beside the
product. The loop order becomes blocks, column tiles, row groups; B, copied
once, is read from DTCM by every block. A block is the fewest rows, a
multiple of a k step's rows, whose bytes are whole beats, times as many as
the halves hold. The ring has two obligations, each a mutation the
subsystem catches: wait for a block before reading it (`No_ring_wait`) and
fetch into the other half (`Aliased_ring`). The ring's source is a buffer
base, which every Coral layout aligns; a misaligned one or a chain error
executes `unimp`. `in_sram` now also copies a contiguous B that more than 16
rows reuse. On `subsystem-vector-normal`, operands in SRAM, the weight
prepacked: linear 192x32 K=128 554842 -> 226815 cycles (2.45x), 2.83 -> 6.93
ops/cycle, against the DMA suite's hand-built resident-B kernel at 9.3
(which packs A for its block and copies C out by the DMA; the generated
function stores C from the core); linear 200x16 K=64 457172 -> 148565
(3.08x). With A streamed the staged copy is no longer the only chain, so
the copy-not-waited check runs over a staging of B alone.

The RVV function reads a row group's A values through one pointer and
immediate offsets when the last row's offset fits a load's 12 bits (rows of
at most 1023 bytes for three rows), saving two `addi` a k step. The figures
above predate it; after it, on the VME core: bmm 1x9x32 K=64 4874 -> 4678
cycles (7.88 ops/cycle), linear 9x32 K=64 prepacked 4961 -> 4765, bfloat16
linear contracted 12738 -> 11226 (16.4x the loops); on the subsystem the
streamed 192x32 K=128 226815 -> 218311 (7.20 ops/cycle). Products bound by
SRAM move by a cycle. What is left against the suite's 9.3 is mostly the
vector unit's own rate at m8 (three `vfmacc.vf` a k step) and C's stores to
SRAM, which the suite's kernel hands to the DMA.

## Transfer plans and their model (stage 5.1, 5.4)

Staging is a plan, not a rule inside the generator. `lib/coral_transfer`
(pure: no Rivet, no simulator) holds `Transfer_plan.t`: A in place, copied
whole into a DTCM panel, or streamed by blocks of rows through the ring; B
in place or copied. `check ~budget d` is the only way to a `Witness.t`: it
refuses a copy past one DMA transfer, a streamed A whose rows are not
contiguous, a block that is not a positive multiple of the fewest rows whose
bytes are whole beats (and of a k step's rows), and panels past the DTCM
given (`Refusal`, typed). `Rvv_contraction.module_ ?plan` takes only a
witness, and refuses one checked for another descriptor. The Coral image asks
its `transfer` chooser for each generated function's plan within what the
functions before it left of the five-eighths budget, checks it, and makes a
refusal an error rather than a silent fallback. `candidates` offers every
plan worth ranking (B in place or copied; A in place, copied, or streamed by
the largest block the rest holds), the in-place one always among them.

Whether the DMA may be used at all is the route's `dma` option
(`Rv32_mir_coral.Dma.t`, `Allowed | Forbidden`, default `Forbidden`): the
standalone cores and MPACT have no DMA engine, so their images read every
operand in place, and an image built that way runs unchanged on MPACT (a fast
functional gate) and the RTL (cycles). `Allowed` takes `Transfer_model.choose`
for each function and is refused up front on a configuration with no
DMA-reachable region; `transfer`, a rule of one's own, excludes it.

`Transfer_model.predict` times a plan on the subsystem and `choose` takes the
cheapest candidate, replacing the old staging rule. Each k step of a row
group costs the longer of its vector work (per row, a fixed part and a part
per four lanes) and its loads (A's values, B's row by beats when contiguous
or by elements when gathered, each rate by where the operand is), since the
two overlap, plus the step's scalar instructions; each group stores C by
beats; copies run by the DMA alone first; a streamed A's later blocks move
beside the block before, costing what it does not hide and, when the product
reads B from SRAM, a contention per byte (the SRAM term stage 5.1 asked for).
The structure came from the measurements, each fix forced by a residual: a
strided B copied to DTCM still gathers there (`b_element_dtcm`); A's SRAM
latency hides behind a longer ordered step and does not behind a short tail
tile, which an additive model cannot say and a `max` can; B and C cost by
beats, so a 8-lane tail tile is not priced as a full one. The rates are
fitted by Nelder-Mead on relative error to 85 plans of 16 shapes
(`test/machine_rivet_riscv32_coral_transfer`, five hours, `make
coralnpu.transfer.runtest`, manual), the DMA's own rate and start held at the
DMA suite's.

The model's own error is not what stage 5.4 bounds (see below), but for the
record: the worst plan is off by 8.8% in the fit, 9.5% against the function
after its k loop was pipelined (the rates were fitted before; a refit does no
better); left out a shape at a time it is 6.1% at the median shape
and 19.1% at the worst, an ordered shape (five of the sixteen are ordered,
too few to pin their rates down). Two earlier held-out sets were spent on
finding the structure, which is why the final figure is a cross-validation
rather than a fresh set. Since the plans gained B shared and C by the DMA
(the overlay work) the suite measures 169 plans with the same rates, not
refit: the worst is off by 19.2%, and the chooser misses the measured best
on two of the sixteen shapes, by 9.0% and 10.1% (the v0.0.12 refit below
answers it). Before
that, as a chooser it did what it is for: under the
fitted rates it picked the measured best plan on all sixteen shapes (in the
fit; on the two held-out sets, before they joined it, the best or within
5.7% of it).

v0.0.10 put the vector and tile accesses to external RAM on TileLink-UL, so
the SRAM terms moved. Five rates (A's value, B's beat and element, C's beat;
B's row stays zero) are refitted to the 26 plans of the three-shape CI cut
only, not the full grid: worst error 11.2% there, and the best plan chosen
for each shape. The other rates were the v0.0.5 fit.

v0.0.12 reads a strided B in place from SRAM about three times faster
(`linear 48x32 k64`, A and B in place: 194k cycles to 62k), and against the
v0.0.10 rates the 169-plan grid was 427% off at worst. Every free rate is
refitted to the whole grid (`make coralnpu.transfer.full.runtest`, about
2.5 hours on v0.0.12): worst error 12.3%, the measured best plan chosen on
fifteen shapes and the sixteenth within 1.0%; left out a shape at a time,
7.5% at the median shape and 23.5% at the worst, an ordered one. Refitting
`b_element_sram` alone (7.8 to 1.0) leaves 14.9% and five shapes off their
best by up to 1.2%, so the whole refit is taken. It moves weight between rates
the grid barely separates: a group's own instructions go from zero to 231
cycles while C's beat drops from 2.9 to 0.4, and a fused row's fixed vector
part and the contention go to zero. Small products, outside the grid, now
read in place rather than staging; the SoC suite's 9x32 k64 and 7x29 k63
had measured staging 0.91x and 0.92x as fast as reading in place, and now
take the in-place plan.

Since a contraction writes C in place (no copy nest after the helper), the
same rates are 31.5% off at worst on the grid, every chosen plan unchanged.
A refit to that grid reaches 16.7% but misses the measured best on four
shapes, by up to 3.8%, and swings the same weakly separated rates back (a
group's instructions to zero, C's beat to 2.9), so the rates stay: the
chooser is what the model is for.

The evidence stage 5.4 asks for is the DMA suite's committed rates
reproduced through the generated path, and it is a kernel-to-kernel
comparison: `kernel_test.ml` (beside the subsystem suite) calls the
generated function alone, A, B and C in SRAM, from a caller handed the slot
table, at the suite's resident-B shape (M=192, W=32, K=128, binary32,
fused). Under the plan the model chooses (B copied by the DMA, A streamed by
three rows, C stored by the core) it takes 186304 cycles, 8.44 ops/cycle,
bitwise; the suite's kernel at the same geometry (`gemm_rvv_float.t`, B by
the DMA alone, C by the core) takes 186003, 8.5: within 0.2%. Both in place
it takes 526546 cycles, 2.99, against the suite's direct 527868, 3.0. The
suite's faster variants (B shared with the core's copy, C out by the DMA:
9.0 and 9.3) are geometries the generator does not produce. The earlier
figure of 7.2 ops/cycle was a whole program's, which also copies C out of
the contraction's scratch buffer. Reaching it took the k loop pipelined as
the peak kernels' is: k steps in pairs, the next step's A values loading
into a second register set (fa3-fa5) while the current step's multiply-adds
run, A's pointers advanced once a pair, the last one or two steps peeled so
that no load reads past A's last step.

## Integer contractions (stage 6.4)

`Contraction.Element.I8 { a; b }` names 8-bit operands, each signed or not;
C is a 32-bit signed integer and the sum exact, so the numerical requirement
does not apply and any order computes it. `make` refuses a k at which the
largest products' sum could pass 2^31 - 1 (`Overflow`: 131071 signed by
signed is the last k accepted). The selection sends an integer product to the
matrix engine when the core has one (`integer_on_matrix`): unlike binary32
and bfloat16, nothing in the engine's rounding stands in the way.

The RVV function loads A's value with `lb`/`lbu` into an integer register
(t1, t2, s4, free when the group's rows share t0, which an integer A with rows
under 1 KiB always does), B's row with `vle8.v`/`vlse8.v` into v6, the top
quarter of v0's group, widens it with `vsext.vf4`/`vzext.vf4` and adds with
`vmacc.vx` into 32-bit accumulators: no INT16 intermediate, so no bound is
needed beyond `make`'s. The Zvt function multiplies four k steps a tile
multiply at e8 m1, their slices two registers apart, zero past k, with
`vtmms` for a signed A and `vtmmu` for an unsigned one, `altfmt` for a signed
B, and stores the 32-bit accumulators under the binary32 configuration.

No recognized loop nest is an integer product, and no downloaded model is
quantized, so the functions are reached directly: a caller module hands them
A, B and C from the slot table (`int8_test.ml` beside the qemu and the Coral
suites). Under qemu all 32 cases are exact (four sign pairings, B contiguous
and strided, two shapes with tails, VLEN 128 and 1024) and A's row stride
mutation is caught; swapping sign and zero extension turns all 32 red. On
the RTL both functions are exact for every pairing (`vtmmu` with `altfmt`
included): at 32x32 K=64 the vector unit takes 12855 cycles (10.2 ops/cycle)
and the matrix engine 5907 (22.2), at 19x29 K=61 8.8 against 16.2.

## The DMA suite's kernels in the libraries (stages 4.1, 5.1)

The peak suite's GEMM and tile kernels and the DMA suite's RVV block emitters
moved into `lib/coralnpu_kernels` (`Peak_kernels`, `Dma_block`; no coral-isa:
the harness's `build_with ~extensions` takes the Zvt encoder from its caller)
and `lib/coralnpu_kernels_zvt` (`Peak_zvt`, with the encoder and `build`); the
DMA-fed multiplies and their model followed (`Dma_gemm`, `Dma_model` in the
Zvt library, since they emit tile kernels), their geometry types as pure data
in `lib/coral_transfer` (`Dma_geometry`). The suites re-export every module
under its old name, so their byte baselines are unchanged. `Dma_model` gained
what stage 5.1 asked of it: `variants` returns a typed refusal (`Rows`,
`Nothing_fits` with the least DTCM any variant needs) where it returned `[]`;
`~a_row_major` ranks the row-major geometry where resident B's applies, as an
activation arrives; and the core's stores of C contend with a chain carrying
C's other rows (`store_contention`, above). It is within 0-5% of every
measured run but split K's small RVV steps (+6%), as before. The modules keep
`int` extents and no interface: every caller is a suite whose byte baseline
pins their code.

## The suite's resident-B geometries, generated (stages 5.2, 5.4)

Stage 5.4 asks the generated path to reproduce the suite's committed rates
within `Dma_model`'s recorded error (0-5%) for every geometry the model
picks. For the binary32 resident-B shape on the 32 KiB SoC the model picks B
shared and C out by the DMA, so the plan gained both. `B.Shared`: the chain
copies B's head while the core copies the rest, three quarters in 256-byte
trips of two e8 m8 groups, as the suite's `b-shared` prologue. `Out.Dma`
(with A streamed, C's rows contiguous and all of C whole beats, else a typed
refusal): a ring half holds a block's A and then its C, the core stores the
block's C into its half, and the chain started before block j's product
also carries block j - 1's C out of the other half (a second descriptor,
from the second block on); a last chain carries the last two blocks' C out.
The model prices the shared copy and C's DTCM stores from the suite's rates
(the core's copy 2.42 B/cycle, the DMA 1.03 beside it; a DTCM store a beat a
cycle, unmeasured) and picks, at 192x32 K=128, A streamed by three rows, B
shared, C by the DMA, the suite's pick.

`kernel_test.ml` runs every candidate there, bitwise, and catches two new
defects (the core's share of B not copied; C carried out of the half being
computed). Against the suite at the same geometry: B shared, C by the DMA
170634 cycles against 168368 (1.3%); B shared, C by the core 177041 against
175628 (0.8%); B by the DMA, C by the DMA 179896 against 178743 (0.6%); B by
the DMA, C by the core 186304 against 186003 (0.2%). Both in place, 2.99
ops/cycle against the direct control's 3.0.

## The matrix engine's bfloat16 pair (numerics `Paired`)

The earlier probe showed `vtfmm.alt` at tk = 2 agrees with neither ordered nor
fused rounding, and four hand-picked candidates could not tell what it does
instead. Random bfloat16 data over wide exponents on the VME RTL (v0.0.5) can:
a tile multiply from a zero accumulator rounds the two products' sum **to
odd** in binary32 (truncated, last bit set when anything was cut off), and
with a nonzero accumulator that pair sum is then added to it **to nearest**:
`acc <- RNE (acc + RTO (p0 + p1))`, each product exact. At exponent spread 12 a single
rounding of the three terms to nearest (what the probe's cases allowed) is
wrong on 213 of 1024 cells at k = 4, and rounding the pair to nearest on 307
at k = 2; the rule above is bitwise on all 1024 at both, and on 32x32 k64
and 19x29 k61 with partial tiles. A result does not depend on its neighbours
(a cell run alone gives the same bits). Found by sweeping `1 + small` with the
small product's depth and bits known: the added bit below the result's last
set it however far down, and the bits above were truncated.

**Release v0.0.8 changed the accumulate.** The pair sum is still
rounded to odd, but it is now added to the accumulator **to odd** too:
`acc <- RTO (acc + RTO (p0 + p1))`. Upstream, `zvt_pe_block.sv` forces the
round-to-odd mode for a multiply whose source format is not binary32
(commit "Sync backend updates", "zvt's accumulator use ROD when fp sew <= 16").
On the RTL it is bitwise over random bfloat16 data of exponent spread 0 to 12,
seeded and unseeded, at k = 4, 8 and 64 (12,288 cells), and none of the twelve
alternative roundings of the three terms is; the v0.0.5 to v0.0.7 rule, nearest,
matches 920 of 4096 at k = 64. A result's last bit is therefore sticky: it is
odd whenever the exact sum was not representable. The v0.0.7 emulators still
follow the older rule.

`Contraction.Numerics.Paired` names it (bfloat16 operands only; a last odd
step adds one product; a zero sum is +0, the engine's adder never gives -0,
measured with seeds and products of both signs), `F32_math.add_odd32` computes the pair sum (checked
against exact integer arithmetic over 400,000 pairs, 143,346 of which
rounding to nearest gets wrong), and `Select` sends it to the matrix engine,
or to the planned loops on a core without one (the vector unit has no way to
round to odd). `Zvt_contraction` emits it: e16 m2 with `altfmt`, two k steps a
multiply, slices four registers apart, a last odd step's second slice zeroed.
`bf16_pair_test.ml` runs it on the RTL against the reference, with the
partial-tile and swapped-operand defects caught. No policy produces `Paired`
from a model yet: ordered and contracted are the only source policies, so a
recognized bfloat16 product stays on the vector unit until a policy grants it.

## The matrix engine's bfloat16 function at block rate (`Zvt_packed_contraction`)

`Zvt_contraction` loads two slices of A and two of B for every tile multiply,
one tile at a time: 16.6 ops/cycle at 64x64 K=128 with A row-major, 30 with A
transposed, against a 150 peak, issue- and load-bound. `Zvt_packed_contraction`
instead reuses the suite's `Tile_gemm.block_items`: two tile rows by two tile
columns, the next step's slices loading while the multiplies read the current
ones, so a multiply costs about one load. Those blocks read A and B packed per
tile, k-major, the two tiles of a row or column side by side; the function
packs them itself, B once a batch and A a block of 32 rows at a time (a tail
in blocks of at most 16, k taken to a multiple of four with zero steps, which
add nothing to a pair), into `.bss` panels of its own. The ABI is the other
functions': three addresses, one symbol.

Where the time goes is measured by skipping one phase at a time (32x32 K=64, 4770 cycles: packing A 2620, packing B 830, the blocks
1200 against 873 at peak). Packing A from a row-major matrix is a strided
load, and none of Zvt's 22 instructions transposes. Read with coralview on the
VME RTL (`commits`, `memory` over a `--trace_file` run), a strided
load is one 4-byte TCM read a cycle, a request per element, and the next k
step re-reads the same words: 41 cycles for 32 elements of `vlse16`, 64 times
for 2616 of 4770 cycles. Where two k steps share a word (rows a whole number
of words apart, k adjacent) one `vlse32` brings both, and two `vnsrl.wi` (0
and 16) split them into the two slices: 45 cycles for two k steps, packing
A in 1680 cycles, 32x32 K=64 from 3933 to 3003 cycles (43.6 ops/cycle). That
is the LSU's one request a cycle; going lower means overlapping the packing
with the multiplies. Rows an odd number of elements long are not word
aligned and keep the slow path (14-18 ops/cycle at K=61 and 33). An operand whose k rows are contiguous runs of the
tile's indices is not packed at all: the blocks' loads advance by the row
pitch instead of 64 bytes (`block_items ~a_pitch ~b_pitch ~b_pass`), so B as it
is, and A when it is kept transposed, are read in place. That needs k a
multiple of four (a zero step is not in the operand) and leaves the blocks
reading a few k rows past its end. With both in place and the operands in
DTCM the function runs at 99.8 ops/cycle (32x32 K=64) and 104.5 (32x64), the
suite's best DMA-fed BF16 rates (91-113), bitwise against the paired
reference; with A row-major and packed, 33 at 32x32 K=64. Operands in
SRAM cost the core a read each (coralview `axi`: the load unit issues one
16-byte read at a time, one every 4 cycles, 4 bytes a cycle, with no
overlap with the multiplies), so 32x32 K=64 with A in SRAM runs at 62
ops/cycle, A and B 45, with C stored to SRAM too 33.5; 192x32 and 192x64 at
K=128 with everything in SRAM 42.8. Staging them is bounded by the DMA's
1.14 bytes a cycle (the core's copy 2.42): an A block streamed by the DMA
is slower than the core reading it in place unless N is above about 90, and
C stored by the core costs 4 bytes a cycle, a fifth of the block at K=64.
The bound a staging could reach is B resident in DTCM with A and C in SRAM:
57.5 ops/cycle at 192x64 K=128 before the copy of B (about 51 with it), 1.2x
the in-place rate, so a ring composition for this function is not built. What is built
is the copy: `module_ ~stage_b:true` copies a B read in place, rows and pitch
as they are, into a panel of the function's own by the core (6.3 bytes a
cycle, 649 cycles for 4 KB), for a B in SRAM reused by more than one block of
A. Bitwise on the RTL with everything in SRAM: 192x32 and 192x64 at K=128
42.8 -> 52.0 and 42.9 -> 52.1 ops/cycle (1.2x, as bounded); one block (32x32
K=64) loses, 33.5 -> 28.7, so the caller grants it only past one block.
A kept transposed through a model removes the packing: the layer computes the
product with its operands swapped, C^T = B^T A^T, so its output is the next
layer's k-major A. `Contraction.transpose` is that swap (the operands, M and N,
and C's strides exchanged; every numerics is symmetric in a product's
operands, so the bits written are the same), and the function accepts a C
stored transposed by running the swapped descriptor: bitwise on the RTL at
the same 99.8 and 104.5 ops/cycle as the plain layout, and 43.6 with the
row-major operand packed word-wise on either side. Which layers store their
output transposed is a layout decision for the graph, not for this function.

The typed kernel DSL gained the data this needed: `Item.bss`, `Item.zero`
(refused when negative) and `Insn.La` of a label, so a function declares its
own panels and takes their addresses (a workspace pointer argument was tried
first and dropped: it gave the function an ABI the RVV helper does not have).
`block_items` takes a label prefix so a function may hold several, and
defaults reproduce the suite's bytes.

### Granting `Paired` from a model

`Paired` is a relaxation (the result differs from the binary32 oracle), so a
policy grants it, not the recognizer: `Ssa_plan.resolve ~bf16_pairs:true`
(with `~contractions`, through `Ssa_backends.plan` and `Mir_model.prepare`)
makes each bfloat16 product the recognizer finds `Paired`; every other
product keeps the requirement of its policy. It is a flag beside
`contractions`, not a new `Ssa_numerics` preset: the presets are shared with
the Loop planner, whose interpreter has no pair accumulation, so the
comparison oracle of a granted run is the descriptor's `Contraction.eval`
(`Model_test.Custom`). Without a matrix engine the product falls back to the
loops, ordered, which is not the pair rounding: the grant means the matrix
engine's rounding where the engine runs the product.

The Coral image prefers `Zvt_packed_contraction` to the per-tile function
when every operand it packs goes by words (`fast`) and its `.bss` panels
fit what the earlier functions left of the DTCM's five eighths; an operand
read in place is read past its end, so every slot gets `overread` bytes more
room. On the VME RTL, bitwise against the reference over a model's own
operands: linear bf16 9x32 K=64 in 4236 cycles against 11130 for the same
product rounded step by step (granting nothing differs from the pair
reference, the control), 64x64 K=64 37784 against 58773 for the per-tile
function; bmm 3x7x29 K=63, with odd rows, stays on the per-tile function.

Packing A cannot be overlapped with the tile multiplies in this block loop.
The loop's double-buffered slices take all 32 vector registers (A at v8/v12
and v0/v4, B at v16/v20 and v24/v28, each a group of four), so the packing's
vectors have nowhere to live; doing it on the scalar core instead costs two
instructions an element, 4100 cycles a block against the vector path's 1680.
The vector path is itself near the load unit's bound (32 requests and the
stores of an iteration in 45 cycles; software pipelining could take 8-10%
off). Nor does re-blocking help: every element of A and B is packed once
whichever operand plays which role, so the cost per multiply-add is fixed by
N, and packing (0.8 cycle an element) bounds a product with N under about 50
no matter how the work is ordered. What removes it is a k-major A, which is
the graph's layout decision.

The image does grant the copy. It cannot tell which slot a call's B is (the
call's arguments are addresses computed in the program), so the function
checks at run time: `Stage.Outside {base; bytes}` copies a B read in place into
the panel unless its address lies in the DTCM (a subtract and a shift, four
cycles when it does). The image passes the profile's DTCM region for a product
that is `reuses_b` (B read in place, more than one 32-row block of A) and
whose panel fits what the DTCM budget has left; otherwise B is read where it
is. On the RTL, 96x32 K=64 with A and B in SRAM: 11507 -> 10588 cycles; with
both in the DTCM 6776 -> 6780, so the check costs nothing it would not save;
a bmm of 64x32 K=64 from a model is bitwise. Only a bmm's B is read in place
(a Linear's weight is packed), so the grant is for attention-shaped products.

A model-level profile (coralview `profile` over a `--trace_file` run of the
64x64 K=64 product) shows the work around the function: the runtime zeroing
the image's `.bss` (the panels included) a word at a time, B packed from SRAM
at 4.4 cycles an element (a strided word load is 140 cycles for 32 rows
there, 45 in DTCM), and the epilogue the contraction rewrite leaves, `out =
scratch + 0.0` over the whole result. The epilogue looks removable (a sum
seeded with positive zero is never negative zero, so the add changes no
value, and the contraction could write the output itself), and it is not: the
output slot is in SRAM and the matrix engine's strided tile stores there cost
more than the streaming copy from a DTCM scratch (9x32 K=64 4236 -> 5561
cycles, 64x64 37784 -> 51198, the ordered contraction 9280 -> 10605), so the
scratch stays.

## Fused streaming attention (`Zvt_sdpa`)

The generated `Sdpa` used to be refused on the VME core (its one kernel
exceeded the 8 KiB instruction memory by a few hundred bytes); with the
runtime's per-slot transfers as calls it fits and runs bitwise, too slowly at
64x64 d64 for the simulator's deadline. Its per-op composition (a paired
scores product, scale, softmax, a binary32 context product) takes 4.2 M cycles at
64x64 d64, 97% of it the generated softmax at 1,023 cycles an element. `Zvt_sdpa`
is one function per `Attention_block` descriptor (contract: the attention design
record, section on the bfloat16 streaming grant) that takes 386 k cycles there.

Layout. Q is taken 16 queries at a time (`Bq` is fixed at 16: a 16-lane row is
one LMUL 4 vector, and `Bq` changes no bit). Q, K and V rows are always staged
dense into one buffer in the DTCM before they are packed or read in place: the
staging makes the pack independent of the operand strides, gives V's block its
zero rows past the valid keys and readable bytes past its end (a V in the DTCM
needs both as much as one in SRAM), and is 4% of the run. A ragged block
pre-zeroes its panel and packs with a run-time `vl`. The scores block writes
`z` rows of 16 f32 into the tile; pass 2 overwrites them in ascending row order
with the bfloat16 `P^T` rows (row r of P lies in z rows at most r/2); the
context block reads that tile and the staged V in place and accumulates into
`O_acc` from its loaded tiles. `m`, `m'`, `l`, `a`, `s` and the masked `m'` are
one 16-lane array each in `.bss`, so the `exp` code exists once per use.
Budget at d 64, `block_keys` 32: tile 2,048, `O_acc` 4,096, Q panel 2,176, K
panel 4,224, staging 4,736, arrays 384 = 17,664 of the 20,480-byte allowance;
`.text` 7,484 of 8,192 bytes with the runtime (before the runtime's per-slot
work became calls). `.bss` is explicit zero bytes in the ELF and costs no run
time; the runtime zeroes only output and scratch slots (six instructions a
word).

The HTIF runtime (VME and the other non-subsystem cores) emits each slot's
work once as a subroutine — zero fill, direct read and write, staged read and
write — and walks the slots from three data tables (reads and writes as
address, length and a staged flag; zero fills as address and length), one
loop each with the cursor in `s0` and the count in `s1`, so its code no
longer grows with the slots. The staged copies call the direct transfers and
one shared copy loop; the refusals share one tail and every exit one HTIF
exit sequence. The calls that reach `sys` keep their return address in
`s11`, the staged ones in `s5` (free while the slot loops run). Only the
subroutines some slot needs are emitted. The kernel's
cycles are measured around the kernel call alone, so they move only by the
code's new placement (a cycle or so). The attention layer's runtime was 2,748
bytes of a bare layer's 8,740 when every slot had its own transfer loop; with
the tables it was 1,376 bytes at fastvit's shape, before the copy and exit
were shared, whose image went from
55,280 bytes (before the contraction loop) to under the 8 KiB, and the Pre
LayerNorm with RoPE layer from 10,824 bytes to under it.

The online softmax's `exp` is `F32_math.Make_fast` over `Vexpr`, the
two exact pieces as Machine IR emits them (`Vexpr.Fast`): `2^n` as the bits
of `n + 1.5 * 2^23 + 127` moved up 23 (`vfadd.vv`, `vsll.vi`), truncation as
`vfcvt.rtz.x.f.v` then `vfcvt.f.x.v`, exact for the `|x| < 2^23` its call
sites prove. Both have `F32_math.Value.exp`'s bits for every input; the
reference sequences (`F32_math.Make`, the `pow2` bit cascade and the
add-subtract truncation) stay as `Zvt_sdpa.Exp.Reference`, taken when the fast
emission refuses. Standalone over 1,024 inputs at LMUL 4
(`vexp_test.ml`): 352 instructions and 7 register groups become 90 and 6,
67,387 cycles 17,019 (65.8 to 16.6 an element), and both run bit for bit
alike, NaN payloads included, on each side of every rounding boundary of
`t = x log2 e`, at the clamps and through the subnormal results; a wrong
bias in `pow2_int` turns that red.

Its constants are `.vf` scalars (`Vexpr.emit ~scalars`): the distinct ones,
in the order built, take the caller-saved binary32 registers (ft0-ft11,
fa0-fa7; nothing else in the function writes one), loaded once at entry
(`Plan.setup`), each then the scalar of `vfadd`/`vfsub`/`vfrsub`/`vfmul`/
`vfdiv`/`vfrdiv`, `vmfeq`/`vmflt`/`vmfgt` or `vfmerge.vfm`, or broadcast
with `vfmv.v.f` where no form takes it. The same operations, the same bits.
Standalone the fast exp drops from 90 instructions and 6 register groups to
39 and 4, but only from 17,019 to 15,968 cycles: the vector unit, not issue,
bounds it.

Cost at 64x64 d64, by leaving a phase out: exp pass 88 k of 161 k (with the
reference sequences and broadcast constants 294 k of 374 k); scores 32 k,
context 29 k, normalize 18 k, the rest 16 k. The whole call is 2.32x faster
(373,821 to 161,343 cycles; 165,797 with the fast pieces alone), every
fixture of the suite bitwise and every mutation still detected; `.text` is
1,096 bytes smaller. The resident bfloat16 layers on the VME core save
27,334 cycles each (bare 229,883 to 202,549; Pre LayerNorm with RoPE 351,846
to 324,512). The lever not taken is one shared copy of the code.

Two softmax identities keep a register group free: `p`'s select on `z = -inf` is
`exp (z - ms)` with `ms = m'` and 0 where `m' = -inf`; `a`'s select on
`m' = -inf` is `exp (m_eff - mn_eff)` with both 0 there. Each equals the
oracle's select bit for bit.

Route. `Ssa_op.Attend` (Q, K, V, optional mask, O) is interpreted by
`Attention_block.eval`, refused by the C, Wasm, JavaScript and Loop backends,
lowered to the helper call `attend.<descriptor>` (`Mir_attention`, ids from
1024), and bound in the artifact as `Generated_attention`. The Coral image gives
the function what the contractions before it left of the DTCM allowance;
`Mir_model.prepare ?attention` substitutes the SSA program of a selected node.
The function's argument order is Q, K, V, O, then the mask.

## Gemma's elementwise kernels as generic fixtures

Residual add, RMS norm and tanh-approximated GELU gated by an up projection
(`Model_test.transformer_fixtures`, at the 2x160, 1x67 and 1x33 shapes Coral's Gemma
kernel programs check) are ordinary graphs, not Coral code: every target runs
them through its regular lowering (generic, aarch64, x86_64, RV32 under qemu,
MPACT, the RVV RTL core), bitwise against the binary32 oracle. The Gemma
matmuls are the existing contraction fixtures.

On the RVV RTL core (`rvv-core-mini-highmem-axi`, release v0.0.12, measured
2026-12-10), kernel cycles of the generated code (traced, `kernel` inclusive,
LMUL 4 unless noted, DTCM) against the release's hand-written RVV kernels
(their own reported cycles), 2x160 + 1x67 + 1x33 summed, bf16 meaning bf16
operands and result:

| op | generated | Gemma | ratio |
| --- | --- | --- | --- |
| residual add f32 (LMUL 8) | 586 | 531 | 1.10x |
| residual add bf16 | 997 | 701 | 1.42x |
| RMS norm f32, relaxed | 2,063 | 1,482 | 1.39x |
| RMS norm f32, strict | 2,941 | 1,482 | 1.98x |
| RMS norm bf16, relaxed | 2,559 | 1,627 | 1.57x |
| RMS norm bf16, strict | 3,393 | 1,627 | 2.09x |
| tanh GELU mul f32, approximate | 7,313 | 3,192 | 2.29x |
| tanh GELU mul f32, reference | 12,623 | 3,192 | 3.95x |
| tanh GELU mul bf16, approximate | 7,728 | 3,316 | 2.33x |
| tanh GELU mul bf16, reference | 13,038 | 3,316 | 3.93x |

The contracts differ. Gemma's tanh is a [3/2] rational clamped to [-3, 3]
(maximum error 0.0235); the approximate activation is far more accurate and the
reference one is the oracle's. Its RMSNorm scales by `1 + weight`, fuses and
reduces unordered.

The GELU gap, bf16, by instruction (`coralview commits` charged cycles).
Approximate against Gemma, 7,728 against 3,316: 918 cycles are the `mul`, a
second invocation with its own loads and stores (the bundle does not fuse it);
division costs the same (1,554 against 1,462, one `vfdiv` per 16 elements at
LMUL 4 or per 32 at LMUL 8); the rest, about 3,400, is the other arithmetic of
the GELU kernel, about 27 vector arithmetic instructions per 16 elements against
17 per 32. Those are a longer approximation, unfused multiply-adds
(`Fp32_ordered`) and clamps as compare and merge where Gemma has `vfmax` and
`vfmin`. The reference tanh's GELU kernel is 12,120 cycles against the
approximate one's 6,810: the same one division, and about twice the vector
instructions, the sigmoid's `exp` (range reduction, polynomial, the power of two
built from the integer exponent, NaN and range selects).

Matmul, op cycles (the same date and core; Gemma's from the same release's
`rvv_matmul` ELFs, A in DTCM, B and C in external RAM, bf16 with A external
too; generated `Fp32_contracted`, all operands and C in the named memory):

| MxKxN | f32 Gemma | f32 RAM | f32 DTCM | bf16 Gemma | bf16 RAM | bf16 DTCM |
| --- | --- | --- | --- | --- | --- | --- |
| 1x1x1 | 46 | 109 | 95 | 54 | 128 | 114 |
| 1x4x64 | 202 | 222 | 176 | 174 | 223 | 192 |
| 1x5x65 | 316 | 326 | 255 | 301 | 341 | 285 |
| 1x7x33 | 384 | 297 | 233 | 410 | 318 | 258 |
| 2x8x32 | 327 | 285 | 216 | 304 | 288 | 235 |
| 3x7x35 | 826 | 517 | 360 | 858 | 580 | 457 |
| 3x4x96 | 1,030 | 624 | 435 | 985 | 700 | 589 |
| 1x640x65 | 28,574 | 26,045 | 20,259 | 26,813 | 21,138 | 15,367 |
| 2x4x1024 | 4,699 | 4,444 | 3,004 | 4,335 | 4,929 | 4,032 |

The bf16 fixtures (`Model_test.transformer_bf16_fixtures`) take bfloat16
operands and give binary32 results; `Transformer_fixtures.bf16_out` stores the
result as bfloat16. `Model_test.check` stores generated tensors in each
signature's format, so neither needs a per-suite wrapping.
Residual add vectorizes (about 5x over scalar). RMS norm vectorizes its
pointwise loop (about 2.1x over scalar, 2x160 13,757 to 6,150); its ordered
sum stayed a scalar chain until the vector reduction below. Softmax and layer
norm over H, W=32 still run scalar (1.00x): they hold a local array indexed by
a varying position.

RMSNorm's ordered reduction and pointwise loop were always separate, but the
pointwise emitter read the reduction's result from a one-cell local on every
trip, and `Ssa_vector_body` has no vector form for `local.read`
(`no_vector_form:local.read` on every shape and format). Hoisting a proven
invariant local read (see the SSA design record) removes the obstacle without
relaxing the reduction: RMS norm went from 26,754 to 9,128 cycles at m1 and
the scalar code from 26,754 to 19,997, bitwise. The same hoist made scalar
layer norm over H, W=32 33% cheaper (84,166 to 56,608) and softmax 4%. RVV
ordered reduction (`vfredosum.vs`) is a separate possible strict lowering of
the remaining sum; the reference instead uses lane FMA and unordered
reduction.

The fast binary32 `exp` (the same bits, see the Machine IR design record)
took tanh GELU mul from 223,410 / 73,260 / 48,746 cycles (scalar, m1, m4,
three shapes summed) to 109,627 / 30,056 / 19,831 when measured as an option:
`exp`'s two power-of-two ladders and its add-and-subtract truncations were
most of the kernel. Machine IR now lowers only that form, so the GELU rows of
`rtl_test.ml`'s goldens are its cycles: 106,798 / 29,700 / 19,461 after the
later loop work. Scalar softmax over H, W=32 went from 474,689 to 213,975
cycles with it. MPACT m3 runs the same fixtures bitwise in `coral_test.ml`.

Profiled by instruction at LMUL 4 (2x160, 13,391 kernel cycles, twenty
sixteen-lane trips), the GELU trip spent its cycles on: `vfdiv` 1,140; spills
and reloads of groups to the frame 2,088; select masks materialized as integer
vectors 1,380 (`Vfcmp` writes `vmv.v.i` + `vmerge.vim` and `Vmerge` re-tests
with `vmsne.vi`, so each select is five instructions where `vmflt` +
`vmerge.vvm` would do); and two guarded truncations of about 50 cycles a trip
each (`vfcvt` there and back, the sign restored, the `|x| < 2^23` guard). Two
exact rewrites of the fast `exp` removed the second clamp and the second
truncation (see the binary32 SIMD design record): 18,493 to 16,363 kernel
cycles over the three shapes (13,391 / 3,449 / 1,653 to 11,851 / 3,045 /
1,467), bitwise everywhere; on the VME core generated `exp` 16x16 went from
12,757 to 8,901 cycles and softmax over C 16x16 from 70,076 to 58,028
(`vme_test.ml`). That is under the 15% the GELU trims were to reach, so
the rest is recorded rather than done: a guard-free `trunc_small` form (about
700 cycles at 2x160, 5.9%) needs a Machine IR operation every target lowers,
and fusing a comparison into its one select (660 cycles, 5.6%) is selection
work for every exact sequence, not a trim of this one.

Selecting the `.vf` forms for splatted binary32 constants (see the Machine IR
design record) removed the group spills: tanh GELU's kernel went from 16,516
to 13,452 cycles over the three shapes (11,901 / 3,098 / 1,517 to 9,599 /
2,604 / 1,249), and under the approximate activation from 10,228 to 7,253
(7,366 / 1,870 / 992 to 5,169 / 1,377 / 707), all bitwise. Its 2x160 trip
(`coralview disasm`) went from fifteen group reloads and fifteen stores to the
input load and the result store. Across the Coral suites 71 cycle figures
fell, 35 held, and 27 rose by at most 1.1%, each with fewer instructions
retired. Fusing a compare into the one select reading it (the 660 cycles
recorded above) then took GELU to 12,672 (8,999 / 2,484 / 1,189) and 6,759
under the approximate activation (4,789 / 1,301 / 669).

Residual add 2x160 at LMUL 4 after the addressing and loop work: 612 cycles
at the start; carrying pointers in one-loop kernels and folding their start
(`Mir_offsets`), 593; one 320-element loop (`Ssa_opt_collapse`), 568;
two interleaved copies a trip (`Ssa_opt_unroll`), 448, a kernel window of 397
against the reference's 350, 38 cycles per 32 elements with the memory port
63% busy (48% before). `coralview disasm` shows the interleave kept by
allocation and emission (load, load, load, add, load, store, add, store), so
no Machine IR scheduler was needed. Four copies measured 478.

The relaxed policy's scheduled sums run under register groups too: their
horizontal combine extracts lanes of a sixteen-lane group, which selection
accepted only from one register. A group's lane `k` slides down at LMUL 4 into
the group copy scratch (v24-v27, never allocated) and moves from its element 0,
so it holds at any VLEN; the first attempt, lane `k mod 4` of register
`k / 4`, was right at VLEN 128 only and the qemu suite at VLEN 1024 caught it.
Relaxed RMS norm at LMUL 4 on the RTL: 1,781 / 744 / 785 cycles (2x160, 1x67,
1x33; the first two were refused before), the golden "relaxed sums, register
groups" in the RTL suite, bitwise against the policy's own schedule on the
generic route (the policy's contract; on these inputs the relaxed sum happens
to round like the sequential one too). A wrong lane (`k mod 4`) differs at
2x160 and 1x67; 1x33's sum is too short to be scheduled.

The combine is timed inside the kernel by marker symbols. RV32 selection
recognizes each adjacent-pair lane tree (`Rv32_select_st.pair_trees`: binary32
adds over every lane of one vector, neighbours first, each extract and inner
add read once) and gives its instructions a mark in their origin
(`Mir_origin.Mark`). Asked with `~markers` (the Coral route's flag), the
emitter brackets each marked sequence with local labels `mlt_mark_<n>_begin`
and `_end`, which the Coral ELF writer keeps as local zero-size symbols, and
`coral_window --pc-range` times the code between them. The markers are
symbols only: text bytes, function symbols and coralview's per-function
profile are equal with and without them
(`test/machine_rivet_riscv32_coral/combine_window_test.ml`). On the RTL, DTCM,
the extracts and scalar tree of relaxed RMS norm took 215 of 722 kernel cycles
at m4 and 763 of 1,429 at m8 (1x128), 430 of 1,683 and 1,526 of 3,077 (2x160,
two rows), 215 of 2,133 and 763 of 3,427 (1x640): at m8 each lane's
`vslidedown.vi` of the eight-register group costs 20 to 27 cycles, so a
thirty-two-lane combine is over half of a short row.

So selection now makes each recognized tree one form, `Rv32_vop.Vfsum_pairs`:
log2 n rounds of `vslidedown.vi` by 1, 2, 4, ... and a lanewise `vfadd.vv`,
then `vfmv.f.s` of lane 0. After the round that slides by `s`, lane `2s·j`
holds the sum of lanes `2s·j` to `2s·j + 2s − 1` paired exactly as the
schedule's tree pairs them (neighbours, then those sums pairwise), so the bits
are the schedule's; a tree that pairs lanes `i` and `i + n/2` first is a
different sum (`[2^24, −2^24, 1, 0]` gives 0 there and 1 here), which is why
the order of the slides is load-bearing (the mutation `Halves_first`, which
reverses them, differs on every bit-sensitive fixture). The plan's
de-interleave (`vcompress`/`vrgather` per round) computes the same tree at a
higher cost; the slide tree needs no masks or index vectors. Scratch, which no
choice allocates: v0 and v5 for one register, the group copy and cycle
scratch v24 and v28 at LMUL 4, v24 and v0 at LMUL 8. The fixtures
(`Machine_model_test.Lane_sum_fixtures`: the pattern at every lane offset,
sixteen and thirty-two lanes, tails of one to three) run on qemu at VLEN 128
and 1024, MPACT and the RTL, bitwise against the policy's schedule. The
schedule adds its seed and tail after the tree, so a nonzero seed takes the
unchanged scalar path, and its lane counts are powers of two, so no
odd-one-out arises in the vector tree. The combine falls to 78 cycles at m4 and
144 at m8 (1x128; 13.3% and 19.7% of the kernel), 156 and 288 (2x160), and
relaxed RMS norm at m4 to 1,452 / 564 / 754 whole-run cycles (2x160, 1x67,
1x33). Still short of 1.3x Coral's 1,482 kernel cycles over those three
shapes: the kernel windows are 1,399 / 510 / 700 (m4), where 1x33's sum is too
short to schedule and runs as a scalar loop, twice the strict policy's ordered
vector reduction, and the rest is the normalizing pass and the scalar
`fsqrt`/`fdiv` per row.

Two changes outside the RMS kernel took its kernel windows to 1,271 / 483 /
341 (2,095, 1.41x Coral's): a sum the relaxed schedule leaves sequential runs
as the strict policy's ordered chunks (1x33 697 -> 347), and a repeated vector
load is shared, so `x * x` loads once and the four accumulators fit the five
free groups without a spill (2x160 1,387 -> 1,271). The remaining gap to
Coral's `RmsNormF` is what its numerics permit and ours do not: one
accumulator per 32 lanes at LMUL 8 with `vfmacc.vv` (fused, half our
instructions an element), one `vfredusum.vs` whose order the hardware picks,
a `vfmadd.vv` in the normalizing pass (its formula is Gemma's `x * r * (1 +
w)`, not ours), and strip-mined tails where ours are scalar loops. Its sum
also depends on VLEN. What is left of ours that the numerics do not fix is
the three accumulator moves a trip at 2x160 (65 cycles: the allocator steered
a result into an operand's register only for a tied operand, and `vfadd.vv`
ties none; a result carried back to the parameter it last read now takes
that parameter's register, 2x160 1,271 -> 1,239, 2,063 in all, 1.39x, with
fourteen group moves left where an accumulator's register is taken when its
result is written) and the scalar tails.

The bfloat16 fixtures run under register groups too. Sixteen bfloat16 lanes
are 32 bytes, half a group, which `Mir_vsplit` refused; a narrow integer
vector smaller than the register unit now stays one fractional slice when
every value of its type is only widened to 32 bits, so nothing fractional
lives past the widening. RV32 holds it in a whole group, loads it with
`vle16.v` at e16/m2 (`Vle_int` carries its lane count) and widens it with
`vzext.vf2` at e32/m4 into a whole group, before the `vsll.vi` by 16. No
`vfwcvtbf16` is used (m3 and m4 trap on it). Bitwise on qemu at VLEN 128 and
1024, MPACT m3 and the RTL; residual add bf16 at LMUL 4: 691 / 287 / 177
cycles (LMUL 1: 1,451 / 439 / 253), tanh GELU mul bf16 35,729 at 2x160.

bfloat16 results store from vectors too: the binary32 lanes round in int32
lanes (`vadd.vv`, `vsrl.vi`, the canonical-NaN `vmerge`), then narrow and
store as 16-bit lanes. Under groups one `vnsrl.wi` at e16/m2 narrows a group
into half a group (`Vnsrl16`) and `vse16.v` at m2 stores it (`Vse_int`); on
single registers two `vnsrl.wi` at e16/mf2 fill the low lanes of the result
and of v0, which a tail-undisturbed `vslideup.vi` by 4 joins
(`Vnsrl16_pair`). This integer sequence is what an executor without an
approved `vfncvtbf16` runs; the bundle now also folds a narrowing `To_copy`
into its producer, so the bf16-in, bf16-out figures are those in the table
above.

The strict sums reduce in order on the vector unit: `vfredosum.vs` measured
3.2 cycles an element at LMUL 4 (3.75 at LMUL 1) against the scalar chain's
15 (a hand-written probe, N against 2N trips). Strict RMS norm at LMUL 4:
2,130 / 685 / 435 cycles (from 5,755 / 1,858 / 988), 3,250 over the three
shapes against the reference's 1,464 and the relaxed policy's 3,310, bitwise.

Thirty-two binary32 lanes a vector iteration (`Ssa_target.neon128_x32`,
`zve32f128_x32`) plan and split generically: eight 16-byte slices a vector,
bitwise on generic, aarch64, x86_64, RV32 and qemu at VLEN 128 and 1024, and
the slice mutations caught at eight slices. On RV32 such a vector can live
in one group of eight registers (LMUL 8, `Rv32_mir_route.Registers.Grouped8`,
`Rv32_regs.Grouped8`): allocatable groups v8-v15 and v16-v23, copy scratch
v24-v31, cycle scratch v0-v7 (also the forms' v0, within an instruction only),
so the pool admits only thirty-two-lane vectors, whose transfers never meet a
single-register scratch (decision Q4: the two-group pool; a third group
would need a spill-slot cycle break or a scratch-free swap in the
allocator). `vl` 32 is past `vsetivli`'s immediate, so the configuration is
`vsetvli` from the reserved scratch; copies are `vmv8r.v`, spills 128-byte
`vle32`/`vse32` under LMUL 8, a lane extract slides within the group into the
copy scratch. Bitwise on qemu at VLEN 128 and 1024, MPACT m3 and the RTL for
the kernels whose forms need at most two groups at once; the others are
refused (an operand the allocator leaves in a slot, which the physical
verifier rejects, or a frame past the code model). Residual add at LMUL 8:
398 / 208 / 139 cycles, the 2x160 kernel window 343 against the reference's
350, the memory port 73% busy; RMS norm 2,098 / 678 / 431.

Register groups (LMUL 4) take binary32 residual add from 1,611 to 1,120
cycles, RMS norm from 9,128 to 8,601, tanh GELU mul from 73,260 to
48,746.

Where the residual add's cycles go (a `coralview commits` trace of the RTL run,
2x160 at LMUL 4): 25 cycles a 16-lane trip, a serial chain of `vsetivli`, a
first `vle32` (about 11 cycles to retire), a second (about 6), `vfadd` (about
7, waiting for the loads) and `vse32`. The scalar instructions (counter, three
pointer bumps, branches) retire in zero to one cycle beside it, and `Mir_offsets`
has already hoisted the address terms, so the loop body is only the vector work
and the bumps. The buffers are in DTCM. Gemma's hand kernel runs at LMUL 8,
about 17 cycles per 16 elements in a fresh trace. What it has that the generated loop lacks is
a longer vector per trip or loads overlapped across trips, not cheaper
addressing. LMUL 8 needs a 32-lane target, a register pool whose groups do not
meet the group scratch (v24-v31), and `vsetvli` in place of `vsetivli` (its
immediate stops at 31).

Reading Gemma's own kernel with `coralview disasm` (since coralview `cdefe1be`:
Rivet disassembly of an RV32 ELF, Zvt included, labelled by symbol, branch
targets as `<symbol+off>`, `--function`/`--range`/`--format jsonl`) shows it does
two things: `vsetvli x15, x0, e32, m8` (32 lanes), and a main loop unrolled by two.
The compiled f32 loop issues three loads, the first add, then the fourth load
reusing a dead source group; the source's four-load-first ordering is not the
binary's schedule. A fresh trace gives 68 cycles per 64-element steady-state
iteration. The bf16 residual-add binary spills/reloads an m8 temporary each bulk
iteration; wider groups need a register-pressure cost check. Its tail is a vector
strip-mine, `vsetvli` with the remaining count in a
register, not a scalar loop. The generated loop has none of the three. The same
tool lists the generated kernel: `coralview disasm --function kernel guest.elf`;
the ELF is a guest image of the route. `Coral_run` removes its own copy after a
run; `Rv32_mir_coral.route ~on_elf` hands each run's ELF bytes to the caller
before the simulator starts, once per run, which is the supported way to keep
one. A trace needs no hook: `--trace_file=PATH` in `Config.flags` reaches the RTL
simulator (and makes the profile load the traced build).

Since coralview `a746f9ae` (the devcontainer pin) the loop measurement needs no
hand arithmetic. `coralview loops -p rvv-core-mini-highmem-axi --elf guest.elf
--around-symbol kernel TRACE` reports the generated residual add's vector loop as
12 instructions and 25 cycles a trip (21 to 35; the first trip of each row is the
slow one), the figure derived earlier by differencing retire cycles. Also used:
`disasm --vconfig` (each vector instruction's SEW, LMUL and AVL),
`commits --vector` (the traced `vl`, `# e32,m4 vl 16`), `--annotate` (a sidecar of
`symbol+off-off label` lines), `summary` and `compare` (windows side by side; run
only against one trace twice here, so the per-instruction differences are
unchecked), and `--entry NAME` as the window start. `--entry` has no end, so the
window includes the runtime's copy-out loop after the kernel; `--around-symbol`
is the bounded form.

The 2026-11-07 review disassembled all nine released programs with coralview
`cdefe1be` (upstream HEAD when checked), finding no nonzero undecoded words, and
reran all nine on the RVV RTL successfully. The six elementwise cycle totals
above reproduced exactly. MPACT v2's RMSNorm f32 failure is an illegal
`vfmacc.vv` at `0x27d8`; the released bf16 RMSNorm traps on both m3 and m4 at
`vfwcvtbf16.f.f.v`, `0x2814`, despite their manifest advertising conversion.
Those emulator capabilities need investigation. Generic source fixtures and
tests retain no upstream-kernel references, dependencies or side-by-side
comparisons; comparison measurements belong in research records.

The wrapper's successful v0.0.9 release workflow
(`TheCBaH/devcontainer.coralnpu`, Actions run `41418885490`, wrapper `9210842`)
was also checked using `gh`. Both aarch64 and x86_64 test-job logs and published
fixture-result assets contain 27 Gemma reference-program PASS records, all on
RVV RTL variants, and zero on MPACT. MPACT's `rvv_fp.elf` passes test vector f32
addition plus scalar bf16 conversion, not the failing vector bf16 conversion.
The nine local reference ELFs and three local MPACT binaries match the hashes
in the published aarch64 results. CI verification is real but does not establish
MPACT support for these reference programs.

## Window kernels (`Rvv_window`)

A convolution whose windows do not overlap (a kernel no wider than its stride, no
padding: the stride-2 one-tap case and the 2x2, 3x3 windows) is one RVV function
in `lib/coralnpu_kernels`, vectorized over the output channels (one e32 group of at
most 16 lanes) with the weights prepacked channel, row, column, output channel. It
is not a `Contraction`: the convolution's sum is nested (per channel, an inner sum
over a kernel row's columns, folded into the rows, folded into the channels, each
seeded `+0`, products rounded one at a time, the bias last), and a flat tap sum
rounds differently, so the descriptor path would be wrong where the nesting
matters. The fixture is `test/coral_window` (nested oracle 1, flat contraction 0);
`test/machine_rivet_riscv32_coral` runs the kernel on the vme-core-mini-axi
emulator bitwise against the Loop oracle over several windows, and a kernel that
adds every tap into the output sum goes red there. Padding is a skipped tap in the
reference, not an added zero (a weight of infinity on a padded tap leaves the
output finite), and average pool sums rows then divides once, by the kernel area
or, without `count_include_pad`, the clipped window; pins sit beside the fixture.
Overlapping windows, padding and the matrix engine's window form are open.

## What is left open

The suite's geometries beyond resident B (B by column panels with A
resident, split K) are not generated: a contraction whose B does not fit
DTCM is read in place. The matrix engine's bfloat16 multiply is generated for
operands already in memory but not yet with the DMA schedules, which are the
vector unit's, and no policy yet grants `Paired`. Integer operators wait for a
quantized model to recognize.

## A granted attention layer

A granted bfloat16 `Attention_layer` is one invocation whose body holds paired
products, one `attend.<descriptor>` call and generated loops (norm, bias,
rotation, bfloat16 copies, epilogue). Resident its image is past the 8 KiB
ITCM, so on the subsystem the route's ITCM retry makes **each attention
function an overlay of its own**, reached through the manager's stub that
bears its symbol, beside the kernel's outlined regions. Two rules make that
work: an overlay cannot call another (one slot), so a kernel region that
names an attention symbol stays resident (`Rv32_mir_outline ~avoid`); and
since the slot is already as large as the attention function, the outliner
takes every disjoint region that fits it, scoring each larger slot size by
what it moves out less what it grows (`Rv32_mir_outline.fill`) instead of the
two largest. At L 16, E 64, two heads of 32 the layer then runs bitwise in
370,918 to 561,331 cycles with its tensors in SRAM. The plain matrix-engine contraction function (`Zvt_contraction`) used to
unroll every 16 x 16 output tile, so its code grew with rows times columns of
tiles: 49,168 bytes for one 49 x 512 x 512 product, past the ITCM by itself.
Each row of tiles now runs its full column tiles as one loop (B and C
advanced in `s3`/`s4`, the count in `s5`, saved with `s1`/`s2`), the partial
tile after it, so the code grows with the rows of tiles alone; the results
are unchanged, bit for bit, and a looped row costs about 0.5% more cycles
(13694 -> 4895 against 4870 for a 9 x 32 x 64 Linear on the engine). With it
fastvit's attention layer shape (49 tokens, 512 features, 16 heads) runs on
the subsystem bitwise in 47,930,016 cycles.

**Contraction engines selected before MIR (2026-11-08).** The Coral route's
SSA finalizer supplies the manifest's matrix/vector capabilities (respecting
`~engine:false`) to the generic `Ssa_contract_plan` pass. Its SSA output is what
`Mir_model.prepare ~on_program` observes. Lowering carries each chosen engine
in the checked planning summary; image/helper generation honors the recorded
choice and refuses incompatible capabilities, with no silent engine fallback.
Legacy direct unannotated helper artifacts keep their previous path. Packing,
staging/DMA and overlay choices remain downstream and are not yet part of this
SSA plan. Focused VME RTL matrix/vector and MPACT vector cases are bitwise.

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

## Plan tests without a simulator

`test/coral_plan` prints what the Coral route plans for a few estimator cases,
with the matrix engine on and off: the engine chosen for each contraction and
each invocation's final SSA program (`Ssa_pp`), the program lowering sees. It
plans through a `Custom` route over `Ssa_contract_plan`, so it needs neither
the release archive nor a simulator and runs in seconds; a change to engine
selection, unrolling, numerics or fusion is a readable diff before any RTL or
MPACT run. It shows one fact worth knowing: a bfloat16 paired contraction with
the matrix engine off is refused, not lowered to loops. Machine IR and layout
are not printed yet; the layout needs a profile's regions, which would come
from a hand-built manifest as in `test/coralnpu`.

## Executable capacity and the code budget

`coral_capacity` places an image (its executable size and data allocations) on
a configuration. Sizes are `int64` in two types of their own, `Code_bytes`
(the ITCM budget and an image's code) and `Data_bytes`, so a data size cannot
be compared with the code budget. The budget is the profile's ITCM size; an
image over it is refused as `` `Code_over_budget `` with both sizes before the
layout runs, and data capacity stays the authority of `Coral_layout.place`
(its `Over_capacity`), with no sum of its own. The two witness images of the
segment-plan capacity claim (a mobilenetv2_050 pointwise segment at 112x112
and an efficientnet_b0 expand plus depthwise segment) are derived from their
shapes; the hermetic suite pins their sizes and addresses on the 8 KiB
configurations, and `make coralnpu.runtest` places them on every baseline
profile of the release. Both fit the 4 MiB RAM (2.85 MB and 2.27 MB); on the
1 MiB-DTCM configuration the layout puts what fits in DTCM. The code size used
is the one measured for a block's three kernels and runtime; the driver is not
in it. Open: the sizes of the assembled images with the real driver, tail
loops and variants, and selection of the cheapest candidate that fits.

Candidates carry their code size. `Capacity.admit` runs each candidate image
through `place` and returns the placed ones with the rejected ones and their
typed reasons (`` `None_fit `` when none is placed). The route supplies the
size: `Rv32_mir_coral.candidate` takes the image the Machine IR route
assembled (the bytes of its executable segments, one allocation per layout
slot), and `route ~on_candidate` hands it over as the image is built. An
image over its own configuration's ITCM is not assembled, so measure on a
configuration that holds the candidate and admit against the target's
profile. The gated suite in `test/machine_rivet_riscv32_coral` pins a linear
fixture's measured size (matrix 1608, vector 1680 bytes) and the boundary at
exactly that size.

## Staged inputs (`Ssa_stage`, opt-in)

`Rv32_mir_coral.route ~stage` (and `machine_rivet_coral_model --stage`)
copies each binary32 input a kernel reads at least 64 times per element into
a scratch buffer at entry, within half the DTCM, and redirects its loads and
bounds checks to the copy. The layout puts the copy in DTCM where it fits,
while the bound tensors stay in RAM. The copy is exact and the reads are the
same, so the program is bitwise the unstaged one; it is refused under
`Conservative` aliasing and for a buffer any other operation names (a
contraction's operands keep their transfer plans). Reads are counted
statically, trip counts from the range analysis where bounds are not
constants (a padded window's clamped bounds).

The copy is a scalar loop, about 12.6 cycles an element from RAM, so the
threshold is high: at 8 reads an element it also staged a 3x3 convolution's
activation (9 reads, unit-stride vector loads, little to gain) and lost 31%
at 8x8x16. At 32 it takes a depthwise convolution's weight and bias (one read
per output pixel, strided vector loads) and gains 7.6%, 5.3% and 8.5% at
3x3 14x14x32, 7x7 10x10x32 and 3x3 28x28x48 on the VME core (RTL, copy
included; 9.1% at 28x28x48 if the copy were free). A vector copy would lower
the threshold, but these weights have no axis long enough to vectorize over
in their own layout. Off by default: it changes the code of every kernel it
applies to, which the estimate's rates were not measured on, and the
estimate overstates its gain (about 1.6x since strided loads got waveform
priors; see the estimate's design record).

Whole model (2026-12-04): test_convnext2 on `rvv-core-mini-highmem-axi`
(RTL, `--contractions --prepack`), 112,122,351 cycles unstaged and
107,164,772 staged, 4.4% less, both outputs equal to the oracle. 21 of 49
invocations gain (to 14.5% on one); two lose, by 2.1% and 12.4%. Both are
7 x 7 depthwise convolutions whose activation was staged too: a window
reads an activation element at most 49 times, counted at that bound
however much the padding clips it (about 21 to 34 real reads on these 5 x 5
and 10 x 10 images), and its unit-stride vector loads gain too little to
repay the scalar copy. A depthwise weight is read once per output pixel,
100 times and more in this model, so the threshold is now 64. Each of the
four 7 x 7 kernels alone on the same core (the probe reproduces the
whole-model figures to the cycle), unstaged / at 32 / at 64:

| shape | unstaged | reuse 32 | reuse 64 |
|---|---|---|---|
| 40x40x32 | 10,886,837 | 10,050,180 | 9,770,097 (-10.3%) |
| 20x20x64 | 4,994,609 | 4,738,050 | 4,533,387 (-9.2%) |
| 10x10x96 | 1,556,659 | 1,589,225 | 1,492,559 (-4.1%) |
| 5x5x128 | 342,126 | 384,567 | 342,126 (nothing staged) |

Every other staged input in the model is read 100 times or more per
element, so the rest is unchanged: the model comes to about 106.5 M
cycles, 5.0% below unstaged (summed, not rerun whole).
