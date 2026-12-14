# Machine IR — implemented design

Libraries: machine_alloc, machine_check, machine_interp, machine_ir, machine_lower, machine_model, machine_target_aarch64, machine_target_riscv32, machine_target_x86_64
Status: 2026-11-12 — ownership recorded; the body was not re-audited against the code

Status: **in progress**. The project-owned representation below the CFG form of
the structured SSA IR (see the SSA IR design in this directory). Three
executable forms share one container: generic (primitive computation, byte
addressing, virtual SSA values), selected (one target's legal forms over virtual
values) and allocated (physical register views, spills, resolved transfers).
Each boundary has a verifier, a deterministic printer and an independent
interpreter; native execution and SIMD performance are later gates.

Loop transformations, numerical planning and algorithm choice stay in
structured SSA. Machine IR consumes the resolved computation: it never chooses
another reduction tree, enables FMA on its own, or reconstructs matmul from
instruction patterns. CompCert remains a separate C backend.

## Libraries and dependency direction

| Library | Role | Depends on |
|---|---|---|
| `lib/machine_ir` | Schema, types, containers, builder, verifier, printer, comparison protocol | `core`, `err_trace`, `expr`, `fmt` |
| `lib/machine_interp` | Byte memory, numeric primitives, generic interpreter, helper models | `machine_ir` |
| `lib/machine_lower` | Census; verified CFG SSA -> generic Machine IR | `machine_ir`, `ssa_ir` |
| `lib/machine_target_aarch64` | AArch64 views and AAPCS64, admitted forms and semantics, selection, allocation registers | `machine_ir`, `machine_interp` |
| `lib/machine_target_x86_64` | x86-64 views and System V, admitted SSE2/GPR forms (SSE4.1, FMA3 under features), selection, allocation registers | `machine_ir`, `machine_interp` |
| `lib/machine_target_riscv32` | RV32IMF views and ILP32F, admitted forms and semantics, selection of LP64 generic programs onto ILP32 (i64 as word pairs), allocation registers | `machine_ir`, `machine_interp` |
| `lib/machine_alloc` | Liveness and intervals, physical parallel copies, the reference allocator, frame realization | `machine_ir` |
| `lib/machine_check` | The independent symbolic allocation checker | `machine_ir` only — never the allocator |
| `lib/machine_model` | Whole bundles through Machine IR on every route: per-invocation lowering, contexts with persistent tensor storage, published artifacts | `machine_lower`, `machine_interp`, `ssa_backends`, `loop_ir`, `native` |
| `test/machine_ir`, `test/machine_lower` | Fixtures, malformed-IR and mutation evidence, census matrix | the above |
| `test/machine_source` | Source differential harness: reference, structured SSA, CFG, generic | the above, `native`, `ssa_lower`, the Loop/SSA test fixtures |
| `test/machine_aarch64` | Selected forms, malformed rejections, generic vs selected (C3), selection mutations | the above |
| `test/machine_a64_native` | Native per-form conformance executable (C3n), `make machine.a64.conformance` | `machine_target_aarch64`, `unix`, gcc on an AArch64 host |
| `test/machine_alloc` | Allocation, checking, physical interpretation (C4), frames (C5), mutations, liveness | the above |
| `test/machine_x86_64` | x86-64 forms, negatives, C3/C4/C5 interpreted on any host, mutations | the above |
| `test/machine_riscv32` | RV32 binary32 kernels and i64 pair programs, C3/C4/C5 interpreted on any host, mutations | the above |
| `test/machine_model`, `bin/machine_model_census` | Bundles against the per-node reference; the cohort census and real-weight prefixes (`make machine.pt2.census`) | the above, `native_test`, downloaded models for the census |

`expr` supplies only neutral language identities (axes, sources, local
variables) used by failure static identity. `machine_ir` never depends on
`ssa_ir`, `native`, Loop emission, Unix, Bigarray, CompCert or rivet. Target
interfaces will live in `machine_ir`; target implementations depend on it,
never the reverse. Both libraries are in the integer-signature audit's scope.

## Types, identities and data model

Ids are `Core.Tagged_int` domains (`Mir_id`: block, function, helper,
instruction, region, revision, site, slot, register unit, value, view); a
builder allocates them through bounded counters. Value types (`Mir_type`):
`f32`, `f64`, `i8/i16/i32/i64` (width without signedness — operations choose
it), `pred`, `ptr64` (not an integer), fixed vectors/masks, and `order`, the
compile-time sequencing state with no storage. Constants (`Mir_const`) are typed
raw bits: binary32 in the low 32, integers canonical zero-extended, predicates
0/1. Sizes, offsets and alignments are `int64` with checked arithmetic
(`Mir_layout`); host indices are narrowed only after a fit check.

The one data model is 64-bit pointers, little-endian, Linux/ELF; a generic
program records it without naming an ISA.

A source `Index` is an `i32` holding its checked signed 32-bit domain; byte
offsets exist only in Machine IR (SSA's unused `Offset` scalar was removed when
this IR took byte addressing). `Local` becomes an object pointer and an SSA
effect becomes order state.

## Program, blocks and order

A program holds functions, regions (byte objects: caller-bound, constant or
program-owned uninitialized), views (a window of a region with a permission,
role and optional source identity — overlapping views are allowed and distinct
ids prove nothing about disjointness), helper descriptors, the data model, the
planning summary and a revision id that never enters normalized text.

A block has typed parameters, one order parameter, straight-line instructions
and one terminator. Every edge binds its target's parameters and order
parameter simultaneously. Generic terminators: `branch`, `jump`, `return`, and
`fail`, which commits an already-computed failure kind and payload and ends the
invocation without reevaluating anything.

An instruction's uses, results and effect class are derived from its opcode
(`Mir_op`, `Mir_typing`); there is no cached operand or clobber list to
override. Ordered operations (call, event, load, store) consume the block's
latest order state and produce the next; terminators consume the latest. A
stale or missing order state is a verifier rejection. `Partial` operations
(`sdiv`/`srem`, `fcvt.f64.i64`, `narrow`) are pure but domain-restricted and are
never speculated.

## Generic operations

Address of a view; bitcast (i32<->f32, i64<->f64 only); call (function or
helper); const; copy; event (a logical mark with multiplicity); float binary
(`add`, `div`, `max` — IEEE maximum, NaN propagates and +0 > -0 — `mul`,
`sub`), compare (ordered `eq`/`le`/`lt`, `uno`), conversions (each one rounding:
`fext`, `fround`, `scvt.i64.f32`, `scvt.i64.f64`), `ffma` (always one
rounding), `fcvt.f64.i64` (defined only on finite values in `[-2^63, 2^63)`),
unary (`neg`, `sqrt`, `trunc`); modular integer arithmetic and shifts (count a
constant below the width), comparisons, signed division/remainder (defined only
for a nonzero divisor and not `min / -1`), sign/zero extension, truncation,
`narrow` (signed narrowing defined only when the value fits: the realization of
an SSA in-domain proof, a defect in interpretation otherwise); raw
little-endian load/store of a width with an alignment; predicate logic;
`ptr.add` (pointer plus signed i64 bytes); select.

`load.bf16` and `store.bf16` are memory operations on a vector access of
16-bit cells (the access's `elem` is `i16`, checked as the `bf16_cell`
immediate): the load widens each cell to the high half of a binary32 lane, so
every NaN keeps its bits, or, as `load.bf16.canonical` (`Widen_nan.Canonical`),
makes every NaN `0x7FC00000`, RVV's `vfwcvtbf16` NaN; the store narrows binary32 lanes to nearest, ties to
even, a NaN lane the canonical `0x7FC0`. Both are exactly the expanded integer
sequences below (the canonical load but for NaN bits, so legalization may
expand one the target cannot run natively). They are memory operations rather than value conversions, so
the narrowed lanes are never a value and no use but a store or a load can
exist. `Mir_vsplit` passes one through only when its binary32 vector is a
single slice, and refuses any wider (`Lanes`); a target's legalization expands
those first.

## Verification (generic)

Shared structure (`Mir_check`, reused by later stages): unique ids and single
definitions; every block reachable; the entry never a branch target; every use
dominated (same block earlier, or a dominating block); each use carries its
definition's type; edge arity and types; the order chain; regions (size,
power-of-two alignment up to 4096, constant bytes), views (inside their region,
never writable over constant bytes), helpers (no order types). The generic stage
adds: shift counts; static access permissions for addresses derived from a
view; failure payloads against their kind's schema; returns against the
function's results; and **guard evidence** for `sdiv`/`srem` and `fcvt.f64.i64`.
Evidence is a predicate fact established by a dominating single-predecessor
branch edge (closed under `and`/`or`/`not`): `y != 0` and `not (x == min && y ==
-1)` for division, `-2^63 <= x` and `x < 2^63` (which a NaN fails) for the
conversion. Without it the operation is refused, never assumed.

Diagnostics (`Mir_diagnostic`) name the stage, function, block, instruction
and a closed problem variant. A verified program exists only as
`Mir_verify.Generic.t`, the verifier's result.

## Printing

`Mir_pp` names blocks in reverse postorder and values in definition order, so
two builder histories of one program print the same text; the revision never
appears. Stages print their own opcodes through the same naming.

## Census and support matrix

`Mir_census` matches every SSA operation, decode, encode, conversion and type
exhaustively, giving its generic expansion or named helper, the plan slice
that admits it, its observable, and each failing condition classified as a
**language failure** (the guard ends a generic block; the operation's effect
runs only after all its guards) or a **compiler invariant** (a verified proof
or interpreter defect check, never a failure row). The classification follows
the SSA interpreter, not `Ssa_effects.may_fail`: `Index_of_i64` outside the
index domain, an invalid in-domain add/scale, a flat or proven access outside
its buffer, a local write outside its object and an anonymous-local or
unwritten read are defects; a named local read outside its object is an
`unbound_local` failure. The test prints the matrix.

## Planning provenance

The SSA plan does not retain the target it consumed and a bare SSA/CFG program
carries no FMA provenance. `Mir_planning.t` is the resolved, immutable,
line-serialized summary: subject (a digest of the planned program's text),
policy and schedule identity, working precision, logical lane width, FMA mode
(`exact`, `forbidden`, `relaxed_madd`) and required capabilities — data, never
the closure-bearing target. `admit` refuses a missing summary, one bound to a
different subject, and a contraction under `forbidden`. Permissions are never
inferred from opcodes.

## Failure records and the comparison protocol

A failure (`Mir_failure`) is the SSA interpreter's row: kind, static identity
(source and axis, overflow operator, meter limit kind, scan axis and variable,
local variable) and typed payload. The model record keeps each kind's existing
schema — `kind:int32` at 0, `invocation:int32` at 4, twelve `int64` words from
8 — and only `scan_projection` (word 5) and `unbound_local` (word 0) hold a site
word. A site binds to the first compatible entry of the bundle's own site table
(the SSA C emitter's rule). What a table's silence means is stated, not
guessed (`Mir_failure.Unlisted`): by default a site-bearing failure with no
compatible entry is a refusal; a table declared complete — a bundle's Loop
table, which lists every site its lowering could not prove unreachable — gives
it the one-past-table sentinel, as `Ssa_c` does, and decoding the sentinel is
a defect, so a failure the declaration wrongly ruled out still cannot pass as
a row.

`Mir_observation` normalizes a route's run: status (success, failure row,
defect, unsupported capability, exhausted fuel), defined cells of each public
output and logical event counts. `Mir_compare.observations` agrees only on two
successes with equal outputs and events, or two failures with equal rows and
equal failure-prefix events. Defects, unsupported capabilities and fuel never
agree, even with themselves. Integers and signed zeros compare exactly; a NaN
matches any NaN. Rows compare decoded static identity, payload and invocation;
raw site numbers only under an explicit shared numbering. Machine IR's `ffma`
is always compared against the fused (`fused:true`) oracle; only
`relaxed_external`, for an external engine whose summary says `relaxed_madd`,
accepts the unfused oracle's cell instead.

## Generic interpreter

`lib/machine_interp` executes a verified generic program by its own dispatch;
it never calls the SSA interpreter, `Ssa_scalar` or a generated kernel.

- **Memory** (`Mir_memory`): one instance per region at a deterministic
  synthetic base address (page aligned, with an unmapped gap after it), stored
  as sparse 4 KiB pages with a per-byte initialization map, so a region wider
  than 4 GiB costs only the pages touched. A pointer is (instance, view window,
  permission, region offset); `ptr.add` defects on wraparound; every access
  checks the whole byte range against the view window and the region, the
  synthetic address's alignment, the permission and each byte's
  initialization. One-past pointers exist; dereferencing one is a defect.
  Nothing is a host pointer.
- **Numerics** (`Mir_numeric`): exact bits throughout. Binary32 `+ - * / sqrt`
  are the binary64 result rounded once more (exact for these operations);
  binary32 FMA forms the binary64 sum rounded-to-odd (TwoSum error, sticky
  bit) before the final binary32 rounding; i64 to binary32 shortens the
  magnitude to 53 bits with round-to-odd first; maximum, the checked
  float-to-i64 domain and integer division domains are written out. Shared
  primitives with the SSA oracle: binary64 arithmetic, `Float.fma` and the
  host's binary64-to-binary32 rounding. Tests cross-check FMA and i64-to-f32
  against the SSA library's separate derivations (random and constructed
  double-rounding cases).
- **Freshness**: `undef` clears the initialization of exactly its view's
  window; the bytes stay, so a stale read is a defect rather than a value.
- **Control**: an iterative block dispatcher; edge arguments are all read
  before any parameter is rebound; calls nest to a bounded depth; a step
  budget bounds the run. A `fail` stops at once with its row; a callee's or
  helper's failure propagates unchanged.
- **Outcomes**: success with results; a failure row; a defect (`bad_access`,
  `domain`, `invalid_program`, `uninitialized`) with its location; unsupported
  capability; exhausted fuel (never a scan-budget failure). Events are counted
  per kind and survive a failure (the failure prefix).
- **Helpers**: a helper id binds to a deterministic `Mir_helper_model`; a
  declared helper with no model makes the run `unsupported` before anything
  executes, and a model raising a failure its descriptor does not declare is a
  defect.

## CFG to generic lowering

`Mir_lower.program` verifies the structured program, admits the planning
summary against its subject (refusing a missing or foreign summary, a
contraction under `forbidden`, and binary32 arithmetic under a binary64
summary — a binary32 value produced by a rounding conversion is not binary32
arithmetic), lowers to the CFG, translates it and verifies the result; a
generic program the verifier rejects is reported as a lowering defect, never
returned. Anything outside the admitted slice is a typed refusal naming the
census slice that will admit it.

- **Layout** (`Mir_layout_map`): each SSA buffer becomes one region and one
  view sized `elements × element bytes` with checked arithmetic; inputs are
  read-only bound regions, outputs read-write bound regions, scratch
  uninitialized. The kernel function takes no parameters and addresses
  buffers through `addr view`.
- **Values**: an SSA effect has no machine value — the order chain follows
  control flow and original instruction order, which is the effect order —
  so effect parameters and arguments are dropped. `Index` is `i32`.
- **Guards**: each source-failing check ends the current generic block: the
  true edge continues in a fresh block, the false edge reaches a block that
  computes the payload and fails. Coordinate checks run per axis in N T D H W
  C order (the first axis outside wins, payload all six coordinates
  sign-extended); `Index_add`/`Index_scale` compute in i64, guard the index
  domain and truncate, with payload `(lhs, rhs)` (`(k, x)` for a scale).
  In-domain variants use `narrow`. A checked load's guards precede its
  address formation and read.
- **Access**: the row-major element offset in i64 (sign-extended
  coordinates, extents as constants), scaled by the element bytes, added to
  the view's address. The fold leaves out only what is exactly neutral: a
  coordinate emitted as the constant 0 (and every leading one while the
  offset is still zero) and a multiplication by an extent of 1, so the
  offset's value never changes and no bounds argument is needed. Decodes and encodes are explicit (`load.i32; bitcast;
  fext` for binary32, `fround; bitcast; store.i32` back). Unchecked accesses
  keep only the interpreter's byte-range defect check.
- **Origins**: every instruction records its CFG block and position, the SSA
  output origin and its expansion role.

- **Integers and conversions** (the M4.1 slice): `i64.div` guards a zero
  divisor, then `min / -1`, before `sdiv`; `float.to_i64` guards NaN, then an
  infinity, then `[-2^63, 2^63)` (a NaN or an infinity also fails the range
  test, so the order is the row) before `fcvt.f64.i64`; `i64` to binary32 and
  binary64 are single `scvt` conversions; floor and ceiling division by a
  positive literal adjust the truncated quotient by the remainder's sign and
  `narrow`; `Index_of_i64` is `narrow`; maximum is IEEE `fmax`; the pool
  predicate is `olt(best, value) or uno(value)`; a gather check guards
  `[-extent, extent)`; `Float_fma` is `ffma`, admitted only when the summary
  permits contraction.
- **Storage and quantization** (the M4.2 slice): binary16 decodes through
  explicit bit manipulation to binary64; bfloat16 is the high half of a
  binary32 (`zext; shl 16; bitcast`); i32 sign-extends then `scvt`. Bool is
  computed in i32 — a decode zero-extends the byte and compares with zero, an
  encode selects `0`/`1` (NaN stores 1) and `itrunc`s to i8 before the byte
  store — because neither target keeps i8 arithmetic: on both, an i8 or i16
  value lives in a 32-bit register with only its low bits meaningful, which
  is all a byte store and an extension read. The `itrunc` is AArch64
  `uxtb`/`uxth` and x86-64 `movzx`, natively conformance-tested on AArch64.
  Dequantization is `scale × (q − zero_point)` with `q` sign-extended to
  i64: per-tensor parameters are constants; per-channel ones are an i64-word
  table per buffer (`Mir_layout_map.Params`: scale bits at `8c`, zero point
  after the scales), a read-only bound region indexed by the access's C
  coordinate. A flat access names no channel, and the SSA verifier already
  rejects a per-channel buffer through one, so the lowering's own refusal is
  only a backstop.
- **Locals and the meter** (the M4.3 slice): each `local.alloc` site owns a
  scratch region (`Mir_layout_map.Scratch`, eight bytes per cell — a binary64
  value fills it, a binary32 value (`Ssa_op.Cell.F32`, read at the type it was
  written at) the low four bytes with no widening,
  checked arithmetic, all sites together bounded by `local_limit`), and every
  run of the site begins with `undef view` — the generic op that makes a
  view's bytes undefined again — before `addr view` gives the local's
  pointer. Reusing one region for every run of a site is sound only because
  no earlier instance stays reachable: a local reaching a use through
  anything but its own allocation's result (a loop or join parameter) is
  refused, so no CFG lifetime or escape metadata is needed, and SSA handle
  uniqueness is never taken as a stack-reuse proof. A read of a cell this run
  never wrote is then the interpreter's `uninitialized` defect, as it is the
  oracle's. A read outside a named local's object guards `[0, slots)` (in
  i64) and fails `unbound_local`, its site bound to the first compatible
  table entry; outside an anonymous one, and any write outside, is the
  byte-range defect. A vector access to consecutive cells
  (`vec.local_read`/`vec.local_write`, every lane proved inside) is one
  `vload`/`vstore` with no guard whose lanes are a slot (eight bytes)
  apart, so a binary32 cell is read from its slot's low half: on RV32 a
  strided `vlse32.v`/`vsse32.v` of stride 8, never a contiguous load, which
  would read the slots' high halves. `check_local` is the same guard;
  `check_scan` guards the row, then the lane, with payload `(row, lane, extent)`. The scan meter is a
  runtime region of two i64 words (updates remaining, live state), reset at
  entry when the program touches it and by `meter.reset`: a charge loads the
  remaining count, fails `scan_meter(updates_exhausted)` unless it is
  positive — before the body it guards — and stores it less one; a reserve
  fails `scan_meter(state_over_limit)` when the live state plus `2 × width`
  passes the limit; a release subtracts. Both are invocation storage
  re-established on entry or at the site, so a failure needs no cleanup.
  `Local` lowers to `ptr`.
- **Math functions** (the M4.4 slice): `cos`, `exp`, `log` and `sin` are
  calls to `Mir_math` helpers — versioned, pure, binary64, infallible — each
  bound to the C library symbol of its name, which a native realization
  declares and links. Their interpreter models (`Mir_math_model`) are the
  host's binary64 libm, which is the primitive the oracle and the C and Wasm
  backends use: agreement holds by construction, and another platform's libm
  is a reported disagreement, never a tolerance. A binary32 operand widens,
  calls, and rounds once, as the precision rewrite defines. `erf` is owned:
  no helper, but the reference's Abramowitz-Stegun formula expanded into
  primitives (an exact absolute value by masking the sign bit, `fdiv`, the
  Horner chain in the reference's association) with one `exp` call; at
  binary32 every step is a binary32 operation and, since the owned binary32
  `exp`, no widening or call appears: `erf` and `exp`, `log`, `sin`, `cos` at an
  `f32` operand are inline generic binary32 instructions (`F32_math`),
  matching `Ssa_numerics.erf32`. A program
  declares exactly the helpers it calls. A flat `check_access` lowers to
  nothing (it has no source failure).
- Vectors (M11.1). A planned program's logical vectors stay logical: a
  `vec<xN,f32|f64>` or `mask<xN>` value is one generic value of any lane
  count up to 64, and splitting it into physical registers is selection's
  job. The float and predicate operations (`fadd`… `fmax`, `fcmp`, the
  precision conversions, `ffma`, `fneg/fsqrt/ftrunc`, `pand/por/pxor/pnot`,
  `select`, `copy`) apply lane by lane to vectors and masks of one lane count
  (a vector `fcmp` is a mask, a mask selects between vectors); the vector
  operations proper are `vsplat`, `vextract`, `vinsert`, and `vload`/`vstore`
  of `lanes` elements at `addr + k * stride` bytes (stride the element size:
  contiguous; 0: a broadcast), every lane accessed. A `Lanewise` lifts only
  operations whose scalar expansion is itself lanewise; a lifted binary32
  transcendental (`exp`, `log`, `sin`, `cos`, `erf`) is the `F32_math`
  sequence on the vector itself (`Mir_lower_f32.f32_math_vector`: a constant
  splat to the lanes, every operation lanewise, a select on the lanewise
  mask), so each lane is exactly the scalar sequence. The sequence is always
  `F32_math.Make_fast`: `exp`'s powers of two from their bits (a float add, a
  bitcast to i32, a shift by 23, a bitcast back) and its truncation as
  `ftrunc`, the same bits as the reference sequence for every input (the
  exhaustive check is in `test/f32_math`, `make f32.exhaustive`), so there is
  no choice for a planner or a cost model to see. It was an option (default
  the reference) until measured: about 2.0x on scalar and 2.3x-2.5x on Zve32f
  for tanh GELU on Coral. Every Machine IR route selects it: generic,
  aarch64, x86_64 (SSE2 included, through the integer truncation) and RV32
  scalar and Zve32f, each bitwise against the oracle in its own suite on
  operands across `exp`'s range, within two patterns of every point where its
  `k` steps (every power of two the pieces build), and the non-finite values.
  `Mutation.Pow2_bias` (a bias of 128) is seen by the generic interpreter.
  C, Wasm and JavaScript keep the reference; so does the hand-written Zvt SDPA
  kernel. A binary64 one has no
  vector form and is expanded a lane at a time: the lane extracted, the scalar
  function (a helper call) applied, the result inserted into the vector the
  lanes build.
  A vector access's stride is its steps' row-major element offset times the
  element size; its decode or encode is a lanewise conversion, and binary32
  and binary64 storage are loaded as vectors. An exact binary32 access
  (`F32_exact`, the `Fp32_ordered` form) is a binary32 `vload`/`vstore` with no
  conversion. A float decode of any other
  storage (`bf16`, `bool`, `f16`, `i32`, `i64`) is likewise a scalar decode
  at each lane's address, inserted a lane at a time into a vector of the
  decode's result element, a dequantizing decode included (every lane takes
  the access's channel, which the vectorizer keeps uniform). A binary32
  dequantization of contiguous `i8`/`i16` cells whose run fills whole
  registers is instead an integer `vload`, `iext sext` to `i32` lanes,
  `fconvert scvt.i32.f32` and the binary32 `(q - z) * s` with `z` and `s`
  splatted, in the scalar decode's order. `Mir_vsplit` cuts the widening
  into four-lane `vslice`s of the register; `Mir_vsplit.widening_slices` names
  the slices only a sign extension reads, which the selectors fuse into it
  (`Sxtl_w`, `Sext_lanes`) so no sixteen-byte value is ever a narrower
  register. Contiguous `f16`/`bf16` cells read straight to binary32 the same
  way, as integer lanes: `iext zext` to `i32`, then (`bf16`) `shl 16` and a
  bitcast, or (`f16`) `(h << 17) >> 4` as binary32 bits times 2^112 (exact,
  a subnormal operand included), an infinity or NaN (a product at or above
  2^16) given the all-ones exponent by `or`, and the sign `or`ed last, every
  NaN's bits kept. A `bf16` encode of binary32 lanes into contiguous cells
  whose run fills whole registers is the reverse, in `i32` lanes: the bits
  plus `0x7FFF` plus the kept half's lowest bit, shifted down 16, a lane
  unequal to itself (a NaN) selecting the canonical `0x7FC0`, then `itrunc`
  to `i16` lanes (typed lane by lane on an integer vector) and one 16-bit
  `vstore`; any other `bf16` encode is each lane extracted and stored
  through the scalar encode. `Mir_lower.program ~bf16` takes the route's approved
  forms (`Mir_bf16.Forms`, none by default). In those two contiguous branches
  only, it emits `store.bf16` when a vector narrowing (`narrow_v` or
  `narrow_v_nan_fixup`) is approved and `load.bf16` when `widen_v` is, or
  `load.bf16.canonical` when `widen_v_nan_canonical` is and the planning
  summary carries `Canonical_nan` (the policy leaves NaN bits unspecified;
  without it the form is dropped from the offer); the
  per-lane paths for every other layout are unchanged, since a native 16-bit
  access steps two bytes a lane. Integer vectors take `iarith` lane by lane (a shift's count
  a splatted constant, which the verifier requires and
  `Mir_vsplit.shift_counts` names so a selector shifts by the immediate) and
  `bitcast` between `i32` and `f32` lanes, and `itrunc` to narrower lanes.
  Any other integer vector stays refused. A `vec.splat` of a predicate is a mask.
  `vec.iota` is the splat of `f64(base)` plus inserted lane constants (each
  exact below 2^53). The oracle is the plan's own (`Ssa_plan.oracle`: every
  vector spelled out lane by lane, at the plan's precision); binary32 plans
  agree with it bitwise, and a doubled lane stride is caught.
- Slices (`Mir_vsplit`, generic to generic, before selection). Every vector
  becomes `register_bytes / element bytes`-lane slices — the lane map: logical
  lane `k` is lane `k mod per` of slice `k / per` — so selection sees only
  register-wide vectors. Lanewise operations run per slice, block parameters
  and edge arguments expand slice by slice, a lane access splits into one
  access per slice at its first lane's address (chained on the original's
  order), and extracts and inserts touch the slice holding the lane. A
  precision conversion changes how many lanes a slice holds, so a widening
  converts each half of a narrow slice (`vslice`) and a narrowing joins two
  converted halves (`vconcat`); a lane truncation (`itrunc`) likewise joins
  the truncated source slices, which `Mir_vsplit.narrowing_halves` names so a
  selector makes the joined register from the two `i32x4` sources at once
  (AArch64 `UZP1 .8H`; x86-64 `PSLLD`/`PSRAD` by 16 then `PACKSSDW`, exact
  once each lane is its low half sign-extended; RV32 two `vnsrl.wi` at
  e16/mf2 joined by a tail-undisturbed `vslideup.vi`). A narrow integer
  vector smaller than the unit (sixteen 16-bit lanes under 64-byte register
  groups) is one fractional slice when every value of its type is only
  widened to 32 bits or stored (no other use, no block parameter or edge):
  the widening fills whole units and the store ends the value, so no
  fractional value outlives either; RV32 narrows a group into it with one
  `vnsrl.wi` at e16/m2 and stores it with `vse16.v`. The split program runs on the generic
  interpreter against the plan's oracle; swapped or stale slices are caught.
  A mask is split like the vector it was compared from: its lane width is
  that vector's elements', found by a fixpoint from the compares that make
  masks, through `pand/por/pxor/pnot`, `copy`, block parameters fed by known
  masks, and (backward) the arms of the `select` that consumes it, so a
  splatted predicate is typed by its use; a mask whose elements are never
  found is refused. Vectors that fill no whole register, and vectors through
  a call, return or failure payload, are refused.

`Mir_ssa_rows` maps an SSA interpreter failure to the Machine IR row it must
equal; it is the oracle adapter, used by tests and model hosts.

`Mir_lower.Mutation` is fault injection for the evidence suite only
(channel zero, charge after the body, conversion guard order, double
rounding through binary64, eager load, the error function's last step
distributed or its binary32 form rounded once, guard order, operand order,
byte scaling, sequential transfer, stale local bytes, zero extension);
every mutation is detected by the source harness.

## Source differential harness

`test/machine_source` lowers fresh source kernels (pointwise, noncommutative
arithmetic, shifted and competing coordinate failures, index overflow, matmul
of odd shapes, empty and reversed reductions) and directly built recurrences,
and runs each through the reference, the structured SSA interpreter, the CFG
interpreter and the generic interpreter over bytes packed by the harness (not
the SSA memory; outputs start zeroed as in the existing hosts). The generic
route must agree with the SSA routes on outputs as exact binary32 cells, on
failure rows and on logical marks. The reference's own verdict against SSA is
shown alongside: on a 63-bit host it does not report the index overflow the
SSA IR checks for, which is the existing documented difference.

## Model adapter

`Mir_model.prepare` takes a `Loop_bundle.t` and lowers each invocation's
placed kernel with the bundle path's own SSA producer (`Ssa_backends.program`,
`Exact`, `Representation` or an unblocked `Planned`, which is lowered with the
plan's own summary: its numerics, working precision and target, so the oracle
is the plan's and not the binary64 reference) and then
`Mir_lower`, reporting every refusal with its invocation and node rather than
the first. The bundle's schedule, positional argument convention (a Loop
buffer is the SSA buffer of the same id, bound to its edge) and invocation
numbering stay the bundle's. A `Context` owns one memory instance per graph
tensor: constants (and Region nodes' synthetic operands) are written once,
inputs per call, and an invocation binds its buffer regions to those
instances through `Mir_interp.instantiate ~shared`, which leaves their bytes
as they are. Storage therefore persists across calls, so freshness is
enforced, not assumed: before each invocation its output tensors' bytes are
undefined, and a read of any undefined byte is the interpreter's defect.
Each invocation's own scratch (locals, meter, parameter tables) is a fresh
instance. A call stops at the first invocation that does not succeed, with
its position (the record's invocation word) and node; the context remains
usable. `run_prefix` runs an explicit invocation sequence and returns the
tensors written, for real-weight prefixes far shorter than a model.

`prepare ~route` makes every kernel executable on one route
(`Mir_model_route`): the generic interpreter, or a target's selected program
(AArch64 or x86-64), or that program reference-allocated, physically verified
and symbolically checked — a checker rejection refuses the kernel. Target
routes select against the invocation's own Loop site table, declared
complete, and read a failure from the stored record (`Mir_record`), whose
invocation word the program leaves as all ones for the host. Selected and
physical programs keep the generic program's buffer regions, so one binding
scheme serves every route. The realized stage runs only a published artifact.

`prepare ~candidates` chooses per invocation instead: an ordered list of
routes and pipelines, of which the first that lowers is taken (a refusal of
every one reports the last). The Coral model driver uses it for register
grouping (`--registers=auto`, its default on a Zve32f core,
`Rv32_mir_route.Registers.ordered_fp32`): groups of eight, then four, then one
register (`Registers.auto`), with one exception below. Every transformer kernel measured on Coral's RTL core is fastest at
LMUL 8 (ordered RMS norm 2x160 1654 cycles against 2009). A relaxed sum too
short to schedule across thirty-two lanes once put four first (RMS norm 1x67,
525 against 426); since an ordered-lanes target schedules two vectors with
one accumulator (see the SSA record), LMUL 8 wins there too (412 against
415), and the order is fixed. A kernel LMUL 8 cannot
allocate (a masked form whose two vector operands outlive it) still
compiles at LMUL 4.

The exception: a lowering that succeeds can hold only scalar code. The
vectorizer keeps a loop scalar as `Too_short` below one full vector of the
planned width, and the planned width is not the physical one: `Single` and
`Grouped` both plan `zve32f128` (sixteen binary32 lanes), `Grouped8` plans
thirty-two. A loop of 16 to 31 trips is therefore scalar at LMUL 8 and vector
at LMUL 4, and the fixed order took the scalar one. `Registers.order` puts four
first when the LMUL 8 plan vectorizes nothing, keeps a loop too short with
trips in `[lanes Grouped, lanes Grouped8)` (read from `Ssa_target.f32` of each
target, so the bounds follow the targets), and the LMUL 4 plan vectorizes a
loop; a failed plan, or any loop LMUL 8 already vectorizes (an enclosing one
can subsume several short inner loops), keeps the fixed order, and every
fallback stays in the list. `ordered_fp32` evaluates it over `Fp32_ordered`
plans with the route's own `contractions` and `in_place`, at about the cost
of one more plan per invocation (0.57 s over csatv2's 1,015). On the VME
core: softmax over C and over W at 16x16 91,672 to 51,672 and 51,880 cycles,
over W at 16x64 366,465 to 207,236, sigmoid 1x16 2,901 to 423, an add of 16,
17 and 31 lanes 248/259/413 to 84/103/105; the same add at 4, 8, 15 (scalar at
every width) and at 32, 33 (LMUL 8 wins) keeps groups of eight. A narrower
plan for `Single`, or partial vectors below one full vector, would be needed
for loops under sixteen trips; reordering cannot reach them. On a whole
model (mobilenetv3_small_050 on `rvv-core-mini-highmem-axi`, contractions
and prepacking on) the rule moves nine of 159 invocations to four and the
model falls from 210,924,805 cycles under eight-first to 47,731,295 (4.42x),
both bitwise; one invocation (n387) is 163.2 M to 14.1 M of it, the next two
15.0 M to 1.39 M and 561 k to 64 k.
Evidence: `test/machine_rivet_riscv32_mir/candidates_test.ml` (a fallback
taken, a lone LMUL 8 refused, the first candidate preferred; the order rule
on hand-made reports and the add, sigmoid, SiLU, exp and softmax graphs run
under the order it picks, bitwise); dropping the fallback turns it red.

## Assembly handoff

`Mir_artifact` is what native assembly receives, and `Make(T).publish` is
the only way to make one: it refuses a program with an unrealized frame,
re-runs the physical verifier and the symbolic checker (against the selected
program) rather than trusting the allocation that produced it, and refuses a
helper with no native binding — interpreter-only helper support cannot
complete a native artifact (`Mir_math`'s helpers bind their libm symbol). An
artifact carries its identity (target, cited specification, features, the
planning summary, helpers), its symbols (each region a data symbol: `Bound`
regions are defined by the host per invocation, `Uninitialized` ones are the
artifact's bss, `Constant` ones its rodata; each function; each libm
binding), its relocations and every executed instruction's origin. A form
names the symbolic addresses it encodes through the target's `references`
hook (`Mir_target.Reference`: an AArch64 ADRP page and ADD `:lo12:` offset, an
x86-64 RIP-relative displacement, a call), so a relocation is listed from
the instruction, never inferred by a printer; a view's relocation targets its
region's symbol with the view's offset as addend. Origins survive selection
for every instruction a generic one expands to — including a failure's record
stores, since a generic `fail` carries the origin of the guard it ends.
Printing GNU syntax, assembling, linking or loading through rivet are
downstream (native roadmap P8/P9).

Measurement keeps the stages apart (`machine_model_census --measure=TARGET`):
SSA lowering, Machine IR lowering, selection, reference allocation, frame
realization, publication and constant packing are timed separately with the
caller's clock; printing, assembly, loading and first/warm native calls are
reported as downstream, never estimated, and interpreter timing is never
evidence of native speed.

## Target interface and the selected stage

`Mir_target` (pure, in `machine_ir`) names features (closed across targets),
register banks, physical views (`bits` of a unit from bit `lo`: W0/X0 share a
unit, as do S0/D0/Q0), destination write rules (`merge` or `zero_upper`),
allocation constraints (fixed use/result, tied, early clobber), classes, the
ABI (argument/result views, preserved views with their preserved bit range,
reserved views, stack alignment) and the cited specification. Hardware,
assembler and interpreter capability stay separate properties.

`Mir_sel.TARGET` is what a target supplies: its closed opcode and branch-test
families, per-form features, uses, typing, order, constraints, result write
rule, implicit clobbers, whether it changes condition state, the condition bits
it defines and reads, and the register shape (bank and width) of each value
type — `Mir_target.lp64_shape` for the 64-bit targets, whose vectors share the
floating-point bank; the physical verifier, the allocators and the checker read
it from the target, and the physical interpreter takes a pointer's width from
the program's data model. `Mir_sel.Make` instantiates the selected container (the
generic `Mir_block`/`Mir_func`/`Mir_program` over `Op.t = Event | Machine of
target op | Undef` — the two target-neutral instructions emit no code; `undef`
stays through allocation, where it has no locations, so every stage's
interpreter still checks a local's freshness — and `Terminator.t = Branch of test | Jump | Return` — no `fail`
exists here), its verifier (the shared structure plus: features within the
program's set, constraint shapes, branch-test typing, and **local condition
state** — a `flags` value is used only in its own block with no
condition-changing instruction in between, reads only bits its producer
defines, and is never a block parameter) and printer. A verified selected
program exists only as `Verified.t`. `Mir_sel_interp.Make` runs one through
the target's semantic function (`exec`, `test`) with the generic dispatcher's
control and simultaneous edges; a tie constrains allocation only, so the
virtual input keeps its value. Reading an undefined condition bit is a defect.

## AArch64

Forms (DDI 0487 K.a): add/sub (register, imm12), mul, sdiv, msub, logical
(register, bitmask immediate — encodability checked), shifts by immediate,
mov/movz/movn/movk (movk tied), sxtw/uxtw/W truncation, cmp (register, imm12),
csel/cset, fp add/sub/mul/div/max, fneg/frintz/fsqrt, fcmp, fcsel, fcvt,
fcvtzs, scvtf, fmadd, fmov (register, to/from GPR), ldr/str (B, H, W, X, S, D
at an unsigned scaled offset), adrp + add :lo12: for a view's address, and
b.cond/cbz/cbnz tests. W arithmetic takes i32 only (a predicate or byte would
leave its canonical range); a predicate lives in a W register as 0/1.
Every form zeroes the rest of its destination unit. SUBS and FCMP define all of
NZCV (FCMP: 0011 unordered, 0110 equal, 1000 less, 0010 greater); nothing else
in the slice touches NZCV. Loads and stores permit unaligned normal-memory
access.

**Selection** (`A64_select`) keeps every generic value's id and type, and
blocks, parameters and order states unchanged; temporaries are fresh.
Constants are MOVZ/MOVN/MOVK sequences (floats via a GPR and FMOV); an address
is ADRP + ADD :lo12:; a predicate result is CMP/FCMP then CSET (ordered
less-than is `mi`, less-or-equal `ls`, unordered `vs`, unsigned `lo`/`ls`); a
select is CMP #0 then CSEL/FCSEL `ne`; remainder is SDIV then MSUB; a
predicate branch is CBNZ, except that a branch on a compare of its own block
compares again and takes B.cond (the CSET is pruned when nothing else reads
it). A constant operand a form encodes is folded into it:
ADD/SUB and CMP take an imm12 (a subtraction only on its right), AND/ORR/EOR a
bitmask immediate, a multiply by a power of two becomes LSL, and a pointer plus
an imm12 ADD (immediate); the constant's MOVZ is pruned when nothing else
reads it. `fail` becomes the model failure record written
into a runtime view (kind, invocation -1, the kind's words from
`Mir_failure.layout`, the site word bound through the supplied table — a
missing compatible entry is a refusal) and a return of status 1; a return gets
status 0. i8/i16 arithmetic is refused in this slice; calls are described
with allocation below. `A64_select.Mutation` is fault injection for evidence
(contraction, `lt` for ordered less-than, a missing record word, signed for
unsigned compare, a subtraction's left constant folded as its right).

**Generic vs selected (C3)**: the selected run's status 0 means success with
outputs in memory; otherwise the stored record is decoded through the site
table and compared as a row. Source kernels, failure kernels, matmul and the
integer/conversion programs agree with both the generic route and the SSA
oracle.

**Native per-form conformance (C3n)**: `make machine.a64.conformance` builds a
generated inline-assembly harness with gcc and runs every admitted form
instance (immediates, conditions and sizes enumerated) on the host CPU: NZCV is
seeded before and read right after the instruction, the destination is seeded
with a pattern so the write rule is visible, memory forms use a canaried
buffer, FPCR is fixed to round-to-nearest-even with no flush-to-zero, no
default NaN and no traps, then restored, and FP/ASIMD support is probed with
`getauxval`. Operands are every pair of boundary values plus seeded random
ones. Results compare exactly (any NaN for a NaN — payloads are not modelled),
flags exactly, memory exactly; ADRP/ADD :lo12: are checked against a real
symbol. Each deliberately wrong semantic entry (carry, unfused fmadd, fmax of
signed zeros, unordered flags, W-write merge) must make the run fail. A
non-AArch64 host reports "unavailable", never a pass.


**Vectors** (M11.2): selection splits first (`Mir_vsplit`, 16-byte slices),
then selects Advanced SIMD forms on Q (4S, 2D) and D (2S) registers: `fadd`…
`fmax`, `fneg/fsqrt/frintz`, `fmla` (tied accumulator, one rounding), `mov`,
`fcvtl`/`fcvtn` for the half-slice conversions, `dup` (splat, a lane, a half),
`ins` (a lane; a 2S half into a widened 4S), `ldr`/`str` Q for a contiguous
access, `ld1r` for a broadcast, and a strided access as `ld1r` then one
`ld1`/`st1` lane at a time, in lane order. Each form's semantics are per lane
(`Mir_datum.Lanes`), FMAX as the scalar one. Evidence: planned binary32
pointwise and matmul kernels, selected, agree with the generic route and the
plan's oracle; a strided load read contiguously, a contracted multiply-add and
a narrowing's dropped upper half are each caught by some kernel. A swapped
pair of halves is not a usable mutation: every load and store narrows once,
lanewise arithmetic commutes with the permutation, and the two swaps cancel.
Native NEON execution waits on an assembler that encodes these forms.

## x86-64

Selection runs through the shared builder (`Mir_select`: value identities,
temporaries, order remapping across splits, status propagation, record stores
from `Mir_failure.layout`, the record's runtime view), which AArch64 now uses
too. Forms (Intel SDM 325462-084): ALU ops (register or imm32), IMUL, NEG and
shifts by immediate tied to their first operand; IMUL r, r/m, imm32 untied;
CMP r, imm32 (an imm32 is sign-extended at 64 bits, so a 64-bit form reaches
only [-2^31, 2^31)); CMP/TEST/BT/UCOMISD producing condition state
(TEST leaves AF undefined, BT defines CF only); CMOV tied to its else operand;
`setcc`+`movzbl` as one probed pair; CQO+IDIV with the dividend and both
results in rax/rdx and rdx early-clobbered against the divisor (IDIV's #DE is a
domain defect); MOV/MOVABS immediates; LEA (RIP-relative for views); loads and
stores with `[base + index*scale + disp32]` (selection folds a pointer plus an
index times 1, 2, 4 or 8); legacy-SSE scalar arithmetic, conversions and SQRT
merging the destination's upper bits; whole-register ANDP/ANDNP/ORP/XORP and
MOVAP leaving them untracked (`undefined_upper`); CMPSD/CMPSS equal and
unordered masks; ROUNDSD/SS under SSE4.1, else `ftrunc` is CVTTS2SI and
CVTSI2S back with the sign ORed in (a `-0` for an argument in (-1, 0)) where
the magnitude is below 2^23 (2^52), the operand itself otherwise (a NaN
included); VFMADD231SD/SS only under
FMA, else a typed refusal for a vector one — never a rounded multiply and add;
a scalar binary32 `Ffma` without the feature is the exact sequence below.
Compares:
ordered equality is `e` and `np` combined; ordered less-than and
less-or-equal compare reversed with `a`/`ae`; unordered is `p`. MAXSD returns
its source operand for a NaN or two zeros, so IEEE maximum is a sequence:
equal operands give their AND, a NaN operand their sum. A float select masks
through CMOV-chosen all-ones/zero moved to the XMM bank. System V calls take
rdi, rsi, rdx, rcx, r8, r9 and xmm0-7, return in rax/rdx and xmm0/1, and
clobber rax, rcx, rdx, rsi, rdi, r8-r11, every XMM register and the flags;
rbx, rbp and r12-r15 are preserved; rsp, rbp, r10 and r11 are reserved. A
call pushes an 8-byte return address (`call_push`): the frame plus the push
keeps rsp 16-byte aligned at calls; the physical interpreter pushes a token
and requires it intact at the callee's exit. Selection folds a constant operand an imm32 reaches into the ALU, IMUL and
CMP immediate forms (a subtraction's only on its right; `Commuted_sub` folds
its left one and is caught), and a pointer plus a disp32 into LEA. A branch on a compare of its own
block compares again and takes one Jcc (`setcc`+`movzbl` and TEST pruned
when nothing else reads the predicate) — except ordered float equality,
which needs ZF and not PF, two conditions; `Fused_float_eq` fuses it anyway
and is caught. MXCSR moves
only through memory,
which the late-form contract does not admit, so x86-64 frames leave it to the
native entry wrapper. Per-form conformance runs on the CPU of an x86-64 host.


**Vectors** (M11.2): after the same split, SSE2 packed forms on XMM
registers: `addps`… `divpd` (tied), `sqrtps/pd`, negation as `xorps` with a
splat of -0, `cvtps2pd`/`cvtpd2ps` for the half-slice conversions, `movq` for
a half and its widening, `pshufd` for a splat, a lane and the upper half,
`movlhps` to join halves, `movups/pd` for contiguous access, a scalar load
then a splat for a broadcast; `vfmadd231ps/pd` only under FMA. `maxps` is
not IEEE maximum, so a packed maximum is the scalar sequence on masks (equal
operands their AND, a NaN operand their sum). A packed compare is `cmpps/pd`
into a mask (a register with every bit of a lane set or clear; a NaN is false
for every ordered predicate), masks combine with `andp/orp/xorp`, not is an xor
with `pcmpeqd`'s ones, and a select is `b ^ ((a ^ b) & m)`. SSE2 has no lane
insert, so one is a splat of the scalar and two `shufps/pd` picking lanes from
it and from the vector; a strided access is one scalar access per lane, a
load joined by those inserts. A tie needs equal types, so the destructive
compare takes a mask-typed copy of its first operand.

## RV32

`lib/machine_target_riscv32` is RV32IMF (the RISC-V unprivileged ISA,
20240411) under ILP32F: every register is one 32-bit view of its unit, there is
no binary64, and RISC-V has no condition register (a compare writes a general
register, a branch compares registers; the target's `flags` view is written by
no form). The generic program stays LP64 — `machine_lower` is unchanged — and
**selection realizes it on ILP32**: the selected program's data model is
`Ilp32_le`, a pointer is one register, and a `ptr.add`'s i64 offset contributes
its low word (a pointer plus a word wraps modulo 2^32, which is the signed
offset for every address inside an object below 2 GiB, the data model's
limit). Every other i64 value is a pair of i32 values, named for the whole
function before any block is selected so a use finds them in any block order:
an extension's low half is its operand, a copy shares its operand's halves, a
32-bit truncation or narrowing reads the low half directly. i64 operations are
sequences on the halves (carry and borrow by `sltu`, a product's high word by
`mulhu` and two cross products, compares decided by the high words, constant
shifts across the halves), and a half nothing reads is pruned. A pair known to
be a sign-extended word (an extension, a small constant) compares and converts
as the word, and divides as one by a constant other than -1; any other i64
division and an i64 call argument are typed refusals. A full i64 converts to
binary32 with one rounding in word arithmetic: the magnitude's top 32 bits
(the high word shifted up by its leading zeros, found by a branch-free binary
search, filled from the low word) with every lower bit folded into a sticky
bit seven places below binary32's rounding position, `fcvt.s.wu`, then an
exact scale by 2^s and the sign (dropping the sticky bit is caught on the
ties). The failure record's 64-bit words are stored as
pairs (`sw.pair`). A generic program is not rewritten into 32-bit form: the
split lives in selection so the failure payload, block parameters and edges
need no new generic convention, and C3 (selected against generic) is the
evidence.

IEEE maximum is `fmax.s` (maximumNumber) with the operands' sum where either
is a NaN; truncation is a round trip through `fcvt.w.s` (toward zero) below
2^23 in magnitude, the sign restored by `fsgnj.s`, else the operand; a select
is a branch around a move (no conditional move without Zicond). The semantics
model the canonical NaN 0x7fc00000. A frame offset encodes up to 4094 (the
emitter adds 2047 in the reserved scratch t6 above 2047); a large one's
address is a wide add (`lui`, `addi`, `add`). s11 is reserved for the table of
region addresses, t6 for frame scratch. Evidence (`test/machine_riscv32`):
binary32 kernels (pointwise, failures, matmul, max pool) and i64 pair
arithmetic at the half boundaries agree with the generic route and the oracle
selected, allocated and realized; contraction, maximumNumber for maximum, an
unguarded truncation, a dropped carry, low words compared signed, a missing
record word and pruning a terminator's values are each caught.

**Vectors (Zve32f).** The vector forms are their own family (`Rv32_vop`, inside
`Rv32_op.Vec`): RVV 1.0 under one configuration — SEW 32, LMUL 1, vl 4, tail
and mask agnostic — so a slice is four binary32 or int32 lanes of a register
whatever VLEN beyond 128 the core has, and selection runs after `Mir_vsplit`
at 16 bytes, as on the 128-bit targets. A mask is four lanes of all ones or
zeros, as on NEON: RVV's own masks (a bit a lane, always in v0) exist only
inside a form's sequence (a compare's bits made lanes with `vmerge.vim`, a
select's lanes made bits with `vmsne.vi`), so v0 is reserved scratch like t6
and the allocator never sees a fixed mask register. Vector registers are their
own bank (`Mir_target.Bank.Vector`), all caller-saved, and linear scan scans
that bank too. The vector configuration is emission state, not a register: the
module writer puts `vsetivli zero, 4, e32, m1, ta, ma` before the first vector
item of a block and after a call, and a lane insert (a tail-undisturbed
`vslideup.vi` at vl k+1) restores it. A spill moves sixteen bytes with
`vse32.v`/`vle32.v` through t6 — a whole-register move would write VLEN/8. IEEE
maximum, truncation and the unordered compare are the scalar sequences on
lanes; a broadcast is a scalar load and a splat; any other stride is
`vlse32.v`/`vsse32.v` with the stride in a register. The integer-lane decodes
(dequantization of i8 and i16, binary16 and bfloat16) load a whole register
of narrow lanes under their own width (`vle8.v`, `vle16.v`, the configuration
restored after) and extend each four-lane slice the decode reads
(`Mir_vsplit.widening_slices`) by a slide into v0 at that width and
`vsext`/`vzext` (a result sharing no register with its source, as RVV
requires of a widening); lane shifts by the splatted counts
(`Mir_vsplit.shift_counts`) are `vsll.vi`/`vsrl.vi`/`vsra.vi`. A binary32
splat read only as one operand of an add, division, multiplication,
subtraction or ordered compare (the other operand not a splat too) or as a
select's `then` arm is never made (`Rv32_select_st.scalar_splats`): those
forms take the scalar itself (`vfadd.vf`, `vfrsub.vf`/`vfrdiv.vf` when it is
the left operand, `vmflt.vf`, `vmfgt.vf`/`vmfge.vf` reversed, `vfmerge.vfm`),
so a kernel's constants sit in floating-point registers instead of vector
groups. Under LMUL 4 only five groups are allocatable, and tanh GELU's
coefficients held as groups were spilled and reloaded every trip. A fused
multiply-add takes them too: a splat multiplicand is `vfmacc.vf`'s scalar
(the other multiplicand not a splat), and a splat accumulator is made in the
result by the form itself (`vfmv.v.f`, then the multiply-add), the result
early-clobbered so the splat overwrites no multiplicand. RVV has no form with
a scalar addend, so without this every constant addend (the coarse GELU's
27, 9 and its inner coefficient) was a whole group held live: at LMUL 8, with
three groups, the contracted GELU spilled and ran slower than the
uncontracted one (2x160: 3,361 cycles against 2,333; now 2,263). Without the
early-clobber the allocator puts the result on a dying multiplicand, and the
contracted GELU under qemu goes wrong at LMUL 4 and 8. A matrix product's
broadcast operand is a splat too, so its accumulation is now `vfmacc.vf`:
on the RTL core most matmul goldens move 1-7% faster, and three by under
1% slower. An ordered
binary32 compare read only as the mask of one select in its block is made by
that select (`Rv32_select_st.fused_compares`, `Rv32_vop.Vfcmp_merge`):
`vmf<cmp>` into v0, then `vmerge.vvm` or `vfmerge.vfm`, where a separate
compare writes its mask as lanes (`vmv.v.i`, `vmerge.vim`) and the select
tests them again (`vmsne.vi`). Other integer
lane arithmetic and a vector through a slice or join are refused. Evidence:
planned binary32 pointwise, mask and matmul kernels agree selected, allocated
and realized (`test/machine_riscv32/rv32_vector_test.ml`, which also counts the
vector forms), and under qemu (see the RV32 process record).

**Native bfloat16 conversions (Zvfbfmin).** `Rv32_select.program ~bf16` first
runs `Mir_bf16_legalize` with the target's table of native shapes
(`Rv32_select.bf16_native`): sixteen lanes filling a group of four at 64-byte
registers (`Grouped`) or thirty-two filling a group of eight at 128
(`Grouped8`), over contiguous cells. Every `load.bf16`/`store.bf16` outside
the table, or whose form the route did not approve, becomes the expanded
integer sequence again, before `Mir_vsplit` sees it; a single register's four
lanes is never native. The rest are selected as `Vle_bf16` (`vle16.v` into
the narrow scratch group, `vfwcvtbf16.f.f.v`) and `Vse_bf16`
(`vfncvtbf16.f.f.w` into it, `vse16.v`). Both run under the group's own
configuration, which sets VL (a `vsetvli` by register for thirty-two lanes),
and switch to half the SEW and LMUL with `vsetvli zero, zero`, which keeps
VL because the ratio is unchanged; then they restore the group's. The narrow
group is v24 (m2 or m4), the grouped choices' copy scratch, free within a
form and declared as the form's scratch so no value sits there on any pool.
With `Narrow_v_nan_fixup` the store first marks the binary32 source's NaN
lanes into v0 (`vmfne.vv`: at e16 a binary16 compare would read the bfloat16
infinity as a NaN), and `vmerge.vxm` writes `0x7FC0` there after narrowing.
Its v0 scratch constraint also keeps the source group off v0, where the
compare would overwrite it before the narrowing reads it; dropping it lets
the allocator put the source there, and qemu shows the lanes wrong. The two
forms' features are `Zve32f` and `Zvfbfmin`. `Rv32_select.features` collects
each selected form's own, so a form that legalization expanded asks for
nothing. The route derives its encoder profile from them:
`Rv32imf_zve32f_zvfbfwma_ilp32f` exactly when `Zvfbfmin` is present.
`Rv32_op.bf16_form` reads an artifact's forms back from its selected code.
Evidence: `test/machine_rivet_riscv32_mir/bf16_native_test.ml` covers every
set of approved forms at m4 and m8, at VLEN 128 and 1024, special values with
and without the fixup, and an approved form at a shape no form takes. All of
it is bitwise under qemu, and the census of each kernel's forms and profile
shows only the approved forms reached the code. Groups of eight now take
bfloat16 kernels that were refused while the narrow i16 half had to be a
value. Without an approved widening their loads take the integer path too:
thirty-two 16-bit lanes are half a group of eight (`Rv32_vop.i16x32`, held
in a whole one), and `Vle_int`, `Vnsrl16` and `Vse_int` at that width run
under LMUL 8's configuration (VL 32, past `vsetivli`'s immediate) with a
`vsetvli zero, zero` to e16/m4 and back to e32/m8 around them. LMUL 8
allocates three groups, but the third is v0-v7, which a masked form takes for
its mask, so a masked form whose two vector operands both outlive it has no
group left for its result (the integer store's NaN select without an
approved narrowing, the reference GELU's truncation guard) and is still
refused: linear scan splits a piece only before an instruction, never
between an operand's read and the result's write. Mutations: a conversion without its
own `vsetvli` traps; dropping the fixup's v0 constraint gives wrong lanes;
a legalization that admits every shape is refused by the splitter; a
thirty-two-lane form that does not restore e32/m8 traps.

**Partial vectors at LMUL 8.** A plan with a partial tail (see the SSA IR
record) holds vectors of fewer lanes than thirty-two. `Mir_vsplit ~partial`,
which `Rv32_select` passes at 128-byte registers only, keeps such a vector as
one slice of its own lanes. `Rv32_vop.partial` names the counts 1-31 other
than 4, 8 and 16 (those name a register's binary32 lanes, a register's
16-bit lanes and a group of four). A partial vector's binary32, int32, mask
or 16-bit lanes live in a whole group of eight (`Rv32.shape`), and its forms
run under `Vconfig.M8_part n`: `vsetivli zero, n, e32, m8`. The configuration
tracker re-establishes it like any other. The bfloat16 forms and the 16-bit
integer path (`Vle_int`, `Vnsrl16`, `Vse_int`, `Vext`) keep VL across their
e16/m4 switch, so they run at the remainder's length unchanged. `Mir_lower`
gives a partial vector's 16-bit cells the whole-register sequences (native
form, `half32`, `bf16_round`) rather than lane-by-lane inserts and extracts,
which selection takes only on a single register.

## Allocated stage, checking and reference allocation

**Form** (`Mir_phys`): SSA is gone. A location is a register view or a frame
slot (read and written whole, before layout). A block has no parameters: its
origin is the selected block it realizes or the selected edge a split block
carries, and its entry contract lists where each selected parameter arrives.
An executed instruction keeps its selected form — whose virtual operands are
correspondence metadata only — plus one location per use and per result;
moves carry the value they transfer as a witness. Terminators branch on
located operands, jump, or return values already in convention registers.

**Physical verifier** (`Mir_phys_verify`): each location fits its value (bank
and width; a condition only in the condition register; a slot exactly the
value's bytes), no reserved register is touched, operand counts match, fixed
operands are in their register, a tied result shares its use's unit, an
early-clobber result overlaps no use, instruction operands are registers.

**Physical interpreter** (`Mir_phys_interp`): register units with a validity
mask per bit; every register starts undefined; a result is written under its
form's write rule (zero-upper or merge); a declared clobber leaves its units
undefined; slots hold a value of the size written. It never consults virtual
names: operands resolve by position to their listed locations.

**Checker** (`Mir_checker`, in its own library with no allocator import): from
the selected program it takes what each use expects; from the allocated one
what each location holds, by symbolic dataflow over units and slots (a holder
is a value and the width it was written at). Moves copy a holder after
verifying the witness; an instruction checks its uses, forgets clobbered
units, the condition register when it changes condition state without a
condition result, and every older holder of the values it defines (a stale
loop-iteration copy), then records its results. Entering a block's
realization renames the carrying selected edge's arguments to the block's
parameters at the claimed locations. States meet by intersection to a
fixpoint, so a value unknown on any path is unknown at the join. Structure is
checked too: each selected block realized once, its instructions present in
order, terminators reaching the selected targets directly or through one
split block of that edge. A rejection is a compiler error; the artifact is
never run.

**Reference allocator** (`Mir_ref_alloc`): every value in its own slot;
operands reloaded into per-position scratch registers (or their fixed
register), the result written to a result scratch (or its fixed or tied
register, or the condition register) and spilled. Parameters live in slots, so
an edge is a simultaneous slot-to-slot transfer resolved by
`Mir_parallel_copy` — a move whose destination nothing pending still reads
goes first; a remaining cycle saves one destination to a cycle scratch; overlap
decides "still read" — placed at the end of a single-successor block or in a
split block. AArch64 draws scratch from x9-x14 and v16-v21 (`A64_regs`).
`Mir_ref_alloc.Mutation` injects allocation defects for evidence.

**Calls.** The fallible convention is a status return: every selected
function returns its results then an `i32` status (0 success); on failure the
callee has already stored its record and no result is defined. AArch64 `bl`
takes its arguments and results in fixed registers (AAPCS64 sequences:
x0-x7 with W views for 32-bit values, v0-v7 as S or D; several results in
the same sequence, an extension of the base convention) and clobbers every
bit AAPCS64 does not preserve: x0-x18, x30, v0-v7 and v16-v31 whole, the
upper 64 bits of v8-v15, NZCV. Selection follows a call that may fail
(a helper declaring failures, or a function that can reach `fail` or such a
call) with a branch on its status whose taken side returns that status, the
record untouched; the block splits there and later order states are remapped
to the continuation's. A call that may fail with results, or from a function
with results, is refused in this slice (neither result could be left
undefined). The selected interpreter runs a callee function in its own frame
and a helper by its model, storing a failing helper's record exactly as an
owned native helper must; the physical interpreter does the same over shared
registers with a frame of slots per activation, invalidates exactly the
clobbered bits after the call, and on every function exit compares each
callee-saved range that was defined on entry (a change is a
`preserved_state` defect). The checker kills a holder only when the clobbered
bits overlap the bits it was written with, so a D value in v8 survives a call
and the same value in v16 does not.

**Frame realization** (`Mir_frame`, target hooks in `Mir_sel.TARGET`,
`A64_frame` and `X64_frame`): slots become memory based on the stack pointer
(`Mem {base; offset; bytes}`). Layout gives each slot and save word an aligned
offset (an optional pad forces large offsets in tests); the frame size plus
any pushed return address keeps the stack 16-byte aligned, and each target
decides which stack-pointer steps encode and keep its own alignment (AArch64
multiples of 16, as an access through a misaligned SP faults; x86-64 whole
words). A function's frame size is `None` until realization. The prologue moves the stack pointer in encodable
steps (a 4 KiB-multiple part and the rest; a frame needing more is refused as
beyond the code model), saves the link register when the function calls,
every callee-saved register it writes, and — in the entry function — the
caller's FPCR, which it then zeroes (round to nearest even, no flush to zero,
no default NaN, no traps); an epilogue before every return, failure exits
included, restores all of it. An offset no access encodes is reached through
reserved x16: a late `add` computes the address and the access is based on
x16; FPCR travels through reserved x17. Late forms touch only reserved
scratch, the stack pointer and control registers; saves move preserved, link
or reserved registers whole. The physical verifier checks frame accesses
(based on SP or reserved scratch, inside the frame, encodable), step
encodability and alignment, and save widths. The checker resolves frame memory
through address holders (`entry SP + k`, tracked through `Sp` steps and late
address arithmetic), kills overlapping frame bytes on writes, and otherwise
treats realized programs like abstract ones. The physical interpreter, with
`~realized:true`, runs on a stack region: an activation may touch only its
own frame, a spilled pointer keeps its provenance while its bytes are
untouched, a call needs an aligned stack, an exit needs the entry stack
pointer back and the link register's return address intact, preserved state
and FPCR are compared on every exit, and an FP form under any FPCR but the
modelled zero is unsupported. Bounding the window per activation stands in
for canaries: any access outside it is a defect at once.

**Liveness** (`Mir_liveness`): live-in/out to a fixpoint (block parameters
define, edge arguments use at the source's end, order excluded) and linear-scan
intervals over reverse postorder with two positions per instruction, lifetime
holes, and loop-header extension. A value's range covers each read; coverage
where a value is dead is accepted imprecision from the loop rule — reverse
postorder need not keep a loop contiguous, so a header's live-ins can cover
blocks of an unrelated loop. Allocation may treat such coverage as occupancy,
but no move may read a value there: on a path around the other loop the
register can hold something else, which the checker reports.

**Production allocation** (`Mir_linear_scan`, after Wimmer and Franz): the
same intervals allocated as pieces, each wholly in one register or spilled,
split only at even positions — before an instruction, where a parallel copy
moves every piece that changes location there, or at a block start, where
edge resolution does. An instruction's operands and results and a branch's
test are *needs*: the piece holding a value there is in a register. A piece
that needs one at once is never spilled: it evicts an occupant the evicting
instruction does not itself need (split where the eviction lands, which for
a definition is the instruction before it), and a definition whose next use
is farther than any occupant's holds the register only until the next
instruction, then is stored. Only fixed and tied operands, edge arguments and
moves read a slot, so linear scan keeps none of the reference strategy's
operand or result scratch: those registers are allocatable, and only the
parallel copy's slot-to-slot and cycle scratch stay out of the pool, unless the
pool says a shape's cycles go elsewhere (`POOL.cycle_in_frame`): then a
transfer with no slot-to-slot move breaks its cycle through the copy scratch,
free there, and one with such a move through a frame slot of the value's
size, declared only where one is used. RV32's LMUL 8 pool does this for its
groups, so v0-v7 joins v8-v15 and v16-v23. Evidence: `test/machine_model/scan_test.ml`
runs the kernels with every cycle so placed, all checked; an undeclared cycle
slot, a cycle slot that is a spill slot, and the copy scratch taken beside a
slot-to-slot move each turn it red. A cycle
break saves the register as its readers read it, which matters once a W and
an X view of one register meet in one transfer. Fixed uses and results block their register for the instruction
and are reached by moves; a call's clobbers block the views it writes (so
AArch64's v8-v15 keep scalars across a call); an instruction's own results
ignore its clobbers, being written after them, and a fixed result's block is
ignored only by that result; a tied or early-clobber result
opens at the instruction's read, and a tied operand is copied into the
result's register — as part of one parallel copy with the split transitions
at that instruction, every source read where it was before it. A tied operand
the instruction reads last, and only once, ends just before it instead, and
the result takes its register when that is free for the result's whole piece:
the copy becomes a move to itself and vanishes. On x86-64 those copies were 80%
of executed register moves (`test_convnext2`: 213M of 268M over its first 30
invocations); with it, executed register moves fall from 591M to 291M over the
whole of `test_convnext2` and from 778M to 328M over `mobilenetv2_050`'s first
60 invocations, while frame stores rise there from 43M to 60M (the result
holds the operand's register longer) and fall here from 125M to 103M — a
tenth and a sixth less executed work. An untied result passed along an edge
to a block parameter that its instruction reads for the last time takes that
parameter's register on the same terms (a loop's accumulator, `acc' = acc +
x` carried back as `acc`), so the back edge moves nothing; every allocator
census in the suites moved fewer registers with it and none more (AArch64's
four-row tile 229 executed register moves to 69). The register free longest wins (preferring the value's
previous one); with none, the occupant whose next use is farthest — weighted
tenfold per natural loop around it — is evicted, or the current piece is
spilled when its own next use is farther still. A value with no use ahead
that lives across the back edge of the innermost loop around the eviction
counts its first use in that loop, on the next trip: the layout puts a loop's
header before its body, so a bound the header compares reads as never used
again, and was the first victim. Loop depth is natural-loop membership, not
a span of the layout, whose exit blocks sit between a loop's header and its
body. An evicted occupant is split where its moves run least often (Wimmer
and Franz's spill position out of loops): the latest of the cheapest of right
after its last read, a block start since, and the eviction point, a split
costing the depth of the hottest edge it separates — register on one side,
slot on the other — or of the block it falls in. So a value a loop never
reads is stored before the loop rather than in it. Over the whole of
`test_convnext2` this takes x86-64's frame stores from 45M to 22M (moves
unchanged at 71M), and over `mobilenetv2_050`'s first 60 invocations from
102M to 82M; AArch64 does not spill there. A layout with each loop's body
contiguous (exits after it) halves the moves instead, but raises
mobilenet's stores to 122M, and leaves the hole fault below uncaught: it
was not kept. Moves are emitted only for values live by
dataflow. Spilled values share slots when their spilled pieces never overlap.
A value whose instruction reads nothing and is pure, total and unconstrained
is rematerialized: no slot, a reload becomes a `Remat` of the selected
instruction, a store is dropped. `Remat` is a physical instruction of its
own: the physical verifier admits only such instructions into one register,
the checker requires it to be the function's own selected instruction and
keeps every other holder of the value, and it is not the instruction's one
realization. The model adapter's `Scanned` route runs linear scan, frames and
publication. Fault injection: call clobbers not blocked, inactive intervals
ignored, an occupant evicted at an instruction that needs it, a split without
its move. The checker catches the first and last on both targets; the hole
on the three-register pools, and with full ones on x86-64 through a padded,
strided convolution over a batch of two, whose loop exits reload values while
every other register is taken (AArch64's larger pools always leave one free
there); the physical verifier catches the needed eviction on both
three-register pools as an operand in a slot, and with full pools no eviction
meets an operand of the evicting instruction.

**Vectors in registers and frames** (M11.3). A register-wide slice is one
value of 128 bits (Q, XMM) and a half of 64 (D, the low half of an XMM); the
physical verifier, both allocators and the scratch views take them like any
float, and a spilled one gets a 16-byte slot. The physical interpreter packs
lanes into the register unit's two words and reads them back by the value's
lane count, and moves a vector through frame memory a word at a time. A call
clobbers the upper half of AArch64's v8-v15, so a Q value cannot stay there
across a call: given only v8-v10, linear scan keeps such a vector in its slot,
and with the call's clobbers ignored the checker reports the stale register.
A spill given half a vector's bytes does not fit its value and the physical
verifier rejects it. Row-blocked vector matmul under the production pipeline
(4x8x32, neon128): AArch64 keeps one and two rows' accumulators in registers
and spills at four (peak 41 FPR values); x86-64 spills in the loop at every
factor (14 of its 16 XMM registers allocatable): 4, 15 and 42 hot FPR stores
at one, two and four rows.

**Scheduling** (`Mir_schedule`) runs on the selected program before liveness
and allocation, one block at a time — so nothing is speculated across a branch
or a failure check. A block's dependence graph, taken from its source order,
holds a value's definition before its uses, the order chain (every load,
store, call, event and `undef` keeps its place relative to the others: there
is no alias analysis), and condition state: a flags writer stays on the side
of each `Flags` value's range (definition to last use) it started on, stricter
than the verifier's rule. A schedule is checked to permute every body within
that graph, the selected verifier runs again, and a changed order is a new
revision. The production policy, `Sink`, places a pure, flags-preserving
instruction whose results stay in the block just before its first dependent's
source place, unless that would lengthen an operand's life (an operand not
read at or after the new place); the `Scanned` route schedules so before
linear scan. It cuts spill stores on three-register x86-64 pools (sdpa 114 to
91), barely moves them on three-register AArch64 pools (80 to 78), and with
full pools is neutral to slightly worse (x86-64 sdpa 25 to 30); sinking a whole pure chain to its
final consumer spilled more, and sinking past an operand's last use spilled
row-blocked vector accumulators (AArch64 matmul, two rows: 4 hot spills, none
with the rule). `Reverse` (latest ready first) is evidence
only: the legal order farthest from the source, run bitwise on every model
route, and with any one dependence class dropped refused by the check.
The structured route's kernels are compact enough that softmax and sdpa leave `Sink` nothing to move and the flags class is caught on two or three kernels, so the comparison route's kernels (`Direct`, same graphs) are a second fixture set pinning sink moves and the flags mutation on four.

**Pressure feedback** (`Mir_pressure`, `Mir_blocking`). A kernel's pressure is
counted, never timed: the most values live at once per bank of the selected
program, the spill stores and reloads per bank in blocks on a cycle of the
physical one (its hot loops) — also by natural-loop depth (a back edge's
target dominates its source) and in innermost loops, those holding no other
loop's header — the largest realized frame and the helper calls,
all after the production pipeline (sink scheduling, linear scan, frames). The
model adapter's `Feedback` blocking feeds it back to structured SSA: the
candidates are the unblocked exact program and the exact program with
independent outputs blocked at each group size (8, 4, 2) the SSA pass itself
admits for some loop — bounded and each already legal, and bitwise the
unblocked program — and the choice is the candidate whose hot loops spill
least, the largest group among equals. Precision and operation order are never
a candidate, so a spill is reported or avoided, not hidden. On the CI models
AArch64 keeps every blocked matmul's accumulators in registers at group 8 and
spills in no loop. x86-64 allocates ten GPRs (rsp, rbp, r10 and r11 are
reserved, rcx and rdx the parallel copy's scratch) against a peak demand of
24-26 before address hoisting (below): hot GPR spills then remain in 578 of
3859 invocations (3507 stores, 2886 reloads; 21925 stores in 3453 while the reference strategy's operand and result
scratch stayed out of the pool, 4653 in 665 before the access fold dropped zero
coordinates and unit extents, 3784 before evictions were split out of loops),
and feedback blocks invocations where it once blocked none. What stays live is the kernels' own index state,
not address temporaries: in a convolution, the six loop counters, the clamped
window bounds and the row and column bases are live through the innermost
loop, and the spilled values are those loop parameters, integer selects and
narrowed index sums. By depth, 4088 of x86-64's 7683 hot spill moves are in
innermost loops and 3712 at depth 5 or 6, a convolution's kernel-window loops,
and most of them are of values those loops read. Static counts are no proxy
for executed moves, though — a convolution's kernel-window loops run three
taps. The physical interpreter counts what a run executes of the allocation's
making (`Mir_phys_interp.Traffic`: frame stores and reloads, register moves,
rematerializations, other instructions), each allocated route's kernel
accumulates it, and the census's `--traffic` runs a model's invocations on a
target's production pipeline, compares them with the reference and reports it
by operation.

**Address hoisting** (`Mir_offsets`, generic to generic, in both selectors
after the vector split). An address is a pointer plus an i64 byte offset; the
offset, read through additions, subtractions, multiplications by a constant
and sign extensions, is coefficients times leaves plus a constant — exact
modulo 2^64, and an extension of a `narrow` result is the narrowed value
itself (out of range, the `narrow` is already a defect), so no bound is
needed. In an innermost natural loop with a preheader (the header's one
predecessor outside it, ending in a jump), the base and the terms whose leaves
are defined outside the loop become one pointer at the end of the preheader,
shared by every access with the same base and terms; inside, an address adds
the varying terms, their common factor last so a scaled address form takes it
(once per block for accesses sharing them), then its constant, which both
selectors fold as a displacement (x86-64 `[base + index*scale + disp32]`,
AArch64's unsigned scaled immediate). A view's address counts as a term
defined outside: a loop at function level whose accesses' only term is its own
counter (every one-row kernel, and every loop `Ssa_opt_collapse` makes) still
moves each base out of the loop and carries one pointer advanced by the
counter's step. Before that rule such a loop re-read every base from the table
and multiplied the counter on each trip: residual add 1x67 at m4 on Coral's
RVV core went from 329 to 252 cycles, 40 to 25 a trip. Pure instructions and narrowings nothing
reads are then deleted, and the result is verified again.

Each preheader still read its own bases, so a kernel with loops in sequence
(a one-row norm: the sum, the scaled body, its remainder) loaded every base
from the table again after each loop, a chain of dependent loads before the
next one started. `Mir_cse` (RISC-V and AArch64 selectors, after the 32-bit
index arithmetic) computes each view's `addr` once, first in the entry block,
and every other `addr` of the view reads it: `addr` reads nothing and the
table is fixed for the call, so the entry dominates every use, and a base the
allocator spills is rematerialized where it is read, as a repeated `addr` was.
A base read once moves too: first in the entry, its load issues before the
constants are made (RMS norm 2x160, 7 cycles). In a function that calls, a
view addressed once stays put: moved above the call into the matmul helper it
lived across it in a callee-saved register, saved and restored (matmul 1x1x1,
1 to 3 cycles).
On Coral's RVV core (2x160 + 1x67 + 1x33, LMUL 8, `Fp32_relaxed`): RMS norm
f32 1413 to 1380 cycles and bf16 1649 to 1618, residual add f32 549 to 521 and
bf16 668 to 644, tanh GELU times up f32 3202 to 3152 and bf16 3374 to 3331.
The x86-64 selector runs no `Mir_cse`, so it keeps one per preheader.

Only the innermost loop, measured. Moving each pointer's own offset out
through the enclosing loops too built a tower — a pointer per access per
level, each live through every loop inside it on top of the counters — that
raised x86-64's peak GPR demand from 24-26 to 29-32 and its hot spill sites
from 3507 to 7959 stores; executed, it cut instructions by 35-40% on
`test_convnext2` but raised `mobilenetv2_050`'s frame stores by 42%. Innermost
only, peak demand is 22-28, hot spill sites 4082 stores in 675 invocations,
and AArch64 has none. Executed over the whole of `test_convnext2`, x86-64
runs 1613M instructions, 591M register moves and 43M stores and reloads each
(2380M, 916M and 73M without hoisting), AArch64 1556M instructions instead of
2419M; on `mobilenetv2_050`'s first 60 invocations x86-64 runs 1981M, 778M
and 125M (2281M, 863M and 139M) — every invocation equal to the reference.
The source harness runs every scalar kernel with and without it, and an
address missing a varying term (`Dropped_term`) reads the wrong elements
there.

**Soft fused multiply-add** (`Mir_soft_fma`, generic to generic, in the x86-64
selector when the FMA feature is absent). A scalar binary32 `Ffma` becomes
`F32_math.fma32` step for step: the product in binary64 is exact, TwoSum splits
its sum with the addend into `s + e`, and when `e` is nonzero `s` is replaced by
the binary64 neighbour whose last mantissa bit is odd (a bitcast and an integer
nudge toward or away from zero) so the one rounding to binary32 sees a sticky
bit; an `e` that is zero or NaN takes `s`, as the nonfinite fallback does. Every
step is evaluated and the result selected, so no branch is added. It is
bit-equal to the instruction, which a rounded multiply and add is not: a product
exactly halfway between two binary32 values with a tiny addend of either sign
(`(1 + 2^-12)^2` plus `+-2^-60`) separates them, and the evidence suite uses it.
A vector or binary64 `Ffma` is left for the target to refuse.

**32-bit index arithmetic** (`Mir_narrow`, generic to generic, in both
selectors after address hoisting, which reads through the extensions it
removes). A `narrow` to 32 bits of an i64 addition, subtraction or
multiplication equals the same operation at 32 bits on the operands truncated
(two's-complement arithmetic is a ring homomorphism modulo 2^32), and a
truncated sign extension is the extended value, so in-domain index sums and
scalings read their 32-bit operands directly and the extensions left unread
are deleted. Only the narrowing's own defect is lost, for operations the
source proved in the index domain. Executed, it removes about a ninth of the
instructions: x86-64 runs 1431M instead of 1613M over the whole of
`test_convnext2` and 1770M instead of 1981M over `mobilenetv2_050`'s first 60
invocations, AArch64 1374M instead of 1556M. The source harness runs every
scalar kernel through it too, where a narrowed constant one larger
(`Shifted_constant`) steps a loop past outputs it should write.

**Pruning** (`Mir_sel.prune`, both selectors, before the selected verifier).
A selected instruction nothing reads, not ordered, clobbering nothing and with
no fixed or early-clobber operand is removed, to a fixpoint — chiefly the
arithmetic an address form folded in (x86-64's `[base + index*scale + disp]`
reads the index, leaving the multiply and add it replaced unread), whose
two-address forms also cost a copy and a register each. Executed, x86-64 runs
1169M instructions, 70M register moves and 33M frame stores instead of 1431M,
246M and 57M over the whole of `test_convnext2`, and 1660M, 243M and 92M
instead of 1770M, 327M and 103M over `mobilenetv2_050`'s first 60 invocations;
AArch64, which folds no index, is unchanged. With values only a terminator
reads counted as unread (`Pruned_live`), the re-run selected verifier rejects
a branch reading a value nothing defines.

**Immediate operands** (both selectors). Folding constants into immediate
forms takes executed instructions over the whole of `test_convnext2` from
1169M to 1049M on x86-64 and from 1374M to 1192M on AArch64, and over
`mobilenetv2_050`'s first 60 invocations from 1660M to 1414M; every tensor is
still bit-identical. On x86-64 the frame traffic moves the other way: the
constants used to be the cheapest values to evict, rematerialized for nothing
(7.6M rematerializations on convnext, 0.8M after), and without them linear scan
spills real values instead. Convnext's frame stores go from 33M to 38M, and
mobilenet's from 92M to 109M. In convnext's first conv2d, one value now spills at an outer
loop header and reloads on every back edge; that placement is still open.

**Executed profile.** `Traffic.ops` counts the executed instructions by
origin role and mnemonic, from how often each block ran, and sums to
`Traffic.instructions`; `census --traffic` prints it. Over `test_convnext2`
on x86-64, address formation is 30% of what runs (the sign extension,
multiply and add of an index recomputed every iteration: 16%, 6% and 6%),
float decode 34% (an f32 element is a 32-bit load, a move to XMM and a
widening: three instructions), compute 34%; on AArch64 address formation is
43%, and over `mobilenetv2_050`'s first 60 invocations on x86-64 50%. A
pointer induction variable per access stream (strength reduction) and a
float load straight into the FP bank are what this points at; in the planned
binary32 kernels, an f32 lane widened to f64 by decode and narrowed straight
back by compute is another fifth.

**Compare and branch** (both selectors). Branching on the flags instead of a
materialized predicate takes the same runs to 913M instructions on x86-64
(convnext) and 1124M on AArch64, and mobilenet's 60 invocations to 1202M.

`Feedback` ranks candidates by static hot spill sites. Weighting each site by
the trip counts of the loops around it (a header branching on a parameter
below a constant, entered at a constant and stepped by one; unknown counts
taken as four) was built and measured, and not kept: it estimated a one-row
matmul's executed spills exactly and blocked ones two to four times over, but
changed no choice on any CI model for either target — where groups compete,
both orders agree. Executed, the choices pay: over the whole of
`test_convnext2`, x86-64 with feedback runs 978M instructions and 88M register
moves against 1169M and 70M unblocked, at the same frame traffic.

## Host numerics

OCaml's arm64 backend contracts `x *. y +. z` into one fused instruction. Any
host computation that must round a product before a sum (an unfused oracle, a
two-step reference) hides the product behind `Sys.opaque_identity`;
`Ssa_scalar`'s unfused `Float_fma` path does, and so does the reference error
function (`Expr`'s Abramowitz-Stegun form), which on AArch64 had compiled to
five fused instructions and differed from the as-written formula — the one
the C (`-ffp-contract=off`), Wasm and JavaScript evaluations compute — by an
ulp at 0.5. Still fused on AArch64 and outside this design's scope: the Loop
reference interpreter's unfused binary64 `Fma` branch and the `arange`
factory's `start + i * step`.

**Recorded contraction implementations (2026-11-08).** The compilation
summary now carries typed `Contraction_engine` capabilities (descriptor plus
engine) copied from final SSA. The canonical codec round-trips them; lowering
rejects missing/different choices and conflicting engines for one descriptor.
The source subject also includes SSA's printed engine metadata. Generic helper
names and their mathematical interpreter models are unchanged.

RV32 helper realization reads the recorded engine from the published summary.
An explicit vector choice bypasses the matrix-realizer callback; a matrix
choice without a matrix realization is refused. Legacy unannotated helper
programs retain their prior realization path. Coral rechecks recorded choices
against the actual image configuration; it cannot silently replace one.
Tests catch deliberately discarding the choice in the backend and deliberately
removing the SSA/summary consistency check. This moves engine selection before
MIR, rather than adding another independent selector inside the cost model.
