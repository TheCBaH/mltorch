# Structured SSA computation IR — implemented design

Libraries: ssa_backends, ssa_bridge, ssa_c, ssa_ir, ssa_js, ssa_lower, ssa_wasm
Status: 2026-11-12 — implemented

Implemented: the typed structured IR (verifier, printer,
reference interpreter), direct source lowering including Region programs, locals,
scans and groups, the differential harness, the analyses and optimizations over
it, the vector form (`Ssa_vectorize`, `Ssa_vec_expand`), the CFG form with its own
lowering, verifier and interpreter (`Ssa_cfg_*`, which Machine IR lowers from),
direct C, JavaScript and WebAssembly emitters, and whole-model bundles. The
semantics, task list and per-task evidence live in the
SSA design, implementation plan and tracker in the sibling design repository;
this file records what the code in `lib/` actually does and where it deliberately
differs from the proposal.

## Libraries

| Library | Role | Depends on |
|---|---|---|
| `lib/ssa_backends` | Producers for the whole-model bundles: lowers each kernel (directly, or through the Loop converter when asked) and hands it to an emitter | `js_ast`, `loop_ir`, `native`, `ssa_c`, `ssa_ir`, `ssa_js`, `ssa_lower`, `ssa_of_loop`, `ssa_wasm`, `wasm_ir` |
| `lib/ssa_bridge` | Differential harness against `Kernel_eval`; the `Loop_of_ssa` converter | `loop_ir`, `native`, `ssa_ir`, `ssa_lower`, `ssa_of_loop` |
| `lib/ssa_c` | Direct C emitter | `loop_ir`, `ssa_ir` |
| `lib/ssa_ir` | IR: ids, types, ops, regions, builder, verifier, printer, interpreters (structured and CFG), analyses, passes, vector form | `attention_block`, `attention_layer_block`, `contraction`, `f32_math`, `norm_block` |
| `lib/ssa_js` | Direct JavaScript emitter | `js_ast`, `loop_ir`, `ssa_ir` |
| `lib/ssa_lower` | Direct lowering of a `Fusion_plan.t`; runs a lowered program over bound tensors | `native`, `ssa_ir` |
| `lib/ssa_of_loop` | Loop program to structured SSA: the converter behind the structured route; a refusal is a typed construct | `loop_ir`, `native`, `ssa_ir`, `ssa_lower` |
| `lib/ssa_wasm` | Direct WebAssembly emitter | `loop_ir`, `ssa_ir`, `wasm_ir` |

Every library also depends on `core`, `err_trace`, `expr` and `fmt`. The emitters
reuse `loop_ir`'s index, failure-record, numerics and per-target runtime modules
and parts of its emitters (`Loop_c_base`, `Loop_wasm_ctx`, …), not its lowering.

`ssa_ir` owns no tensor, kernel or graph type, so it cannot reach a native process
API or a physical target. Its block dependencies (`attention_block`,
`attention_layer_block`, `contraction`, `norm_block`) are descriptor libraries
that depend only on each other, `f32_math`, `err_trace` and `fmt`. Nothing in `loop_ir` or `native` knows SSA exists. A
module in `ssa_lower` may not be named `Ssa_lower`: a wrapped library's module of
its own name becomes its interface and hides its siblings (the lowering is
`Ssa_lower_plan`).

## Representation

- Values are `{id; ty}`; ids are `Core.Tagged_int` types, one per space (value,
  region, buffer, revision), so one cannot be passed for another. A buffer id is
  the tensor id it was lowered from.
- Operations are data (`Ssa_op.t`) with runtime type witnesses; `Ssa_typing` is
  the single typing rule, used by the builder to mint results and by the
  verifier to check declared ones. The builder adds phantom types on top; a
  transformed or hand-built program is checked by the verifier alone.
- Regions are `{id; params; body; yields}`; `Ssa_stmt.t` is parametrized by its
  region type so the region record can be named `t` in its own module.
- **Effects are explicit and linear along a path.** An effectful operation
  (`Index_add`, `Index_scale`, `Load`, `Store`, `Mark`) names the effect it
  consumes (`token`) and returns the next as its last result. `for`,
  `ordered_sum` and `if` each carry exactly one effect in their signature.
  `if` branches both start from the incoming effect (path-sensitive: only one
  runs); a loop body can reach the outer effect only through its own parameter.
  The verifier rejects forks, stale reuse and a lost chain.
- Loads check their coordinate and fail with the first axis outside, in
  `Expr.Axis.all` order. Checked index operations fail at the operation that
  leaves the 32-bit domain, with its operands, even if a later one would return
  to range. A flat access or a store outside its buffer is a defect
  (`Invalid_argument`), never a row.
- A failure ends the invocation (`Err.Escape` in the interpreter). There is no
  failure terminator yet; failure is a dynamic outcome of an operation.
- An instruction's `origin` is its provenance: `Value` names the stored value
  whose lowering made it (buffer and the extents of its iteration domain, in
  axis order), `Output` a buffer it stores to, `Unknown` neither. A pass keeps
  the origin of what it moves or rewrites and gives a clone its source's. The
  passes behind `Ssa_rewrite.program` inherit it for every instruction a rule
  makes without one, nested loops included; precision narrowing, lane
  expansion and the control-flow lowering carry it themselves (loop control
  takes the origin of the loop). The tests pin, per pass, zero `Unknown` and
  that each stored value's nest, domain included, is attributed to that value.
  The origin is part of the printed program, so it is part of a plan's
  subject digest.

## Scalar semantics

- **Index.** `Add` and `Scale` are checked and effectful; `min`, `max`,
  `clamp_low`, `floor_div` and `ceil_div` (positive literal divisor, a
  mathematical floor and ceiling for a negative numerator) are total and pure.
  A literal outside the 32-bit domain or a non-positive divisor is a typed
  refusal at lowering, never narrowed.
- **int64.** `add`, `sub` and `mul` are modular. `div` is checked (a zero
  divisor fails first, then `min_int / -1`) and `float_to_i64` is checked (NaN,
  an infinity or out of range). `i64_to_f64` rounds once at binary64 and
  `i64_to_f32` once at binary32: the integer's top 24 bits and a sticky bit, not
  a conversion through binary64 (checked against an integer-only oracle).
  Narrowing an int64 to an index is a defect outside the domain; a gather checks
  its raw index in the int64 domain before it normalizes and narrows.
- **Selection.** A source `Select` lowers to an `if`, so only the selected arm
  loads, fails or loops; the `select` operation only chooses between values
  already computed and exists for reductions and for passes that have proved an
  arm total. `pred.or` is not a short circuit.
- **Maxima.** A float `max` is `Expr.Max_op`'s `Float_max`; argmax advances value
  and index together under `pool_better`, whose ties keep the incumbent and whose
  NaN re-triggers (so the last NaN wins). The max-pool intrinsic is the
  rows-then-columns double loop over its clipped window, written with the same
  operations.
- **Formats.** A buffer is one of bf16, bool, f16, f32, f64, i16, i32, i64 or i8,
  the quantized two carrying `scale * (q - zero_point)` per tensor or per channel
  along C. A load names its decode; a flat offset cannot name a channel, so the
  verifier rejects a flat access on a per-channel buffer, and per-channel
  parameters must cover exactly the C extent. A `Filled` input is a scratch
  buffer that is never written: its read checks the coordinate against the shape
  and folds to the value a materialized fill decodes to.

## Regions, locals and scans

- **Locals are scratch objects.** `local.alloc` makes a fresh object of binary64
  cells, every cell unset; `local.write` and `local.read` address it by index. A
  read of an unset cell is a defect, never an undefined value. A Region program
  allocates each local inside its key's region, so what one key wrote is never
  visible to the next by construction; reusing an object across keys is a later,
  proved optimization. A read outside an object fails as the reference's unbound
  local when the object names a variable, and is a defect when it does not.
  `check_local` is the range check of a vector read or a scan's `prev`.
  `vec.local_read` and `vec.local_write` address cells `at` to
  `at + lanes - 1`, lane `k` cell `at + k`, each cell still one eight-byte
  slot at the type it was written at. The verifier accepts one only where
  the ranges prove the last lane inside the object its allocation made
  (`local_lanes_in_bounds`; an object reaching the access any other way is
  unproved), so neither can fail as an unbound local; a read of an unset
  cell stays a defect. The expansion is one scalar read or write a lane at
  `at + k`, in lane order.
- **A trace** is written row 0 from the initializer and rows 1..steps from the
  update, each lane charged against the meter before its update runs; its cached
  read checks the row, then the lane, before either is used (`check_scan`), so
  the row wins a simultaneous failure. An **inline scan** reserves `2 * width`
  live state, fills two rolling rows, charges per lane update, copies the next
  row back, reads the lane and releases the state.
- **The meter** (`meter.reset|charge|reserve|release`) is invocation state with
  the program's scan limits. A Region key starts a fresh meter, and so does a
  pixel cell that reads it: whether a key or a cell reads the meter at all is
  found by lowering it once into a block that is thrown away
  (`Ssa_builder.probe`), because a reset the emitters then declare meter state
  for, and never use, does not compile.
- A group lowers to one nest over the canonical key: the shared locals once per
  key, then each member's emitter over its own Whole axes at its own physical
  key, each with its own conversion and store.

## Analyses and passes

- **`Ssa_expand_attend`** replaces each `Attend` whose precision is binary32
  (`Attention_block.Precision`) with the loops of `Attention_block.eval`: per
  batch and head the keys in blocks, each block's scores and context as one
  `Contract` over dense scratch copies of Q, K and V (a `Contract` addresses
  whole buffers and has no base offset, so a block is staged), and the running
  maximum, sum and accumulator updated per query between them. The expansion is
  built once with `Ssa_builder` as a small program over the attention's buffers
  plus eight declared scratch buffers, then cloned in place of the `Attend`.
  The arithmetic is binary64 until `Ssa_precision.to_f32`; narrowed and
  interpreted it equals `Attention_block.eval` bit for bit. A bfloat16 attention
  is untouched: only the Machine IR route realizes it. No emitter needs an
  `Attend` for binary32; each needs `Contract`.
- **`Ssa_expand_contract`** replaces a `Contract` with its loop nest (an ordered
  sum per output cell, seeded with +0 or the output's own cell) for a backend or
  Machine IR route that realizes none of its own. `Ordered` over binary32 or
  bfloat16, and `Fused_sequential` over binary32: the fused form is the same
  loop, fused by the plan's dot contraction (`Fp32_contracted`) when it is
  lowered, so the caller must run it under that plan. A bfloat16 C is stored
  rounded to binary32, then to bfloat16 (`store_bf16`), its seed read widened.
  A paired or integer contraction stays. Run after `Ssa_expand_attend`, an f32 attention holds no
  `Contract` and no `Attend`. The helpers both passes share (offsets, counted loops, cell access,
  splicing the built body in place) are `Ssa_expand_util`.
- **`Ssa_norm`** builds a row normalization's loops from its descriptor
  (`Norm_block`), not from the Native norm's lowered Region program, so the
  descriptor defines the arithmetic: per row the mean and the sum of squares,
  the inverse root, the affine output. An `F32_ordered` descriptor's sums are
  `Ordered_sum`s, the sum of squares one product a term, which is exactly the
  site the `Fp32_contracted` plan fuses when it is lowered; an `F32_fused` one
  carries that sum through explicit `Float_fma`s, so C, Wasm and JavaScript
  compute it too. No other site is fused: the plan contracts dots only, so
  `* w + b` stays two roundings. A bfloat16 descriptor has no loops (no store
  rounds to bfloat16).
- **`Encode.Bf16_round`** stores a binary32 value rounded to bfloat16 (to
  nearest even on the high half of its bits, `Attention_block.bf16_round`) into
  a bfloat16 buffer: the only way a program produces bfloat16. Its operand is
  binary32 (a binary64 working value is converted first, which narrowing makes
  the identity), so it needs no binary64 register on RV32. A NaN's pattern
  stores as the canonical `0x7FC0` (`Expr.Value.bf16_value`, tested on the
  bits). A kernel value declared BF16 (`Kernel.Result_conversion.Round_bf16`)
  stores through it too. The interpreter, C, Wasm, JavaScript and Machine IR
  realize it. The vectorizer prices a vector store of it as an ordinary
  contiguous or strided store, as it prices a bfloat16 load: Machine IR
  rounds in int32 lanes and stores 16-bit lanes (the machine IR design
  record), and the C and Wasm backends store such a vector lane by lane
  through the scalar encode. A bfloat16 rounding as an operation
  (`Float_unary Round_bf16`) is ill-typed.
- **`Ssa_attention_layer`** builds a granted attention layer
  (`Attention_layer_block`) as a sequence of existing operations over its
  buffers and declared scratch (norm output, Q, K, V, attention output, output
  projection, residual): `Ssa_norm`'s loops, `Contract`s with bias loops, the
  rotation loops, one `Attend` (which `Ssa_expand_attend` then expands for
  binary32), the epilogue loop and a Post norm. No new operation. A bfloat16
  layer copies each paired product's and the attention's operands into
  bfloat16 scratch through `Bf16_round` (the norm's output, or X; Q, K, V; the
  attention's output) and its projections are `Paired` `Contract`s; on the
  interpreter it equals `eval` at `Bf16_paired` bit for bit. `Mir_model` builds
  a layer's body before the plan at every precision, so the plan narrows its
  loops; the bfloat16 `Attend` and the `Paired` products stay for the
  helpers.
- `Ssa_uses` records definitions, uses and the region tree of one revision and
  answers lexical dominance; it is bound to its revision. `Ssa_range` derives
  integer ranges (a missing fact is the whole domain, `Empty` is an unreachable
  definition; a checked operation's range is its wide range clipped to the
  domain, because an execution that left it failed first) and the claims they
  back: a sum or product stays in the domain, an access stays in its buffer, a
  loop runs a known number of times. `Ssa_effects` summarizes what a statement
  reads, writes, may fail on and counts (a `Contract` or `View_call` seeded
  from C reads C as well as writing it, at every C format; its consumers,
  `Ssa_opt_block` and `Ssa_opt_rows`, only refuse a loop whose reads it may
  write, so the read makes them more conservative and reorders nothing; the
  verifiers' disjointness check uses `Ssa_view_call.reads`, the operands
  alone), and states which buffers may overlap as
  a policy a caller chooses: `Conservative` (any pair may), or `Distinct_buffers`
  for a caller that has established it (a runner that allocates each buffer).
  No pass picks one.
- **Proofs are re-derived, never trusted.** An operation that carries a proof
  (`index.add_in_domain`, `index.scale_in_domain`, `load.in_bounds`) is accepted by
  the verifier only where `Ssa_range` re-derives the claim from the program; a
  second phase of `Ssa_verify.check` does it after the structural walk. This
  replaces a private proof constructor: the proof object would only have named a
  claim the verifier then had to check anyway.
- `Ssa_rewrite` rebuilds a program with a rule applied post-order and returns the
  next revision; a pass states what happens to one statement. `Ssa_scalar` is the
  single definition of the pure scalar operations: the interpreter and the
  constant folder both evaluate through it.
- **Relational bounds** (`Ssa_range`). A window loop's taps run over
  `[max (0, a), min (K, b))` and an access inside it reads `base + k`: inside
  the buffer only relationally, which intervals over `base` and `k` cannot show.
  An induction value keeps the facts its bounds give (`d * k >= a`,
  `d * k <= a`, from `clamp_low`, `max`, `min` and the ceiling and floor
  divisions of a dilation) and a coordinate's linear form, built through the
  additions, scalings and constants that define it, is proved by replacing
  `c * k` with the matching fact's side (depth two) and checking the rest by
  interval. The loop's own bounds are the only premise, and the verifier
  re-derives a proof through the same function. A vector access's coordinate the
  lanes do not move along takes the same proof.
- Passes (`Ssa_opt`): **simplify** (fold, pure CSE, dead pure values) never deletes
  a checked operation, a load, a mark or a meter operation for being unused and
  applies no algebraic identity; **guards** turns a checked operation the ranges
  prove cannot fail into its in-domain form (pure, its effect reconnected), a
  load proved in bounds into the unchecked form, deletes a check that cannot
  fire, removes a loop that cannot run and inlines one that runs once; **hoist**
  moves pure total operations out of any loop and a load only when it is in
  bounds, the loop runs, and nothing in it may write what it reads; a
  `local.read` moves under the same three shapes of proof: its object is
  allocated outside the loop, the loop runs, its index is a constant inside the
  object's slots, and no `local.write` in the loop (however nested) names the
  object (`Ssa_effects.writes_local`). The loop-runs condition is what keeps a
  hoisted read from reaching a cell nothing wrote. A varying or non-constant
  index stays put. This is what lets a reduce-then-pointwise kernel (RMS norm)
  vectorize its pointwise loop, which reads the reduction's one-cell result on
  every trip and `Ssa_vector_body` has no vector form for; **share**
  replaces a repeated load by the earlier one until something may write its
  buffer, and discards what a loop body may overwrite on entering it; a
  vector load repeats another only at the same lanes and steps (the plans run
  it after vectorizing, so the two loads of `x * x` become one and its four
  relaxed accumulators no longer spill on Coral); a `local.read` of the cell an
  earlier `local.write` or read named (same object and index values) is the
  value written or read, until any scratch write, since another index value
  may name the same cell; the share pass then deletes an object no read is
  left of, with its writes when each is to a constant cell inside it (a write
  outside is a defect the deletion would hide), keeping the marks. RMS norm's
  per-row scratch round trips go: on the Coral RTL core (2x160 + 1x67 + 1x33,
  LMUL 8, `Fp32_relaxed`) f32 1517 to 1413 cycles, bf16 1763 to 1649;
  **convert_ifs** (`Ssa_opt_if`, planner pipelines only, after guards) turns a
  branch whose arms hold only pure instructions and loads proved in bounds into a
  select over the arms' values: both arms run, which cannot fail or count, the
  then arm's loads precede the else arm's on the one effect chain, and an arm with
  a checked operation, mark, store or loop keeps the branch. A lowered clamp or
  guarded load is a branch, and the vectorizer holds no branch in a loop body.
  The driver verifies every revision a pass returns.
- **Dense-row collapse** (`Ssa_opt_collapse`, planned pipelines only, after the
  first hoist and before vectorization). The SSA counterpart of
  `Loop_opt_collapse`, which the planned pipelines never see: they lower from
  the fusion plan. A perfect nest of two unit-step loops from zero, carrying
  only the effect, whose variables appear only as adjacent coordinates
  `(a, a+1)` of in-bounds loads and stores with the inner trips the whole of
  axis `a+1`, becomes one loop over `g = n2 * v1 + v2`. Each such buffer is
  declared with the two axes merged (extent 1 at `a`, `E(a) * E(a+1)` at
  `a+1`), the same dense bytes, accessed at `(0, g)`. A buffer merges one
  pair of axes a pass (the declarations are rewritten once, at the pass's
  end); a nest sharing it waits for the next round, which sees the merged
  extents (csatv2's 1x1 convolution, `(t, d)` around `(h, w)`, otherwise
  indexed the second pair against the first pair's extents). A `Flat` access would
  have been the Loop rule's form, but the vectorizer refuses a varying flat
  access, so the coordinate merge keeps the loop vectorizable. Refused: a
  buffer accessed anywhere else (a checked load, a bounds check, a
  contraction, an attention, another nest), a per-channel quantized buffer, a
  broadcast row, a transposed pair, a partial row, and `v1`/`v2` anywhere but
  those coordinates (a bound, a yield, index arithmetic). Consumers that pair
  a buffer with its tensor walk the tensor's own shape (`Ssa_exec`; the test
  harnesses through `Loop_of_ssa.loop_buffer_in`/`loop_buffer_of`), since only
  the element count must agree. Residual add 2x160 becomes one 320-element
  loop; it pays only with `Mir_offsets` carrying function-level pointers
  (without that rule the collapsed loop re-read its bases every trip and was
  slower on Coral, 612 to 864 cycles).
- **Unroll and interleave** (`Ssa_opt_unroll`, planned pipelines, after
  vectorization and before row blocking; `Ssa_target.unroll` copies, 1 off,
  2 on `zve32f128`). A vector loop of constant trips becomes a main loop of
  `unroll` copies of its body at `iv + k * step`, then the original loop for
  the leftover trips. The next copy's loads are issued after the current
  copy's last load and after each of its later operations (a two-copy add:
  load A0, load B0, load A1, add 0, load B1, store 0, add 1, store 1), and the
  effect chain is rebuilt in that order. Loads stay ordered among loads and
  stores among stores; the one reordering is a later copy's load above an
  earlier copy's store, allowed only when every store and every load of a
  buffer that may overlap it use the same coordinate, so each copy touches its
  own lanes (vectorizing at `unroll` times the lanes would be legal). The
  vectorizer already refuses a loop carried through memory, so the check
  never fires on its output; a directly built vector recurrence shows it does
  (without it the answer is wrong). Register-bounded: only a body of exact
  binary32 or bfloat16 accesses (a widening is a shift, a narrowing one
  rounding sequence or one native form) and cheap lanewise arithmetic, at most
  four vectors a copy (splats excluded), unrolls; a binary16 decode unrolled
  spilled past an RV32 frame's code model.
- **Independent-output blocking** (`Ssa_opt_block`, in the pipeline after hoist
  and before share). A loop with constant trips whose iterations are separate
  outputs around one ordered sum becomes full groups of G outputs (one reduction
  loop with an accumulator per output, each adding its own terms in the original
  order) plus the original loop over the remainder. Legality is checked and a
  refusal names the failing condition: the body cannot fail (so reordering
  outputs is unobservable), touches neither the meter nor locals, reads nothing
  it may write, the reduction's bounds do not vary with the output, and every
  store's coordinates are the iteration index or independent of it. Values and
  logical work are unchanged by construction and checked against the unblocked
  program; the loads the group repeats are merged by share. G is chosen from 8,
  4 and 2 by the trip count and a sixteen-value register estimate, and only if
  some read is shared across outputs; `Fixed` forces a size for the tests.
  `Ssa_clone` copies statements with fresh definitions and regions. A strided
  loop projects to the Loop IR as a trip counter with the induction value
  reconstructed from it.
- **Vectors** (`Vec`, `Mask`, `Ssa_type.Lanes`; at most 64 logical lanes, a width
  and never a register). A vector holds binary32 or binary64 lanes, a mask holds
  predicates; no int64 vector exists. Every pure float or predicate operation of
  the scalar surface lifts through one constructor, `Lanewise`, whose typing
  scalarizes the operands and applies the scalar rule, and whose interpreter
  evaluates each lane through the scalar function: lane semantics cannot drift
  from scalar semantics. `Vec_splat`, `Vec_iota` (lane `k` is the binary64 value
  of `base + k * step`, in int64), `Vec_extract` and `Vec_insert` are the only
  other pure vector operations. `Vec_load`/`Vec_store` address lane `k` at
  `at + k * steps` per axis, read or write every lane, and are accepted only where
  the range analysis proves every lane inside the buffer, so a mask can never
  hide a lane that would have failed: there is no masked memory operation.
  `Vec_local_read`/`Vec_local_write` are the same for consecutive cells of a
  scratch object (above).
  `Mark_lanes` counts what a vector iteration stands for, and an `Ordered_sum`
  or a loop may carry a vector, each lane its own left fold. `Ssa_vec_expand`
  rewrites a vector program into scalar lanes from the program alone (a memory
  operation becomes one access per lane with the proofs the vector one carried),
  which is the independent reference every vector result is checked against. The
  Loop converter refuses a vector operation: expand first.
- **Numerical policy and precision.** `Ssa_numerics` restates the three presets
  (`Reference_f64`, `Simd_fp32_ordered`, `Simd_fp32_relaxed`), their permissions
  and identities, the backends that accept them, and the admission rule (a
  dequantizing read has no binary32 decode), because this library sees no Loop
  type; the bridge suite checks every name, identity, target price and binary32
  helper against the Loop planner's. `Ssa_precision.to_f32` makes binary32
  explicit before vectorization: a read is narrowed once, a constant rounded
  once, an int64 or index converted in one rounding, a store or checked
  conversion widens first (exact), a scratch cell widens on write and narrows on
  read. Binary32 operations round once in the interpreter, `Float_unary` on a
  binary32 operand is the binary64 function rounded once (`erf` is `erf32`) and
  `Float_fma` is `fmaf`. The binary32 sweep (every walked plan against the Loop
  interpreter at binary32) agrees bitwise.
- **Targets.** A binary32 transcendental in a vector body is priced as
  `Transcendental_sequence` (native: the backends' vector instance of the
  sequence, one scalar call's price per register); a binary64 one stays
  `Transcendental` (expanded). The row exists in `Loop_target` too, identical,
  and the Loop vectorizer never counts it, so its decisions do not move.
  The C emitter has no vector instance: it applies the scalar sequence lane by
  lane, so `Ssa_backends.c` plans with `Ssa_target.lanewise_sequences`, which
  makes the sequence expanded at two moves a lane over the scalar price.
  Priced natively, softmax's fill loop (each element's exp into a strided
  scratch row) vectorized on C and ran 4-9% slower than scalar; with the C
  price it stays scalar there, and a sigmoid, with more lanewise arithmetic
  around its exp, still vectorizes. Wasm and Machine IR keep the native price.
  `Ssa_target` is the Loop target description as data: legality
  (native or expanded per operation) kept apart from cost, per precision, with
  the logical width a `Lanes` value; `forced` zeroes every price so a test takes
  every legal loop.
- **Vectorization** (`Ssa_vectorize`, in the pipeline after hoisting and before
  scalar blocking when a target is given). A loop whose iterations are
  independent outputs, with the loops inside it, becomes full vector iterations
  plus the original loop as the remainder. Every value the body defines is
  classified uniform, affine in the induction value with a literal stride, or a
  vector; an access is a base coordinate and a step per axis; a carried value
  becomes a vector when anything feeding it is one, found by a fixed point.
  Refused, each with its reason named: a branch, an operation that can fail, a
  scratch allocation or meter operation, a varying int64, a non-affine index, a
  varying inner bound, a store every lane would write, a loop that carries
  values, a buffer the loop writes and reads at different coordinates or
  at a coordinate an inner loop moves while none it leaves alone moves with
  the iteration (`out[w + j]` over an inner `j` lands on the next lane's
  cell; `out[w, c]` over an inner `c` does not), an unproved overlap of buffers (unless the caller states them distinct), too
  few trips, and a body the target prices out.
  **Scratch objects** allocated outside the loop are memory the lanes share
  and follow the buffer rule. A `local.read` at an index affine with stride
  one becomes `vec.local_read`; at an invariant index it stays one scalar
  read a vector iteration (no write in the loop can reach its cell). A
  `local.write` takes stride one only (`vec.local_write`); at an invariant
  index every lane would write one cell (`store_through_broadcast`), and
  any other stride is `non_affine_access`. Every access's index must lie
  inside its object by its interval over the whole loop
  (`local_unproved` otherwise, and for an object no allocation defines):
  the lanes are iterations the loop runs, so the vector access lies inside
  that interval and the verifier re-derives it from the vector program. A
  `check_local` the guards could not drop keeps the loop scalar, so a
  per-lane check goes only once proved to succeed. Two accesses of an
  object the loop writes that can meet are at the one index value, defined
  in the loop's own body or outside it (`local_carried` otherwise): an
  index an inner loop moves would land an inner iteration on the next
  lane's cell. Reading a cell the loop may write rules the overlapping tail
  out, as for a buffer. Two accesses meet only if their indices' intervals
  over the loop intersect: a Region program keeps all of a key's locals in
  one object, so a loop that fills a vector local at slots 1..n while
  reading a scalar local at slot 0 neither carries values nor loses the
  overlapping tail. A local's binary32 lanes are priced as strided (a slot is eight
  bytes), its binary64 lanes as contiguous. A row normalization's per-key
  scalars (layer norm's mean and inverse root, written at constant
  indices) are not such an object: on its key loop every lane would write
  one cell, so the short-axis layer norms stay scalar
  (`store_through_broadcast`) until those cells are replaced by values.
  A vector's element is its scalar's (a load's is its decode's result), and
  `?elements` names the elements a vector body may hold: a loop whose vector form needs another stays scalar with
  `Element_not_admitted` (masks are always admitted). **The lane axis is the
  innermost loop that qualifies, else the next one out**: a convolution with
  fewer output channels than lanes is `Too_short` on the channel loop and its
  lanes run along the pixel loop, the inner channel and reduction loops
  carried per lane. That needs the window bounds, clamped by the pixel
  position, to count as uniform: with `Ssa_target.point_uniform` (NEON only;
  Wasm and Zve32f unmeasured) an index value the ranges pin to one value
  (a 1x1 kernel's `clamp_low (-x)` and `min 1 (n - x)`) is uniform though
  computed from the induction value, so the pixel loop is no longer
  `Non_affine_access`. Folding such values to constants in `Ssa_opt.guards`
  instead was tried: it changed many optimizer goldens and measured no faster.
  Exact binary32 reads and
  writes (`F32_exact`) vectorize like any other access, and so does a
  dequantizing read, except a per-channel one whose channel varies across the
  lanes (`Channel_varies`: its parameters would be a gather); an integer read
  does not. The vector program is checked against the
  reference, the scalar program and its scalar-lane expansion, and the sweep
  runs it for the cost model's target and for every legal loop.
  **Overlapping tail** (`Ssa_target.overlap_tail`, the Zve32f targets only):
  a remainder of at least the target's least runs as one more vector ending at
  the bound instead of the scalar loop, recomputing cells the last full vector
  wrote. It is bitwise by construction only when the loop reads no buffer it
  writes (an in-place update would read its own results: the test shows the
  cells go wrong with that guard removed), and it is taken only for a body with
  no inner loop, where a recomputed cell costs one lane rather than a whole
  sum. The least is measured on Coral's RTL core: a remainder of 1 is cheaper
  scalar at either grouping, 3 is cheaper as a vector at sixteen lanes, and at
  thirty-two lanes a heavy body (fused tanh GELU) still loses at 3, so the
  least is an eighth of the lanes: 2 and 4. Measured (fused
  approximate GELU, residual add, RMS norm's scale loop; cycles at 1x67, m4):
  1,183 → 1,143, 164 → 142, 645 → 610; bfloat16 linear 7x29 on the vector
  core 11,444 → 9,182. Wasm, NEON and the C host keep the scalar tail, so
  their goldens and gates are unchanged.
  **Partial tail** (`Ssa_target.partial_tail`, `zve32f128_m8` only), taken
  before the overlapping one: the remainder runs as one vector of just the
  lanes left, the body emitted again at that lane count, each lane its own
  iteration. Nothing is recomputed, so it is bitwise by construction and an
  in-place loop takes it too; a body with an inner loop does not. It needs a
  backend that runs a short vector at its own length in a whole register (RVV:
  VL = remainder, so a 3-lane divide costs a 3-lane divide), which is a
  property of the route, not of the plan: `zve32f128_x32` is also run as
  eight single registers, so the partial tail is its own target, the one the
  Coral model plans for LMUL 8. Remainders of 4, 8 and 16 keep the
  overlapping tail, since those lane counts name the backend's other vector
  types, and a remainder of 1 stays scalar. Measured on Coral's RTL core at
  LMUL 8 (cycles; old tail, then partial): coarse tanh GELU 1x67 735 → 630
  (bfloat16 815 → 670), residual add 1x67 208 → 174, RMS norm 1x67 579 →
  539. A remainder of 1 measured worse as a partial vector: GELU 1x33 355 →
  400, residual add and RMS norm +2. Solving the two GELU points gives about
  75 cycles per scalar lane against about 120 for the partial vector, so two
  lanes already pay; the least is 2, an estimate that no fixture measures
  directly. A lowering tells a partial vector apart by its lanes being fewer than
  the planned width (`Mir_planning.lanes`).
- **Scheduled sums** (`Ssa_vector_sum`, relaxed policy only). A sum no enclosing
  loop's lanes took is rewritten along its own axis. An enclosing loop took
  them only if it is itself a vector loop: a step above one and a vector
  operation in its own body, not merely in a loop nested beside the sum (a row
  loop holding a sum and the vectorized pointwise loop that consumes it, as RMS
  norm is, leaves the sum schedulable). The schedule is a
  definition, not an accident of the code: the terms split into `parts` lanes of
  `rounds` terms each, plus `extra` leftover terms; each lane folds its terms in
  order, the lanes combine by adjacent-pair trees, and the result is the seed plus
  (horizontal total plus the tail folded in order). The oracle evaluates exactly
  this definition scalar by scalar, so a regrouping error shows as a bitwise
  mismatch rather than a tolerance miss. A sum is taken only when its terms
  read consecutive cells: a contiguous load, or consecutive cells of a
  scratch object (a softmax denominator over the exponentials a loop
  stored), the same here and in the strict chunked schedule below, whose
  scratch accesses are held to the vectorizer's rule.
  **Fused** on a target with `Ssa_target.fuse_reductions` (the Zve32f ones)
  under a contracting policy: every accumulate of a product term, into an
  accumulator lane or into the tail (then a loop carrying the sum, not an
  ordered sum a backend would accumulate its own way), is one fused
  multiply-add; the trees and the seed's add are unchanged. It is Loop's
  `fuse_reductions` schedule, which measured slower on NEON and stays off
  there. On Coral's RTL core relaxed RMS norm went 1,292 to 1,200 cycles at
  2x160 and 502 to 477 at 1x67 (m4). The test writes the fused definition
  out with a binary32 `fma32` on operands whose products are inexact, and an
  unfused tail or unfused accumulators each turn it red.
  **Ordered lanes** on a target with `Ssa_target.ordered_lane_combine` and a
  native `Ordered_reduce` (the Zve32f ones), binary32 only: the combined
  accumulator's lanes are not a tree but added one by one, lane 0 first, onto
  the tail's sum, and the result is the seed plus that, so RV32 selection makes
  the chain one `vfredosum`. On Coral's RTL core `vfredosum` costs about 96
  cycles at 32 lanes against about 145 for the tree's five slides and adds
  (`vfredusum` costs the same as `vfredosum` there, so an unordered contract
  would buy nothing); relaxed RMS norm went 1,009 to 911 cycles at 2x160 (m8)
  and 1,200 to 1,142 (m4), the combine 144 to 97 cycles a row. The chain
  carries a mark like a tree's (`Rv32_select_st.ordered_chains`, ranked after
  the trees), so traced windows bracket it. The test oracle spells it out;
  keeping the tree on Zve32f, or the lanes in reverse order, turns it red.
  **How long, how many accumulators.** A sum needs four full vectors, so the
  combine is a small part of it, except on an ordered-lanes target, where it
  needs two: a sum kept sequential there is reduced in order chunk by chunk
  (below), one ordered reduction per vector, which the schedule's one combine
  replaces. It takes half its full vectors as accumulators, at most four and
  at most the target's `sum_parts`, which is one for `zve32f128_m8`: two LMUL 8
  accumulators and the loaded vector fill all three groups, so the zero that
  seeds them was spilled and reloaded per row, and the combine cost one more
  add. On Coral's RTL core (relaxed, m8) RMS norm 1x67 went 488 to 412 cycles
  and 2x160 911 to 886 (bf16 544 to 524, 1,121 to 1,087), 1x640 1,682 to
  1,130 (four accumulators had spilled), and LMUL 8 became
  the faster grouping on every shape measured, which retired the route's
  per-kernel grouping order. The short-sum test fails with the old minimum and
  the candidates test with two accumulators at LMUL 8.
- **Strict sums as ordered vector reductions** (`Ssa_vector_sum.ordered_program`,
  `Fp32_ordered`, only where the target's `Ordered_reduce` is `Native`:
  Zve32f). A binary32 sum's terms are taken in chunks of the target's lanes:
  each chunk's terms as one vector (the body vectorized at the chunk's base,
  lane by lane the scalar terms), then added into the carried sum one lane
  at a time in lane order (an extract and an add a lane), then the leftover
  terms as the original sum. The same additions in the same order as the
  sequential fold, so no new operation and no new oracle: every engine runs
  it bitwise as it is, and a target turns the lane chain into one ordered
  reduction (RV32 selection: a chain over every lane of one register or
  group, each step read only by the next, is `vfredosum.vs`). On targets
  without it the chain would cost more than the scalar fold, hence the gate.
  The `Simd_fp32_*` plans apply it to every sum still sequential after the
  relaxed schedule (too short to reassociate, or a policy that does not), for
  the same reason: the Machine IR lowering adds a sum's products unfused under
  either policy, so the bits are the scalar binary32 plan's (a C kernel that
  fuses a sum's products under contraction now fuses only the tail's, which
  the policy permits as well). The plan's dedicated `Vec_sum_ordered` operation
  was not needed. Adding the
  lanes in reverse order fails the matmul and RMS suites; the unordered
  `vfredusum.vs` gives the same bits on qemu and Coral's RVV core, so no
  executor distinguishes it and the ordered instruction is used by contract.
- **Contraction** (`Ssa_opt_contract`, relaxed policy, targets with a fused
  operation). `a + x * y` becomes one `Float_fma` with the product on the right
  taken first; a scalar flag selects scalar contraction for targets whose fused
  form is only scalar. `Float_fma` is a single rounding in the interpreter
  (`fma32` at binary32, `Float.fma` at binary64); `?fused:false` gives the
  unfused reading (round the product, then the sum) for a target whose
  multiply-add may or may not fuse, so `wasm128_relaxed` is accepted only where
  the result matches under the fused reading. `Float_fma` has no Loop form: the
  Loop converter refuses it, and a planned program runs through `Ssa_exec`.
- **The planner** (`Ssa_plan.resolve ?target ?alias ~numerics`). Binary32 is
  chosen only when the target vectorizes at least one loop or schedules a sum
  and admission passes; otherwise the plan stays binary64 and says why
  (`refusal`). Contraction runs before sum scheduling, otherwise it would fuse
  the scheduler's own accumulate and break the schedule definition. The plan
  records the precision, the program, the vectorized and scheduled counts and the
  contracted count, and `Ssa_plan.oracle` is the independent evaluation.
  `Ssa_plan.vectorize_f32` is the binary32 vector program a plan starts from
  (narrowed or exact form), for coverage: `Ssa_backends.Coverage` tallies it
  per bundle beside the Loop planner's decisions (`make ssa.vector.census`).
  Under `Fp32_ordered` with a target, `resolve` is `Ssa_plan.fp32_vector`,
  the `Fp32_ordered` vector plan: the exact form
  vectorized with only `F32` vectors admitted, then rows and clean-up; a kernel
  with no vector loop is the scalar `Fp32_ordered` plan. It asserts
  `Ssa_numerics.wide_values` (every binary64 value by defining op, the IR-level
  census) holds no vector. The binary32 vector sweep runs every walked plan
  through it for neon128 and wasm128, priced and forced, bitwise against its
  oracle, the Loop binary32 interpreter and the scalar `Fp32_ordered` plan.
  `Ssa_check.run_planned` compares the plan with its own oracle bitwise, then,
  for an ordered policy, with the Loop binary32 interpreter, and for a relaxed
  one with the binary64 reference within 1e-4. Both references are an
  `Ssa_check.Reference.t`, run when a verdict first needs one, so the sweep's
  five resolutions of a kernel plan share them; a vector plan structurally equal
  to the agreeing scalar plan takes the scalar verdict, and the scalar comparison
  runs only where it does not follow from both plans agreeing with one
  reference. Most walked kernels keep no vector loop, which is what makes this
  the difference between one run of each program and five.
- **Row blocking** (`Ssa_opt_rows`, after vectorization, factor `Ssa_target.row_block`).
  A loop over rows around a vector loop that holds one ordered sum and its stores
  runs a block of rows per iteration: the rows' sums share one loop with an
  accumulator per row (the jam of `Ssa_opt_block`), so a load the rows share is
  issued once and their dependent add chains interleave. Each output cell does
  the same operations in the same order, so the result is bitwise the unblocked
  program's under every policy; the rows left over run as the original loop.
  Legality is the independent-output test on the row index: the vector loop
  cannot fail, touches no meter or scratch, reads nothing it may write, its
  and the sum's bounds do not vary with the row, every store's coordinates are
  the row index itself or independent of it. A vector loop with a remainder
  loop beside it, and a scalar column loop (the column blocking's), are left
  alone.
- Evidence beyond mutations: the op sweep through the optimizer has no
  disagreement, no change of logical work and no extra read; hand-built failing
  programs keep exactly the checks that report their failure; the optimized
  programs run through C, Wasm and JavaScript.

## Control-flow graph form

`Ssa_cfg_lower.program` turns a verified structured program into `Ssa_cfg.t`:
blocks (`Ssa_cfg_block.t`) with typed parameters (the only phi convention),
straight-line operations and one terminator (`Branch`, `Jump`, `Return`), and
edges (`Ssa_cfg_edge.t`) whose arguments bind the target's parameters
simultaneously. A `for` is a header (parameters: induction value and carried
values, the effect among them) that compares against the bound and branches to
the body or to an exit whose parameters are the loop's results; the body ends in
`index.add_in_domain iv, step` and the back edge. A loop whose bounds' ranges
prove a trip (`Ssa_range`: the greatest lower bound below the least upper one)
has its test at the bottom instead: the entry jumps into the body, whose
parameters are the header's, and its last block compares the next index and
branches back or to the exit, one taken branch an iteration rather than two.
On Coral's RTL core the second branch kept the vector unit from overlapping
the iterations of a load, widen and accumulate loop (22 and 12 cycles in turn
against 12 each); RMS norm over 2x160, 1x67 and 1x33 went 1,608 to 1,517
cycles in binary32 and 1,866 to 1,763 in bfloat16. An ordered sum is rotated
the same way. An `if` branches to two blocks
that meet in a join whose parameters are its results. An ordered sum is a loop
whose accumulator is a header parameter and whose terms are added on the back
edge (lane-wise for a vector), the effect threaded through the iterations. A
captured value is a dominating definition; the one critical edge made is a
rotated loop's back edge, which the allocators split when it needs moves.

`Ssa_cfg_verify` checks reachability, one definition per value, dominance of
every use (`Ssa_cfg.immediate_dominators`), edge arguments against parameters,
predicate branch conditions, operation typing and buffer rules, and the effect
chain: a block with an effect parameter starts the chain there, one without
needs exactly one predecessor and continues its chain, an edge passes the chain
to the target's effect parameter and `Return` consumes it. Proof-carrying
operations are claims verified in the structured program; the lowering re-checks
the one it adds (the last increment stays in the index domain) and refuses
otherwise. `Ssa_cfg_interp` owns only control flow and runs every operation
through `Ssa_interp.Machine.exec`, so a disagreement with the structured
interpreter is a disagreement about control flow; `Ssa_exec.run ~engine:Cfg`
and `Ssa_check.run ~engine:Cfg` run whole plans that way (the graph sweeps run
every walked plan lowered, optimized and vectorized).

`Ssa_cfg_handoff` is the boundary to the native plan: values are machine data
(`Data ty`) or erased effects, precision and access layout are already explicit
in types, operations and accesses, and no register, spill or frame appears.
`copies` gives an edge's parallel copy without effects or self moves and
`sequentialize` orders it with one temporary per cycle.

## Direct C consumer

`Ssa_c` (library `lib/ssa_c`) emits C straight from a structured program, with no
Loop IR between: one `static int` function with `Loop_c`'s shape (error record,
scratch `double *local`, one typed pointer per buffer the program names), the
same runtime helpers and failure-record ABI (`Loop_c_runtime`, `Loop_js_failure`)
so every existing host runs it, and a failure-site table the record decoder
reads. Every value is a C variable declared at function scope and assigned where
it is defined, so a carried value or an `if` result is a plain assignment and an
iteration's transfer goes through temporaries unless a parameter is yielded to
itself. Types are the program's: binary32 values are `float` (the translation
unit asserts `FLT_EVAL_METHOD == 0`), `Float_fma` is `fma`/`fmaf`, vectors are
GCC/Clang generic vectors of the logical width (a power of two) with masks as
64-bit-lane vectors, a contiguous full-lane access is one `memcpy` (with a
`__builtin_convertvector` for a widening read or a rounding write; none for an
exact binary32 one) and any other stride goes lane by lane, and the operations C has no vector form for run lane by
lane through the scalar helper. Checked operations are explicit `if` + record at
their own site, with the operands the interpreter reports. Precision and
contraction are never decided here. A `Contract` is the descriptor's own loop
nest over its three buffers, binary32 only: `Ordered` is a rounded product then a
rounded sum, `Fused_sequential` is `fmaf`, and any other format or `Paired`
refuses (the host compiles with `-ffp-contract=off`, which `Ordered` relies on). A buffer no operation touches is no
argument (the caller validates its binding).
An `i8`/`i16` buffer is `int8_t`/`int16_t` and its dequantization the explicit
operations (in binary32 with `float` literals); a contiguous binary32
dequantizing vector read is one copy of the integer lanes and a
`__builtin_convertvector`. A per-channel buffer's parameters are file-scope
`static const` tables (`float` for a binary32 decode: every parameter is a
binary32 value), indexed by each lane's C coordinate.
Checks against the reference: the op sweep lowered and optimized, plans for every
policy on neon (against the structured interpreter on the same program),
hand-built control flow and every failure row, the vector surface, and mutations
of addressing, checks, transfers, masks and fused operations.

## Direct JavaScript consumer

A `Contract` is a loop nest over the typed arrays, binary32 only: `Ordered` is a
rounded product then a rounded sum, and `Fused_sequential` (like a scalar binary32
`Float_fma`) calls the runtime's `fma_f32`. JavaScript has no fused multiply-add,
so that helper is `F32_math.fma32`: the exact binary64 product, a TwoSum split,
and one `Math.fround` after the sum is made odd when the split leaves a remainder;
the odd step reads the sum's bits through a `Float64Array`/`BigInt64Array` pair on
one buffer. `Paired`, other formats and a binary64 `Float_fma` are refused. A binary32 `exp` is the runtime's `exp_f32`, the
`F32_math` sequence one `Math.fround` operation at a time, so it is bit-equal to
the interpreter, C and WebAssembly; `Math.exp` serves only binary64. (The Loop
IR's own JavaScript emitter still calls `Math.exp` for a binary32 `exp`.)

`Ssa_js` (library `lib/ssa_js`) builds a `Js_ast.Program.t` straight from a
structured program, with the argument convention (one typed array per buffer the
program names) and the failure-record shape of `Loop_js`, so the same in-process
host runs it (`Loop_js_exec.compile_kernel` takes the failure-site table the
emitter made). Representations: an index is a `Number`, an int64 a `BigInt`
wrapped with `asIntN`, a float a `Number` (binary32 results rounded with
`Math.fround`), a predicate a boolean; every value is a `let` at function scope.
A loop runs a trip counter, `iv = lo + k * step`, so any step and the empty range
need no special case, and an index that came from `ceil`/`floor` is normalised
(`+ 0`) before it becomes a float because it can be `-0`. Checked operations
return their record at their own site. Refused, typed, not emitted: vectors and
masks, a binary64 fused multiply-add, binary32 `erf` and an int64 to binary32
conversion (each would lose its single rounding in a `Number`). Checks: the op sweep lowered
and optimized under node, hand-built control flow, every failure row, int64
wrap, `-0`, binary32 rounding and a stride that does not divide its range, and
mutations of each.

## Direct WebAssembly consumer

A `Contract` is a loop nest over `i32` element offsets, binary32 only: `Ordered`
is a rounded product then a rounded sum, and `Fused_sequential` (like a scalar
binary32 `Float_fma`) calls the module's own `fma_f32`, since WebAssembly has no
scalar fused multiply-add. It is `F32_math.fma32` without a branch: every step is
evaluated and `select` picks (the exact binary64 product, a TwoSum split, the sum
made odd through `i64.reinterpret_f64` when the split leaves a remainder, one
`f32.demote_f64`). `Paired`, other formats and a binary64 `Float_fma` are refused
rather than computed with other rounding.

`Ssa_wasm` (library `lib/ssa_wasm`) emits one exported `loop_kernel` over linear
memory straight from a structured program, producing the same `Loop_wasm.kernel`
and `Loop_wasm.t` records as the Loop emitter (`Loop_wasm.lower_with` takes any
kernel producer), so the module layout, helper functions, `Math` imports,
manifest and failure-record ABI are one definition and `Loop_wasm_exec.exec_module`
runs it under node. A value is a local typed by the program's own types (index
`i32`, int64 `i64`, binary32 `f32`, predicate `i32`) and a vector or mask is a
group of `v128` registers, two `f64` lanes or four `f32` lanes each; a mask is
held as `i64x2` or `i32x4` lanes by the comparison that made it and re-held lane
by lane where it meets the other shape. A loop's carried values transfer through
the operand stack (every yield pushed, then popped in reverse), so the rebinding
is simultaneous with no temporary; an induction counter that could wrap an `i32`
(its last increment leaves the index domain) is a typed refusal. Contiguous
`f32` to `f64` vector loads are `v128.load64_zero` plus a promote, `f64` to `f32`
stores a demote plus a 64-bit lane store; any other stride goes lane by lane.
A vector load builds the registers of its result's element: an exact binary32
read (`F32_exact`) is one `v128.load` (align 4) per four lanes when contiguous
and `v128.load32_splat` when every lane reads one cell, an exact binary32 store
one `v128.store` per register when contiguous; a contiguous binary32 read of
narrow storage widens integer lanes: a per-tensor `i8`/`i16` dequantization is
the `extend_low` chain, `f32x4.convert_i32x4_s`, then the binary32 subtract
and multiply (each rounding once, as the scalar decode); `bf16` a zero-extend
and a shift; `f16` the integer-lane decode (rebias, infinity/NaN, subnormal as
mantissa times 2^-24, the sign last). Otherwise lane by lane through the
scalar decode or encode. The binary64 forms are unchanged byte for byte.
`Float_fma` is the one relaxed-SIMD `f32x4.relaxed_madd`, only where the plan was
made for relaxed SIMD; a scalar fused operation and a binary64 one are refused.
Checks: the op sweep lowered and optimized, planned programs for strict vectors,
ordered binary32 (standard SIMD), relaxed binary32 (relaxed SIMD) and the
`Fp32_ordered` vector plan (`Ssa_plan.fp32_vector`) against the
structured interpreter, hand-built control flow and every failure row, the vector
surface, and mutations of addressing, checks, transfers, selects, lanes and
accumulation.

## Whole-model bundles through SSA

The three bundle builders take an optional `kernel` hook that makes each
invocation's kernel instead of the Loop emitter: `Loop_bundle_c.build ?kernel`,
`Loop_bundle_wasm.build ?kernel`, `Loop_bundle_js.build ?kernel`, threaded through
`C_host.prepare`, `Wasm_host.prepare` and `Loop_bundle_exec.prepare`. Each
`Loop_bundle.invocation` carries `placed`, the placed kernel its program was
lowered from, so a consumer can lower plans itself; the storage plan, the payload
and workspace layout, the schedule, the argument convention (every program buffer,
positionally, bound through `edges`) and the failure-record ABI stay the bundle's.
`Ssa_backends` (library `lib/ssa_backends`) supplies the producers: it lowers
`placed`, runs a `Pipeline` (`Representation`, the exact passes only, or the
policy planner for a numerical policy and target) and emits with the invocation's
own buffer list. Passes take one invocation's buffers as distinct memory (the storage plan
allocates every output before releasing any operand, and the arena checker rejects an
overlap), the guarantee `Distinct_buffers` asks a caller to have established; a kernel's
own types and helper functions travel as a `Loop_c.t` `prelude`, guarded blocks that
the bundle emits once. A record names its site by the index of an entry of the Loop program's own
failure-site table (`Loop_failure.same_site`: the same kind of failure at the same
local variable), which is how the bundle hosts decode a failure from an SSA kernel
unchanged. A kernel the SSA path cannot make is `Kernel_refused`, never a silent
fallback; the unoptimized pipeline refuses an invocation whose lowering still
names a fusion scratch buffer the invocation does not have, which the exact passes
remove. A kernel's precision is its pipeline's (the plan's, for a planned one), not
the types its text uses: the strict pipelines hold binary32 buffers' values in
binary32 and compute in binary64, and report no binary32 kernel. Checks: the chain and a convolution, batch norm and relu bundle through
each of C, Wasm (node) and JavaScript (node) are bitwise the reference for the
representation, exact and strict-planned pipelines, and within 1e-4 under the
ordered and relaxed binary32 policies. On the model cohort (mobilenetv2_050,
regnetx_002, efficientnet_b0, fastvit_sa12, mobilenetv3_small_050, test_convnext2,
csatv2) every model runs bitwise against the reference through the exact and
strict-planned pipelines and within the frozen tolerance through the planned
performance policy. These runs are CI gates: `make c.pt2.ssa.runtest`/`c.pt2.ssa.perf`,
`wasm.pt2.ssa.runtest`/`wasm.pt2.ssa.perf`, and `loop_js.bundle.pt2.ssa.runtest`
(`js/jsoo/ssa_js_pt2`, over the ordinary libraries: it evaluates no `Expr` of its
own, its reference being `Eval_direct`, so the tail-call mirrors are not needed). The performance policy is not yet as fast as the Loop path:
the planner vectorizes fewer kernels (mobilenetv2_050: 178 of 415 invocations in
binary32 against 205) and the run is 1.0 to 1.2x the Loop time (csatv2 equal),
because the Loop IR collapses dense nests that the SSA vectorizer meets nested;
`test/ssa_c/bench` measures generation,
compile, first and warm costs and source size per pipeline beside the Loop path.

## Verifier and interpreter bounds

`Ssa_verify.max_region_depth` (256) bounds region nesting; the interpreter
recurses once per level and verifies first, so execution depth is bounded
independently of source expression depth (expression trees are flattened into
statements by lowering). The inline suite runs the depth-200 case under node.

## Deviations from the proposal

- Buffers are declared objects named by id in an operation's attributes, not
  first-class `buffer<F>` values.
- There is no byte-offset scalar: the reserved `Offset` type, which no
  operation produced, was removed when Machine IR took ownership of byte
  addressing (see the Machine IR design in this directory).
- A gather, a division and a float-to-int conversion have no separate guard
  operation: the checked operation is the check. The Loop converter turns each
  Loop guard into the same check at its own site and relies on the later
  checked operation being unable to fail again.
- The first lowering emits a checked access at every load and a checked
  operation at every index `Add`/`Scale` and does no range reasoning; removing
  checks is the range analysis' job, over a program that is already correct.
  Unsupported source constructs are typed refusals (`Ssa_unsupported`), distinct
  from every runtime failure.

## Loop converters

`Loop_of_ssa` is a comparison instrument, never a consumer. `Ssa_of_loop` is the
converter of the structured route (the role record decides the route); it is
an explicit `Ssa_backends` selection until its gate covers a model's classes.

- `Ssa_of_loop` turns mutable temporaries into values: a temporary assigned in a
  loop body and live before it becomes an iteration argument, one assigned in
  both arms of an `if` becomes its result, and a structured sum becomes an
  `ordered_sum`. A `Fail_if` is converted when it is one the Loop lowering writes
  (an index that may leave the domain, a coordinate outside its buffer, a gather,
  a division, a float-to-int conversion); any other guard is refused rather than
  dropped.
- `Loop_of_ssa` gives every value a Loop temporary, so an SSA program runs
  through the existing interpreter and the C, Wasm and JavaScript emitters. A
  loop's yields are all snapshotted before any parameter is overwritten; a
  checked index operation becomes the `Fail_if` of its own overflow at the same
  site; a coordinate load is preceded by the bounds check the SSA load performs.
  It has more locals and copies than a direct emitter would produce, which is why
  a representation-only measurement must not be read as a consumer result.

## Testing

`test/ssa_ir` (verifier mutations built from records, interpreter control flow,
printer determinism) and `test/ssa_bridge` (differential against `Kernel_eval`,
logical-work marks against the Loop interpreter, the two converters) run
natively and under node. `test/ssa_projection` runs one shared table of cases
(the source-direct and the bridge program, each projected to the Loop IR) through
generated C (native, part of `runtest`), the direct Wasm emitter (under node,
`make wasm.runtest`) and generated JavaScript (in process under node,
`make jsoo.inline-runtest`), against the reference.
A correctness-sensitive rule is considered tested only after reverting it and
watching a test go red.

**Seeded programs (2026-11-12).** `test/ssa_fuzz` generates well-typed programs
from a PCG seed through the typed builder, so the verifier checks the
generator rather than filtering it. A case is `(seed, size)`; minimizing
regenerates the same seed at smaller sizes. The structured interpreter is the
oracle, and each backend is compared with it, never with another backend:
failure row and bitwise-portable cells. The CFG interpreter runs 2,000 seeds,
the C emitter 200 (`test/ssa_fuzz_c`, one compiler run each, part of `runtest`),
generated JavaScript 500 (`test/ssa_fuzz_js`, in process under node,
`make jsoo.inline-runtest`) and the Wasm emitter 100 (`test/ssa_fuzz_wasm`, one
node start each, `make wasm.runtest`). The generator library and its own tests
assume no wide `int`, so the same seeds also run under js_of_ocaml, where a
committed digest of the first programs must come out the same as on native code.
An emitter with no form for an operation (`Ssa_js`: a binary64 fused multiply-add
and an int64 to binary32 conversion; `Ssa_wasm`: the fused multiply-add) refuses
it with a typed error; its driver generates a profile without that operation and
requires no refusal, and a separate test requires that the full profile still
shows the refusal, so a capability gap stays visible instead of being skipped.
The generator covers the scalar core, then structured control (loops carrying
binary64 and int64 values, branches and ordered sums, nested two deep, with
constant or computed bounds that may make a range empty, a store allowed inside
a region) and the memory and accounting operations that fail with a row of
their own (one scratch local per program, the checks of a local, a scan
projection and a gather index, the scan meter under limits the program is built
with). Targeted idioms guarantee every integer-division, float-to-integer,
index overflow, coordinate, gather, local, scan-projection and scan-meter row is
reached, and the double rounding of an integer to binary32 is exercised; the
test asserts both that every row is reached and that a quarter of the programs
run to the end, since cells are compared only then. `MLTORCH_FUZZ_SEEDS`
rescales the budget. The suite can fail: `scripts/ssa-fuzz-mutation-check.sh`
seeds defects into each of the C, JavaScript and Wasm emitters, one at a time
(a wrong guard constant, a double rounding, a dropped loop-carried transfer, an
off-by-one scan limit among them), and requires a disagreement, not a build
failure, for each. Not yet generated: integer and bfloat16 buffers (`load_i64`,
`store_i64`, `store_bf16`) and vectors.

**Contraction engine planning (2026-11-08).** `Contract.engine` is optional
implementation metadata; the descriptor remains the operation's generic
semantics. `Ssa_contract_plan.program ~capabilities` uses the shared
`Contraction.Select.choose` before MIR lowering, preserving an explicitly
selected legal engine. `Select.supports` separates legality from preference:
a vector implementation may remain selected on a matrix-capable target, but
paired arithmetic cannot become a vector operation and a fused sequential
float dot cannot become an unfused matrix operation. Unsupported choices are
typed refusals, not fallbacks. The current stage selects vector/matrix helpers;
a loop implementation must be expanded earlier. Conflicting engines for the
same descriptor are refused because current helper bindings have one symbol
per descriptor. Prepacking invalidates a changed descriptor's old engine.

Custom MIR routes now provide a final SSA planning callback, run after
prepacking and before the observed program is lowered. Coral supplies manifest
capabilities and its explicit engine-disable option as data. Other custom
routes initially use the identity callback. The SSA printer includes recorded
engines, binding a compilation summary's subject to the chosen implementation.
Generic interpretation and C/JS/Wasm semantic shadows still evaluate the
mathematical descriptor independently of the implementation hint.

Unit tests cover numerical legality, preservation of explicit choices,
refusal instead of reselection, conflicting bindings, idempotence, and bitwise
SSA interpretation before/after selection. Generic MIR and qemu cover the
lowered path; focused VME RTL and MPACT cases cover actual matrix/vector
execution. Deliberately replacing an explicit choice with the target's default
was observed failing the SSA tests. Packing/staging, ordered-reduction ops,
and math-sequence finalization are subsequent increments.

**A contraction's output in place, and its bias (2026-12-06).** A
`Contraction.t` carries an `epilogue` (`Bias_col`/`Bias_row` of a bias's
per-batch and along-axis element strides, or `Identity`), applied after the
sum with one binary32 rounding, which is the loops' own order. `Contract`
carries the bias buffer, present exactly when the epilogue reads one; both
verifiers check its format, its reach (structured verifier), its disjointness
from C, and refuse an epilogue on a `View_call`, which has no bias operand.
`Ssa_contract` used to put every product in a fresh scratch buffer and keep
the nest, which then copied it into C. Given a route's
`Ssa_contract.Capability` (custom routes supply theirs; the interpreted routes
add every epilogue), a found product whose nest (the outermost loop of its
variables) holds only its sum, at most one binary32 bias added to it, pure
arithmetic and one unconditional binary32 store of the result at one cell per
batch, row and column, with contiguous columns, is replaced whole by a
`Contract` writing C at the store's strides with the bias as its epilogue.
The nest's effect becomes the contraction's; a value another loop of the
nest carries out may not be used after it. Everything else keeps the scratch
path with a `Scratch` reason in the census: `guarded_store`,
`retained_access`, `live_result`, `output_format` (a store that is not a
binary32 cell, or a bfloat16 one where the route's helpers write none,
`Capability.bf16_c`: the kept loops narrow the scratch), `output_map`,
`epilogue_unsupported` (the
route's helpers add no epilogue, or the bias is indexed by neither the
column nor one row variable), `epilogue_row_streamable` (a bias by row where
A may be streamed by blocks of rows, which restart the row index), `no_nest`
and `not_asked`. The decision is made before the plan, from the route's
policy, because the transfer plan is chosen per helper only after the loops
are gone. A sentinel-filled C shows a guarded store's untouched cells
survive; disabling the guard, live-result or column-stride checks was
observed to go red.

**A bfloat16 C (2026-12-08).** `Contraction.t` carries C's element format,
`c_format`: `Accumulator` (binary32, or a 32-bit integer over integer
operands) or `Bf16`, which only `Contraction.rebuild ~c_format` sets, so a
fresh descriptor is the accumulator's and a derived one keeps its own. Its
name gains `.cbf16`, and a binary32 C keeps the name it had. `eval` narrows
each result (after the epilogue) to binary32, then to nearest even on the
high half, a NaN `0x7FC0`, and reads a seed widened; even an untouched
seed (`k = 0`) is narrowed, so a NaN seed becomes canonical. Where a route's
`Capability.bf16_c` holds, `Ssa_contract` takes a `Bf16_round` store to a
bfloat16 cell as C in place with that format. `Ssa_op.contract_output` is
C's family, which both verifiers check, and `Ssa_op.contract_c_codec` is the
decode and encode `Ssa_interp` uses for C in `Contract` and `View_call`.
Encoding C as binary32 makes the interpreter refuse the cells. The integer
formats have no bfloat16 C (`Invalid.C_format`). The C, Wasm and JavaScript
emitters, the AArch64 helper and the matrix engine refuse one, and so does
`Contraction_tail` for its core (`Core_c_format`).
`test/ssa_ir/contract_bf16_c_test.ml` covers the raw halfwords through the
interpreter and the expansion (zero and C seeds, strided C, a tie, a
binary32-first row and a negative NaN), a view call with per-row C bases, the
verifiers' format check, and the effects.
