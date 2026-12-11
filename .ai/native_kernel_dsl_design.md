# Native executable kernel DSL and fusion

Status: **Kernel IR and Region Foundation implemented**, August 2026; later
Region-native lowering, locality scheduling, and Loop IR phases remain
proposed.

Landed: the semantic Kernel IR (`lib/native/kernel.ml`), its `Stage_program`
adapter (`kernel_adapt.ml`), the reference interpreter (`kernel_eval.ml`),
capture-safe one-edge elaboration (`kernel_elab.ml`), the first fusion planner
(`fusion_plan.ml`), and the Region Foundation.  Every `Kernel.Value.t` now
stores `computation : Region_program.t`; the O(1) `Region_program.pixel`
embedding preserves the existing `Expr.Value.t` object, while non-degenerate
scalar-local programs have validated scope, partition, specialization, and a
reference executor.  Conv2D followed by Add executes with the conv's buffer
eliminated, bit-for-bit identical to materializing both stages.

RMSNorm, LayerNorm, Softmax and SDPA are Region-authored; their `Compute` became
`Legacy_pixel`, kept only as a test oracle.  LSTM is Region-authored too, as a
multi-output `Region_group` over a scan.  Every other operation is unchanged.
Grounding (transform verification) routes through
`Stage_program.Stage.pixel_body`.  The Kernel layer is no longer additive:
Native and Native4D's Direct and Symbolic drivers, Kernel adaptation, and the
Model Explorer export all consume `Region_program.t`.  See
`region_compute_design.md` for the landed design.

Still proposed: Loop IR and its interpreter, the JavaScript and C emitters,
analysis-driven fusion, and solver-backed symbolic-coordinate comparison. The
sections below marked as sequence phases describe those.

## Decision summary

The proposed DSL should not start as a second, independent description of each
operator. The existing `Compute(S)` functors are already an embedded DSL:
`Direct` interprets them as numbers and `Symbolic` interprets the same program as
an `Expr.Value.t` construction computation. The scalar language is now a
separate, implemented `Expr` library; the safest next step is therefore to wrap
its completed expressions and `Stage_program.t` in an executable **kernel IR**,
rather than introduce another handwritten operator language that can drift from
`Compute`.

Use two levels of IR:

1. **Kernel IR** describes what one or more output elements mean as pure
   expressions over tensor loads, output coordinates, and ordered reductions.
   Fusion, dependency analysis, and semantic comparison happen here.
2. **Loop IR** describes how a kernel runs: loops, local variables, reduction
   accumulators, loads, explicit rounding, and stores. JavaScript and C printers
   consume this IR.

Keep graph optimization and code-generation fusion distinct:

- A graph rewrite changes the semantic graph and continues to produce a
  `Graph_map` with an `Identical` or `Equivalent` claim.
- A fusion plan groups existing stages and removes intermediate storage. It does
  not need to rewrite the graph. When it retains an explicit float32 round at
  every eliminated materialization boundary, it implements the same graph
  bit-for-bit.

For example, exact Conv2D + Add fusion is conceptually:

```text
conv_value = round_f32(conv_expression(...))
result     = round_f32(conv_value + residual[...])
```

The first round stays even though `conv_value` is no longer stored in a tensor.
Removing it is a different, numerical optimization and must not be called
`Identical`.

## Goals

The DSL should provide one concrete, inspectable AST that can:

- be interpreted directly;
- represent the current `Compute` semantics;
- be composed into fused kernels without manually reimplementing operators;
- be analyzed for dependencies, reduction axes, backend support, and cost;
- be lowered deterministically to JavaScript and later C;
- support mechanical comparison of two matched graph clusters at a symbolic
  output coordinate;
- preserve the repository's exact stage-rounding, max/NaN, layout, and index
  semantics;
- retain `Map_verify` as an independent integration oracle while a stronger
  symbolic kernel checker is introduced.

It is not initially intended to be:

- a user-facing textual language or stable serialization format;
- a general-purpose programming language;
- a replacement for graph shape inference;
- a promise that every legal graph cluster is profitable to fuse;
- a proof of JavaScript or C compiler correctness;
- a solver for arbitrary floating-point algebra.

## What already exists

The repository has most of the semantic front end already:

- Each operation's `Compute(S).pixel` is a pure per-output-element program over
  `Semantics.SEMANTICS`.
- `Direct` interprets that program with concrete floats and indices.
- `Symbolic` is stateless. Its value and boolean domains are `Expr.Builder`
  computations producing `Expr.Value.t` and `Expr.Bool.t`; its index domain is
  the pure, role-typed `'role Expr.Index.t`. The caller runs each completed
  computation once at the expression boundary.
- `Expr.Eval.value` is the scalar reference interpreter, with storage supplied
  through a host callback.
- `Eval_symbolic.run` builds a topologically ordered `Stage_program.t`, one
  independently closed `Expr.Value.t` stage per graph output edge.
- `Stage_program.ground` walks that DAG; `Schedule.ground` supplies each stage's
  output-coordinate loop and materializes a float32 tensor.
- `Ground_eval` expands a stage at a concrete coordinate and records
  materialization with `Ground_expr.Round`.

This means the current relationship is already:

```text
Compute(S) ── Direct ──────> concrete element
     │
     └────── Symbolic ─────> Expr.Builder computation
                                      │ run once
                                      ▼
                                Expr.Value.t
                                      ├──── Expr.Eval.value ──> concrete element
                                      └───────────────────────> analysis/codegen
```

The scalar composition primitives now exist, and the kernel wrapper, source
resolution, capture-safe elaboration and explicit storage semantics are built on
top of them (`Kernel`, `Kernel_adapt`, `Kernel_eval`, `Kernel_elab`,
`Fusion_plan`). What remains missing is a scheduled loop IR and backend
printers.

## Why there should be two IRs

A scalar expression tree alone is excellent for saying what an element means,
but poor at saying where values are stored, which reductions are shared, or how
loops should be ordered. Conversely, an imperative loop nest is awkward to
compare semantically and difficult to fuse by substitution.

The two levels keep these concerns separate:

| Concern | Kernel IR | Loop IR |
|---|---:|---:|
| Tensor element meaning | primary | inherited |
| Fusion by composition | primary | no |
| Symbolic equivalence | primary | translation validation only |
| Dependency footprint | primary | checked against schedule |
| Loop order and tiling | no | primary |
| Common subexpressions | represented as sharing | locals |
| Memory allocation | logical boundaries | physical buffers |
| JavaScript/C emission | no | primary |

A backend should never have to rediscover tensor semantics from an imperative
loop, and the semantic verifier should never need to reason about JavaScript
syntax.

## Kernel IR

### Program shape

Record types follow the repository convention: each record is a `t` owned by a
distinct module. The landed wrapper (`lib/native/kernel.mli`, abridged — limits
and the derived `by_id` indices omitted) is:

```ocaml
module Kernel : sig
  module Binding : sig
    type t = Caller | Captured_constant | Filled of float | Filled_i64 of int64
  end

  module Input : sig
    type t = {
      id : Tensor_id.t;
      sg : Tensor_sig.t;
      binding : Binding.t;
    }
  end

  module Result_conversion : sig
    type t = Nonzero_bool | Round_bf16 | Round_f32
  end

  module Value : sig
    type t = {
      id : Tensor_id.t;
      sg : Tensor_sig.t;
      computation : Region_group.Ref.t;
      result : Result_conversion.t;
    }
  end

  module Value_i64 : sig
    type t = { id : Tensor_id.t; sg : Tensor_sig.t; pixel : int64 Expr.Value.t }
  end

  module Output : sig
    type t = private { value : Tensor_id.t; sg : Tensor_sig.t }
  end

  type t = private {
    inputs : Input.t list;
    values : Value.t list;
    values_i64 : Value_i64.t list;
    outputs : Output.t list;
    ...
  }
end
```

`Region_group.Ref.t = Grouped of Region_group.t * Ordinal.t | Solo of
Region_program.t`: a value either owns a program or names one emitter of a group
it shares with sibling values (see "Lowering a Region group" below).

This is deliberately close to `Stage_program.t`. A fusion group consists of a
set of stages; its inputs are edges entering the group, and its outputs are
edges leaving the group or requested as graph outputs. Internal edges are
logical values, not necessarily buffers. `result` records the conversion at a
stage boundary independently of whether a schedule stores the value. For the
current engine it is `Round_f32`: evaluate the body in working precision, round
to f32, then make that rounded value available to consumers. A fusion plan may
change a value's placement from materialized to virtual, but it does not change
this result conversion.  `Nonzero_bool` is the Bool boundary: a value declared
`Bool` computes on the same float path, its body is mapped to exactly 0. or 1.
(NaN and infinities true, both zeros false, a subnormal true) wherever a
consumer sees it, and it is stored as canonical Bool bytes. `Kernel.create`
requires the conversion to match the declared format (`Round_f32` with f32,
`Nonzero_bool` with Bool), because the two disagree on inputs like a subnormal.
A filled Bool input and `Stage_program.ground` follow the same storage rule.
`Round_bf16` is the BF16 boundary (a `To_copy` to `Bfloat16`, or a producer
the bundle folded such a copy into, which stores the same bits): the binary32
value rounded to nearest even on the high half of its bits, every NaN the
canonical quiet `0x7FC0`, `Expr.Value.round_bf16` (a `unary_op`, so
`Expr.Value.bf16_value` is the one definition). Under the binary64 reference
that is two roundings, f64 to f32 to bf16, by definition: it is what every
binary32 engine computes. `Kernel_elab` never inlines a `Round_bf16` producer
(the rounding stays a stored value's), and the Loop and SSA lowerings take
`Result_conversion.before_store`, which stops at binary32 and leaves the
bfloat16 rounding to the store's encode (`Loop_stored.Bf16`,
`Ssa_op.Encode.Bf16_round`), so no bfloat16 rounding is ever an operation
inside a Loop or SSA expression; `Ssa_typing` rejects one. `Half.Bf16.of_float`
stays the plain bit rounding the attention tests pin as the engine's operand
rounding; the storage boundary applies `bf16_value` first.
Bool values are exact in the float domain, so nothing is lost; exact I64 is
different and has its own `values_i64` track.  For a Pixel-form computation the emitter is the
original expression; a non-degenerate Region computation applies the same
conversion once to its emitter, never to scalar locals.

`Tensor_id.t` can initially be the authoritative stored identity because
`Expr_bridge` already gives a stateless bijection to `Expr.Source.t`. Kernel
validation resolves every `Expr.Value.Load` source by that mapping and by
membership in `inputs` or `values`; `Expr` itself remains independent of native
tensor and graph types. Synthetic entries from `Stage_program.consts` become
ordinary kernel inputs with `Filled`, rather than evaluator-only special cases.

Multiple outputs matter. Pooling with indices already has paired results, and a
stage used both inside and outside a fusion group may need both a fused use and a
store. A one-expression/one-output kernel model would quickly become a special
case factory.

**Grouped values.** `Stage_program.Stage.t` carries the same
`Region_group.Ref.t`, for the same reason. `Kernel.create`'s per-value
`check`/`preflight` and `max_scan_updates_total` aggregation project a
`Grouped` value to an ordinary `Region_program.t`
(`Region_group.Ref.project`) before applying the unchanged checks; a `Solo`
value is unaffected. `Kernel_eval.execute`'s eager materialize loop
(`run`/`run_plan`) partitions `Kernel.Value.t` into maximal runs sharing one
physical `Region_group.t` (`Region_group.runs`) and evaluates each run's
shared locals once, reading every stored member off that one evaluation,
instead of projecting and materializing each member independently;
`value_at`'s on-demand scalar path still projects per member (design record
§5.3's disclosed exception). See `native_multi_output_design.md` §5.

**The int64 track.** `values_i64` holds exact `int64 Expr.Value.t` pixels with
no Region computation and no result conversion: an int64 pixel is exact, so
there is nothing to round. `Kernel.create` checks both lists as one dependency
graph — an int64 entry may read an input, an earlier float value or an earlier
int64 entry, and a float value may read an int64 entry through
`I64_to_float (I64_load …)` — and `Kernel_eval` always materializes an int64
value; it is never virtual.

## `Expr` foundation after the refactoring

The scalar-language refactoring is complete. Kernel work consumes the current
API; it does not redesign `Expr` again.

### Implemented language boundary

`Expr` is a separate library depending only on `core` and `fmt`. Native depends
on it, never the reverse:

```text
core, fmt
    │
    ▼
  expr
    │
    ▼
  native: Stage_program, Kernel, scheduling, storage
```

That boundary determines ownership:

- `Expr.Value.t`, `Expr.Bool.t`, and role-typed `Expr.Index.t` own pure scalar,
  predicate, and index syntax;
- `Expr.Source.t` is an opaque symbolic load key, not a tensor descriptor;
- `Tensor_sig.t`, tensor identity, payload decoding, graph membership, and
  materialization belong to the native host and the future Kernel wrapper;
- output loops, tiling, buffers, stores, and backend syntax belong to Loop IR.

The public variants are private: consumers can inspect them exhaustively, while
construction goes through smart constructors. `Expr.Index.t` retains
position-versus-delta roles in the AST; `Expr.Value.Load` accepts only position
indices; `Expr.Index.assume_position` remains a visible proof obligation instead
of erasing the claim.

Constants remain OCaml `float`, but `Expr.Value.compare`, `equal`, and `hash`
use their binary64 bits. `Round_f32` is already a first-class value form. The
compact max-pool family is already an `Expr.Intrinsic` whose checked geometry and
selection semantics are shared by the interpreters.

### Construction and stage boundaries

Reducer allocation is purely state-passing:

```ocaml
Symbolic.t = Expr.Value.t Expr.Builder.t
Symbolic.b = Expr.Bool.t Expr.Builder.t
```

`Symbolic` has no `Make` functor and no mutable reducer supply. Every combinator
threads the immutable supply, and `Eval_symbolic` runs each completed stage
computation exactly once. Each stage starts from `Expr.Builder.initial`, so two
closed stage bodies deliberately reuse reducer ordinals. An ordinal has meaning
only inside the expression that binds it; cross-stage numerical uniqueness is
not a Kernel invariant.

Using one `Symbolic.t` twice runs its construction twice. If it contains a
reduction, the resulting scalar tree contains two alpha-equivalent reductions
with different identities. That is semantically pure but can duplicate work.
Kernel-level tensor sharing must therefore come from the logical value DAG, not
from OCaml physical sharing or from assuming a symbolic computation is memoized.

### Existing analysis, validation, and composition API

Kernel code must use the existing trusted operations:

- `Expr.Fold` supplies sources, output axes, free reducers, binder inspection,
  intrinsic count, and size/depth measurements;
- `Expr.Check.value` rejects free reducers, a binder repeated on one lexical
  path, and configured size/depth excesses. Its two budgets share one metered,
  early-aborting traversal; Kernel must run it before any unmetered full-tree
  analysis of an elaborated body;
- `Expr.Rewrite.freshen` renames bound reducers without capturing free ones;
- `Expr.Rewrite.substitute_output` replaces output coordinates while leaving
  reducer variables alone;
- `Expr.Rewrite.map_sources` changes load keys without rebuilding syntax by
  hand;
- `Expr.Rewrite.alpha_normalize` and alpha-aware `Expr.Value.compare` provide
  deterministic structural comparison;
- `Expr.Eval.index` uses checked host-`int` arithmetic and `Expr.Eval.value`
  provides the independent scalar interpreter;
- `Expr.Pp` assigns reducer display names lexically, independent of allocation
  history.

These construction and traversal paths hold no mutable supply, measurement
budget, rewrite state, or printer counter. Kernel elaboration should continue
the same explicit state-passing model rather than recreate a private reference
around `Expr.Builder.state`.

`Expr.Check` intentionally does not prove that a position index is below a
tensor's upper extent: `Expr` owns neither shapes nor tensors. Kernel validation
must resolve each source to a `Tensor_sig.t`; static upper-bound proof belongs to
Kernel's later index/footprint analysis, while concrete interpretation continues
to reject an out-of-range load.

### Remaining Kernel-specific limitations

The refactor resolves typed syntax, constant identity, explicit f32 rounding,
pure reducer construction, alpha-aware comparison, and capture-safe rewrite
primitives. Kernel and the Region foundation have since resolved three of the
concerns that were listed here:

- result conversion is attached to every logical value as
  `Kernel.Value.result`, and `Result_conversion.apply` is the one place it is
  expressed;
- values are no longer separate trees connected only by `Expr.Source.t`
  membership. Membership still links *values*, but a value's computation is a
  Region program, whose ordered locals share work across all outputs of one
  partition key, and a `Region_group` shares one set of locals across several
  values;
- scalar sharing turned out to need no `Let` in `Expr`: a Region scalar local
  gives it, scoped per partition key rather than per scalar tree.

What remains open:

- repeated physical expansion — `value_at`'s on-demand path, `Kernel_elab`, and
  `Region_program.specialize_pixel` — can still duplicate expensive producers.
  The buffer-based `run` does not;
- fusion admits Pixel-form values only. `Kernel_elab` rejects any use whose
  endpoint has a non-degenerate Region computation (`Regional_computation`), and
  a grouped value is never virtual;
- max-pool remains a compact intrinsic, which needs its own analysis and Loop
  lowering (below);
- `Expr.Index` uses checked host `int`. Dense storage offsets, loop trip counts
  and backend address domains need separate aggregate checks;
- Kernel's int64 track is Pixel-only. `Region_local_i64` and `Region_slots_i64`
  define int64 scalar and vector locals, but no `Kernel.Value_i64.t` carries
  one; the track has no scan and no fusion;
- `Expr.Fold` and `Region_program.Fold` are a small set of reviewed queries. They
  are not yet a general footprint or use-count analysis.

These are reasons to add Loop IR and analyses, not reasons to reopen the Expr
representation.

### Working values versus stored formats

There are three different notions that should not be collapsed into one type:

- **working value**: currently an OCaml binary64 `float` used by arithmetic;
- **result conversion**: currently an f32 round followed by widening back to the
  working value when a consumer reads it;
- **payload format**: F32, F16, BF16, integer, or quantized storage described by
  `Tensor_sig.t` and decoded by a load.

`Round_f32` therefore has semantic type `work -> work`: its result is still used
by ordinary arithmetic, but it is known to have passed through binary32. It
does not require a distinct arithmetic sort called `F32_stored`. Actual integer
tensor values may justify additional value sorts later; they should be added
from concrete operation requirements rather than speculatively.

Working binary64 is intentional. Current OCaml arithmetic is `float` arithmetic
and is rounded to float32 by `Tensor.materialize` at a stage output. Emitting
every operation as float32 arithmetic would silently change existing semantics.

### Where rounding belongs

Store stage-result conversion in `Kernel.Value.result`, and make composition
elaborate it into the scalar language:

```text
load Value(v)[i]
    ==> round_f32(substitute(kernel_value(v).body, output_coord := i))
```

`Expr.Value.Round_f32` is the scalar representation used by proof normalization
and Loop IR lowering. The authoritative placement is nevertheless the value's
result contract, not a printer guessing where a store used to be.

A fused kernel may eliminate the buffer but must retain the conversion. Loads
must also retain the source format decode semantics so F16, BF16, quantized, and
integer payloads mean the same thing across interpreters and backends.

### Sharing without tree explosion

Do not make physical tree substitution the stored representation of fusion.
Keep `Kernel.values` as an SSA-like DAG. A load whose `Expr.Source.t` resolves by
membership to a kernel value references that logical definition. Expansion for
proof or lowering should be lazy, memoized, and budgeted. This directly
represents “Conv2D then Add, with Conv2D virtual” without copying the Conv2D body
into every use.

Within one scalar body, a hash-consed arena or an A-normal lowering can recover
common subexpressions. A semantic `Let` constructor is not required for Phase 1
and adds another binder class to substitution. Add it only if real operators
need scalar sharing that cannot be represented as a kernel value. Loop IR still
uses locals freely.

This decision makes the kernel AST a DAG even while each `Expr.Value.t` body
remains a tree, and it gives cost analysis an explicit place to count virtual
uses and detect recomputation.

### Binder and builder discipline

Reduction variables need capture-safe identities. `Symbolic` allocates them from
a threaded `Expr.Builder` supply, which makes them fresh within one expression
but deliberately not across expressions. The stored Kernel DAG does not require
cross-body uniqueness; elaborating one body beneath another does.

The composition protocol is:

1. establish one `Expr.Builder` namespace for the elaborated result;
2. freshen the destination body and every inserted producer fragment by
   threading that same builder state—running `freshen` independently from
   `Builder.initial` is not sufficient;
3. substitute the fresh producer's output variables with the consumer load's
   six indices through `Expr.Rewrite.substitute_output`;
4. wrap the substituted producer in its `Kernel.Value.result` conversion;
5. validate the completed expression with `Expr.Check.value` and the configured
   budgets.

Freshening must happen before insertion. Once two nominally identical reducer
IDs have captured each other, renaming the combined tree cannot recover which
binder a reference originally meant. Comparison can then use the alpha-aware
`Expr.Value.compare`; explicit `Expr.Rewrite.alpha_normalize` is useful when a
canonical rendered or solver input is required.

Kernel should add only the recursive operation it still lacks: resolution and
lazy elaboration of logical-value loads. It must delegate binder renaming,
output substitution, source mapping, structural comparison, size limits, and
printing to `Expr` rather than introduce a second traversal with subtly
different scope rules. Direct mutation tests must cover capture, shadowing,
sibling reducer reuse, nested insertion, and repeated use.

### Reductions and intrinsics

Reduction order is semantic. The current interpreter folds from `lo` to `hi-1`
with a specified initial value. Kernel comparison may rename the binder, but it
must not treat a floating-point reduction as a commutative multiset when proving
`Identical`.

The existing opaque `Max_pool` node may remain as a first implementation step,
provided the interpreter, footprint pass, and each backend call the same
specified `Max_op` selection behavior. Longer term it can lower to a structured
ordered reduction that carries paired value/index state. `Reduction.Argmax_value`
and `Argmax_index` now provide that state for a one-axis ordered fold, using the
same `Max_op.pool_better`. Lowering it prematurely to an ordinary maximum would
lose NaN and tie behavior.

Do not force every intrinsic into the generic AST before its semantics can be
represented faithfully. Each retained intrinsic must instead provide one
coherent bundle: interpreter, printer, footprint summary, well-formedness
checks, Loop IR lowering, and proof-comparison rule. An intrinsic missing any of
those is unsupported for generated kernels.

### Migration from stages to kernels

The Expr migration is finished, and steps 1–4 below have landed without a flag
day. Step 5 remains:

1. **Done.** `Kernel.t` over existing `Expr.Value.t` stage bodies, with an
   explicit result conversion per value.
2. **Done.** `Kernel_adapt` adapts a complete or selected `Stage_program.t`,
   resolving sources by membership and keeping bodies a compact DAG.
3. **Done.** `Kernel_eval`, with a buffer-based `run` and a recursive `value_at`
   that expands logical-value loads without syntactic substitution.
4. **Done.** `Kernel_elab` elaborates one edge capture-safely through
   `Expr.Rewrite` and one threaded `Expr.Builder` namespace.
5. Lower validated kernels to Loop IR without changing `Compute(S)` or Expr.

At every step, `Compute(Direct)` versus symbolic interpretation remains the
front-end oracle, and `Stage_program.ground` remains the whole-stage oracle.

### Alternatives considered

**Redesign Expr again as part of Kernel.** The completed library already has
separate value/bool modules, role-typed indices, private construction, explicit
rounding, checked evaluation, and scoped rewrites. Replacing it now would remove
the independent `Direct`/`Symbolic` comparison and delay the kernel wrapper for
no demonstrated expressive need.

**Encode boundary-versus-logical sources in `Expr.Source`.** That would make the
scalar library depend on native tensor/stage ownership. Membership is a Kernel
property and already suffices to resolve the opaque source key.

**Store fusion as a completely inlined scalar expression.** This makes a small
Conv2D + Add printout attractive, but duplicates producers under fan-out and can
explode for nested stencils/reductions. The logical value DAG is the concrete
kernel AST; its pretty-printer may show an inlined view, and Loop IR may inline a
profitable single use.

**Put loops directly in `Expr`.** This makes code generation immediate but
couples semantic comparison to one schedule. Ordered `Reduce` belongs in scalar
semantics; output loops, tiling, locals, and stores belong in Loop IR.

### A possible surface notation

The first Kernel surface should be a typed OCaml construction API consuming
completed `Expr.Value.t` bodies. `Expr.Builder` already owns scalar reducer
construction; the Kernel API should not replace or wrap it with another reducer
supply. A textual syntax is useful for printing and tests, but should not
initially become a second source of truth.

For readability, a fused Conv2D + Add kernel could print approximately as:

```text
kernel conv_add(
  x        : tensor<N,H,W,Cin>,
  weight   : tensor<Kh,Kw,Cin,Cout>,
  bias     : tensor<Cout>,
  residual : tensor<N,Oh,Ow,Cout>
) -> y : tensor<N,Oh,Ow,Cout> {
  y[n,h,w,c] = round_f32(
    let conv = round_f32(
      reduce_sum kh in [0,Kh), kw in [0,Kw), ci in [0,Cin) {
        x[n, h*Sh + kh-Ph, w*Sw + kw-Pw, ci]
        * weight[kh,kw,ci,c]
      } + bias[c]
    ) in
    conv + residual[n,h,w,c]
  )
}
```

This notation is explanatory, not a proposed parser grammar. Shapes and valid
window bounds still come from `Graph_shape` and the validated op configuration.

## Fusion is a plan over stages

### Do not rewrite the graph merely to fuse code

For ordinary buffer-elimination fusion, retain the original graph and build a
separate `Fusion_plan.t`. A group names its member stage IDs and its externally
visible outputs. This has several advantages:

- graph debugging still shows Conv2D followed by Add;
- shape inference and graph maps do not need a synthetic `Conv_add` op;
- an intermediate can be materialized when debugging or when it has an outside
  consumer;
- legality and profitability remain scheduling decisions;
- exactness is expressed by preserved virtual stage boundaries.

Only introduce a graph rewrite when the graph itself changes, such as algebraic
simplification or a backend-specific operator replacement.

### Composition rule

Suppose producer stage `P` defines:

```text
P[o] = p_body(o)
```

and consumer body `C` contains a load whose source resolves to `P` at `i(o,r)`,
fusion changes `P`'s placement from materialized to virtual; it does not
physically copy `p_body` into the stored AST. The semantic elaboration of that
load is:

1. freshen `C` and every inserted fragment in one threaded `Expr.Builder`
   namespace, so producer binders cannot collide with consumer binders;
2. replace each fresh producer output coordinate variable with the
   corresponding index expression from `i` through
   `Expr.Rewrite.substitute_output`;
3. apply `P`'s result conversion, currently `round_f32`;
4. memoize the elaborated use instead of repeatedly copying its tree;
5. leave any externally live producer value as a kernel output/store as well;
6. run `Expr.Check.value` with configured size/depth budgets on the completed
   body.

The transformation is mechanical and local. One small, heavily tested Kernel
elaborator should orchestrate `Expr.Rewrite.freshen` and
`substitute_output`; no second scope-aware Expr traversal is permitted.
`Kernel.values` remains the compact source representation.

### Legality is not profitability

Substitution may be semantically legal while producing terrible code. A fusion
planner must consider:

- cycles and topological order;
- matching concrete output shapes and valid index domains;
- backend support for every expression node and payload format;
- fan-out and whether an internal edge is used outside the group;
- duplicated producer evaluation;
- reduction reuse, especially softmax-like stages;
- stencil halos and recomputation cost;
- data-dependent indexing;
- estimated arithmetic, load, and temporary counts;
- code-size and compiler limits.

The planned footprint interpretation from `native_symbolic_language.md` supplies
the key dependency classification. Elementwise consumers are the easiest first
target. Stencils are possible with a bounded halo. Reduction-coupled and
data-dependent footprints usually require their own materialized pass.

### First supported fusion class

Start with a single producer and a pointwise consumer where:

- the consumer loads the producer once per output element;
- the load index is the output coordinate, possibly with ordinary broadcasting;
- the producer output has no required external materialization, or an extra
  output store is explicitly planned;
- every operation is supported by the target backend;
- the composed AST is under a fixed size budget.

Conv2D followed by Add fits this class: Conv2D remains the inner ordered
reduction and Add becomes the output epilogue. More aggressive producer-into-
stencil or producer-into-reduction fusion should wait for dependency and cost
analysis.

### Pointwise segments in the bundle

`Loop_bundle.build ~fuse` (off by default) realizes the first class across
nodes, narrower still: both ends pointwise (`Fusion_plan.pointwise`), so a
contraction keeps the shape its recognizers match. `Loop_segment` groups a
node with the one reader of its output when that output is not a graph output
and both nodes have one output and a per-node Loop body; the group's nodes are
adapted as one kernel (`Eval_symbolic.segment_program`, `process_node` folded
over them) and placed by `Fusion_plan.plan`. A group the plan leaves any member
stored is dropped, so a segment is all-or-nothing and every invocation writes
only its root's output. The graph is unchanged.

The segment runs as one invocation at its root's schedule position, under the
root's node id; its other nodes have none. That moves the reads of a member's
operands to the root, so liveness has to follow: `Release_schedule.schedule
~reads` names edges a node is treated as reading beside its operands, and the
storage script (both dialects) takes it, so the root is the last reader of
every edge the segment reads. A member's own output keeps its block, allocated
and never written — the one cost of leaving the script's per-node shape alone.
A caller-supplied plan must be witnessed against the fused script.

Evidence: `test/machine_model/fuse_test.ml` runs the transformer fixtures
fused, both activations, binary32 and bfloat16, bitwise against the unfused
bundle's oracle (tanh GELU and its multiply become one invocation); a segment
that ignores the activation goes red. `test/loop_c/c_host_test.ml` runs a
GELU-gated product through the C bundle with freed memory poisoned, where
without `~reads` the operand's block is reused before the root reads it; that
mutation goes red.

## Loop IR

Status: implemented in `lib/loop_ir`. This section is the design the
implementation follows, with the deviations listed below. It is written
against the landed Kernel, Region and Expr types, not a generic scalar language.

Deviations from the sketch below, recorded where they were decided:

- `Loop_index.t` is not role-indexed. `Expr` already discharged the
  `Position`/`Delta` distinction, so `Of_position` and `Assume_position` are the
  identity and `Zero` is `Const 0`; index arithmetic keeps `Expr.Eval.index`'s
  host-`int` checked domain in the interpreter.
- `Loop_bool.t` is parametrized by its float and int64 expression types, so it
  can sit below `Loop_expr` (whose `Select` uses it), and gains `Not`, `Or`,
  `Out_of_range` (a bounds check) and `Pool_better`.
- An index temporary is a third assignment domain (`Assign_index`), so an
  argmax's paired state is a working float plus an index, never a float that
  happens to hold an index.
- A `Failure` site carries the expressions the interpreter evaluates only once
  the check has fired, and the interpreter reports `Expr.Eval.error`'s own rows:
  the Loop IR and `Kernel_eval` share one failure vocabulary instead of a
  translation table between two.
- `Mark` is a semantically empty statement naming a unit of Region work
  (key, local, emitter, reduction, scan), so an interpreter can count it as
  `Region_execution.counters` does. Emitters print nothing for it.
- The scan meter is four statements (`Reset_meter`, `Charge_scan_update`,
  `Reserve_scan_state`, `Release_scan_state`) rather than an expression form, and
  a scan projection's bounds are two `Fail_if` sites (row, then lane).
- `Assign_index_of_i64` turns an int64 already inside the index domain (a gather's
  normalized index, after its range check) into an index temporary.
- Region locals are read through a `local` binding that is either a slot range
  (scalar, vector, trace) or a `prev` row (a base index and a width), so a scan's
  `prev` and a rolling inline row share the reads a vector local has.
- The library depends on `native`, never the reverse. Its tests run in the inline
  suite under node, so it is JS-reachable in the sense CLAUDE.md's integer rule
  cares about, though no JavaScript executable links it.

### Input and output of lowering

The input is a `Fusion_plan.t`. It carries the validated `Kernel.t` it was built
for, and `Fusion_plan.default k` is the no-fusion plan. From the kernel,
lowering reads:

- `inputs` — each with a `Tensor_sig.t` (shape, `fmt`, `quant`) and a
  `Binding.t`;
- `values` — each with `computation : Region_group.Ref.t` and
  `result : Result_conversion.t`, in the topological order `create` validated;
- `values_i64` — exact `int64 Expr.Value.t` pixels, interleaved with `values` in
  the one dependency order `create` checked;
- `outputs`, plus the plan's `virtual_uses` and derived `stores`.

It does not read `Stage_program`, `Compute`, or the graph. Everything the Loop
IR needs is already in the kernel, which is what makes `Kernel_eval` a
sufficient oracle for it.

The output is a `Loop_program.t`. Its expression forms follow `Expr`
constructor for constructor wherever `Expr` is already imperative-neutral:
`float`/`int64` carriers, `Bool.t` predicates and role-typed index arithmetic
keep their meaning and names. Only the *binding* forms change. `Output` and
`Reduce` index variables become loop variables; `Local`, `Local_at` and
`Local_scan_at` become temporaries and array reads; `Reduce`, `Scan_at` and
`Intrinsic` become loops with explicit accumulator state; `Load` names a typed
buffer with an explicit decode. The statement structure follows the Region
execution order: key loop, then ordered locals, then emitter loops.

```ocaml
module Loop_var : sig type t end   (* a loop counter: always an index *)
module Temp : sig type t end       (* a scalar temporary, carrier-typed *)
module Array_id : sig type t end   (* per-key local storage *)

module Buffer : sig
  type role = Input | Output | Scratch
  type t = { id : Tensor_id.t; sg : Tensor_sig.t; role : role }
end

module Loop_index : sig
  (* Expr.Index.t's arithmetic with Output/Reduce replaced by Var, and
     Data kept (a gather reads an int64 buffer). *)
  type _ t
end

module Loop_expr : sig
  type _ t =
    | Array_get : Array_id.t * Position Loop_index.t -> float t
    | Binary : Expr.Value.binary_op * float t * float t -> float t
    | Const : float -> float t
    | Float_to_i64 : float t -> int64 t
    | I64_binary : Expr.Value.i64_binary_op * int64 t * int64 t -> int64 t
    | I64_const : int64 -> int64 t
    | I64_of_index : Delta Loop_index.t -> int64 t
    | I64_to_float : int64 t -> float t
    | Load : Buffer.t * Position Loop_index.t Expr.Coord.t -> float t
    | Load_i64 : Buffer.t * Position Loop_index.t Expr.Coord.t -> int64 t
    | Round_f32 : float t -> float t
    | Select : Loop_bool.t * 'a t * 'a t -> 'a t
    | Temp : 'a Carrier.t * Temp.t -> 'a t
    | Unary : Expr.Value.unary_op * float t -> float t
    | Value_of_index : Delta Loop_index.t -> float t
end

module Loop_stmt : sig
  type t =
    | Alloc of Array_id.t * Slot.count Slot.t        (* hoisted, reused per key *)
    | Array_set of Array_id.t * Position Loop_index.t * float Loop_expr.t
    | Assign : 'a Carrier.t * Temp.t * 'a Loop_expr.t -> t
    | Fail_if of Loop_bool.t * Failure.t
    | For of { var : Loop_var.t; lo : Loop_index.t; hi : Loop_index.t; body : t list }
    | If of Loop_bool.t * t list * t list
    | Store of Buffer.t * Position Loop_index.t Expr.Coord.t * Stored.t
end
```

`Loop_bool.t` mirrors `Expr.Bool.t` (`I64_eq`, `I64_lt`, `Index_eq`,
`Value_eq`, `Value_lt`) over `Loop_expr`. `Stored.t` pairs a value with the
buffer's encode, so a store's own conversion is visible rather than implied by
the buffer type. Constructor details may change during implementation. These
invariants may not:

- loops are structured, with explicit half-open bounds;
- expressions are pure; temporaries are assigned, never aliased;
- every load and store names a typed buffer, an explicit coordinate and an
  explicit decode or encode;
- every `Result_conversion` is an explicit expression. A store never stands in
  for it, even where the buffer's encode would give the same bits;
- reducer initialization, update order and result are explicit;
- every runtime failure the interpreters report is an explicit `Fail_if`
  (below). A backend never discovers a failure through a host exception;
- generated names are deterministic;
- a Loop IR interpreter exists before either text backend is trusted.

### Program order

The body is one loop nest per *executed* unit, in the kernel's dependency order:

- a stored `Solo` float value — one nest;
- a maximal `Region_group.runs` run of grouped values — one nest that stores
  every member (below);
- a `values_i64` entry — one nest, always stored. An int64 value is never
  virtual;
- a value whose every use is virtual and which is not in `stores` — no nest. Its
  computation appears only inside its consumers.

A `Filled v` input needs no buffer. Its loads fold to the value that a
materialized fill would decode to, not to `v`: `round_f32 v` for an F32
signature, and `0.`/`1.` for Bool (`v <> 0.`). `Filled_i64 v` folds to
`I64_const v`. Folding `v` itself would drop the f32 round that
`Kernel_eval.input_env` applies by materializing the fill.

### Lowering a Pixel value

A value whose `Region_group.Ref.pixel_expression` is `Some body` lowers to the
dense six-axis nest in `Expr.Axis.all` order (N, T, D, H, W, C), so C is
innermost:

```text
for n, t, d, h, w, c over sg.shape:
  store out[n,t,d,h,w,c] = encode(conv(lower(body)))
```

`conv` is `Result_conversion.apply v.result`, applied once. `Output a` in the
body becomes the loop variable for `a`. Scalar forms lower one-for-one.

**Virtual loads.** For each virtual use into this consumer, lowering takes the
consumer body from `Kernel_elab.elaborate`: the capture-safe, freshened,
conversion-wrapped tree. The proof layer compares that same tree, and it is
already validated by `Expr.Check.value`. Lowering never substitutes a producer
body itself. `Kernel_eval.run_plan`, which reaches the producer by recursion
rather than substitution, stays the independent oracle for this path.

**Reductions.** Each `Reduce` becomes a local loop with explicit state,
transcribing `Expr.Eval` exactly:

| Kind | Initial state | Update per `v` in `[lo, hi)` | Result |
|---|---|---|---|
| `Sum` | `acc = +0.` | `acc = acc + body` | `acc` |
| `Max` | `acc = -inf` | `acc = float_max(acc, body)` | `acc` |
| `Argmax_value` | `best = -inf; best_i = lo` | if `pool_better(best, x)` then `best, best_i = x, v` | `best` |
| `Argmax_index` | as above | as above | `float_of_index(best_i)` |

The seeds are semantic. Seeding `Sum` with its first element makes an all-`-0.`
sum `-0.` instead of `+0.`. `float_max` is `Max_op.Float_max` and
`pool_better` is `Max_op.pool_better`, each as one named runtime helper. The
paired state is updated under one predicate, never as two independent maxima.
The int64 reductions (`I64_sum`, carried by `Reduction.i64`) follow their own
documented seeds: `0L` for a modular sum, `Int64.min_int` for a maximum.

**Max-pool intrinsic.** `Intrinsic (Max_pool d)` lowers to a rows-then-columns
double loop over the clipped window that `Intrinsic.window` defines. The paired
state starts at `best = -inf; best_ix = 0` and advances under `pool_better`,
with `best_ix = ih * in_w + iw` (`Intrinsic.flat_index`). The load reads
`d.source` at `d.out`'s coordinate on every axis except H and W. The result is
`best` for `Value`, or `float_of_index best_ix` for `Index`. Window bounds and
the flat index are aggregates, so lowering bounds them once, in `int64`, at the
extreme output positions. The geometry is concrete and the window is monotone in
the output position, so those two bounds cover every position. That proof is
what lets the backend emit plain arithmetic. The window expressions must be
generated from the same definition `Intrinsic.window` uses; differential tests
against `Expr.Eval` catch any drift. Any rule that sees only loads also misses a
max-pool's source, because the source appears only in the descriptor. Lowering
must read `Region_program.Fold.intrinsic_sources`, for the reason given under
"Adapting a `Stage_program`".

**Inline scans.** A `Scan_at (s, row, lane)` outside a trace local re-executes
its recurrence, as `Expr.Eval` does. It lowers to a two-row rolling array of
`width` cells, run to `row`, then reads `lane`. It is lowered in place for each
occurrence and each evaluation, with no sharing across evaluations.

### Lowering a Region program

A `Solo` value whose program is not a Pixel embedding follows
`Region_execution.materialize`'s order. That order is the definition of when
each local is evaluated:

```text
alloc slots : Float64[Region_slots.total]          -- once, reused per key
for each key over partition's Singleton axes (Region_partition.fold_keys order):
  meter := fresh                                   -- one per key
  for each local, in declared order:
    Scalar l = e      -> t_l = lower(e)
    Vector l[p] = b   -> for p in [0, extent): slots[off_l + p] = lower(b[var := p])
    Scan   l          -> for lane: slots[off_l + lane] = lower(init)
                         for s in [0, steps): for lane:
                           charge(meter)
                           slots[off_l + (s+1)*width + lane] =
                             lower(update[step := s, prev := row s of l])
  for each output over the Whole axes (C innermost):
    store out[key + output] = encode(conv(lower(emitter)))
```

The rules that make this correct:

- **Locals run once per key, not once per output.** That is the point of Region
  execution, and a lowering that sinks a local into the emitter loop is a
  recomputation, not an equivalent schedule.
- **Inside a local, `Output a` reads the key coordinate.** That is the loop
  variable for a Singleton axis and `0` for a Whole axis. `Region_program.check`'s
  `Non_invariant_local` rule proves no local reads a Whole axis, so the `0` is
  never observed. The emitter reads the full output coordinate.
- **Locals hold working binary64, unrounded.** The conversion applies once, to
  the emitter. The slot array is therefore `Float64`, never `Float32`.
- **The slot layout is `Region_slots.of_locals`.** It is one flat array, with a
  scalar at one slot, a vector at `extent` consecutive slots and a trace at
  `(steps+1)*width` slots, row-major. Reusing the executor's layout keeps offsets
  from being derived twice. The array is allocated once and reused across keys:
  locals are ordered (`Forward_local` rejects a read of a later local) and every
  slot range is filled before any later read, so a stale value from the previous
  key is never observable.
- **Reads are bounds-checked unless proven.** `Local_at (l, i)` checks
  `0 <= i < extent`, and `Local_scan_at (l, row, lane)` checks `row <= steps` and
  `lane < width`, before indexing. Each check is a `Fail_if`, and an index
  analysis may delete one only by proving it.
- **The scan meter is explicit.** A counter is reset per key, as
  `Expr.Scan_meter` is, and charged at the same points: once per lane per update
  row, before the update body, and inside inline `Scan_at`. The live-state
  dimension is counted the same way. Deleting the counter needs a bound the
  lowering derives from its own concrete loop extents.
  `Region_program.preflight` is an admission estimate, not a runtime guarantee,
  and is not by itself that proof.
- **Never specialize to lower.** `Region_program.specialize_pixel` turns every
  cached trace read back into a re-executing `Scan_at`. It is a proof tool, not
  a code-generation shortcut.

### Lowering a Region group

A run of grouped values (`Region_group.runs`) lowers to one nest over the
group's canonical key. The shared locals are evaluated once per key. Then each
member is stored:

```text
for each canonical key over canonical_partition(canonical_shape):
  meter := fresh
  shared locals, as above (Output reads the canonical key)
  for each member (ordinal i, value v), in run order:
    pkey = key mapped through emitter i's key_axes
    for each output over emitter i's Whole axes:
      store buf_v[pkey + output] = encode_v(conv_v(lower(emitter_i.output)))
```

Only members present in the kernel are stored. That set is `materialize_group`'s
`selected`. Each member gets its own buffer, its own `result` conversion and
its own encode: one nest with several `Store`s.

The conversion is explicit for each emitter. Leaving it to the store is not
equivalent. For `Round_f32` the f32 store gives the same bits, but for
`Nonzero_bool` it does not: rounding first maps a working value below f32's
smallest subnormal to `false`, while `Nonzero_bool` maps it to `true`.
`Kernel_eval` therefore splices each member's conversion into its emitter
(`Region_group.map_outputs`) before `lower_group`, as it does for a solo value.
`test/native/kernel_bool_group_test.ml` pins this with a `1e-50` body.

`Stage_program.ground` has no result conversion to apply. It still converts by
storage — f32 first, then `Output_spec.store` — on both its solo and its group
path. It agrees with Kernel whenever a Bool-declared body is already exactly
0/1, which is the case for every body the graph ops build. It disagrees only for
a hand-built stage, such as a bare load of an F64 input holding `1e-50`.

### Lowering an int64 value

A `Value_i64` lowers like a Pixel value over the `int64` carrier. It stores
exactly to an I64 buffer, with no conversion. `Float_to_i64` and `I64_binary
I64_div` carry their failures as `Fail_if`s. `Float_to_i64` fails on NaN,
infinities and values outside `[-2^63, 2^63)`, then truncates.
`I64_binary I64_div` fails on a zero divisor and on `min_int / -1`.
`I64_add`, `I64_sub` and `I64_mul` are modular. A float value reading an int64
one does so through `I64_to_float (Load_i64 …)` — an ordinary load of the
int64 value's stored buffer, since that value always has a nest of its own.

### Index gathers

`Index.Data (src, coord, extent)` reads a raw `int64` from an I64 buffer. It
checks `-extent <= raw <= extent - 1` in the int64 domain
(`resolve_gather_index`), normalizes a negative value by adding `extent`, and
only then narrows. Checking after narrowing is the wrap defect the CLAUDE.md
integer rule describes.

### Failures

The Loop IR can fail at exactly the points the interpreters can. Each failure is
a typed `Failure.t` in a `Fail_if`, mapped at the host boundary onto the
matching `Kernel_eval.error` so differential tests compare error kinds as well
as values:

- a load outside a buffer's extents, unless an index analysis proves it in range;
- a gather index out of range;
- a vector-local or trace read out of range;
- a scan meter over its update or live-state limit;
- an int64 division fault, or an unrepresentable `Float_to_i64`;
- an index-arithmetic overflow that lowering could not rule out statically
  (next section).

Which failure is reported first depends on evaluation order. The Loop order
follows `Region_execution`'s order, so the first failure matches too. A later
schedule that reorders loops must either preserve that or weaken the claim to
"fails iff the reference fails".

### Schedule

The initial schedule is the naive one described above: dense, six-axis, C
innermost, one nest per executed unit, with every local evaluated per key.
Tiling, vectorization, parallelism, loop fusion across nests and
layout-specific variants are separate lowering policies. They are added after
the naive path is validated, and each needs footprint legality checks.

## JavaScript and C semantics

### Index and offset boundary

`Expr.Eval.index` checks every operation in the host `int` domain, but that does
not by itself establish that a tensor allocation or dense storage address is
safe. The initial Kernel admission contract is deliberately stricter and
backend-independent: tensor extents, concrete coordinates, and reachable
storage offsets stay below `2^31`.

Products and sums used to prove that contract are evaluated with checked
`int64` arithmetic before any narrowing, and each aggregate is bounded
separately. Individually valid dimensions do not prove that their product or a
stride-weighted sum is valid. Code reachable through js_of_ocaml must still
respect its narrower host-`int` range; the `< 2^31` runtime contract is not
permission to construct a too-large OCaml `int` there.

A future runtime using a wider address domain must name that domain explicitly
and retain checked overflow for every aggregate. Native OCaml's signed host
`int` is not a substitute for a `2^64` address contract, and moving the limit
does not justify validating an already wrapped result.

### Two integer-width rules, not one

The CLAUDE.md integer rule applies twice here, to different code.

**The lowering pass is OCaml in a JS-reachable library.** It lives beside
`Kernel` in `lib/native`, which js_of_ocaml compiles with a 32-bit `int`. Every
quantity it computes that can reach `2^31` is therefore `int64` until bounded.
Every aggregate is bounded on its own, before its factors are multiplied
(`Vec6.numel_bounded`, `Dim.product_bounded`, `Kernel.Bounds.signature`):
strides times coordinates, a nest's trip count, `(steps+1)*width`, key counts
times per-key updates, `ih * in_w + iw`, and window endpoints. A check on an
already-wrapped result is not a bound.

**The generated code is not OCaml.** It inherits neither js_of_ocaml's 32-bit
`int` nor native's 63-bit one, so every integer in it has an explicitly chosen
representation (below). The lowering proves, for every `Loop_index`
subexpression, an interval inside `[-2^31, 2^31)` from the nest's concrete loop
extents and the checked gather range. That keeps the emitted index arithmetic
exact in a JavaScript `Number` and matches the `Hard.extent` / `Hard.numel`
runtime domain. `Expr.Eval.index` reports an `Index_overflow` wherever this
interval proof fails. A subexpression it cannot prove gets a `Fail_if` overflow
check instead of silent wrapping, or the value is refused for code generation.

### JavaScript

Generated code uses ordinary named functions and `for` loops — no `eval` and no
closure per element. It uses a small runtime of named helpers — decode, encode,
`float_max`, `pool_better`, `erf`, int64 checks — each tested directly against
its OCaml counterpart.

| Kernel concept | JavaScript representation |
|---|---|
| working `float` | `Number` (binary64) |
| `Round_f32` | `Math.fround`, only where the IR says so |
| index, `Loop_var` | `Number`, proven in `[-2^31, 2^31)` |
| region slots | one `Float64Array` per nest, reused per key |
| F32 / F64 buffer | `Float32Array` / `Float64Array` |
| Bool buffer | `Uint8Array`, canonical 0/1; a read is `cell !== 0 ? 1 : 0` |
| F16 / BF16 buffer | `Uint16Array` of raw bits plus a decode helper |
| I8 / I16 quantized buffer | `Int8Array` / `Int16Array` plus per-tensor or per-C `scale`/`zero_point` |
| I32 buffer | `Int32Array` (exact in `Number`) |
| I64 buffer, `int64` carrier | `BigInt64Array`; arithmetic in `BigInt` |

Each decision, and the reason for it:

- **Working precision.** `Number` is binary64, as OCaml `float` is. Rounding
  after every operation would change current semantics, so `Math.fround`
  appears only for an explicit `Round_f32` and inside an F32 store's encode.
  `Math.fround` and `Expr.Eval`'s `Int32.float_of_bits (Int32.bits_of_float x)`
  both round to nearest-even from binary64.
- **Bool.** A Bool value computes on the float path. `Nonzero_bool` is an
  explicit `Select`, so NaN and infinities become 1 and both zeros become 0. The
  store writes that 0/1 as a byte. A load decodes any nonzero byte as `1.`, as
  `Payload.get_float` does.
- **F16 and BF16 are decode-only.** `Kernel.create` requires every locally
  materialized value and fill to be F32 or Bool (`Format_rule`), and I64 for the
  int64 track, so generated code never encodes a reduced-precision or quantized
  format. BF16 decodes by placing the 16 bits in the high half of an f32
  pattern. F16 transcribes `Half.Half.to_float` (subnormal, infinity/NaN and
  normal branches, with `ldexp` as exact power-of-two scaling). Don't assume
  `Float16Array` is available. Both helpers are tested against every one of the
  65536 bit patterns, compared with the OCaml codec.
- **Quantized decode.** `Quant.dequantize` is `scale *. float_of_int (q - zp)`.
  The integer difference is exact and small, then there is one binary64
  multiply. The helper keeps that order. `c` selects per-channel parameters, and
  `Kernel.create` has already checked the array length against the C extent.
- **int64.** `BigInt` gives exact modular arithmetic through
  `BigInt.asIntN(64, …)` after `+`, `-` and `*`. Division needs explicit checks
  before it runs, because `BigInt` division throws on zero and does not wrap
  `min_int / -1`. `I64_to_float` is `Number(b)`, which rounds to nearest the way
  OCaml's `Int64.to_float` does. `Float_to_i64` checks NaN, infinity and range
  first, then applies `BigInt(Math.trunc(x))`. `BigInt` is slow, but the int64
  track is small today: shape arithmetic, `arange`, gather indices. Correctness
  comes first. A later pass may use `Number` for an int64 value proven within
  `±2^53`.
- **Gather index narrowing.** The range check runs on the `BigInt`. `Number()`
  is applied only after it passes, which is the JS form of "narrow only after
  bounding".
- **Index arithmetic** stays in `Number` with no bitwise operators. `x | 0` and
  `>>> 0` truncate to 32 bits, which is exactly the class of silent wrap the
  integer rule forbids, even when the proven interval makes it harmless today.
  `Floor_div_pos (a, d)` is `Math.floor(a / d)`, and `Ceil_div_pos` is the
  matching `Math.ceil`. Both are exact: for `|a| < 2^31` the gap between the
  true quotient and the next integer is at least `1/|d|`, far above binary64's
  rounding error. `Value_of_index` needs no conversion.
- **Transcendentals.** `Exp`, `Log`, `Sin`, `Cos` map to `Math.*`. The
  ECMAScript spec does not require these to be correctly rounded, so they carry
  a recorded tolerance, not a bit-identity claim. `Sqrt` is correctly rounded in
  glibc and in V8; its bit-identity is measured by the helper tests rather than
  assumed from the spec. `Trunc` is `Math.trunc`. `Erf` is not libm's:
  `Expr` defines it as the Abramowitz–Stegun polynomial `erf_approx`, so the
  helper transcribes that polynomial operation for operation, and only its
  inner `exp` carries a tolerance.
- **FMA.** `ocamlopt` may contract `a *. b +. c` into a fused multiply-add,
  while bytecode, js_of_ocaml and generated JavaScript do not (see the
  JS-backends design doc). Products of two f32 values are exact in binary64, so
  most kernel arithmetic is immune. `erf_approx`'s polynomial and any product
  of computed working values are not. A native-vs-JS mismatch confined to such
  a site is triaged against the `.bc` build, as the probe already does, before
  it is called a lowering defect.

### C

Using C `float` for every temporary would round after every operation and would
not implement the current interpreter. The exact lowering uses `double` working
temporaries and an explicit conversion through `float` at each `Round_f32`, and
it compiles with `-ffp-contract=off`, so the compiler cannot introduce FMA that
neither interpreter performs. Index products and offsets use checked `int64_t`,
bounded by the same interval proof; the int64 carrier is `int64_t`, with modular
arithmetic done in `uint64_t` so the wrap is defined behavior. The decode and
selection helpers are the same specification as the JavaScript ones, not new
designs.

`exp` and friends may differ in their last bits across OCaml, JavaScript engines
and C libraries. Backend validation therefore needs an operation-specific claim:
bitwise identity where the runtime contract supports it, and a stated numerical
tolerance otherwise. This does not weaken structural fusion proofs; it describes
the separate code-generator/runtime boundary.

## Static analyses over Kernel IR

The AST makes useful compiler questions mechanical:

- free tensor inputs and internal stage dependencies;
- free output and reduction variables;
- capture and binder validity;
- tensor-load bounds under the output/reduction domains;
- local, stencil, reduction-coupled, or data-dependent footprints;
- broadcast and reuse axes;
- pure common subexpressions and loop invariants;
- reduction nesting and estimated operation count;
- virtual versus materialized float32 boundaries;
- supported payload formats and required decode helpers;
- backend capability and code-size checks.

All analysis results should be derived from the AST, not separately asserted by
an op. Small op-specific annotations may guide cost choices, but they must not
override semantic dependencies found in the expression.

## Mechanical cluster comparison

### Compare functions, not every output element

Given a source cluster and a candidate destination cluster:

1. identify the same ordered boundary inputs and corresponding outputs;
2. lower each cluster to a `Kernel.t`;
3. introduce one arbitrary symbolic coordinate for each output axis;
4. state its domain constraints, such as `0 <= h < H`;
5. compare the two output bodies under those constraints.

If this succeeds, the result covers every coordinate in that concrete output
shape without enumerating the output tensor. It does not require or justify
removing concrete differential tests; it replaces enumeration as the proof
mechanism for the supported AST fragment.

### Tiered checker

Use deliberately narrow proof tiers:

1. **Well-formedness.** Shapes match, binders are scoped, loads are in bounds,
   boundary inputs correspond, and outputs are paired.
2. **Alpha/canonical structural equality.** Fresh names, harmless index syntax,
   and DAG sharing are normalized. Exact scalar and ordered reduction structure
   must match.
3. **Integer/index solver.** Prove corresponding load indices, conditions, and
   reduction bounds equal under coordinate and shape constraints. This handles
   identities involving floor division, reshape linearization, min/max, and
   broadcasting that are not syntactically equal.
4. **Approved scalar rules.** Apply only explicitly registered and tested rules,
   classified by claim. Floating-point reassociation is not `Identical`.
5. **Unproved.** If no tier establishes equality, preserve the candidate only
   under a policy that permits an unproved claim, or reject it. Random probes may
   find a counterexample but never turn an unproved rule into a proof.

The integer solver should be hidden behind a small interface and consume an
SMT-LIB representation of index obligations. A practical initial policy is Z3
by default with the ability to run cvc5 for cross-checking or difficult cases.
The proof report must record the solver, version, timeout, and whether the result
was `unsat`, `sat` with a model, `unknown`, or an infrastructure error.

Do not initially ask the solver to prove arbitrary floating-point expression
equivalence. Most exact fusion comparisons should have the same scalar tree once
loads and index expressions are aligned. Keeping solver work in integer/index
logic makes the trusted encoding smaller and failures more understandable.

### Concrete SMT proof model

#### The logical obligation

For corresponding cluster outputs `L` and `R`, correctness means:

```text
forall boundary tensors B, valid shapes S, and valid output coordinates o:
  eval(L, B, S, o) = eval(R, B, S, o)
```

An SMT solver normally searches for the negation:

```text
preconditions(S)
and output_in_bounds(S, o)
and eval(L, B, S, o) != eval(R, B, S, o)
```

`unsat` proves that no counterexample exists in the encoded semantics. `sat`
provides a model for the free variables in a full encoding. `unknown`, timeout,
or a solver error is `Unproved`, never success.

Mltorch should initially implement this obligation compositionally rather than
emit one enormous value formula. Boundary tensor cells remain opaque leaves;
the solver proves that corresponding leaves address the same source cell. The
trusted comparator then uses congruence of identical scalar operators to build
the whole proof.

#### Boundary tensors and cluster correspondence

The source and destination clusters first receive the same ordered boundary
variables from the `Graph_map`. A symbolic load is identified by:

```text
(boundary variable, payload/decode contract, six index expressions)
```

Two loads are equal when:

1. they name the same boundary variable;
2. their decode contracts are identical;
3. the solver proves all six indices equal under the current context.

This quantifies over every possible input payload without placing the payload
values in SMT. If two expressions read the same arbitrary cell and apply the
same decode, they receive the same value. A future full-value encoding can model
each boundary tensor as an SMT array or uninterpreted function from coordinates
to values, but that is unnecessary for structural fusion proofs.

An index query has this shape:

```text
constraints(S, o, reduction_vars)
and (lhs_index != rhs_index)
```

An `unsat` result establishes index equality. A `sat` result here is an **index
witness**, not automatically a complete numerical counterexample: surrounding
arithmetic might mask the different load. The report must preserve that
distinction. Only a satisfying model of the full output-inequality formula, or a
replayed concrete payload, is a semantic counterexample.

Model constants require the same care as graph inputs. A bound constant may be
read into concrete leaves or compared by an exact payload identity; an unbound
constant must be a mapped boundary variable. Independently numbered constants
must never be assumed equal merely because both graphs classify them as
constants.

#### Recursive proof rules

After alpha-normalization and virtual-stage elaboration, compare expressions
with a small proof calculus:

| Left and right form | Obligation |
|---|---|
| constants | binary64 bits equal |
| same binary/unary operator | recursively prove operands |
| same `Round_f32` | recursively prove arguments |
| loads | same boundary/decode, SMT-equal indices |
| selects | prove guards and corresponding branches |
| index comparisons | SMT-equivalent predicates |
| reductions | same ordered fold, then use the reduction rule below |
| supported intrinsic | apply its dedicated proof rule |
| anything else | `Unproved` |

This is not algebraic simplification. In particular, operand reordering,
reassociation, erased rounds, or a changed select structure cannot pass the
`Identical` tier merely because they look mathematically reasonable.

#### Ordered reductions without unrolling

For two reductions:

```text
reduce kind r from lo to hi: body(r)
reduce kind r' from lo' to hi': body'(r')
```

prove:

1. the kind, seed, update operation, and iteration direction are identical;
2. SMT proves `lo = lo'` and `hi = hi'`;
3. introduce one arbitrary reducer coordinate `q` with
   `lo <= q && q < hi`;
4. alpha-substitute both binders with `q` and recursively prove their bodies.

The trusted reduction rule concludes that the two folds perform the same
updates in the same order. SMT does not unroll `Cin`, and it is not asked to
prove floating-point associativity. Nested reductions apply the rule
recursively. A rewrite that changes the reduction order or factorization needs
a separate claim-aware theorem and is not covered.

#### Example: reshape versus direct indexing

One cluster might load an input through flattened and delinearized coordinates,
while the other loads it through a direct permutation. For output coordinate
`o`, the checker asks whether any corresponding input axis can differ:

```text
0 <= o.N < Out.N
and ...
and 0 <= o.C < Out.C
and delinearize(linearize(o)).axis != permute(o).axis
```

If every per-axis query is `unsat`, both clusters read the same arbitrary input
cell at every output coordinate. The scalar tree above the load then determines
whether the output expressions are identical. This proves the whole concrete
shape without enumerating its pixels.

#### Conv2D plus Add

For exact buffer-elimination fusion, virtual-stage elaboration produces this on
both sides:

```text
round_f32(round_f32(conv_body(o)) + residual[broadcast(o)])
```

The comparator proves the two ordered convolution reductions recursively. SMT
proves the input, weight, bias, and residual index expressions and bounds equal.
It does not reason algebraically about the multiply/add sequence. If the fused
kernel omits the inner `Round_f32`, structural comparison fails immediately,
which is the correct `Identical` result.

#### Integer theory and bounds

Encode tensor coordinates and shape arithmetic as mathematical SMT integers,
not machine bit-vectors. This prevents an overflow from accidentally satisfying
an index identity. Encode operations to match `Expr.Index` exactly:

- positive floor division, including negative numerators;
- ceiling division as the specified dual of floor division;
- min/max as `ite` terms;
- half-open reduction and tensor bounds;
- broadcasting conditions and positive extents.

The encoder needs differential tests against `Expr.Eval.index`, especially for
negative numerators and division boundaries. Do not assume a host language's
`/` or an SMT operator has the required rounding convention without those
tests.

Machine safety is a second obligation. After proving mathematical index
correctness, prove or check that aggregate offsets fit the chosen runtime type
and, for JavaScript numbers, the exact-integer range. Narrow to OCaml `int` only
after both individual values and aggregate products/sums have been bounded.

Current Native shapes are concrete six-axis values, so the first solver context
contains concrete extents and six symbolic coordinates. Future symbolic shapes
add integer variables plus explicit preconditions such as positivity, equality,
products, and divisibility. A missing shape precondition must produce
`Unproved`, not be inferred from the rewrite's desired result.

#### Well-formedness uses the same solver

Before equivalence, check each symbolic load independently. For index `i` into
extent `E`, refute:

```text
context and (i < 0 or i >= E)
```

An `unsat` result proves the load in bounds. `assume_position` specifically
creates such an obligation; its distinct representation in the current
`Expr.Index` AST prevents an unchecked role cast from disappearing. The same
mechanism checks positive divisors, valid reduction intervals, broadcast
compatibility, and schedule tile bounds.

Legality proof and equivalence proof should remain separate in reports. Two
expressions can be equal while both perform an invalid load.

#### Limited full floating-point tier

An optional later tier may encode small local expressions with SMT IEEE
binary64 arithmetic and explicit binary64-to-binary32-to-binary64 conversion for
`Round_f32`. It can be useful for finding counterexamples to a proposed
algebraic rule. It should not be the initial proof foundation because:

- large reductions become impractical if unrolled;
- transcendental `exp` is outside the ordinary SMT floating-point fragment;
- runtime `exp`/`sqrt` behavior is not automatically the solver's behavior;
- NaN payloads, signed zero, and mltorch's bitwise comparison contract need more
  care than the ordinary floating-point equality predicate;
- quantized and integer load decoding enlarges the trusted encoding.

Any floating-point rule must name its exact domain and claim. A real-arithmetic
proof cannot establish mltorch `Identical`; at most it supports an explicitly
defined numerical `Equivalent` claim with separate error reasoning.

#### Solver interface and evidence

Use a narrow solver interface with results such as:

```ocaml
type result =
  | Unsat of Proof_metadata.t
  | Sat of Model.t
  | Unknown of string
  | Error of Err.Error.t
```

Record the normalized obligation, solver name and version, timeout, elapsed
time, and model where available. Deterministic SMT-LIB output makes failures
replayable and permits selected CI obligations to be cross-checked with both Z3
and cvc5. The trusted surface includes cluster lowering, the recursive proof
rules, index encoding, and solver-result parsing; mutation tests must target all
four. A second solver is useful defense, but agreement between solvers does not
validate a wrong encoding.

### Fusion by construction

For a fusion plan that only makes a materialized `Kernel.Value` virtual, the
logical kernel definition does not change. Its consumer still loads the same
value at the same index and the value retains its result conversion. The
capture-safe elaboration rule turns that virtual load into the producer body at
the exact index with the old `round_f32` retained. Running the cluster comparator
is still useful as defensive validation of elaboration and lowering, but it
should normally prove immediately.

This is stronger and cheaper than inventing a special `Conv_add` implementation
and trying to rediscover that it matches Conv2D followed by Add.

## Relationship to `Map_verify`

`Map_verify` remains valuable, but has a different role.

Today it grounds symbolic expressions at concrete output coordinates, unrolls
reductions, expands stage boundaries with `Round`, and compares binder-free
terms. It is sensitive to exact cell coordinates and the graph correspondence,
which makes it an excellent integration oracle for graph transformations.

The kernel checker adds symbolic-coordinate reasoning so a supported cluster can
be checked once for all coordinates instead of one coordinate at a time. The two
should coexist:

- **Kernel comparison** validates composition and future graph rewrite rules at
  an arbitrary coordinate.
- **`Map_verify`** validates the actual `Graph_map`, cluster boundary, and current
  transformation pipeline.
- **Concrete execution** validates AST interpreters and generated backends.

Do not create a circular test by generating the AST with `Symbolic` and only
comparing it to the same `Symbolic` result. The independent observations are:

1. `Compute(Direct)` versus
   `Expr.Eval.value(Expr.Builder.run (Compute(Symbolic)))` on concrete inputs;
2. semantic Kernel interpreter versus Loop IR interpreter;
3. Loop IR interpreter versus generated JavaScript/C;
4. graph before/after through `Map_verify` for real graph rewrites;
5. deliberate AST mutations that every comparison layer must reject.

## Validation strategy

### Front-end validation

For every supported operation and a spread of valid configurations:

- build the AST through the existing `Compute(Symbolic)` path;
- interpret it at all coordinates of small shapes;
- compare bitwise with `Compute(Direct)` after the same output rounding;
- include zero, signed zero, infinities, NaNs, subnormals, boundary indices,
  empty/one-element reductions where legal, and broadcast dimensions;
- retain existing operation-specific max-pool and quantization tests.

If operations are later authored directly in Kernel IR, keep the legacy
`Compute` implementation until this differential suite establishes parity.

### Fusion validation

For each fusion pattern:

- compare unfused and fused Kernel IR symbolically;
- interpret both on small exhaustive shapes and randomized values;
- run `Map_verify` when a graph rewrite is actually involved;
- assert that removing the internal `round_f32` is rejected as `Identical`;
- test fan-out, graph-output intermediates, broadcast operands, and reduction
  binders;
- mutation-test wrong axes, wrong reduction limits, operand swaps, and missing
  format conversions.

### Backend validation

- interpret Loop IR as the backend-independent reference;
- emit deterministic JavaScript and compare every output element;
- compare bits for operations with an exact cross-runtime contract;
- use explicit, recorded tolerances for transcendental runtime differences;
- repeat the same suite for C when introduced;
- include aggregate-size overflow and out-of-range index rejection tests;
- retain end-to-end model comparisons because a locally correct kernel can still
  be wired to the wrong graph edge or shape.

## Resource limits and the cross-backend stack ceiling

Kernel construction carries budgets in four independent dimensions. They are
independent because bounding one leaves the others open, and the third exists
only because the first two compose.

| Dimension | Fields | Bounds |
|---|---|---|
| per-expression | `max_size`, `max_depth` | one `Expr.Value.t` |
| value DAG | `max_values`, `max_dep_depth` | the logical-value graph |
| interface | `max_inputs`, `max_outputs` | the public arity |
| combined | derived `eval_depth` | the recursive `value_at` stack; checked where a recursion starts, not at construction |

Bounding only the per-expression dimension leaves an arbitrarily long chain of
one-node bodies, on which the recursive evaluator exhausts the stack before it
can return the `Err.t` it promises. Bounding the first two *independently*
is still not a stack bound: `Expr.Eval.value` descends a body and invokes the
host load callback with its enclosing frames live, so a chain of `L` values whose
producer load sits `D` nodes deep retains on the order of `D x L` frames. Hence
the derived quantity, computed iteratively over the topo-ordered values:

```text
eval_depth(v) = Expr.Fold.depth(Result_conversion.apply v.result v.body)
              + max over v's value-sources p of eval_depth(p)
```

with inputs contributing zero. It measures the CONVERTED body, not the raw one:
every consumer — a store, a load, `value_at` — evaluates
`Result_conversion.apply`, so the conversion node is a level the evaluator
really walks, and measuring `v.body` undercounts each value by it. It
over-approximates when a body's deepest branch holds no load, which is the safe
direction.

The quantity is computed by `Kernel_eval`, not `Kernel.create`, and over the
chain of *virtual* edges the recursion will follow — every edge for `value_at`,
the planned ones for `run_plan`, none for `run`. A materialised producer is read
from its buffer, so the stored DAG's depth bounds no stack; checking it at
construction refused 57 of the 100 corpus models that `run` executes fine.
`Kernel_eval.error` therefore carries `Eval_too_deep`, raised before anything is
evaluated. On native this entry check is what bounds the combined body depth,
because native charges 1 per transition whatever the body's depth.

### A static level count does not bound a recursive evaluator

`eval_depth` bounds a *flat* expression. It does not bound
`Kernel_eval.value_at`, whose recursion crosses a producer transition per value,
and a transition costs far more stack than an expression level. Calibrating the
ceiling against a flat 2048-deep expression was therefore wrong. The failing
configuration, measured under the ORIGINAL raw-body formula, was a 1024-value
chain whose computed `eval_depth` came to exactly 2048: accepted by
`Kernel.create`, then overflowing under node. Conversion-inclusive validation
now rejects that particular shape, but only incidentally — the frontier is still
not a level count, which is why the real bound moved to runtime.

The frontier is also **unstable and not modelable** — that same chain passed
once before failing three consecutive runs, and 384 transitions over depth-4
bodies overflows while 192 transitions over depth-16 bodies does not, so
transition count dominates but no simple weighted sum separates the observed
safe and unsafe points.

So the recursion is bounded at **runtime**, by a stack-cost budget
(`Hard.eval_stack_budget`), where the recursion actually is. Rejecting deep DAGs at construction would have been the
wrong fix twice over: the buffer-based `run` never recurses, so a long chain
executes perfectly well, and a limit low enough to be safe (~128 transitions)
would sit uncomfortably close to a real model's layer count. `dep_depth` remains
a cheap early guard on the stored DAG; `eval_depth` is checked at the entry of
the recursive paths (above), and the runtime bound is what makes the
no-overflow promise true.

The budget is spent per producer transition: entering a producer whose converted
body has depth `d` costs `Hard.transition_cost ~body_depth:d`. Native charges 1,
so the budget is `eval_recursion` (96) transitions, exactly as before. JS charges
`4 + min d 50`: a transition holds real stack across the synchronous `Env.load`
callback, which the hybrid evaluator's heap machine cannot move (it only helps
inside one `Expr.Eval.value` call), and the body's direct segment is capped at
the hybrid cutoff. Counting transitions alone was unsound on JS: a chain of 50
producers over depth-50 bodies passed both `eval_recursion` and `eval_depth`
and overflowed. The JS budget (672) sits at ~0.6 of the lowest measured
frontier (1134 cost units, reached where the direct segment saturates); the
manual probe in `test/native_js` reproduces the measurement. Melange never
reaches `Kernel`, so it needs no separate calibration.

The general rule: a resource guard belongs at the recursion it guards, and a
count of *structure* is not a count of *frames*.

### The `Hard` ceilings are measured, not chosen

Custom limits may tighten any ceiling, never widen it — including the per-body
ones, because `Expr.Check.value` is itself recursive and bounded by the
*configured* depth, so an over-wide `max_depth` lets validation overflow before
it reaches the limit it was asked to enforce.

`Hard.depth` and `Hard.eval_depth` are empirical stack limits under **node**,
which has the tighter stack. The original, pre-scan calibration found:

| Depth | Node result |
|---:|---|
| 1024 | all survive |
| 2048 | overflow in `Pp.value`, `Value.compare`, `Value.hash` |
| 4096 | additionally `Check.value`, every `Fold`, every `Rewrite`, `Eval.value` |

Two consequences fix the constants:

- **`Check.value` is not a proxy for the traversals that follow it.** It still
  survives at 2048, where the printer and the structural comparison already
  fail. Since Kernel's safety argument is "check first, then unmetered `Fold`",
  `Hard.depth` must sit below the *minimum* over every recursive traversal
  applied to a validated body — not below the checker's own threshold. Adding a
  traversal to `Expr` means re-running the probe.
- **`Eval.value` was the outlier upward**, surviving 4096 and failing at 8192.
  The scan primitive subsequently widened its frame, so these are historical
  calibration figures, not the current frontier.

`Hard.depth = 256` (8x margin under node's 2048, 18x the largest observed body
depth). `Hard.eval_depth` is now 1536 after the scan extension, still roughly 2x
the resnet18 requirement. The test pins that accepted ceiling, not an exact
failure point: the latter changes with whole-program linking and V8
optimization. The remaining `Hard` values bound memory and time rather than
stack. `Hard.extent` and `Hard.numel` are `2^31`, the JS-reachable runtime
domain.

`test/native/depth_probe.ml` pins both constants on both backends and is what
makes the claim falsifiable — a compiler, jsoo or node change that lowers the
real threshold turns `make jsoo.inline-runtest` red.

Defaults are census-derived with headroom over the largest observed values
(body size 246, body depth 14, 36 stages, dependency depth 6, 17 inputs), not
guessed; the per-graph census is regenerated as gitignored scaffolding rather
than tracked, so the selected values and their basis live here.

## What construction validates, and what it deliberately does not

`Kernel.create` is a validating public boundary, not an adapter-internal
helper, so nothing about a hand-built kernel is a trusted precondition. Two
rules are worth stating because they are not obvious from the type:

**A locally materialized signature must be honest.** `Tensor.materialize` always
produces an f32, unquantized payload and is the only materializer the evaluator
has, so a `Filled` input or a stored value declaring f16 or a quantized format
would be handed a tensor that does not match what every analysis says it is —
`Expr_bridge.env` would decode the real f32 payload regardless. Caller and
captured-constant inputs carry real data and stay free to be f16, bf16 or
quantized. `Graph_builder.new_edge` already gives every op output `~fmt:f32`, so
no graph built through the builder can violate this; the two fixtures that do
reach it patch a format afterwards specifically to construct a state the builder
cannot.

**Quantization is checked in both directions.** `quant` must be present exactly
for a quantized format — the `Payload` GADT enforces that for real tensors
through its `` `Real ``/`` `Quant `` tag, but `Tensor_sig.t` is a plain record
that cannot — and a per-channel value's array length must equal the C extent,
asked through `Quant.channel_count`. That the two arrays agree with *each other*
is `Quant.per_channel`'s invariant, established at construction.

There is deliberately **no** "output axis extent > 0" rule: `Vec6.shape`
components are `Dim.extent`, valid from 1 by construction, so such a check could
never be turned red. Likewise no output-signature mismatch, because `create`
derives each `Output.sg` from the value it names.

### Adapting a `Stage_program`

`Stage_program.t` is a public record, so the adapter treats it as untrusted and
validates the **whole definition table** before projecting any selection.
Skipping that would let a selection launder a structural defect: with stage `a`
reading a later stage `b`, selecting only `a` turns `b` into a synthetic
boundary input and `create`'s forward-reference rule never sees it.

Every boundary rule reads **every source**, never only the loads.
`Symbolic.max_pool` names its input solely inside the intrinsic descriptor, with
no `Load` in the body, so a loads-only rule would fail to create a synthetic
input for a selected max-pool's outside producer and — worse — fail to mark a
producer live when its max-pool consumer sits outside the selection, letting a
later fusion plan drop a store that consumer still needs.

Three further contracts:

- **Boundary inputs are derived** from the selected bodies' free sources, not
  copied wholesale, so a kernel cut from one branch does not demand bindings for
  another branch's inputs — the evaluator validates every declared input before
  computing anything, so an inherited one becomes a spurious failure.
- **Dead terminals are promoted, not sliced.** A `Stage_program` may legitimately
  contain a stage nothing consumes: `Eval_symbolic.run` emits one per node output
  while a `Discard` node emits none. `Stage_program.ground` materializes every
  stage, so dropping them would change behaviour under the guise of adapting it.
- **Pass-through graph outputs are rejected, not filtered.** A graph output that
  is a boundary input has no value to name; silently returning a kernel that
  computes fewer outputs than its source program is the one failure no
  downstream comparison would catch.

## Placement, and where the retained round is observable

Fusion never rewrites `Kernel.t`. A `Fusion_plan.t` records placement beside an
unchanged kernel and **carries the kernel it was built for**: `Tensor_id.t` is a
small integer local to a graph, so a plan built for kernel A is otherwise
silently applicable to kernel B — with overlapping ids the evaluator would skip
stores or virtualize unrelated dependencies, and without them it would return an
incomplete result map.

Placement is **two facts**, not one enum: which dependency *edges* are virtual,
and which *values* need stores. An externally live producer is both. A single
`Materialized | Virtual` per value cannot say that.

`stores` is derived, never accumulated: a value is stored unless it is the
producer of a virtual use. Placement closure — every load surviving elaboration
reads a buffer — follows, but from the **unique-use rule**, not from the
one-edge representation. Inlining `P` into `C` leaves `P`'s own loads of some
`Q`; were `Q` virtualized on another edge it would have two ordinary uses
(`Q→P` and `Q→D`) and be rejected as `Multiple_uses`.

### The round is only observable where nothing is stored

This is the subtlety the whole acceptance case turns on. `Tensor.materialize`
writes into a **float32** bigarray, so a stored value is rounded at the store
whether or not the kernel says so. Removing `Result_conversion.apply` therefore
changes nothing for a materialized value — `run` still matches
`Stage_program.ground`.

It becomes load-bearing exactly when a value is **not** stored, which is the
virtual case. With Conv2D virtual there is no store to round it, and the
explicit `Round_f32` is the only thing between the fused result and `2^24+2`.

Two consequences for testing, both learned by watching a check fail to fail:

- fixture data of small integers cannot test the rule at all, since every result
  is f32-exact. A discriminating value — 2^24+1 is the smallest positive integer
  binary32 cannot hold — is required;
- the elaborator's conversion and the evaluator's are *separate* sites. A test
  exercising one says nothing about the other, and each needs the
  non-representable value to be observable.

### Elaboration is site-local; the planner adds placement policy

`Kernel_elab` admits one edge with one occurrence of that producer in that
consumer and a shape-compatible pointwise coordinate — `Output` axis with equal
extents, or `zero` where the producer extent is 1. The extent equality is not
decoration: `create` does not prove symbolic load upper bounds, so a producer of
extent 1 under a consumer of extent 2 satisfies single-site syntax, and while
both execution paths bounds-check such a load, substituting the producer *body*
carries no such check and a constant producer would quietly succeed.

The class is decided **before** rewriting. `load_uses` is a set of pairs and
loses site multiplicity, so a legitimate pair occurring many times would take a
freshened producer copy per occurrence; checking the finished tree cannot
prevent building it.

The planner's rules — unique ordinary use, no intrinsic use, pointwise consumer
— are about *placement*, not about bounded rewriting, and are deliberately not
the elaborator's. An edge the planner refuses may still elaborate correctly.

Candidate enumeration reads `uses`, not `load_uses`: an edge reaching its
producer only through an intrinsic descriptor must be *reported* as
unfusable, and enumerating loads alone would leave that rejection unreachable
and produce no decision for the producer at all.

## Implementation sequence

### Phase 1: make the current AST a kernel — DONE

- [x] `Kernel.Input`, `Kernel.Value`, `Kernel.Output` and `Kernel` over selected
      `Stage_program` stages.
- [x] Sources classified as boundary or logical-value by membership, with an
      explicit result conversion on every kernel value.
- [x] Composition through `Expr.Rewrite` only. It gained
      `Rewrite.substitute_loads` and the `Fold.loads` / `intrinsic_sources`
      queries, so `lib/native` still holds no second scope-aware traversal.
- [x] Virtual loads elaborated with explicit `round_f32`; the stored
      representation stays a value DAG.
- [x] Every completed and elaborated body validated through `Expr.Check.value`
      under configured limits.
- [x] A Kernel interpreter plus a placement plan separate from the kernel.
- [x] Pointwise-consumer fusion only.

Exit criterion **met**: `conv_add` executes with the conv buffer eliminated,
bit-for-bit identical to the two materialized stages, and each of the two
mutations that would drop the intermediate float32 round turns a test red.

Two contracts were added during implementation that the phase plan did not
anticipate, both because a check turned out to be unfalsifiable as first
written: recursion through the value DAG is bounded at runtime rather than by a
static level count (see above), and locally materialized signatures must be
f32/unquantized because `Tensor.materialize` produces nothing else.

### Phase 2: naive Loop IR and JavaScript — DONE

Phase 2 is implemented in `lib/loop_ir`: the IR types and deterministic printer,
`Loop_lower`, the interpreter (counters mirroring `Region_execution.counters`),
the differential harness against `Kernel_eval.run_plan` (bitwise on values, kind
and payload on failures; a refusal is a verdict of its own), and the emitter with
its node gate (`make loop.js.runtest`). The emitter now goes through a JavaScript
AST and an in-process executor runs its output under jsoo; see the Loop IR
JavaScript backend design doc. `Loop_lower.lower` refuses only what a
kernel cannot express to it (an int64 load of a non-int64 source, an unmaterialized
value, a Region program over its admission budget), naming the construct.

Phase 2 lands in four slices. Each one widens what lowering accepts and has its
own exit criterion. A kernel that uses anything outside the current slice is
refused with a typed "unsupported for code generation" error, never partially
lowered, and `Kernel_eval` still executes it. Every slice is checked three
ways: the Loop interpreter against `Kernel_eval.run`/`run_plan`, generated
JavaScript under node against the Loop interpreter, and the goldens under
`make jsoo.inline-runtest`.

**2a. Float32 Pixel stages — DONE.** Lowered by `Loop_lower`, run by
`Loop_interp`, emitted by `Loop_js`; the op sweep over every native op's walk
finds no disagreement, and `conv_add` fuses with the conv buffer absent.
Decisions recorded where they were made:

- The index domain is `[-2^31, 2^31)` in the Loop IR itself, on every backend.
  The interpreter evaluates indices exactly in saturating `int64`; a checked
  `Add`/`Scale` that leaves the domain is reported only where the program guards
  it (`Index_overflows`), with `Expr.Eval.index`'s own row (`op`, `lhs`, `rhs`).
  Natively `Expr.Eval` checks a wider host `int`, so an index between `2^31` and
  `2^62` is a Loop failure and a reference success; under js_of_ocaml the two
  domains coincide and agree exactly. An unguarded out-of-domain index that
  reaches a use is a defect (`Invalid_argument`), never a wrap.
- The guards are discharged by `Loop_range`, an interval analysis over the
  concrete loop extents in saturating `int64`. A kernel of ordinary geometry
  emits no `Fail_if` at all; a load past its extent emits one, covering only the
  axes the proof leaves open.
- A `Filled` input has no buffer: its load folds to `round_f32 v`, and a
  coordinate is still bounds-checked against the shape a materialized fill has.
- Emitted JavaScript declares every temporary at function scope (an accumulator
  is assigned across iterations), calls named runtime helpers only when the body
  does, and never uses a bitwise operator on an index.
- Recorded transcendental tolerances (D4), measured under node 20 / V8 over 400
  sampled inputs plus signed zeros, NaN and infinities: `exp`, `log`, `sin`,
  `cos` at most 1 ulp of binary64; `sqrt`, `trunc`, `float_max`, `pool_better`
  exact; `erf` at most 1 epsilon (an ulp of 1.0) in absolute terms, not in ulps,
  since `1 - poly * exp(..)` cancels near zero and turns the inner `exp`'s error
  into thousands of ulps of a tiny result. The gate asserts these bounds and
  prints only within/exceeds, because a platform's libm is not a golden.
- Evaluation order inside one expression is left to right and axis order. The
  reference's order for a call's arguments is the compiler's (right to left under
  `ocamlopt`), so two simultaneous failures inside one expression may be reported
  in a different order; only a test that builds two at once can see it.

- `Solo` Pixel values over F32 caller and captured inputs, `Filled` constants,
  and `Round_f32` results.
- `Binary`, `Unary`, `Const`, `Select`, `Value_of_index`, `Load`, and the
  `Sum`/`Max`/`Argmax_*` reductions.
- The max-pool intrinsic.
- Virtual edges through `Kernel_elab`.
- The runtime helpers `float_max`, `pool_better` and `erf`.

Exit: every Pixel-form operation in the native suite, and `conv_add` with the
conv buffer eliminated, are bit-identical across all three executors, except
for the recorded transcendental tolerances. Each of the two dropped-round
mutations from Phase 1 turns a generated-code test red.

**2b. Region locals — DONE.** `Loop_lower_region` lowers a stored `Solo` Region
value in `Region_execution.materialize`'s order over the executor's own
`Region_slots` layout; RMSNorm, LayerNorm, Softmax and SDPA are bit-identical to
the reference in the op sweep, and a counter test shows a local evaluated once
per key. A local read dispatches on its declared shape, never on its slot count
(extent-1 vectors are pinned), and the slot array is `Float64` and unrounded.
Two claims are recorded: counters are compared only for a run that completes,
since after a failure they depend on evaluation order inside one expression
(`ocamlopt` evaluates a call's arguments right to left, the Loop IR left to
right); and a vector read past its extent reports the reference's unbound local.

**2b (scope as designed).**
- `Solo` Region programs with scalar and vector locals: the key loop, locals
  once per key, `Region_slots` layout, and `Local`/`Local_at` reads with bounds
  checks.
- RMSNorm, LayerNorm, Softmax and SDPA.

Exit: those four are bit-identical to `Region_execution.materialize`, and a
counter test shows locals evaluated once per key, not once per output.

**2c. Scans and groups — DONE.** Trace locals, `Local_scan_at` with its row-then-
lane bounds checks, inline `Scan_at` on two rolling rows, the scan meter
(`Reset_meter`, `Charge_scan_update`, `Reserve/Release_scan_state`) and
`Region_group` runs lower through one canonical-key nest, `Loop_lower_region`
serving a solo value as a group of one. Recorded:

- The update charge precedes the update body, and a meter is fresh per Region
  key and per cell of a Pixel value that scans; a mutation that charges after the
  store changes the loads counted at the boundary, and one that never resets
  fails the second key.
- A budget below a scan's cost cannot be built into a kernel (`Kernel.create`
  runs the admission preflight for Region and Pixel scans alike), so the meter's
  runtime failures are reached only by evaluating a body directly, against
  `Expr.Eval` with a meter of the same limits. Lowering itself refuses a Region
  program the reference's `Region_execution.lower_region`/`lower_group` rejects
  at admission.
- Bool storage and loads are supported, since the grouped `1e-50` case needs a
  `Nonzero_bool` member: each member carries its own conversion and store.
- LSTM agrees with the reference over 41 walked configurations, with the same
  once-per-key keys, locals, emitters, scans and scan updates.

**2c (scope as designed).**
- Trace locals, `Local_scan_at`, inline `Scan_at` with its rolling buffer, and
  the explicit scan meter with its failure.
- `Region_group` runs with one store per member and an explicit conversion per
  emitter.
- LSTM.

Exit: LSTM's three outputs are bit-identical to `materialize_group` from one
shared recurrence per key, and a scan over its update limit fails with the same
error kind as the interpreter.

**2d. int64, Bool and format loads — DONE.** `Value_i64` nests, exact modular
arithmetic, checked division and float-to-int64, int64 reductions with their own
seeds, `Index.Data` gathers, Bool results, stores, loads and fills, and every
load format decode. Recorded:

- An int64 value runs after everything it reads and before the first float value
  that reads it (the two lists are one dependency graph), the remainder after the
  floats. `Kernel_eval` instead produces one on demand at the first load of it, so
  a float value that would fail earlier fails first there and after it here; the
  failure row is the same.
- A gather's range check runs on the raw int64 before it is narrowed, then a
  negative value gains the extent. Narrowing first would let a value near
  `Int64.min_int`, or `2^32` under a 32-bit `int`, wrap into range.
- JavaScript holds the int64 carrier in `BigInt`, wraps `+ - *` with
  `BigInt.asIntN(64, ..)` at the operation (storing to a `BigInt64Array` would
  wrap only at the end, so a wrapped sum feeding a division is what pins it), and
  checks division and float-to-int64 explicitly. `Loop_js.emit` is total: every
  format has a decode, so nothing is refused at emission.
- A quantized cell decodes as `scale * (q - zero_point)`. That order is invisible
  through an f32 output, so the gate compares decoded doubles for equality against
  the OCaml codec in a Bool output. `f16` and `bf16` decode is compared over all
  65536 patterns, bitwise as binary32 patterns.
- The harness compares a NaN as a NaN whatever its payload or sign: a JavaScript
  engine does not portably preserve either, and the same expect blocks must hold
  under node.

**2d (scope as designed).**
- The `values_i64` track in `BigInt`, with its int64 division and
  float-to-int64 failures.
- `Index.Data` gathers with their int64 range check.
- `Nonzero_bool` results and Bool storage.
- F16/BF16 decode, and I8/I16 quantized decode with per-channel parameters.
- I32/F64 loads.

Exit: each format and each int64 operation is bit-identical to the interpreter,
including values past `2^53`, `min_int / -1`, a gather index at `-extent` and
at `extent`, the subnormal Bool case, and all 65536 half/bfloat16 patterns.

Quantization comes last because it decodes only: nothing the Kernel stores is
quantized. int64 comes last because it is the one track that needs a second
numeric representation in the generated code.

**Whole-model verification, downstream of Phase 2 — DONE (2026-09-22).** A
real downloaded model's Region-authored nodes run through Loop_js_exec-
compiled JavaScript end to end, checked against the release's own
predictions — the first time any Phase 2 slice ran at real-model shapes
(`fastvit_sa12`'s SDPA, `[H=16 W=49 C=32]`) rather than the op sweep's
random-walk extents; no shape-dependent gap found. Design and outcome
recorded in the Loop IR JavaScript backend design doc's own "Whole-model
verification" section, not duplicated here.

**Every node through its own generated-JS kernel, downstream of the above
— DONE (2026-09-22).** Extends the same JS backend to every computing op
kind, not only the Region-authored arm: parity with the interpreter,
bitwise, with `pending`/`fallback` at zero. Design and outcome recorded in
the Loop IR JavaScript backend design doc's own section of the same name,
not duplicated here.

### Phase 3: analyses and fusion planning

- Implement dependency footprints.
- Add cost and backend-capability checks. Fan-out and external liveness are
  already in the Phase 1 planner — fan-out as `Multiple_uses`, liveness as the
  `also_stored` half of a placement — but only as conservative rejections, not
  as a cost model that could accept a profitable duplicate.
- Add common-subexpression elimination and loop-invariant motion. This item
  lives on the Loop IR, not here — see the Loop IR optimization design doc
  (load CSE within one statement, and loop-invariant motion of closed
  statements, are implemented there).

`Fusion_plan` is already separate from `Graph_ir`, and falling back to full
materialization is `Fusion_plan.default`.

Exit criterion: the planner accepts the intended Conv2D epilogues and rejects or
materializes reduction-coupled, data-dependent, and excessive-recomputation
cases with an explanatory report.

### Phase 4: symbolic-coordinate comparison

- Normalize binders and index expressions.
- Emit well-formedness and integer/index equivalence obligations through a
  solver interface.
- Compare arbitrary-coordinate load leaves and ordered scalar/reduction trees.
- Record replayable queries, solver metadata, and the distinction between an
  index witness and a complete semantic counterexample.
- Integrate results into transformation verification reports without weakening
  current policy.

Exit criterion: supported rules are proved once per output expression rather
than by output-coordinate enumeration, and seeded mutations return a concrete
counterexample or `Unproved`.

### Phase 5: C and optimized schedules

- Add a C printer over the same Loop IR.
- Add tiling and other schedules only with footprint legality checks.
- Benchmark recomputation, code size, and memory traffic before widening fusion.

## Important failure modes

- **Missing internal round:** changes exact Conv2D + Add results even when every
  shape and index is correct.
- **Rounding every primitive:** also changes current semantics; JavaScript
  `Math.fround` and C `float` must not be inserted indiscriminately.
- **Tree substitution:** can exponentially duplicate reductions and code.
- **Captured reduction variable:** silently loads the wrong element after fusion.
- **Treating reductions as sets:** floating-point order and max tie behavior are
  observable.
- **Confusing proof and probing:** random agreement is evidence, not proof.
- **Circular validation:** the same Symbolic lowering cannot independently
  validate itself.
- **Fusing through fan-out without liveness:** loses an externally needed
  intermediate or duplicates expensive work.
- **Backend helper drift:** format decode and max/NaN behavior must have one
  specification shared by interpreters and emitters.
- **Relying on a store to convert:** a grouped emitter or virtual value that
  leans on the buffer's encode loses its conversion as soon as the schedule
  stops storing it, and `Nonzero_bool` differs from f32-then-nonzero even
  where a store remains.
- **Sinking Region locals into the emitter loop:** it is still correct, but it
  silently turns once-per-key work into once-per-output work.
- **Truncating index arithmetic in generated code:** a bitwise operator on a
  JavaScript index, or an unchecked `int` aggregate in the lowering pass itself,
  reproduces the 32-bit wrap defects the integer rule records.
- **Overusing SMT:** solver-normalizing all floating-point arithmetic makes the
  trusted surface and diagnostics worse; solve index obligations first.

## Resolved choices and open questions

Resolved:

- Evolve the current symbolic language instead of duplicating `Compute`.
- Use semantic Kernel IR plus scheduled Loop IR.
- Model fusion as a plan over existing stages by default.
- Preserve removed materialization as explicit `round_f32`.
- Keep the stored Kernel representation as an SSA-like value DAG; elaborate
  virtual loads lazily instead of storing an inlined expression tree.
- Use the implemented `Expr.Index`, `Expr.Bool`, and `Expr.Value` namespaces,
  retaining typed position/delta indices and abstract reduction binders.
- Treat reducer identity as expression-local; compose bodies only through one
  threaded builder namespace and `Expr.Rewrite.freshen`.
- Treat a stage conversion, working value, and payload format as three distinct
  concepts.
- Start with a typed OCaml builder, not a textual parser.
- Compare arbitrary output coordinates with structural scalar equality and
  solver-backed integer indices.
- Use compositional ordered-reduction proof rules instead of SMT unrolling.
- Keep `Map_verify` and concrete differential execution as independent layers.

- Paired max-with-index state is `Reduction.Argmax_value`/`Argmax_index` and the
  max-pool intrinsic. Both fold under `Max_op.pool_better`.
- No semantic `Let` in `Expr`. Sharing within one computation is a Region local;
  sharing across outputs is a `Region_group`.
- Lower a Region program in `Region_execution`'s order (locals once per key,
  then emitters), into the executor's own slot layout, with conversions and
  failures explicit in the IR.
- The generated JavaScript uses `Number` for working values and proven-bounded
  indices, and `BigInt` for the int64 carrier. It only decodes reduced-precision
  and quantized formats, never encodes them.

Open questions:

- Whether the solver interface uses subprocess SMT-LIB initially or an OCaml
  binding; the proof obligation and reporting interface should not depend on
  that choice.
- The cross-runtime exactness policy for `exp`, `log`, `sin`, `cos`, NaN
  payloads and signed zero in generated JavaScript and C. `sqrt` is expected to be
  bit-exact, pending measurement.
- Whether `Stage_program.ground` should adopt Kernel's `Nonzero_bool` for a
  Bool-declared stage whose body is not already 0/1. Today it tests the
  f32-stored value (see "Lowering a Region group").
- Whether the int64 carrier's `BigInt` cost justifies a proven-`Number` fast
  path. Decide once the int64 track carries more than shape arithmetic.
