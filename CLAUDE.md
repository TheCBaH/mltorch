# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Working Principles

1. **Think before coding** — state assumptions explicitly, surface tradeoffs, halt if something is unclear.
2. **Simplicity first** — write minimal code solving only the stated problem; no speculative abstractions.
3. **Surgical changes** — modify only essential code; match existing style.
4. **Goal-driven** — turn vague requests into verifiable criteria before starting.
5. **Reduce Python dependencies** — prefer OCaml or existing shell tools for
   consumer tooling, tests and builds; the target is no Python requirement.
   Do not introduce a dependency on the Python `torch` library, including for
   optional tests, diagnostics or reference generation. PyTorch computations
   belong in producer repositories such as `devcontainer.transformers`; mltorch
   consumes their pinned, verified artifacts. Running producer Python from a
   consumer command still introduces a consumer dependency. Track remaining
   Python uses and their replacement in the integration plan. Upstream ATen
   `torchgen` is an accepted Python build requirement; do not plan to replace or
   relocate it. The existing C++ ATen bridge is distinct from Python torch.

## Conventions

- **Order closed variants, static lists, and exhaustive match arms alphabetically** — keeps
  a vocabulary searchable and lets a reader compare a type with its consumers by eye.
  Preserve non-alphabetical order only when it carries behavior (a numeric ABI, priority,
  an exported traversal sequence), and document why at the declaration or other single
  ordering source. "Alphabetical" means byte order of the lowercased name (`LC_ALL=C`),
  so `_` sorts before letters and a name's suffixed forms stay beside it: `Add`,
  `Add_scalar`, `Addcmul`. (`sort -f` folds to *upper*case and puts `_` after letters.)
  A variant type opts in to enforcement with `(* @alphabetical *)` alone on the line above
  its `type`; `make check.variant-order` (part of `make runtest`) fails on an adjacent
  pair out of order, and on a marker not followed by a variant type.

- **Record types get their own module, named `t`** (e.g. `Node.t`, `Graph.t`), matching
  `Tensor.t`/`Vec6.t`. This guarantees field-label uniqueness by construction
  (`Node.outputs` vs `Graph.outputs`). **Do not silence warning 30** (duplicate labels) —
  give the types distinct namespaces instead. For mutually recursive records use
  `module rec`; a variant that only references the others can stay outside the recursive
  group by parametrizing it (see `lib/native/graph_ir.ml`: `'g gop`).

- **Result/Option handling**: the error framework is `Err`, from `err_trace`
  (an opam package; its melange build is `err_trace-melange`).
  `lib/core` keeps `Core.Pretty` (Fmt glue) beside the scalar types `Core.Dim`,
  `Core.Geometry` and `Core.Tagged_int` — the dependency runs one way, `Err` must never
  depend on Fmt.
  Compose printing through `Fmt.result`/`Fmt.option`/`Core.Pretty` rather than hand-rolling
  `match Ok/Error`. Don't cross an `Err.t` into an exception boundary by hand
  (`Error e -> failwith (...)`) — use `Err.or_raise ~pp_error`, which raises `Err.Exn.E`
  carrying the whole wrapper. Because `Err` registers a `Printexc` printer, a boundary that
  emits **outward** (wire response, browser, third-party log) must match `Err.Exn.E` and
  print `Err.Exn.pp_kind` — the default rendering includes the detection stack. Bridge an
  option with `Err.of_option`, or `Err.map_none` when the payload is expensive, raising, or
  effectful (both are eager — why the hot per-node limit checks in
  `lib/model_explorer_export` stay explicit).
  `Error.t` is **abstract**: rebuilding it is a type error, proved by
  `test/native/error_opacity.t`. Use `Err.map_error` to widen a row — it preserves the
  original detection origin, and `graph_view.ml:352` was a live instance of the bug that
  follows from not doing so. Add `~pos:__POS__` at subsystem seams, not per row: it's the
  only provenance that exists on the JavaScript backends. A deliberate drop of the wrapper
  (into Cmdliner's `(_, string) result`, into Jsont) is fine, but give it a **named**
  helper — `to_cli`, `Pattern.of_err`, `Me_request.or_jsont` — built on `Err.export`, which
  marks `Err.Action.Export` and then unwraps, so the marking can't be forgotten. Inbound is
  `Err.import` (records `Import`, no `Detect` — a third party detected it, not you);
  `Err.payload` is the unmarked unwrap, for tests and rendering.
  **Escape a deeply recursive walk with `Err.Escape`**, never a private exception
  (`make check.exceptions` lists every exception in `lib/` with a category; a new one
  needs an entry, and the `escape-candidate` ceiling only goes down):
  `with_escape` establishes one frame, `throw`/`throw_error`/`or_throw` exit it, and the
  token is threaded so the reach is visible in the types. Carrying a bare row instead of
  `Error.t` is the defect it removes — `Native_interp` had it, reporting every malformed
  graph as detected at the catch. A token is invariant in its payload, so a callee at a
  narrower row gets `Err.Escape.map` of its caller's, not one of its own
  (`Expr.Eval.eval_index`).
  **`Err.Accum` accumulates every failure, so it must not run above a ceiling that hasn't
  yet passed** — `Me_session`/`Me_flow` check aggregates before the walks linear in them,
  and that ordering is the bound. `Err.Accum.fold_errors` then collapses the batch back
  into the module's own domain so the list never reaches a published signature
  (`Me_limits.Limits.check_against`).
  Two-list traversals go through `Err.List.map2`/`iter2 ~unequal_lengths` so the arity
  check can't drift from the pairing it guards — unless the mismatch is a module invariant,
  which stays `invalid_arg` (`Native_interp.add_env`).
  **Payloads carry data, not prose.** A closed value set is a variant, not a string
  (`Me_limits.Field`, `Native_interp.arg_kind`, `Me_flow.Transition.Kind_tag`); a
  multi-field payload is a named record with named fields, in its own module when labels
  would collide (`Me_limits.Over_limit`, `Shape_error`'s `channels_mismatch`). A
  single-tag, single-id payload — `` `Unknown_state of string `` — is already precise;
  leave it. A third-party message (Jsont's) may stay a string, but name the tag for its
  source (`` `Jsont ``, `` `Model_json_decode ``) so it doesn't read as a case the module
  declined to classify.
  Configuration and monitors belong to the **host**, never to `lib/`: `lib/err_host` reads
  `MLTORCH_ERROR_*` once from an executable's entry point. A test that changes the policy
  uses `Err.Config.with_config`, which restores it even when the body raises. `Config.fast`
  is **not** the production preset its name suggests — it empties the action set and drops
  the whole event trail; `Config.deterministic` is the one that keeps boundaries without
  stacks. See `.ai/` for the error-handling design and printer-convention docs.

- **Never assume a 63-bit `int` in the JS-reachable libraries** — `lib/native`,
  `lib/walk_core`, `lib/core`, `lib/pt2_safetensors` (checkpoint shapes compare as
  `int64`; sizes pin as `int64`), `lib/native4d`, `lib/expr`, `lib/interval_alloc` (sizes and
  offsets are `int64` throughout), `lib/pt2`, `lib/native_graph`,
  `lib/native_interp` (js_of_ocaml reaches these last three since the probe began reading
  real `.pt2` models), `lib/loop_ir` (its lowering and interpreter run under node in the
  inline suite, so its index arithmetic is `int64` until bounded, and its emitted
  JavaScript uses no bitwise operator on an index), `lib/js_ast` (its printer never
  formats an OCaml `int` into the output: literals go through
  `float_of_int`/`Int64.to_string`, and Melange mirrors it). The machine libraries behind `Mir_model.lower_one` (`lib/machine_ir`, `machine_lower`,
  `machine_alloc`, `machine_check`, `machine_interp`, `machine_model`,
  `machine_target_{aarch64,riscv32,x86_64}`) are proved reachable by `test/lowering_view`,
  `test/machine_lower`, `test/machine_alloc`, `test/machine_aarch64` and `test/machine_riscv32`
  under node; the rest of `test/machine_ir`, `machine_model`, `machine_source` and
  `machine_x86_64` compare against host libm, direct C or a native-width reference, so stay
  native-only. js_of_ocaml's `int` is **32 bits** (`Sys.int_size = 32`), so a value
  that can reach 2^31 must be `int32`/`int64` **or be bounds-checked at every operation**,
  and a literal like `0xFFFFFFFF` silently truncates to `-1` there — turning a mask into a
  no-op. **Narrow to `int` only after bounding the value**, and bound *aggregates*
  separately: a product or sum of individually-in-range factors can still overflow.
  Seven defects have turned on this — `Pcg.next`'s `[0, 2^32)` contract and
  `Half.f32_bits`'s mask (both live), `Pt2_pickle.int_of`, `Pt2_tensor.numel` /
  `contiguous_strides`, and `Native_interp`'s `storage_index` (all latent, now bounded),
  `Opickle.Src.uint4`'s `land 0xFFFF_FFFF` (live; fixed upstream in the vendored
  submodule), and `Reshape.output_shape`/`Aten_shape.resolve_view_size` comparing
  unchecked `Vec6.numel` results (live at the graph-construction boundary: two *different*
  source/target products can wrap to the same 32-bit `int`, so the equality meant to
  reject a numel-changing reshape target passes instead — fixed by `Vec6.numel_bounded`,
  which divides each per-axis factor into the ceiling before multiplying, the same shape
  as `Kernel.Bounds.signature`'s existing fold). **A check on a wrapped result is not a
  bound** — three of those validated only the folded value, which a mid-fold wrap sails
  straight past.
  **Two commands catch a regression, and they catch different things.**
  `make jsoo.runtest` diffs the backends, so it sees only divergence;
  `make jsoo.inline-runtest` runs the expect suites under node against their committed
  goldens, so it sees a wrong answer that both backends agree on. See `.ai/` for the
  JS-backends design doc.

- **A bare `int` must be dimensionless or external — ask "what does this `int` name, and
  what could it be confused with?"** An extent, position, offset, rank, ATen dim, id,
  ordinal, next-free counter or algorithm-local number gets a type no other domain's `int`
  can be passed for: a phantom-role family (`Dim`) where the domains share arithmetic,
  `Core.Tagged_int.Make ()` where they are only compared, keyed and printed. Budgets,
  tallies, bit patterns, storage cells, compare/hash results, wire values, `Expr`
  literals and values an error reports as written (they failed the check that would have
  typed them) stay `int`. Don't unwrap to do arithmetic and re-wrap — add the operation to
  the domain's module. `make check.int-signatures` (part of `make runtest`) fails on an
  `int` in an in-scope `.mli` that isn't allowlisted with a category, and on stale
  entries; the `todo-domain` ceiling only goes down. See `.ai/` for the design.

## Exploration & Planning — start in `.ai/`

`.ai/` is the canonical design record for this repo. **Before exploring unfamiliar code
or planning any non-trivial change, list `.ai/` and read the docs relevant to the area
you're touching** — they capture the intended design, rationale, and tradeoffs that the
source alone doesn't show, and are the place to check for an existing plan before
writing a new one. The set of docs grows and changes over time, so discover them at the
start of a task rather than relying on a fixed list; filenames are descriptive
(`*_design.md` for designs, area prefixes like `aten_*`, `native_*`, `schema_*`) — grep
`.ai/` by topic when you're unsure which file applies.

**Only the design record is tracked.** Plans, trackers and censuses are working files —
stage checklists, per-site inventories, progress markers — and live in the gitignored
`ai/` directory (no dot), never in `.ai/`, where nothing is ignored and `git add -A`
would pick them up. Write them freely, never `git add -f` them, and expect them to be
missing in a fresh clone:
that's why some tracked docs cite plans that aren't in the repo. When a plan or census
yields a rule that outlives it, fold that rule into a tracked doc (or this file) in the
same change — the plan is scaffolding, the design record is the deliverable.

When a design changes materially, update the corresponding `.ai/` doc — or add a new
one — in the same change so this record stays the source of truth.

**Don't name a `.ai/` file outside `.ai/`.** Documentation elsewhere in the repo (this
file included) and commit messages must not reference a specific `.ai/` filename — point
to the `.ai/` directory or the topic instead. The sole exception is a file inside `.ai/`
referencing another `.ai/` file. This keeps outside references from rotting when a doc is
renamed or split, since only `.ai/` itself is the tracked design record.

## Handling review feedback

Reviews arrive as a list of findings. Two rules do most of the work.

**Check every finding against the source before acting on it.** A finding can be right,
stale, or *understated*, and each needs a different response. Confirm with `file:line`,
and say plainly when one does not hold — accepting a wrong finding is as costly as
ignoring a right one.

**If a finding says a check is vacuous, prove the check can fail.** Revert the fix, watch
the test go red, restore it. A test that has never failed is not evidence, and this is
the one class of defect a passing suite cannot surface.

**Verify the edit landed — a green build is not proof that it did.** Prefer the `Edit`
tool, which fails when its pattern does not match. A scripted `str.replace` silently does
nothing on a miss, and a formatter reflowing the target between writing the patch and
running it is enough to cause one.

Commit fixes as `fixup!` commits naming the commit that introduced the defect — one per
defect, not one per review — so `git rebase --autosquash` lands each where it belongs and
the history records what was wrong where. Group by defect rather than by file: a fix
spanning three files is one commit, and three unrelated fixes inside one file are three.

**Never amend a commit that already exists.** A second `fixup!` onto the same target is
the right move even when the first `fixup!` was itself wrong; both squash together.

Carry the `.ai/` delta in the same commit as the fix it documents, exactly as for any
other change.

## Commits

**Keep the message short.** A subject line naming the change, and a body only where the
diff can't show the *why* — a few sentences, not a narrative of how the work went. Drop
restatements of the diff, status reports, and stage or progress counts.

**Never point at an untracked file from a commit message or a code comment.** Plans,
censuses and other local working files don't exist in a fresh clone, so a reader can't
follow the reference and a tool can't check it. Cite a tracked document, a directory, or
the topic instead. `.ai/` filenames stay out of both for the separate reason given
above — only `.ai/` itself is stable enough to name.

**Don't number work as a "Gate" or a "Stage."** A gate or stage number is internal
milestone tracking that means nothing once the branch lands — name what changed instead,
in the commit message and in code comments alike.

## Commands

```sh
make build      # build
make runtest    # run all tests
make format     # format — mandatory before every commit
make precommit  # build + format + runtest + check.doc-refs + check.exceptions + check.file-size + check.libraries + check.loop-freeze + whitespace check

# Lowering inspector: what a backend family makes of one node of a model.json / .pt2
opam exec -- dune exec -- bin/native_graph.exe lower --model M --node n0 --list
opam exec -- dune exec -- bin/native_graph.exe lower --model M --node n0 --artifact js:ssa --compare js

# Single cram test or promote (no make target)
dune runtest test/model_cram.t
dune promote test/model_cram.t
```

**Run `make precommit` before every commit.** It chains `build`, `format`, `runtest`,
`check.doc-refs`, `check.exceptions`, `check.file-size`, `check.libraries`, `check.loop-freeze` and the whitespace/conflict-marker check (`git diff --check HEAD`) —
the same gates CI runs, minus the JS backends and the pt2/inference suites, which need
extra toolchain or downloaded model data (see `make js.runtest` / `make pt2.runtest`).
Formatting is enforced; unformatted diffs are noise.

### Experimenting in the toplevel

For a quick look at what a library computes, use the toplevel rather than a scratch
executable. `dune top <dir>` builds the libraries defined in `<dir>` and their dependencies,
then prints the `#directory`/`#load` directives for the stock `ocaml` toplevel. Prefer it
to `dune utop`, which links a custom utop binary and needs utop installed:

```sh
ocaml
# #use_output "dune top test/loop_ir";;
# Loop_ir_test.Loop_js_walk.print "conv2d";;   (* modules are wrapped in the library name *)
```

The same two lines, piped in with `ocaml -noprompt < script.ml`, work non-interactively.
Choose the directory whose library already depends on what you need — a test library often
pulls in the walks and fixtures a `lib/` one lacks.

### JavaScript backends (gated on node + the JS toolchain)

```sh
make js.build                # build everything: jsoo + melange
make jsoo.runtest            # build the probe natively + via js_of_ocaml, run both, diff
make loop.js.runtest         # Loop IR: emitted JavaScript under node vs the Loop interpreter
make jsoo.inline-runtest     # the expect suites under node (@runtest-js), incl. the Loop IR JS run in-process
make melange.runtest         # same for the pure half (walk_core + core)
make js.runtest              # the four above
make melange.build.scaffold  # shim + fmt + jsont_base only — the diagnostic floor

# Gated on downloaded weights, so outside js.runtest — CI runs it in the jsoo job,
# which fetches this one model under its own cache key (never ci.yml's).
make jsoo.pt2.download       # = pt2.download for the tier-2/3 model
make jsoo.safetensors.runtest # the same model's weights from its pinned Hub checkpoint, downloaded by hf-hub's JS driver: node vs native, and equal to the .pt2 run
make safetensors.browser.runtest # the same download and run in Chromium (playwright, live Hub via hf-hub's proxy), output equal to the native golden
make jsoo.pt2.runtest        # open a real .pt2, lower it, run inference, diff
make loop_js.node.pt2.runtest # every node of mobilenetv2_050 through generated JS, shadowed, --strict
```

`make loop_js.node.pt2.runtest` is **tier 2** — every node of `mobilenetv2_050`
(`JS_PT2_MODEL`, the same cached archive `jsoo.pt2.runtest` already downloads) through
`Loop_js_exec`-compiled JavaScript (`--nodes`), bitwise-shadowed against the reference
per node (`--shadow`), with `--strict` so a ranking mismatch or a coverage/shadow failure
exits 1. ~100s under node, the same order as `jsoo.pt2.runtest`'s own step in the same
CI job (D6). Reuses `js/jsoo/loop_js_pt2`'s `--nodes`/`--shadow` flags — see that
executable's own doc comment for what they install.

`make jsoo.pt2.run` is **tier 3 and manual** — every sample of one model through
`Native_interp` under node, checked against the release zip's `results.json`, with
`--strict` so a ranking mismatch exits 1. It answers "is the answer right", which the
tier-2 diff can't: that one only compares the two backends to each other and would pass
if both were wrong. ~7.5 min (ten inferences at ~45s), so it is in no CI job and no
`runtest` alias. It shares its flow with the native runner through `lib/infer_report`,
which must never gain `interp`/`aten`/`ctypes`/`unix` — the clock is passed in as `~now`
for exactly that reason.

`make loop_js.pt2.run` is the same tier as `jsoo.pt2.run` — **manual, no CI job** —
but answers a different question: not "does the reference path agree with itself
across backends" but "is generated JavaScript, not just the interpreter, actually
right against a real model's own release outputs." Runs `fastvit_sa12` (the only
`PT2_MODELS_CRAM` model with a Region-authored op — RmsNorm/LayerNorm/Softmax/Sdpa/
Lstm — a pure-CNN model exercises none of this) through `Loop_js_exec`-compiled
JavaScript with a fallback to the reference materializer on any refusal, asserting
the fallback was never taken. One sample only, not the ten `results.json` holds:
one sample alone measures ~103s through the native evaluator, so ten under node
would be well over an hour.

Neither is part of `make runtest` (both need node); in CI, `jsoo`, `jsoo-models` and
`melange` are separate suites of the one `ci.yml` matrix job, which runs every suite on
both x86_64 and arm64. Melange is behind `--profile melange`, so plain `dune build` never
compiles it. Needs a devcontainer rebuild for `js_of_ocaml`/`melange`/`node`.

**The two backends have different scopes, deliberately.** jsoo reaches the whole PT2
path — so it needs `modules/pytorch` for `schema.yaml`, and its CI job checks submodules
out. Melange stops at `walk_core` + `core` + `js_ast` (no Bigarray in any release), reaches no
submodule, and its job asserts that. See `.ai/` for the JS-backends design doc.

### Working in a git worktree

If you work in a `.claude/worktrees/<name>` checkout, **read the `.ai/` worktree-setup
doc first** — `make` from the repo root won't see worktree edits, dune needs `--root .`
there, and submodules/base-ref have gotchas. Quick form:

```sh
git submodule update --init --recursive vendored/opickle   # once per worktree
opam exec -- dune build   --root . lib/native
opam exec -- dune runtest --root . test/native
```

### C backend (needs a host C compiler, gcc)

```sh
dune build @test/loop_c/runtest   # kernel + host-process suites (part of make runtest)
make c.runtest.all                # the same at -O0 and under ASan+UBSan
make c.pt2.runtest                # every CI model through generated C, bitwise vs the reference
make c.pt2.run                    # fastvit_sa12 the same way (manual); c.pt2.san, c.pt2.bench
```

A missing compiler fails these; it never skips. See `.ai/` for the C backend
design record.

The same models through the structured SSA backend (an opt-in path; the Loop
emitter stays the default) have their own gates, in CI beside the Loop ones:

```sh
make c.pt2.ssa.runtest        # every CI model, SSA kernels (SSA_PIPELINES: exact planned), bitwise vs the reference
make c.pt2.ssa.perf           # the planned pipeline under the default policy, within the frozen tolerance
make wasm.pt2.ssa.runtest     # the same two through Wasm under node (wasm.pt2.ssa.perf)
make loop_js.bundle.pt2.ssa.runtest # one model's whole bundle through SSA-made JavaScript, bitwise vs Eval_direct
```

The Native4D dialect compiles through the same backends (`mobilenetv2_050`, the model
known to convert; hermetic breadth is in `test/loop_native4d_{c,wasm,js}`):

```sh
make c.pt2.native4d.runtest         # canonical passes + four-axis lowering, host binary, bitwise vs Eval_direct4 (+ .ssa.runtest)
make wasm.pt2.native4d.runtest      # the same through direct Wasm under node (+ .ssa.runtest)
make loop_js.bundle.pt2.native4d.runtest      # the same through generated JavaScript (+ .ssa.runtest, over ssa_js_pt2)
```

`--dialect=native|native4d` selects the graph in `loop_c_pt2`, `loop_wasm_pt2`,
`loop_js_pt2` (`--bundle` only) and `ssa_js_pt2`; a model outside the dialect is a
refusal, never a Native run. `test/loop_native4d_wasm` runs only under `make wasm.runtest`
(`MLTORCH_WASM`), and `test/loop_native4d_js` under `make jsoo.inline-runtest`.

### Binary32 SIMD kernels (C and Wasm)

```sh
make fp32.bench      # binary64 vs binary32 dense kernels (native C), results verified, --selftest
make fp32.bench.wasm # the same through direct Wasm under node (CI runs both and keeps the samples)
make c.pt2.perf      # default (performance) policy on every CI model, within the frozen tolerance
make wasm.pt2.perf   # the same under node
```

`loop_c_pt2` and `loop_wasm_pt2` default to the performance policy
(`simd_fp32_relaxed`); `--reference` selects the binary64 scalar reference that
every strict bitwise gate (`--shadow`, `c.pt2.runtest`, `wasm.pt2.runtest`) runs,
`--numerics=NAME` picks any policy, `--row-block=N` sets the rows per blocked
iteration, `--ssa=representation|exact|planned` makes the kernels through the
structured SSA backend instead of the Loop emitter (an opt-in comparison path),
and `--shadow-numeric` checks a binary32 run
against the reference within `--atol`/`--rtol` (1e-4 each). A new strict gate must
pass `--reference`. See `.ai/` for the numerical contract, the oracle and the
measured decisions.

### .pt2 / interpreter (gated on real model data)

```sh
make pt2.download-cram   # fetch the models in PT2_MODELS_CRAM (see the Makefile)
make pt2.runtest         # run pt2_load_cram.t + interp_*_cram.t against them
make safetensors.run     # one model from its committed graph JSON + pinned Hub checkpoint, no .pt2 (--strict)
make inference           # timed smoke run over every model in PT2_MODELS_ALL
```

These need real release weights (`data/pt2/`, gitignored) and are not part of
`make runtest`; CI runs them as separate steps after the main build.

## Architecture

```
modules/pytorch/torch/_export/serde/schema.yaml   ← git submodule (excluded from dune scan)
        │  (shell copy rule in data/dune)
        ▼
bin/schema_gen.ml                                  ← reads YAML, emits OCaml source
        ▼
lib/generated/pytorch_types.ml                     ← build-tree artifact (compiled library)
test/schema_pytorch.ml                             ← build-tree artifact (used via #use in cram)
        ▼
test/*_cram.t                                      ← cram tests decode real model.json files
```

### Libraries

`make libraries` lists every `lib/*/dune` library — dune name, directory, a
one-line role from the dune file's opening comment, and its dependencies (tab
separated; `make libraries LIBS="core expr"` filters). `make check.libraries`
(part of `make precommit` and CI) reads the dune files alone and fails on a
library whose dune file does not open with a role comment, and on a repeated
library name; it consults no design document, so a new library needs no doc
to land. Executables are in `bin/`
and `js/`; `bin/schema_gen.ml` is the schema CLI.

Layering the listing does not show:

- `expr` depends only on `core` and `fmt`, so it owns no tensor, storage or graph
  type — `native` consumes it, never the reverse.
- `loop_ir` depends on `native`, never the reverse. The Native4D instance of its
  dialect is its own library, `loop_native4d`, because `loop_ir` must not depend on
  a further dialect; `loop_native4d_model` builds on it.
- `js_ast` depends on `fmt` only and is mirrored into Melange
  (`js/melange/js_ast`) so its output is diffed across native, jsoo and Melange.
- `js/loop_js_exec` is js_of_ocaml only, the one library that may name
  `js_of_ocaml` for the Loop JavaScript backend; it links into a `(modes js)`
  executable or inline-test suite, never a native one.
- `interval_alloc` depends on `err_trace` and `fmt` only and uses `int64` sizes and
  offsets, so it is js_of_ocaml-safe.
- `memplan` (two-level memory planner) is kept extractable into its own repository:
  it depends on `err_trace` and `fmt` only — never on a library of this repo, `core`
  included — and defines its own units. A client adapts to it.
- `pt2_aten` bridges `pt2`'s raw tensors to `Aten_tensor.t` and is separate so
  `pt2`'s own tests need no C++ build; `pt2_safetensors` is pure (js_of_ocaml
  reachable) and `pt2_safetensors_unix` is native only.

Key modules in `pytorch_schema`: `Pytorch_schema` (YAML→type map), `Schema_codegen` (type map→OCaml source), `Type_expr`/`Type_expr_lexer`/`Type_expr_parser` (type-string parser), `Scc` (Tarjan SCC for recursive type detection).

`lib/interp`'s per-node dispatch (`interp_dispatch.ml`) is generated by `bin/aten_ops_gen.ml` from `lib/aten_gen/aten_decode_gen.ml`, the dual of the ATen binding generator: it reads the same `native_functions.yaml` entries that produce a binding and emits the matching decode-and-call arm, so dispatch can't drift from the bindings it calls. Same dep-tracking caveat as `lib/aten/dune` — rebuild manually when the yaml changes.

### Tests

- **Inline expect tests** (`test/scc_test.ml`, `codegen_test.ml`, `type_expr_test.ml`) — `ppx_expect`; promote with `dune promote`.
- **Cram tests** — isolated decode scenarios (`parse_cram.t`, `default_cram.t`), full model parsing (`model_cram.t`, `models_cram.t`), weights config (`weights_config_cram.t`).
- **pt2/interp tests** — `pt2_test.ml` is hermetic (in-memory zip + hand-encoded pickle); `pt2_load_cram.t` and `test/interp_*_cram.t` are gated on `PT2_DATA` (set by `make pt2.runtest`) and run against real downloaded model weights.

Cram tests run `ocaml schema_runtime.cma script.ml 2>/dev/null`. Both `schema_runtime.cma` and `.schema_runtime.objs/byte/schema_runtime.cmi` must be copied into the cram sandbox via dune rules. Source-tree files (e.g., `model_test_utils.ml`) go in `(deps ...)` directly — no copy rule needed.

## Key Constraints

- `modules/pytorch/` and `modules/devcontainer.pytorch-image-models/` are git submodules excluded from dune's scan. Reach them via shell rules using `%{project_root}/../../`. No automatic dep-tracking — `touch data/dune` to force a rebuild when `schema.yaml` changes.
- `yamlt` is vendored under `vendored/ocaml-yamlt/` (not on opam); `opickle` (pickle decoding) is vendored under `vendored/opickle/` the same way. So are `vendored/ocaml-safetensors` (bigstring/mmap checkpoint reader) and `vendored/ocaml-hf-hub` (the sans-IO Hub downloader and its huggingface_hub-compatible cache); both are standalone repos built from here as libraries only.
- `data/pt2/<model>/` (downloaded release weights/images/results) is gitignored and not part of the default build — fetch via `make pt2.download-cram` or `make pt2.download-all` before running the gated tests above.
