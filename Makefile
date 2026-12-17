.PHONY: machine.rivet.rv32.runtest rv32.pt2.runtest coralnpu.rv32.runtest coralnpu.vme.runtest compcert.rv32.install compcert.rv32.runtest model.compare.coverage js.compare.runtest rivet.compare.runtest transformers.assets.check transformers.assets.generate transformers.assets.fetch transformers.cohort.check transformers.cohort.generate transformers.cohort.fetch transformers.generate transformers.text.check transformers.text.demo transformers.gate transformers.matrix transformers.admission transformers.download transformers.open model.compare model.download model.compare.gate model.fetch.timm model.fetch.fixture transformers.replay compcert.compare.runtest compcert.embed.install compcert.embed.runtest machine.rivet.a64.conformance machine.rivet.a64.runtest machine.rivet.x64.conformance machine.rivet.x64.runtest rivet.install c.pt2.bench c.pt2.exe c.pt2.native4d.runtest c.pt2.native4d.ssa.runtest c.pt2.perf c.pt2.run c.pt2.runtest c.pt2.san c.pt2.ssa.perf c.pt2.ssa.runtest c.runtest.all c.runtest.o0 c.runtest.san benchmark.canonical benchmark.canonical.corpus \
	benchmark.region_compute benchmark.region_pixel build check \
	check.doc-refs check.exceptions check.file-size check.int-signatures check.libraries check.loop-freeze check.variant-order check.whitespace failure.parity.runtest ssa.route.runtest ssa.route.pt2.runtest ssa.route.pt2.perf libraries clean lint.zanuda lint.zanuda.list fp32.pt2.runtest fp32.pt2.shadow fp32.pt2.exact fp32.pt2.census machine.a64.conformance machine.pt2.census ssa.vector.census \
	expr_bench.js-benchmark expr_bench.runtest expr_order.runtest \
	expr_probe.deep-runtest expr_probe.runtest format fp32.bench fp32.bench.wasm inference inference-runa \
	inline-timing-report inline-timing-report-js js.build js.runtest \
	jsoo.build jsoo.inline-runtest jsoo.pt2.download jsoo.pt2.run \
	jsoo.pt2.runtest jsoo.pt2.vars jsoo.runtest jsoo.safetensors.golden jsoo.safetensors.runtest loop.js.runtest \
	loop_js.bench loop_js.bundle.pt2.bench loop_js.bundle.pt2.native4d.runtest loop_js.bundle.pt2.native4d.ssa.runtest loop_js.bundle.pt2.runtest loop_js.bundle.pt2.ssa.runtest loop_js.node.pt2.direct.runtest \
	loop_js.node.pt2.fast.direct.runtest loop_js.node.pt2.fast.runtest \
	loop_js.node.pt2.runtest loop_js.pt2.download loop_js.pt2.run \
	loop_js.pt2.vars melange.build \
	melange.build.scaffold melange.runtest native-infer-verify \
	native-infer-verify.% native-infer-verify-arena \
	native-infer-verify-arena.% native-infer-verify-direct \
	native-infer-verify-direct.% native-transform-verify \
	native-transform-verify.% precommit profile.landmarks \
	profile.memtrace pt2.download pt2.download-all pt2.download-cram safetensors.run \
	arena.eval arena.eval.report arena.schedule.eval arena.schedule.eval.report pt2.json-model-support pt2.runtest pt2.vars runtest safetensors.browser.runtest spike.runtest \
	spike.setup tailcall.js-benchmark tailcall.runtest test \
	verify.pristine visualizer.build visualizer.patch \
	visualizer.submodule wasm.browser.runtest wasm.c.pt2.run wasm.c.pt2.runtest wasm.jsoo.pt2.runtest wasm.jsoo.runtest wasm.pt2.bench wasm.pt2.exe wasm.pt2.native4d.runtest wasm.pt2.native4d.ssa.runtest wasm.pt2.perf wasm.pt2.run wasm.pt2.runtest wasm.pt2.ssa.perf wasm.pt2.ssa.runtest wasm.simd.pt2.runtest wasm.runtest wasm.toolchain webapp.bridge-runtest webapp.browser-runtest \
	webapp.build webapp.npm-install webapp.runtest webapp.serve
all: build

# Functional ATen model release, pinned alongside the producer submodule.
# PT2_MANIFEST is now a vendored, byte-for-byte copy of the producer's own
# release manifest.json (schemas/manifest.schema.json in the submodule) --
# not a hand-authored subset -- so archive URLs/digests/required members and
# retirement info all come from it instead of being re-typed here.
PT2_MANIFEST_VERSION := 2
PT2_RELEASE := v0.0.7
PT2_REPO := TheCBaH/devcontainer.pytorch-image-models
PT2_MODEL := mobilenetv2_050
PT2_DIR := data/pt2-functional
PT2_MANIFEST := data/pt2-functional-manifest.json
PT2_MODEL_DIR = $(PT2_DIR)/$(PT2_MODEL)

# Roles are explicit compatibility claims, not a mirror of the producer zoo.
PT2_MODELS_FIXTURES := mobilenetv2_050 test_convnext2
PT2_MODELS_POOL := mobilenetv2_050 csatv2
PT2_MODELS_CRAM := test_convnext2 mobilenetv2_050 regnetx_002 efficientnet_b0 fastvit_sa12 mobilenetv3_small_050
# efficientnet_b0/test_convnext2 joined once GELU/Sigmoid landed (see the
# model-support record in .ai/) -- both now pass native-infer-verify and
# native-transform-verify identically to mobilenetv2_050/regnetx_002.
# fastvit_sa12 is here but not in PT2_MODELS_NATIVE_VERIFY below: the symbolic
# pass of native-transform-verify has not been timed on it, not because of any
# known failure. csatv2 is kept out of this list as a graph-only fixture (see
# the note under PT2_MODELS_NATIVE_VERIFY). mobilenetv3_small_050 joined for the native_graph_*/native_transform_*
# structural crams: it is the closest available architectural match
# to the retired mobilenet_v3_small role model (hardswish decomposition), and
# at ~8MB it is cheap next to the others.
PT2_MODELS_NATIVE_VERIFY := mobilenetv2_050 regnetx_002 efficientnet_b0 test_convnext2
# [csatv2] is selected for its real [7,7] adaptive-pool graph, not as a
# whole-model interpreter claim: it currently reaches unsupported aten.stack.
# Keep that distinction explicit so the CI runnable cohort cannot silently
# grow from a graph-only compatibility role.
PT2_MODELS_INFERENCE := $(PT2_MODELS_CRAM)
PT2_MODELS_ALL := $(PT2_MODELS_CRAM) csatv2
PT2_NATIVE_VERIFY_MODELS := $(PT2_MODELS_NATIVE_VERIFY)

# Fetch one manifest-listed release asset.  Download is the only target allowed
# to refresh assets; tests merely preflight what is already present.
pt2.download:
	scripts/pt2-download.sh $(PT2_MODEL) $(PT2_MANIFEST) $(PT2_MODEL_DIR) $(PT2_RELEASE)

# Download the models the cram tests need (cheap next to the full set: 6
# models, ~418 MB).
pt2.download-cram:
	for m in $(PT2_MODELS_CRAM); do $(MAKE) pt2.download PT2_MODEL=$$m; done

# Download every selected role model, one at a time.
pt2.download-all:
	for m in $(PT2_MODELS_ALL); do $(MAKE) pt2.download PT2_MODEL=$$m; done

# Emit the pt2 cache path/key as KEY=VALUE lines, so CI reads them from here
# (the single source of truth) instead of re-deriving them in YAML. One cache
# entry covers every model zip downloaded so far this release (glob path); the
# key folds in a hash of the model lists so adding/removing a model creates a
# fresh entry (a cache is immutable once saved under a given key) instead of
# silently never picking up the change. restore-key drops the hash, so a
# model-list change still warm-starts from the closest prior cache.
#
# Both lists are hashed, not just ALL: what CI actually populates the cache with
# is PT2_MODELS_CRAM, so a model moving into that list has to invalidate the key
# too. Hashing ALL alone would leave the pre-change cache — which lacks the new
# model — valid forever, and every run would re-download it.
PT2_MODELS_HASH := $(shell echo "$(PT2_MANIFEST_VERSION) $(PT2_REPO) $(PT2_MODELS_ALL) $(PT2_MODELS_CRAM)" \
	| md5sum | cut -c1-8)
pt2.vars:
	@echo "pt2_zip_glob=$(PT2_DIR)/*/*.zip"
	@echo "pt2_cache_key=pt2-functional-$(PT2_RELEASE)-v$(PT2_MANIFEST_VERSION)-$(PT2_MODELS_HASH)"
	@echo "pt2_cache_restore_key=pt2-functional-$(PT2_RELEASE)-v$(PT2_MANIFEST_VERSION)-"

# Run the gated end-to-end tests (load + interpreter) against the downloaded data.
#
# The two native_transform_verify crams had dune stanzas but appeared in no make
# target and no CI workflow, so nothing ran them and their goldens could drift
# unnoticed. They are the only end-to-end evidence that the symbolic verifier
# still proves what it proved, which the Native4D work is about to depend on.
#
# Deliberately does NOT depend on pt2.download-cram: that target's `unzip -o`
# always re-extracts even when the zip is already present, which would refresh
# every file's mtime (and momentarily remove it) on every runtest invocation.
# Instead this checks the data is there and fails fast with a fix-it hint --
# --auto-promote must never run against missing data, since dune would then
# bake the resulting failure straight into the committed goldens (see
# [[testing_strategy]] on the `(universe)` dep it also takes to guard against
# a stale cached failure doing the same after the data reappears).
pt2.runtest:
	@for m in $(PT2_MODELS_CRAM); do \
		test -f $(PT2_DIR)/$$m/$$m.pt2 || { \
			echo "pt2.runtest: missing $(PT2_DIR)/$$m/$$m.pt2 -- run 'make pt2.download-cram' first" >&2; \
			exit 1; \
		}; \
		for f in inputs.pt outputs.pt expected.json preprocessing.json; do \
			test -f $(PT2_DIR)/$$m/$$f || { echo "pt2.runtest: missing $(PT2_DIR)/$$m/$$f -- run 'make pt2.download-cram' first" >&2; exit 1; }; \
		done; \
	done
	@test -f $(PT2_DIR)/csatv2/csatv2.pt2 || { \
		echo "pt2.runtest: missing $(PT2_DIR)/csatv2/csatv2.pt2 -- run 'make pt2.download PT2_MODEL=csatv2' first" >&2; \
		exit 1; \
	}
	PT2_DATA=$(abspath $(PT2_DIR)) PT2_SAFETENSORS_MODELS=$(abspath $(PT2_JSON_MODELS_DIR)) \
		NO_COLOR=1 opam exec -- dune runtest \
		test/pt2_load_cram.t test/pt2_safetensors_cram.t test/interp_functional_cram.t \
		test/const_ssa_trace_cram.t \
		test/const_ssa_payload_free_cram.t test/const_ssa_evaluate_cram.t \
		test/pt2_model_support_cram.t \
		test/native_graph_regnetx_002_cram.t test/native_graph_mobilenetv2_050_cram.t \
		test/native_graph_mobilenetv3_small_050_cram.t \
		test/native_transform_regnetx_002_cram.t test/native_transform_mobilenetv2_050_cram.t \
		test/native_transform_mobilenetv3_small_050_cram.t \
		test/native_transform_verify_cram.t test/native4d_to4d_cram.t test/me_visualize_cram.t \
		test/inference_compare_pt2

# The payload-free counterpart of test/pt2_model_support_cram.t, over every
# model.json in the pinned producer submodule -- no download needed, so it
# covers ~100 models where the cram (real .pt2 archives, gated on PT2_DATA)
# covers 6. See bin/pt2_json_model_support.ml for the mechanism and why this
# isn't a cram test: it calls Me_export.session directly (the library
# native_graph's own `visualize` command calls), so the schema is the OCaml
# record it emits, not a shell/jq reconstruction of one.
#
# Verification is `verify.pristine`, same as every other generated/checked-in
# file in this repo: regenerate here, and CI's later `git status --porcelain`
# check catches drift. Run `make pt2.json-model-support` locally and commit
# the result when a model's frontier moves.
PT2_JSON_MODELS_DIR := modules/devcontainer.pytorch-image-models/models
PT2_JSON_MODEL_SUPPORT := test/data/pt2_json_model_support.jsonl
pt2.json-model-support:
	@mkdir -p $(dir $(PT2_JSON_MODEL_SUPPORT))
	opam exec -- dune exec bin/pt2_json_model_support.exe -- \
		$(PT2_JSON_MODELS_DIR) $(PT2_JSON_MODEL_SUPPORT)

# Graph-only admission checks the default producer checkout against the gitlink
# and verifies catalogue member bytes. Initialize only the top-level producer:
#   git submodule update --init modules/devcontainer.transformers
# Offline; source graphs and released checkpoint fixtures are separate populations.
#   make transformers.admission TRANSFORMERS_SOURCE=/path/to/checkout
TRANSFORMERS_SOURCE ?= modules/devcontainer.transformers
TRANSFORMERS_ADMISSION_OUT ?= _build/transformers-admission
transformers.admission:
	scripts/transformers-admission.sh "$(TRANSFORMERS_SOURCE)" "$(TRANSFORMERS_ADMISSION_OUT)"

.PHONY: transformers.admission.normalized
transformers.admission.normalized:
	scripts/transformers-admission.sh "$(TRANSFORMERS_SOURCE)" "$(TRANSFORMERS_ADMISSION_OUT)-normalized" normalized

# The released checkpoint fixtures a cohort manifest pins (data/transformers/
# cohort.json): every layer -- publication index, manifest, archive, checkpoint
# sources -- is fetched into a content-addressed cache and verified against its
# pin. `transformers.download` explicitly uses the network (curl, HTTPS only);
# `transformers.open` opens cached artifacts offline and proves every capture.
# The 22-entry cohort has ~90 MB of archives and ~1.83 GB of unique checkpoint
# sources. Metadata-only cohort/asset regeneration below does not fetch weights.
# See lib/pt2_fixture_unix.
#   make transformers.download [TRANSFORMERS_ARTIFACTS="id ..."]
TRANSFORMERS_COHORT ?= data/transformers/cohort.json
TRANSFORMERS_CACHE ?= data/transformers-cache
TRANSFORMERS_ARTIFACTS ?=
TRANSFORMERS_SELECTION ?= data/transformers/selection.json
TRANSFORMERS_ADAPTER_SELECTION ?= data/transformers/adapter-selection.json
TRANSFORMERS_METADATA_REPORT ?= _build/transformers-cohort-source-report.json
TRANSFORMERS_ASSETS_OUT ?= data/transformers

# Checkpoint sources that are files of a Hugging Face Hub repository are read
# through hf-hub into its huggingface_hub-layout cache, not into
# TRANSFORMERS_CACHE: 20 of the cohort's 22 entries have such a source (the other two
# are the producer's own conversions of a pytorch_model.bin, fetched by pinned
# URL). The directory is shared with the pt2 safetensors targets and
# with CI; `HF_HUB_CACHE=... make ...` overrides it, `HF_HUB_OFFLINE=1` forbids
# requests. Repo-relative, so CI caches it with one path.
TRANSFORMERS_HF_HUB_CACHE ?= $(CURDIR)/data/hf-hub
transformers.%: export HF_HUB_CACHE ?= $(TRANSFORMERS_HF_HUB_CACHE)

# Offline deterministic generation/check from pinned cached metadata. The fetch
# variants acquire missing metadata/processor assets explicitly; they never run
# producer Python or convert tensors. Check compares all derived fields.
transformers.cohort.check transformers.cohort.generate transformers.cohort.fetch:
	opam exec -- dune exec bin/transformers_cohort.exe -- $(lastword $(subst ., ,$@)) \
		"$(TRANSFORMERS_SELECTION)" "$(TRANSFORMERS_SOURCE)" "$(TRANSFORMERS_CACHE)" \
		"$(TRANSFORMERS_COHORT)" "$(TRANSFORMERS_METADATA_REPORT)"

transformers.assets.check transformers.assets.generate transformers.assets.fetch:
	opam exec -- dune exec bin/transformers_assets.exe -- $(lastword $(subst ., ,$@)) \
		"$(TRANSFORMERS_ADAPTER_SELECTION)" "$(TRANSFORMERS_SOURCE)" "$(TRANSFORMERS_CACHE)" \
		"$(TRANSFORMERS_COHORT)" "$(TRANSFORMERS_ASSETS_OUT)"

transformers.download:
	opam exec -- dune exec bin/transformers_fixture.exe -- fetch \
		$(TRANSFORMERS_COHORT) $(TRANSFORMERS_CACHE) $(TRANSFORMERS_ARTIFACTS)

transformers.open:
	opam exec -- dune exec bin/transformers_fixture.exe -- open \
		$(TRANSFORMERS_COHORT) $(TRANSFORMERS_CACHE) $(TRANSFORMERS_ARTIFACTS)

# Compare two variants on one model, cluster by cluster: both run each cluster of
# the correspondence between them on the same committed inputs, and every cluster
# is printed as it is compared ([k/N]: its operations on each side, then the verdict).
#   make model.compare.<model>   (or: make model.compare MODEL=<model>) [LEFT=aten] [RIGHT=native]
#     [TOL=1e-4] [DONOR=left|right] [SAMPLE=0] [CASE=case-00]
# <model> is either a timm model of the producer submodule (mobilenetv2_050): its
# graph and weight map from the model directory, its weights from the pinned Hub
# checkpoint (no .pt2 is read), its inputs from the release (SAMPLE picks one); or
# a cohort artifact id (data/transformers/cohort.json), or a unique prefix of one
# (smolvlm-256m/image-text-generation/reference/connector), whose fixture and Hub
# checkpoint are fetched if not cached (CASE picks the case). LEFT and RIGHT are
# variants: a graph view -- aten (the C++ ATen interpreter), native (the lowered
# graph), native.canonical (after the canonical passes) or native4d (the four-axis
# graph) -- run by its evaluator; a Native view takes :sequential32 for binary32
# sequential dots (native:sequential32), a storage or scheduling configuration
# (native:arena,scheduled), :symbolic for the symbolic evaluator, or a generated-code
# engine: :loop-c, :ssa-c (the host C compiler), :loop-wasm, :ssa-wasm (node),
# :rivet and :rivet-table (Rivet AArch64 image route and table host, each with a
# -scanned allocator; an AArch64 host) or :compcert (the embedded CompCert, built
# by MLTORCH_COMPCERT=<isa>), or a JavaScript engine run by node through a helper
# process: :loop-js, :ssa-js (generated JavaScript), :jsoo (the Native evaluator
# under js_of_ocaml; needs `dune build js/jsoo/compare_js_engine`). An engine that
# was not built, or whose prerequisite is missing, refuses, exit 3.
# Either orientation works between the
# Native views, and one view against itself compares two configurations; ATen is
# on the left because the importer's correspondence is ATen to Native. TOL is the atol and rtol of the
# binary32 element comparison (default 1e-4; exact between two :fp32 engines). Exit status: 0 agreement, 1 disagreement (make
# reports 2), 3 refused or failed, 4 not established.
CASE ?= case-00
LEFT ?= aten
RIGHT ?= native
SAMPLE ?= 0
# Unset: the pair run chooses -- exact between two fp32 engines, 1e-4 otherwise.
TOL ?=
DONOR ?= left
MODEL_INFO = _build/default/bin/model_info.exe
PAIR_RUN = _build/default/test/inference_compare_pt2/fixture_pair_run.exe
TIMM_TOOL = _build/default/bin/timm_fixture_tool.exe
TIMM_CACHE ?= data/timm-cache
TIMM_MANIFEST ?=
TIMM_SOURCE_DIR ?=
TIMM_MODE ?= authoritative
export TIMM_CACHE TIMM_MANIFEST TIMM_MODE TIMM_SOURCE_DIR
model.compare model.fetch.timm timm.inputs.verify timm.replay: export TIMM_REPO = $(PT2_REPO)
model.compare model.fetch.timm timm.inputs.verify timm.replay: export TIMM_RELEASE = $(PT2_RELEASE)
model.compare model.fetch.timm timm.inputs.verify timm.replay: export MODELS_DIR = $(PT2_JSON_MODELS_DIR)
model.compare model.compare.% model.download model.download.% model.fetch.timm model.fetch.fixture: export HF_HUB_CACHE ?= $(TRANSFORMERS_HF_HUB_CACHE)

# A target name cannot hold a /, so an artifact id given whole is MODEL=; the
# dotted words (smolvlm-256m.connector) work in the target.
MODEL ?=
model.compare.%:
	@$(MAKE) --no-print-directory model.compare MODEL="$*"

model.compare: model.download
	@test -n "$(MODEL)" || { echo "usage: make model.compare.<model> (or MODEL=<model>)" >&2; exit 2; }
	@opam exec -- dune build test/inference_compare_pt2/fixture_pair_run.exe
	@$(if $(TOL),TOL=$(TOL)) DONOR=$(DONOR) SAMPLE=$(SAMPLE) CASE=$(CASE) \
		MODELS_DIR=$(PT2_JSON_MODELS_DIR) COHORT=$(TRANSFORMERS_COHORT) \
		CACHE_DIR=$(TRANSFORMERS_CACHE) RELEASE_DIR=$(PT2_DIR) \
		$(PAIR_RUN) model "$(MODEL)" $(LEFT) $(RIGHT)

# Fetch everything a model needs, wherever it lives: a timm model of the producer
# submodule gets its release assets (inputs, reference outputs; pt2.download) and its
# pinned Hub checkpoint in HF_HUB_CACHE; a cohort artifact gets its fixture and Hub
# checkpoint (transformers.download). <model> is as for model.compare. Prints where
# the model's graph JSON is. HF_HUB_OFFLINE=1 forbids the Hub request.
#   make model.download.mobilenetv2_050
#   make model.download.smolvlm-256m.connector
model.download.%:
	@$(MAKE) --no-print-directory model.download MODEL="$*"

MODEL_INFO_ARGS = $(PT2_JSON_MODELS_DIR) $(TRANSFORMERS_COHORT) $(TRANSFORMERS_CACHE) "$(MODEL)"

model.download:
	@test -n "$(MODEL)" || { echo "usage: make model.download.<model> (or MODEL=<model>)" >&2; exit 2; }
	@opam exec -- dune build bin/model_info.exe
	@kind=$$($(MODEL_INFO) kind $(MODEL_INFO_ARGS)) || exit $$?; \
	$(MAKE) --no-print-directory model.fetch.$$kind MODEL="$(MODEL)" || exit $$?; \
	echo "$$kind $$($(MODEL_INFO) id $(MODEL_INFO_ARGS)): graph $$($(MODEL_INFO) json $(MODEL_INFO_ARGS))"

# model.download keys on the model's kind (model_info kind): one rule per kind.
model.fetch.timm:
	@opam exec -- dune build bin/timm_fixture_tool.exe
	@status=0; $(TIMM_TOOL) download "$(MODEL)" || status=$$?; \
	case $$status in \
	  0) ;; \
	  42) $(MAKE) --no-print-directory pt2.download PT2_MODEL="$(MODEL)" && \
	      $(MODEL_INFO) checkpoint "$(PT2_JSON_MODELS_DIR)/$(MODEL)" >/dev/null ;; \
	  *) exit $$status ;; \
	esac

timm.inputs.verify:
	@opam exec -- dune build bin/timm_fixture_tool.exe
	@$(TIMM_TOOL) verify-inputs-all

timm.replay:
	@opam exec -- dune build bin/timm_fixture_tool.exe
	@$(TIMM_TOOL) $(if $(filter images,$(TIMM_MODE)),replay-images,replay) "$(MODEL)"

model.fetch.fixture:
	$(MAKE) --no-print-directory transformers.download \
		TRANSFORMERS_ARTIFACTS="$$($(MODEL_INFO) id $(MODEL_INFO_ARGS))"

# The comparison itself, end to end, as CI runs it: one timm model (graph and weight
# map from the submodule, weights through hf-hub) and one Transformers fixture (a
# released bundle), each ATen against Native at the default tolerance, and the timm
# model's Native graph against its four-axis one. A run that is not full agreement
# (disagreement, refusal, failure) fails the target.
MODEL_COMPARE_GATE = mobilenetv2_050 mobilevit-xxs
model.compare.gate:
	for m in $(MODEL_COMPARE_GATE); do $(MAKE) --no-print-directory model.compare.$$m || exit $$?; done
	$(MAKE) --no-print-directory model.compare.mobilenetv2_050 LEFT=native RIGHT=native4d

# Offline numerical replay of the cohort's published cases through Native direct
# execution: every output element against the producer's reference under the
# producer's tolerances, immutable manifest and versioned reports per run. Exits nonzero
# unless every selected artifact passes -- a refusal counts as not passing.
TRANSFORMERS_REPORTS ?= _build/transformers-reports
# The opt-in real-fixture gate CI runs: fetch (network) and replay the three
# small artifacts that pass exactly. The first two are converted by the
# producer (fetched by pinned URL); the time-series one is a Hub file, so the
# gate also covers the hf-hub cache. The first two contain no empty captures;
# normalization/history tests and the opt-in normalized gate provide separate
# coverage. Exits nonzero unless all pass. The other cohort rows are measured
# by `transformers.replay` and have open numerical acceptance failures; see the
# Transformers integration design record in .ai/.
TRANSFORMERS_GATE_ARTIFACTS = \
	mobilevit-xxs/image-classification/reference/forward/fp32/dynamo/static/ckpt-6703997f9e94 \
	bert-tiny/text-encoder/reference/forward/fp32/dynamo/static/ckpt-6f75de8b60a9 \
	time-series-small/time-series/reference/forward/fp32/dynamo/static/ckpt-2a40ad41f6ff
transformers.gate:
	$(MAKE) transformers.policies.check
	$(MAKE) transformers.download TRANSFORMERS_ARTIFACTS="$(TRANSFORMERS_GATE_ARTIFACTS)"
	$(MAKE) transformers.replay TRANSFORMERS_ARTIFACTS="$(TRANSFORMERS_GATE_ARTIFACTS)" TRANSFORMERS_DOTS=exact TRANSFORMERS_CASTS=checked

# Bounded greedy generation over the SmolLM2 prefill and its history-4 decode
# snapshot (two new tokens from four prompt ids; ~5 minutes under Direct). The
# fixtures must be in the cache (make transformers.download with both artifact
# ids). Pinned comparisons use transformers.tasks.generation below.
#   make transformers.generate PROMPT_IDS=504,3575,282,4649
transformers.generate:
	@test -n "$(PROMPT_IDS)" || { echo "set PROMPT_IDS (four token ids)" >&2; exit 2; }
	opam exec -- dune exec bin/transformers_generate_demo.exe -- $(TRANSFORMERS_COHORT) $(TRANSFORMERS_CACHE) $(PROMPT_IDS)

# The bounded BERT-tiny text example. VOCAB is the pinned vocab.txt
# (data/transformers/text-assets.json names its URL and sha256); the tools check
# its bytes before using it. `check` compares the pinned producer corpus;
# Unicode refusals cause a nonzero exit. `demo` tokenizes sentences and
# runs the verified graph to print pooled embeddings. Neither is a
# task-ready claim: see the header of bin/transformers_text_demo.ml.
#   make transformers.tasks.fetch  # explicit acquisition before offline check
#   make transformers.text.check
#   make transformers.text.demo VOCAB=vocab.txt SENTENCES="--lines sentences.txt"
TRANSFORMERS_TEXT_ASSETS ?= data/transformers/text-assets.json
transformers.text.check:
	$(MAKE) transformers.tasks.adapters TRANSFORMERS_TASK_SELECTION=data/transformers/text-selection.json

transformers.text.demo:
	@test -n "$(VOCAB)" || { echo "set VOCAB and SENTENCES" >&2; exit 2; }
	opam exec -- dune exec bin/transformers_text_demo.exe -- $(TRANSFORMERS_COHORT) $(TRANSFORMERS_CACHE) $(TRANSFORMERS_TEXT_ASSETS) $(VOCAB) $(SENTENCES)

# Verify immutable runs against current source/release contracts. Historical
# identities never populate current rows; duplicates conflict. JSON + Markdown,
# all explicit policies, "not run" for missing coverage. Offline.
#   make transformers.matrix TRANSFORMERS_REPORTS=dir
transformers.matrix:
	opam exec -- dune exec bin/transformers_matrix.exe -- \
		"$(TRANSFORMERS_COHORT)" "$(TRANSFORMERS_CACHE)" "$(TRANSFORMERS_REPORTS)" \
		--source "$(TRANSFORMERS_SOURCE)" --json "$(TRANSFORMERS_MATRIX_JSON)" \
		--markdown "$(TRANSFORMERS_MATRIX_MARKDOWN)"

TRANSFORMERS_MATRIX_JSON ?= _build/transformers-matrix.json
TRANSFORMERS_MATRIX_MARKDOWN ?= _build/transformers-matrix.md
TRANSFORMERS_DOTS ?= exact
TRANSFORMERS_CASTS ?= checked

# Producer-owned controlled references are pinned data, never Python programs.
.PHONY: transformers.diagnostics.fetch transformers.diagnostics.check transformers.diagnostics.compare
.PHONY: transformers.policies.check
TRANSFORMERS_NUMERICAL_POLICIES ?= data/transformers/numerical-policy.json
transformers.policies.check:
	opam exec -- dune exec bin/transformers_policies.exe -- "$(TRANSFORMERS_COHORT)" "$(TRANSFORMERS_NUMERICAL_POLICIES)"
# Fetch verifies acquisition; check verifies all named tensor bytes offline;
# compare recomputes producer diagnostic pairs without promoting model replay.
TRANSFORMERS_DIAGNOSTIC_SELECTION ?= data/transformers/diagnostic-selection.json
TRANSFORMERS_DIAGNOSTIC_REPORTS ?= _build/transformers-diagnostics
transformers.diagnostics.fetch transformers.diagnostics.check transformers.diagnostics.compare:
	opam exec -- dune exec bin/transformers_tasks.exe -- \
		$(if $(filter %.compare,$@),diagnostics,$(lastword $(subst ., ,$@))) \
		"$(TRANSFORMERS_DIAGNOSTIC_SELECTION)" "$(TRANSFORMERS_COHORT)" \
		"$(TRANSFORMERS_CACHE)" "$(TRANSFORMERS_DIAGNOSTIC_REPORTS)"

.PHONY: transformers.tasks.fetch transformers.tasks.check transformers.tasks.adapters transformers.tasks.models transformers.tasks.generation transformers.consumer.check transformers.gate.normalized transformers.sweep
TRANSFORMERS_TASK_SELECTION ?= data/transformers/task-selection.json
TRANSFORMERS_TASK_REPORTS ?= _build/transformers-tasks
transformers.tasks.fetch transformers.tasks.check transformers.tasks.adapters transformers.tasks.models:
	opam exec -- dune exec bin/transformers_tasks.exe -- $(lastword $(subst ., ,$@)) \
		"$(TRANSFORMERS_TASK_SELECTION)" "$(TRANSFORMERS_COHORT)" \
		"$(TRANSFORMERS_CACHE)" "$(TRANSFORMERS_TASK_REPORTS)"

transformers.tasks.generation:
	opam exec -- dune exec bin/transformers_tasks.exe -- generation \
		data/transformers/generation-selection.json "$(TRANSFORMERS_COHORT)" \
		"$(TRANSFORMERS_CACHE)" "$(TRANSFORMERS_TASK_REPORTS)"

# Run after the accepted upstream ATen generation/build setup.
transformers.consumer.check:
	scripts/transformers-consumer-check.sh

# T5 prefill has empty captures and passes only under explicit saturating casts.
transformers.gate.normalized:
	$(MAKE) transformers.download TRANSFORMERS_ARTIFACTS=t5-small/text-encoder-decoder/reference/prefill/fp32/dynamo/static/ckpt-df1b051c4962
	$(MAKE) transformers.replay TRANSFORMERS_ARTIFACTS=t5-small/text-encoder-decoder/reference/prefill/fp32/dynamo/static/ckpt-df1b051c4962 TRANSFORMERS_DOTS=exact TRANSFORMERS_CASTS=saturating

# Manual complete cohort measurement. Numerical failures retain a nonzero exit.
transformers.sweep:
	scripts/transformers-sweep.sh "$(TRANSFORMERS_COHORT)" "$(TRANSFORMERS_CACHE)" "$(TRANSFORMERS_REPORTS)" "$(TRANSFORMERS_SOURCE)"

transformers.replay:
	opam exec -- dune exec bin/transformers_replay.exe -- \
		"$(TRANSFORMERS_COHORT)" "$(TRANSFORMERS_CACHE)" \
		--source "$(TRANSFORMERS_SOURCE)" --report-dir "$(TRANSFORMERS_REPORTS)" \
		--dots "$(TRANSFORMERS_DOTS)" --casts "$(TRANSFORMERS_CASTS)" $(TRANSFORMERS_ARTIFACTS)

# The arena allocator evaluation over the same corpus, both normalized
# dialects: every strategy, its order search, the portfolio and the bounded
# reference minimum, per element kind. See bin/arena_alloc_eval.ml.
#
# arena.eval is test/arena_eval_corpus_cram.t, whose expected output is each
# model's minimum arena and every strategy's arena at every budget (bytes,
# no timings): gated on ARENA_EVAL_MODELS, so it is in no runtest alias, and
# a drift is an allocator's result changing -- promote it like any cram.
# arena.eval.report is the same evaluation with its timings, summary and
# placements, for a local look; nothing it writes is committed.
arena.eval:
	ARENA_EVAL_MODELS=$(abspath $(PT2_JSON_MODELS_DIR)) \
		opam exec -- dune runtest test/arena_eval_corpus_cram.t

# The canonical-transform performance benchmark. Default subset is the
# three iteration models used for analysis; BENCHMARK_CANONICAL_MODELS
# empty selects the full 100-model corpus. Never a golden: see
# bin/native_transform_bench.ml's own doc comment.
BENCHMARK_CANONICAL_DIR ?= _build/native-transform-bench
BENCHMARK_CANONICAL_MODELS ?= ghostnetv3_050,mixnet_xl,convit_tiny
BENCHMARK_CANONICAL_ARGS ?= --warmup 1 --repeats 5
benchmark.canonical:
	@mkdir -p $(BENCHMARK_CANONICAL_DIR)
	opam exec -- dune exec bin/native_transform_bench.exe -- \
		--models-dir $(PT2_JSON_MODELS_DIR) --expected-models 100 \
		$(if $(BENCHMARK_CANONICAL_MODELS),--models $(BENCHMARK_CANONICAL_MODELS),) \
		$(BENCHMARK_CANONICAL_ARGS) \
		--output $(BENCHMARK_CANONICAL_DIR)/samples.jsonl \
		--artifacts $(BENCHMARK_CANONICAL_DIR)/artifacts \
		--dune-profile dev

# The full 100-model corpus, for the baseline-vs-final comparison.
benchmark.canonical.corpus: BENCHMARK_CANONICAL_MODELS :=
benchmark.canonical.corpus: benchmark.canonical

ARENA_EVAL_DIR ?= _build/arena-eval
ARENA_EVAL_ARGS ?= --iterations 0,10,25,50,100,200,400,800 --seeds 1,2 \
	--reference-max-states 100000 --reference-max-depth 256
arena.eval.report:
	@mkdir -p $(ARENA_EVAL_DIR)
	opam exec -- dune exec bin/arena_alloc_eval.exe -- \
		--models-dir $(PT2_JSON_MODELS_DIR) --expected-models 100 \
		--dialects native,native4d --stage normalized $(ARENA_EVAL_ARGS) \
		--output $(ARENA_EVAL_DIR)/arena-eval.jsonl \
		--summary $(ARENA_EVAL_DIR)/arena-eval.md \
		--models-output $(ARENA_EVAL_DIR)/arena-eval-models.jsonl \
		--artifacts $(ARENA_EVAL_DIR)/placements

# Memory-aware scheduling over the same corpus (bin/arena_schedule_eval.ml):
# the original order against the constructive and beam-searched orders, by the
# pool bytes the production planner allocates. arena.schedule.eval is
# test/arena_schedule_corpus_cram.t, gated on ARENA_EVAL_MODELS like arena.eval
# and kept apart from it: the allocator golden is a fixed-order result.
# arena.schedule.eval.report is the full sweep (budgets, then widths) with
# timings, for a local look; nothing it writes is committed.
arena.schedule.eval:
	ARENA_EVAL_MODELS=$(abspath $(PT2_JSON_MODELS_DIR)) \
		opam exec -- dune runtest test/arena_schedule_corpus_cram.t

ARENA_SCHEDULE_EVAL_DIR ?= _build/arena-schedule-eval
arena.schedule.eval.report:
	@mkdir -p $(ARENA_SCHEDULE_EVAL_DIR)
	opam exec -- dune exec bin/arena_schedule_eval.exe -- \
		--models-dir $(PT2_JSON_MODELS_DIR) --expected-models 100 \
		--output $(ARENA_SCHEDULE_EVAL_DIR)/budgets.jsonl \
		--timings $(ARENA_SCHEDULE_EVAL_DIR)/budgets-timings.jsonl \
		--summary $(ARENA_SCHEDULE_EVAL_DIR)/budgets.md
	opam exec -- dune exec bin/arena_schedule_eval.exe -- \
		--models-dir $(PT2_JSON_MODELS_DIR) --expected-models 100 \
		--settings width1=1:10000,width4=4:10000,width16=16:10000 \
		--output $(ARENA_SCHEDULE_EVAL_DIR)/widths.jsonl \
		--timings $(ARENA_SCHEDULE_EVAL_DIR)/widths-timings.jsonl \
		--summary $(ARENA_SCHEDULE_EVAL_DIR)/widths.md

# Shared argument list for every interp_run.exe invocation below, so
# inference-run and benchmark.inference can't drift apart.
PT2_INFER_ARGS = $(PT2_MODEL_DIR)/$(PT2_MODEL).pt2 $(PT2_MODEL_DIR)/inputs.pt \
	$(PT2_MODEL_DIR)/expected.json $(PT2_MODEL_DIR)/outputs.pt

# Run the interpreter once on $(PT2_MODEL) (downloading it first if needed)
# and print per-image inference timing to stderr. No correctness assertion -
# the cram tests already check that for the smallest model per architecture;
# this is a smoke test + benchmark for every other model. Convenience target
# for ad hoc single-model runs (e.g. `make inference-run PT2_MODEL=vit_b_16`);
# `dune exec` builds the binary as needed.
inference-run: pt2.download
	opam exec -- dune exec test/interp_run.exe -- $(PT2_INFER_ARGS)

# Run $(PT2_MODEL) from its committed graph JSON with the weights mapped from the
# Hub checkpoint its safetensors.json pins (fetched into the huggingface_hub
# cache on first use, then served from it), instead of from the .pt2. The
# inputs and reference outputs still come from the release bundle, the only
# place they exist, so --strict is the check that the checkpoint's weights give
# the producer's own answer. Needs the network once, or a warm cache.
safetensors.run: pt2.download
	opam exec -- dune build test/interp_run.exe
	_build/default/test/interp_run.exe $(PT2_JSON_MODELS_DIR)/$(PT2_MODEL) \
		$(PT2_MODEL_DIR)/inputs.pt $(PT2_MODEL_DIR)/expected.json \
		$(PT2_MODEL_DIR)/outputs.pt --strict --safetensors

# The raw interpreter binary, built once via plain `dune build` (never `dune
# exec`). inference.% below runs this directly instead, so `make -j` can fan
# the per-model runs out across cores: concurrent `dune exec`/`dune build`
# invocations contend on _build locks (see the `.ai/` worktree setup doc), but
# concurrent runs of an already-built plain binary don't.
PT2_RUN := _build/default/test/interp_run.exe
$(PT2_RUN):
	opam exec -- dune build test/interp_run.exe

# inference.<model>: run the smoke test for one specific model. PT2_MODEL is
# a pattern-specific variable, so $(PT2_INFER_ARGS) below resolves against
# the right model; the download itself still goes through a recursive
# $(MAKE) with an explicit override (pattern-specific variables don't
# propagate into a same-named shared prerequisite's own recipe the way they
# do into this target's), which is fine to run concurrently under `make -j`
# since it's plain curl/unzip, no dune involved.
inference.%: PT2_MODEL = $*
inference.%: $(PT2_RUN)
	$(MAKE) pt2.download PT2_MODEL=$*
	$(PT2_RUN) $(PT2_INFER_ARGS)

# Run inference only for the interpreter-validated cohort, not every selected
# graph role. Every inference.<model> is independent (own dir, own download,
# own process), so this is safe to run with `-j` (e.g. `make -j$(nproc)
# inference`) to cut wall time.
inference: $(addprefix inference., $(PT2_MODELS_INFERENCE))

# Keep ATen out of native_graph: this target first writes a reference with the
# existing Interp.run evaluator, then asks the pure native executable to read
# and compare it.  The reference is temporary, never a committed golden file.
ATEN_GRAPH_REF := _build/default/bin/aten_graph_ref.exe
NATIVE_GRAPH := _build/default/bin/native_graph.exe
$(ATEN_GRAPH_REF) $(NATIVE_GRAPH):
	opam exec -- dune build bin/aten_graph_ref.exe bin/native_graph.exe

# CANONICAL is the default form this checks (2026-09-23, matching the JS
# side's own default -- js/jsoo/loop_js_pt2/loop_js_pt2.ml): evaluates the
# FOLDED (Pipeline.canonical ~fold:true, via `transform --fold`) graph and
# compares its output to the real ATen reference. native-transform-verify
# already checks canonical against the untransformed graph, numerically
# and structurally, for the same PT2_NATIVE_VERIFY_MODELS -- this instead
# anchors canonical's own output to ground truth, not just to the
# untransformed graph. native-infer-verify-direct below keeps the raw,
# untransformed graph checked against ATen too, but only for the smaller
# PT2_MODELS_NATIVE_VERIFY_DIRECT subset: paying the ATen-reference cost
# on both forms for every model would be redundant with the
# canonical-vs-untransformed check native-transform-verify already does.
native-infer-verify.%: PT2_MODEL = $*
native-infer-verify.%: $(ATEN_GRAPH_REF) $(NATIVE_GRAPH)
	test -f $(PT2_MODEL_DIR)/$(PT2_MODEL).pt2 || $(MAKE) pt2.download PT2_MODEL=$*
	set -eux; ref=$$(mktemp); trap 'rm -f "$$ref"' EXIT; \
	$(ATEN_GRAPH_REF) $(PT2_MODEL_DIR)/$(PT2_MODEL).pt2 $(PT2_MODEL_DIR)/inputs.pt "$$ref"; \
	$(NATIVE_GRAPH) transform --fold --pt2 $(PT2_MODEL_DIR)/$(PT2_MODEL).pt2 \
	  --input $(PT2_MODEL_DIR)/inputs.pt --expect "$$ref"

native-infer-verify: $(addprefix native-infer-verify., $(PT2_NATIVE_VERIFY_MODELS))

# The smaller subset that still verifies the DIRECTLY converted (raw,
# untransformed) native graph against the ATen reference, not only its
# canonicalized form -- see native-infer-verify's own doc above.
# mobilenetv2_050 alone carries this job, matching the JS side's own
# smaller-subset choice (loop_js.pt2.run --direct on fastvit_sa12).
PT2_MODELS_NATIVE_VERIFY_DIRECT := mobilenetv2_050

native-infer-verify-direct.%: PT2_MODEL = $*
native-infer-verify-direct.%: $(ATEN_GRAPH_REF) $(NATIVE_GRAPH)
	test -f $(PT2_MODEL_DIR)/$(PT2_MODEL).pt2 || $(MAKE) pt2.download PT2_MODEL=$*
	set -eux; ref=$$(mktemp); trap 'rm -f "$$ref"' EXIT; \
	$(ATEN_GRAPH_REF) $(PT2_MODEL_DIR)/$(PT2_MODEL).pt2 $(PT2_MODEL_DIR)/inputs.pt "$$ref"; \
	$(NATIVE_GRAPH) eval --pt2 $(PT2_MODEL_DIR)/$(PT2_MODEL).pt2 --input $(PT2_MODEL_DIR)/inputs.pt --expect "$$ref" --verbose

native-infer-verify-direct: $(addprefix native-infer-verify-direct., $(PT2_MODELS_NATIVE_VERIFY_DIRECT))

# Same direct-graph-vs-ATen check as native-infer-verify-direct above, but with
# `native_graph eval --arena`: intermediates come from a planned tensor arena
# (`?arena:Best_effort`) instead of release-only allocation. Everything else
# lives in in-process unit tests (test/native/eval_direct_arena_test.ml) against
# synthetic Graph_fixtures graphs; this is the one CI-wired check that runs the
# arena path over a real model against the real ATen reference, so a regression
# in the allocator, the witness or the mixed-mode copy shows up here even if a
# fixture-shaped case happens to miss it. `--arena` reports whether the arena
# was actually used or a Best_effort plan was declined (falling back to
# release-only, silently as far as `--expect` is concerned, since outputs are
# equal either way) -- the grep below fails the target on a decline, so a
# regression that makes the plan inadmissible for this model is caught here
# too, not just a wrong answer.
native-infer-verify-arena.%: PT2_MODEL = $*
native-infer-verify-arena.%: $(ATEN_GRAPH_REF) $(NATIVE_GRAPH)
	test -f $(PT2_MODEL_DIR)/$(PT2_MODEL).pt2 || $(MAKE) pt2.download PT2_MODEL=$*
	set -eux; ref=$$(mktemp); out=$$(mktemp); trap 'rm -f "$$ref" "$$out"' EXIT; \
	$(ATEN_GRAPH_REF) $(PT2_MODEL_DIR)/$(PT2_MODEL).pt2 $(PT2_MODEL_DIR)/inputs.pt "$$ref"; \
	$(NATIVE_GRAPH) eval --arena --pt2 $(PT2_MODEL_DIR)/$(PT2_MODEL).pt2 \
	  --input $(PT2_MODEL_DIR)/inputs.pt --expect "$$ref" >"$$out"; \
	cat "$$out"; \
	grep -q '^arena: used ' "$$out"

native-infer-verify-arena: $(addprefix native-infer-verify-arena., $(PT2_MODELS_NATIVE_VERIFY_DIRECT))

# Execute a TRANSFORMED graph and check it against the untransformed one. This
# is a make rule and not a cram golden for two reasons: a full inference is far
# too slow for the test suite, and the residual it reports is floating point, so
# pinning it as text would make the suite platform-dependent. What the cram
# pins instead is the transformed graph's STRUCTURE, which is exact.
#
# Both pipelines are checked, because they make different claims. The structural
# one claims only Identical and must agree bit-for-bit; --fold adds batch-norm
# folding, whose single Equivalent claim says "equal in exact arithmetic, rounds
# differently", so it is held to --atol instead. See
# the `.ai/` native transform design §3.
native-transform-verify.%: PT2_MODEL = $*
native-transform-verify.%: $(NATIVE_GRAPH)
	test -f $(PT2_MODEL_DIR)/$(PT2_MODEL).pt2 || $(MAKE) pt2.download PT2_MODEL=$*
	set -eux; \
	$(NATIVE_GRAPH) transform --verify \
		--pt2 $(PT2_MODEL_DIR)/$(PT2_MODEL).pt2 \
		--input $(PT2_MODEL_DIR)/inputs.pt; \
	$(NATIVE_GRAPH) transform --fold --verify \
		--pt2 $(PT2_MODEL_DIR)/$(PT2_MODEL).pt2 \
		--input $(PT2_MODEL_DIR)/inputs.pt; \
	$(NATIVE_GRAPH) transform --fold --verify-symbolic standard \
		--pt2 $(PT2_MODEL_DIR)/$(PT2_MODEL).pt2

native-transform-verify: $(addprefix native-transform-verify., $(PT2_NATIVE_VERIFY_MODELS))

# --- benchmark.*: permanent latency benchmarks, each isolating one component ---

# Wall/user/sys time + max RSS for one run of the smallest model (PT2_MODEL
# defaults to resnet18), via GNU time. Gives a fast latency signal on every
# push without waiting on the full `make inference` sweep across all 22
# models (20+ minutes).
benchmark.inference: pt2.download
	/usr/bin/time -v opam exec -- dune exec test/interp_run.exe -- \
		$(PT2_INFER_ARGS) --cram >/dev/null

# The pure-OCaml native engine's conv2d, on resnet18's first (smallest) real
# conv node - currently ~27s, which is why conv2d is excluded from the full
# ATen-vs-native comparison sweep (test/pt2_node_bridge_cram.t) and from
# pt2_op_native_walk_cram.t's real-scale walk. See the `.ai/` pt2 inference perf doc
# for the investigation this tracks regressions/improvements against.
# aten_spec_verify's default mode runs both ATen and native and compares
# them; ATen's share of the time is negligible here (ms, not s).
benchmark.native_conv2d:
	/usr/bin/time -v opam exec -- dune exec bin/aten_spec_verify.exe -- \
		test/data/resnet18/000_convolution_default.json >/dev/null

# Pixel hot-path baseline for the Region Foundation work. The executable warms
# each case, then prints 20-sample median wall time, GC words per output cell,
# and the exact fixed input-load/output-cell counts for an identity and add
# Kernel. Keep it outside normal validation: timing belongs to a controlled
# before/after comparison, not CI noise.
benchmark.region_pixel:
	opam exec -- dune exec bin/region_pixel_bench.exe

benchmark.region_compute:
	opam exec -- dune exec bin/region_compute_bench.exe

# --- profile.*: on-demand profiling of the native conv2d benchmark ---
#
# By default both instrument the same fixture benchmark.native_conv2d
# measures, so a profile run's hotspots map directly onto that number.
# Neither is part of `make build`/`runtest`/`benchmark.*` themselves: see
# bin/aten_spec_verify.ml and lib/native/dune for why each is safe to leave
# permanently available without costing the uninstrumented path anything
# (memtrace/landmarks linked in but idle) or, for landmarks, why it needs a
# separate build profile at all (measured ~2.3x slower even idle once
# `--auto`-instrumented — see the `.ai/` pt2 inference perf doc's landmarks
# section).
PROFILE_DIR := .profile
PROFILE_FIXTURE := test/data/resnet18/000_convolution_default.json

# Allocation profile: MEMTRACE self-gates at runtime (Memtrace.
# trace_if_requested), so this runs the same binary as benchmark.
# native_conv2d, no separate build. View with memtrace-viewer/
# memtrace-hotspot (see the memtrace skill).
profile.memtrace:
	mkdir -p $(PROFILE_DIR)
	MEMTRACE=$(PROFILE_DIR)/native_conv2d.ctf opam exec -- dune exec bin/aten_spec_verify.exe -- \
		$(PROFILE_FIXTURE) >/dev/null
	@echo "memtrace: wrote $(PROFILE_DIR)/native_conv2d.ctf"

# CPU-time/call-count profile: needs lib/native rebuilt under --profile
# landmarks (landmarks-ppx --auto); LANDMARKS=1 then starts profiling at
# aten_spec_verify's entry. Landmark's own at_exit hook prints the callgraph
# (a text table, by call count and cycles) to stderr once the run finishes —
# nothing to redirect here beyond the >/dev/null on stdout below. Unlike
# memtrace (which only samples allocations, so cost is independent of
# call count), *active* landmarks tracking times every single instrumented
# call/exit — on PROFILE_FIXTURE's default (802,816 output pixels, ~1.83B
# inner calls) that's minutes, not seconds (measured: killed after 2.5+ min
# still climbing). CI overrides PROFILE_FIXTURE to a tiny synthetic conv
# (test/data/profile/conv2d_small.json, same code path, ~0.05s) instead;
# override PROFILE_FIXTURE=... locally for anything in between.
profile.landmarks:
	LANDMARKS=1 opam exec -- dune exec --profile landmarks bin/aten_spec_verify.exe -- \
		$(PROFILE_FIXTURE) >/dev/null

build:
	opam exec -- dune build $(BUILD_OPTIONS)

format:
	opam exec -- dune fmt

# File-size regression check: no tracked .ml/.mli file over 1000 lines (tree
# check) and no file added by HEAD over 750 lines (new-file check), unless
# listed in scripts/file-size-exceptions.txt.
check.file-size:
	bash scripts/check-file-size.sh

# Loop freeze: no new Loop optimizer, vectorizer, block or vector-emitter file;
# the frozen set in scripts/loop-freeze-files.txt only goes down.
check.loop-freeze:
	bash scripts/check-loop-freeze.sh

# The Loop interpreter and the SSA lowering must fail the same way on the same
# plan; the suite is in test/ssa_bridge (ssa_failure_parity_test), run with its
# neighbours.
failure.parity.runtest:
	opam exec -- dune build @test/ssa_bridge/runtest

# The converter route's gate (Loop_lower.lower_structured then Ssa_of_loop,
# against the direct Ssa_lower_plan): over whole-graph bundles, bitwise under
# the SSA interpreter and against the Loop oracle at binary64 and ordered
# binary32 (neon, wasm, zve32f128 with contractions), the same contractions and
# vector decisions, the failure suite, and a rewritten program that must go
# red. The committed golden is test/ssa_route/route_test.ml's expect output;
# the refusal lines are the gap list. Hermetic, and part of `make runtest`.
ssa.route.runtest:
	opam exec -- dune build @test/ssa_route/runtest

# The same gate over every PT2_MODELS_CRAM bundle (the model's own constants,
# deterministic inputs), diffed against test/ssa_route/expected/<model>.expected.
# Single process, ~5 to 30 minutes per model: in no CI job and not in runtest.
# SSA_ROUTE_MODELS narrows the list. Needs `make pt2.download-cram`.
SSA_ROUTE_MODELS ?= $(PT2_MODELS_CRAM)
ssa.route.pt2.runtest: pt2.download-cram
	opam exec -- dune build test/ssa_route/ssa_route_pt2.exe
	for m in $(SSA_ROUTE_MODELS); do \
	  echo "== $$m" && \
	  ./_build/default/test/ssa_route/ssa_route_pt2.exe $(PT2_DIR)/$$m/$$m.pt2 \
	    | diff -u test/ssa_route/expected/$$m.expected - || exit 1; \
	done

# The performance row: planned binary32 kernels through the direct and the
# structured frontend, paired timing (3 warm-up, 15 kept pairs, Direct old and
# Structured new). Passes when outputs are bitwise equal in every pair and the
# decision is not a regression (the interval's upper end is not below 0).
# Timings are printed, never a golden; run on an otherwise idle host.
ssa.route.pt2.perf: pt2.download-cram
	opam exec -- dune build test/ssa_route/ssa_route_perf.exe
	for m in $(SSA_ROUTE_MODELS); do \
	  ./_build/default/test/ssa_route/ssa_route_perf.exe $(PT2_DIR)/$$m/$$m.pt2 || exit 1; \
	done

# The SSA-against-Loop row: the Loop emitter's kernel (old) against the
# structured planned SSA kernel (new), same numerics and target, same pairing
# and pass rule as ssa.route.pt2.perf.
ssa.loop.perf: pt2.download-cram
	opam exec -- dune build test/ssa_route/ssa_route_perf.exe
	rc=0; for m in $(SSA_ROUTE_MODELS); do \
	  ./_build/default/test/ssa_route/ssa_route_perf.exe $(PT2_DIR)/$$m/$$m.pt2 loop || rc=1; \
	done; exit $$rc

# The same pair as a per-invocation table: each kernel call timed inside the
# generated model, the worst invocations and the op classes by time lost.
ssa.loop.kernels: pt2.download-cram
	opam exec -- dune build test/ssa_route/ssa_route_perf.exe
	for m in $(SSA_ROUTE_MODELS); do \
	  ./_build/default/test/ssa_route/ssa_route_perf.exe $(PT2_DIR)/$$m/$$m.pt2 loop --kernels || exit 1; \
	done

# Exception ratchet: every exception declared in lib/ is listed in
# scripts/exceptions-allowlist.txt with a category; a walk exit should be an
# Err.Escape, so the escape-candidate ceiling only goes down.
check.exceptions:
	bash scripts/check-exceptions.sh

# Reference ratchet: tracked files outside .ai/ must not gain a file name inside
# .ai/, a reference to an untracked plan/tracker/census, or a numbered Gate or
# Stage, and the ceilings in scripts/doc-refs-ceiling.txt only go down.
check.doc-refs:
	bash scripts/check-doc-refs.sh

# Signature ratchet for domain-typed integers: every declaration in an in-scope
# .mli that mentions int must be allowlisted with a category, and the list only
# shrinks (tools/int_signatures). Also part of runtest.
check.int-signatures:
	opam exec -- dune build @tools/int_signatures/runtest

# Library index, read from the dune files: every lib/*/dune library opens with
# a comment whose first sentence is its role, and names are unique.
# `make libraries` lists name, dir, role and dependencies (tab separated);
# `make libraries LIBS="core expr"` filters. No design document is consulted.
libraries:
	@opam exec -- dune exec --no-print-directory tools/libraries/libraries.exe -- list . $(LIBS)

check.libraries:
	opam exec -- dune exec --no-print-directory tools/libraries/libraries.exe -- check .

# Variant-order check: a type marked (* @alphabetical *) keeps its constructors
# in lowercased byte order (tools/variant_order). Also part of runtest.
check.variant-order:
	opam exec -- dune build @tools/variant_order/runtest

# Whitespace/conflict-marker regression check: git's own diff-hygiene check
# against HEAD (trailing whitespace, a mixed tab/space indent the change
# introduced, an unresolved conflict marker). [check] below already runs
# this inline; named here so [precommit] can depend on it directly too.
check.whitespace:
	git diff --check HEAD

# Zanuda lint report (SARIF), run on the built .cmt files. Reports only; it
# exits 0 on findings. .zanuda disables teaching-oriented lints, and
# mutually_rec_types, which runs out of memory on this tree. The filesystem
# check (an .mli for every .ml) is off on the command line, as .zanuda cannot
# disable it: an .mli is written where it hides helpers behind a narrow surface,
# not for tests, executables or modules their siblings open. Findings accepted
# per file are `ignore <lint> <paths>` lines in .zanuda (a new file is not
# covered; a stale entry is listed after the summary once zanuda reports it). Vendored and
# scratch trees are dropped from the report, as is any file that is not tracked:
# generated sources (menhir, schema and ATen codegen) and the copies the JS
# mirrors make are fixed at their origin, not in the build tree. @check
# refreshes the typed annotations for native executables too: the default build
# can leave old bytecode .cmt files behind, making findings refer to outdated
# code.
# Zanuda starts with `dune describe workspace`, which evaluates every dune
# file, unlike a build. CI checks out no nested submodules, so opickle's test
# glob over its cpython/serde-pickle data would name a missing directory and
# fail the whole run; an empty directory satisfies it. Zanuda's stderr is long
# on success (one line per source it finds no .cmt for), so it goes to a file
# that is shown only when zanuda fails.
ZANUDA ?= zanuda
ZANUDA_SARIF ?= _build/zanuda.sarif
lint.zanuda: build
	opam exec -- dune build @check
	mkdir -p vendored/opickle/modules/serde-pickle/test/data
	opam exec -- $(ZANUDA) -no-check-filesystem -dir . -osarif $(ZANUDA_SARIF).all >/dev/null 2>$(ZANUDA_SARIF:.sarif=.err) \
	  || { cat $(ZANUDA_SARIF:.sarif=.err); exit 1; }
	git ls-files | jq -R . > $(ZANUDA_SARIF:.sarif=.tracked)
	jq --slurpfile tracked $(ZANUDA_SARIF:.sarif=.tracked) '.runs[0].results |= map(.ruleId as $$r | .locations[0].physicalLocation.artifactLocation.uri as $$u | select($$tracked | index($$u)) | select($$u | test("^(vendored|modules|experiments|ai|_ai_)/") | not))' $(ZANUDA_SARIF).all > $(ZANUDA_SARIF)
	@jq -r '.runs[0].results | group_by(.ruleId) | .[] | "\(length)\t\(.[0].ruleId)"' $(ZANUDA_SARIF)
	@grep 'matched no finding' $(ZANUDA_SARIF:.sarif=.err) || true

# The same report as file:line: rule: message, one finding per line.
lint.zanuda.list: lint.zanuda
	jq -r '.runs[0].results[] | "\(.locations[0].physicalLocation.artifactLocation.uri):\(.locations[0].physicalLocation.region.startLine): \(.ruleId): \(.message.text | split("\n")[0])"' $(ZANUDA_SARIF) > $(ZANUDA_SARIF:.sarif=.txt)

verify.pristine:
	@git_status=$$(git status --porcelain); \
	if [ -n "$$git_status" ]; then \
		echo "Git directory is not pristine. Modified or created files:"; \
		echo "$$git_status"; \
		exit 1; \
	fi

test:
	opam exec -- dune test

# NO_COLOR: --auto-promote bakes whatever a test prints straight into the
# committed golden. cmdliner and jsont both style their error text with raw
# ANSI escapes whenever $TERM looks color-capable, invisible in a terminal or
# in dune's own diff rendering but real bytes -- and byte-for-byte wrong
# against a headless CI run. See the `.ai/` testing strategy doc's "Promoting from an
# interactive shell" note; NO_COLOR forces the plain (uncolored) renderer so a
# promotion made from an interactive shell can't disagree with one made on a
# runner.
#
# TERM=dumb for the same reason: with a color-capable TERM cmdliner styles
# option names in bold (dune's cram strips the escapes, leaving them bare); with
# none it quotes them. Dune doesn't track the variable, so a cached run under
# another TERM hides the difference until CI.
runtest:
	TERM=dumb NO_COLOR=1 opam exec -- dune runtest --auto-promote

# Per-partition inline-test timing report + regression gate, over every
# (inline_tests) library in the project -- see
# scripts/inline-test-timing-report-all.sh and
# _ai_/lstm_scale_test_timing_notes.md. Split into best/js like
# runtest/js.runtest: js needs node and is heavier to build.
#
# Separate thresholds: js_of_ocaml is slower per-op than native (measured on
# lstm_scale_test.ml's shrunk fixture -- 6.7s native, 36s under node), so a
# shared threshold would either be too loose natively or too tight on js.
INLINE_TIMING_THRESHOLD_SECONDS := 15
INLINE_TIMING_THRESHOLD_SECONDS_JS := 60

inline-timing-report:
	opam exec -- scripts/inline-test-timing-report-all.sh best $(INLINE_TIMING_THRESHOLD_SECONDS)

inline-timing-report-js:
	opam exec -- scripts/inline-test-timing-report-all.sh js $(INLINE_TIMING_THRESHOLD_SECONDS_JS)

# Standalone recursion experiment.  These are committed backend-specific
# expectations rather than a native-vs-JS diff: the point is precisely that
# the compilers support different recursive call shapes.
TAILCALL_BUILD := _build/default/experiments/tailcall

tailcall.runtest:
	opam exec -- dune build --profile melange \
	  experiments/tailcall/jsoo/tailcall_probe.bc.js \
	  experiments/tailcall/jsoo_cps/tailcall_probe.bc.js \
	  @tailcall-melange
	@node $(TAILCALL_BUILD)/jsoo/tailcall_probe.bc.js 200000 \
	  > $(TAILCALL_BUILD)/actual.jsoo
	@diff -u experiments/tailcall/expected.jsoo $(TAILCALL_BUILD)/actual.jsoo
	@node $(TAILCALL_BUILD)/jsoo_cps/tailcall_probe.bc.js 200000 \
	  > $(TAILCALL_BUILD)/actual.jsoo-cps
	@diff -u experiments/tailcall/expected.jsoo-cps \
	  $(TAILCALL_BUILD)/actual.jsoo-cps
	@node $(TAILCALL_BUILD)/melange/output/experiments/tailcall/melange/tailcall_probe.js \
	  200000 > $(TAILCALL_BUILD)/actual.melange
	@diff -u experiments/tailcall/expected.melange \
	  $(TAILCALL_BUILD)/actual.melange
	@echo "tailcall: jsoo, jsoo CPS, and melange match their stack-safety contracts"

tailcall.js-benchmark:
	opam exec -- dune build --profile melange \
	  experiments/tailcall/jsoo_bench/tailcall_js_bench.bc.js \
	  @tailcall-bench-melange
	@echo "js_of_ocaml"
	node $(TAILCALL_BUILD)/jsoo_bench/tailcall_js_bench.bc.js 64 200000
	@echo "melange"
	node $(TAILCALL_BUILD)/melange_bench/output/experiments/tailcall/melange_bench/tailcall_js_bench.js \
	  64 200000

# The Expr tail-call conversion's (see `.ai/`) first probe: the
# evaluation-order oracle. Native, bytecode and jsoo build one shared source,
# js/probe/order_probe.ml, and each route's output is diffed against its own
# committed golden -- there is no cross-backend diff here, unlike
# jsoo.runtest, because the whole point is to record where backends are
# ALLOWED to differ (unspecified evaluation order), not to require agreement.
ORDER_PROBE_BUILD := _build/default/js

expr_order.runtest:
	opam exec -- dune build --profile melange \
	  js/probe/order_probe.exe js/probe/order_probe.bc \
	  js/jsoo/order_probe/order_probe.bc.js \
	  @expr-order-melange
	@$(ORDER_PROBE_BUILD)/probe/order_probe.exe \
	  > $(ORDER_PROBE_BUILD)/probe/order_probe.actual.native
	@diff -u js/probe/order_probe.expected.native \
	  $(ORDER_PROBE_BUILD)/probe/order_probe.actual.native
	@$(ORDER_PROBE_BUILD)/probe/order_probe.bc \
	  > $(ORDER_PROBE_BUILD)/probe/order_probe.actual.bytecode
	@diff -u js/probe/order_probe.expected.bytecode \
	  $(ORDER_PROBE_BUILD)/probe/order_probe.actual.bytecode
	@node $(ORDER_PROBE_BUILD)/jsoo/order_probe/order_probe.bc.js \
	  > $(ORDER_PROBE_BUILD)/jsoo/order_probe/order_probe.actual.jsoo
	@diff -u js/probe/order_probe.expected.jsoo \
	  $(ORDER_PROBE_BUILD)/jsoo/order_probe/order_probe.actual.jsoo
	@node $(ORDER_PROBE_BUILD)/melange/order_probe/output/js/melange/order_probe/order_probe.js \
	  > $(ORDER_PROBE_BUILD)/melange/order_probe/order_probe.actual.melange
	@diff -u js/probe/order_probe.expected.melange \
	  $(ORDER_PROBE_BUILD)/melange/order_probe/order_probe.actual.melange
	@echo "expr_order: native, bytecode, jsoo and melange each match their own golden"

# The tail-call conversion's plain-value probe (see `.ai/`'s
# implementation plan): unlike expr_order.runtest above, this one checks
# cross-backend AGREEMENT (native is the golden, jsoo and Melange are each
# diffed against it), because none of probe_expr.ml's cases are
# order-sensitive -- that is exactly what order_probe.ml exists to isolate.
EXPR_PROBE_BUILD := _build/default/js

expr_probe.runtest:
	opam exec -- dune build --profile melange \
	  js/probe/probe_expr.exe \
	  js/jsoo/probe_expr/probe_expr.bc.js \
	  @expr-probe-melange
	@$(EXPR_PROBE_BUILD)/probe/probe_expr.exe \
	  > $(EXPR_PROBE_BUILD)/probe/probe_expr.actual.native
	@node $(EXPR_PROBE_BUILD)/jsoo/probe_expr/probe_expr.bc.js \
	  > $(EXPR_PROBE_BUILD)/jsoo/probe_expr/probe_expr.actual.jsoo
	@diff -u $(EXPR_PROBE_BUILD)/probe/probe_expr.actual.native \
	  $(EXPR_PROBE_BUILD)/jsoo/probe_expr/probe_expr.actual.jsoo
	@node $(EXPR_PROBE_BUILD)/melange/probe_expr/output/js/melange/probe_expr/probe_expr.js \
	  > $(EXPR_PROBE_BUILD)/melange/probe_expr/probe_expr.actual.melange
	@diff -u $(EXPR_PROBE_BUILD)/probe/probe_expr.actual.native \
	  $(EXPR_PROBE_BUILD)/melange/probe_expr/probe_expr.actual.melange
	@echo "expr_probe: jsoo and melange match native"

# The deep-isolated-Expr gate: probe_expr.ml's [--deep] mode, run
# only against jsoo and Melange -- never native, whose [Eval.value] is still
# ordinary recursion and would genuinely overflow on the depth-200,000
# Value/Bool cases this checks against closed forms. Each route's own exit
# code is the gate (probe_expr.ml exits nonzero on any mismatch), not a diff
# against a golden: unlike expr_probe.runtest above, there is no native run
# to diff against here.
expr_probe.deep-runtest:
	opam exec -- dune build --profile melange \
	  js/jsoo/probe_expr/probe_expr.bc.js \
	  @expr-probe-melange
	node $(EXPR_PROBE_BUILD)/jsoo/probe_expr/probe_expr.bc.js --deep
	node $(EXPR_PROBE_BUILD)/melange/probe_expr/output/js/melange/probe_expr/probe_expr.js --deep
	@echo "expr_probe.deep: jsoo and melange both survive and check out at depth 200000"

# The tail-call conversion's correctness harness (see
# test/expr_bench/corpus.ml and .ai/): every candidate in
# Corpus.candidate_evaluators against the reference evaluator, on every
# applicable case, plus one deep smoke case the reference evaluator is never
# asked to run. Each route's own exit code is the gate -- expr_bench_run.ml
# exits nonzero on any mismatch.
EXPR_BENCH_BUILD := _build/default/test/expr_bench

expr_bench.runtest:
	opam exec -- dune build --profile melange \
	  test/expr_bench/jsoo/expr_bench_run.bc.js \
	  @expr-bench-melange
	node $(EXPR_BENCH_BUILD)/jsoo/expr_bench_run.bc.js
	node $(EXPR_BENCH_BUILD)/melange/output/test/expr_bench/melange/expr_bench_run.js

# Same two routes, [--bench] mode: Sys.time over the shallow corpus plus a
# couple of above-frontier deep_chain depths, reference included on the
# corpus but candidates only on the deep depths (see expr_bench_run.ml).
# Manual, not part of runtest/js.runtest -- a timing report, not a gate.
expr_bench.js-benchmark:
	opam exec -- dune build --profile melange \
	  test/expr_bench/jsoo/expr_bench_run.bc.js \
	  @expr-bench-melange
	@echo "js_of_ocaml"
	node $(EXPR_BENCH_BUILD)/jsoo/expr_bench_run.bc.js --bench
	@echo "melange"
	node $(EXPR_BENCH_BUILD)/melange/output/test/expr_bench/melange/expr_bench_run.js --bench

# JavaScript backends. Deliberately outside `runtest`, same reasoning as
# pt2.runtest: linking js_of_ocaml on every local test run is not worth it, and
# these need node. See the `.ai/` js backends design.
#
# The comparison is always between two runs of ONE program: native_probe.exe
# against node's native_probe.bc.js. There is no golden file to promote -- the
# native binary IS the golden, so the two cannot drift apart independently.

JS_BUILD := _build/default/js

# The tier-1 fixture, copied out of the models submodule by a rule in
# js/probe/dune. Both sides of the diff are handed the same path.
JS_MODEL_JSON := $(JS_BUILD)/probe/model.json

jsoo.build:
	opam exec -- dune build js/probe js/jsoo js/pt2_safetensors_js js/run

jsoo.runtest: jsoo.build
	@$(JS_BUILD)/probe/native_probe.exe $(JS_MODEL_JSON) > $(JS_BUILD)/native.txt
	@node $(JS_BUILD)/jsoo/native_probe.bc.js $(JS_MODEL_JSON) > $(JS_BUILD)/jsoo.txt
	@diff -u $(JS_BUILD)/native.txt $(JS_BUILD)/jsoo.txt \
	  && echo "jsoo: output matches native ($$(wc -l < $(JS_BUILD)/native.txt) lines)"

# Inline expect tests under node. Complementary to the probe above, not a
# duplicate of it: the probe diffs two runs of one program, so it answers "do
# the backends agree" but never "is the answer right", while these carry the
# same committed goldens the native suites do. The runtest-js alias comes from
# the root dune -- without it these would attach to `runtest` and every
# `make runtest` would start linking js_of_ocaml.

jsoo.inline-runtest:
	NO_COLOR=1 opam exec -- dune build @runtest-js

# Tier 2: open a real .pt2, lower it, run inference, diff native against node.
# Outside js.runtest for the same reason as pt2.runtest -- it needs downloaded
# weights. Guards BOTH inputs, because a partial extraction or a half-restored
# cache would otherwise sail past the check and fail later as a bare filesystem
# error, losing the fix-it hint that is the whole point of checking up front.
#
# mobilenet_v3_small rather than the resnet18 used elsewhere: measured natively
# it is 10s and 99MB against resnet18's 86s and 241MB
# (the `.ai/` native inference verify doc), and node multiplies whatever the native cost
# is -- ~4.9x when this was written. Never point this at a PT2_MODELS_VIT entry
# larger than vit_b_*: vit_l_16/vit_l_32 are ~1.15GB each, and nothing has
# measured node/jsoo actually handling a Pt2_archive read anywhere near
# Pt2_archive.max_file_bytes -- see lib/pt2/pt2_archive.ml.

JS_PT2_MODEL := mobilenetv2_050
JS_PT2_DIR := $(PT2_DIR)/$(JS_PT2_MODEL)
JS_PT2_ARCHIVE := $(JS_PT2_DIR)/$(JS_PT2_MODEL).pt2
JS_PT2_INPUT := $(JS_PT2_DIR)/inputs.pt

# The same model with its weights from the pinned Hub checkpoint instead of the
# .pt2. The golden is native: it fetches (and checks) the checkpoint into
# $(HF_HUB_CACHE), prints its path, and runs from that file. Node downloads the
# checkpoint itself, through hf-hub's JavaScript driver into the same cache, and
# its output is diffed against the golden. Needs the network once, or a warm
# cache. Outside js.runtest like jsoo.pt2.runtest.
JS_SAFETENSORS_MODEL_DIR := $(PT2_JSON_MODELS_DIR)/$(JS_PT2_MODEL)
JS_SAFETENSORS_PROBE := $(JS_BUILD)/pt2_safetensors_js/safetensors_probe.bc.js

# The native golden alone; node and the browser are diffed against it.
jsoo.safetensors.golden: jsoo.build
	@test -f $(JS_PT2_INPUT) || { \
		echo "$@: missing $(JS_PT2_INPUT) -- run 'make pt2.download PT2_MODEL=$(JS_PT2_MODEL)' first" >&2; \
		exit 1; \
	}
	@ckpt=$$($(JS_BUILD)/probe/safetensors_path.exe $(JS_SAFETENSORS_MODEL_DIR)) && \
	$(JS_BUILD)/probe/pt2_probe.exe --safetensors $(JS_SAFETENSORS_MODEL_DIR) $$ckpt $(JS_PT2_INPUT) \
	  > $(JS_BUILD)/safetensors_native.txt

jsoo.safetensors.runtest: jsoo.safetensors.golden
	@node js/pt2_safetensors_js/node_run.cjs $(JS_SAFETENSORS_PROBE) $(JS_SAFETENSORS_MODEL_DIR) $(JS_PT2_INPUT) \
	  > $(JS_BUILD)/safetensors_jsoo.txt
	@diff -u $(JS_BUILD)/safetensors_native.txt $(JS_BUILD)/safetensors_jsoo.txt \
	  && echo "jsoo: $(JS_PT2_MODEL) safetensors inference matches native ($$(wc -l < $(JS_BUILD)/safetensors_native.txt) lines)"
	@sed 1d $(JS_BUILD)/safetensors_native.txt | grep -v '^checkpoint-bytes\|^archive-bytes' > $(JS_BUILD)/safetensors_native.body; \
	$(JS_BUILD)/probe/pt2_probe.exe $(JS_PT2_ARCHIVE) $(JS_PT2_INPUT) | sed 1d | grep -v '^archive-bytes' > $(JS_BUILD)/pt2_native.body; \
	diff -u $(JS_BUILD)/pt2_native.body $(JS_BUILD)/safetensors_native.body \
	  && echo "jsoo: $(JS_PT2_MODEL) safetensors outputs equal the .pt2's"

# The same checkpoint download and inference in a real browser (Chromium via
# playwright): hf-hub's JavaScript driver over Fetch and Web Crypto, through its
# example metadata proxy to the live Hub, then the probe on the bytes. The page's
# console output must equal the native golden. Needs the playwright browser like
# wasm.browser.runtest, and the network.
safetensors.browser.runtest: jsoo.safetensors.golden
	cd web && PLAYWRIGHT_BROWSERS_PATH="$(abspath web/.playwright-browsers)" \
	  node scripts/safetensors-browser-check.mjs $(CURDIR)/$(JS_SAFETENSORS_PROBE) \
	  $(CURDIR)/$(JS_SAFETENSORS_MODEL_DIR) $(CURDIR)/$(JS_PT2_INPUT) $(CURDIR)/$(JS_BUILD)/safetensors_native.txt

jsoo.pt2.download:
	$(MAKE) pt2.download PT2_MODEL=$(JS_PT2_MODEL)

# Cache vars for the javascript workflow, deliberately a DIFFERENT key and a
# DIFFERENT glob from pt2.vars. That one covers every model CI has downloaded
# this release; this one covers a single model. Sharing the key would be a
# silent, permanent regression rather than a failure: caches are immutable once
# saved, so whichever workflow reached a cold key first would save its own
# contents there, and a one-model archive stored under the all-models key makes
# every later save a no-op and every ci.yml run re-download the rest.
#
# No model-list hash here, unlike PT2_MODELS_HASH: the key names the one model
# it holds, so changing JS_PT2_MODEL already changes the key.
jsoo.pt2.vars:
	@echo "jsoo_pt2_zip_glob=$(PT2_DIR)/$(JS_PT2_MODEL)/*.zip"
	@echo "jsoo_pt2_cache_key=pt2-jsoo-functional-$(PT2_RELEASE)-v$(PT2_MANIFEST_VERSION)-$(JS_PT2_MODEL)"
	@echo "jsoo_pt2_cache_restore_key=pt2-jsoo-functional-$(PT2_RELEASE)-v$(PT2_MANIFEST_VERSION)-"

jsoo.pt2.runtest: jsoo.build
	@for f in $(JS_PT2_ARCHIVE) $(JS_PT2_INPUT); do \
		test -f $$f || { \
			echo "jsoo.pt2.runtest: missing $$f -- run 'make pt2.download PT2_MODEL=$(JS_PT2_MODEL)' first" >&2; \
			exit 1; \
		}; \
	done
	@$(JS_BUILD)/probe/pt2_probe.exe $(JS_PT2_ARCHIVE) $(JS_PT2_INPUT) \
	  > $(JS_BUILD)/pt2_native.txt
	@node $(JS_BUILD)/jsoo/pt2_probe.bc.js $(JS_PT2_ARCHIVE) $(JS_PT2_INPUT) \
	  > $(JS_BUILD)/pt2_jsoo.txt
	@diff -u $(JS_BUILD)/pt2_native.txt $(JS_BUILD)/pt2_jsoo.txt \
	  && echo "jsoo: $(JS_PT2_MODEL) inference matches native ($$(wc -l < $(JS_BUILD)/pt2_native.txt) lines)"

# Every sample of the same model through the PURE engine under node, checked
# against the rankings shipped in the release. A third thing, not a bigger
# jsoo.pt2.runtest: that target diffs the two backends against each other and
# would pass just as happily if both were wrong, while this one has an external
# reference and no native counterpart in the comparison.
#
# --strict is what makes it a gate: without it a top-5 disagreement only shows
# up in the printed report and the command still exits 0, which is the contract
# the interp_*_cram.t goldens rely on and is deliberately left alone.
#
# MANUAL. Not in runtest, js.runtest, or jsoo.pt2.runtest: ten inferences at the
# ~4.9x node multiplier is minutes, against ~45s for the one-image differential.
# Depending on the download IS safe here, unlike pt2.runtest -- there is no cram
# and no --auto-promote, so unzip -o refreshing mtimes costs nothing.

JS_PT2_RUN_ARGS = $(JS_PT2_ARCHIVE) $(JS_PT2_DIR)/inputs.pt \
	$(JS_PT2_DIR)/expected.json $(JS_PT2_DIR)/outputs.pt

jsoo.pt2.run: jsoo.pt2.download jsoo.build
	node $(JS_BUILD)/jsoo/pt2_run.bc.js $(JS_PT2_RUN_ARGS) --strict

# Every node of JS_PT2_MODEL (mobilenetv2_050 -- no Region-authored node, so
# only --nodes exercises anything new on it, design §4.5) through its own
# generated-JS kernel, checked bitwise against the interpreter (--shadow) and
# against the release's own ranking (--strict). Whole-graph-js-compile plan
# T5.2/T5.5. Reuses JS_PT2_MODEL's own already-downloaded/cached archive
# (jsoo.pt2.download, the SAME cache key jsoo.pt2.runtest uses) -- no new
# download plumbing. Tier 2: ~100s under node, the same order as
# jsoo.pt2.runtest's own step in the same CI job.
#
# Runs canonical (loop_js_pt2's default, see its own doc comment). The raw,
# directly-converted graph is exercised below (loop_js.node.pt2.direct.runtest,
# same model) rather than only manually on fastvit_sa12
# (loop_js.pt2.run's --direct), since JS_PT2_MODEL is cheap enough to pay for
# both forms on every push.
#
# --arena switches this one run's allocation to a planned tensor arena
# (?arena:Best_effort) instead of release-only, rather than adding a second
# ~100s pass with it off: outputs are bit-identical either way, so nothing
# else in this target's own checks (--shadow, --strict, node coverage) loses
# coverage by not also running release-only here -- that's what
# jsoo.pt2.runtest and loop_js.pt2.run already do. This is the jsoo/node
# counterpart of native-infer-verify-arena -- see
# the tensor arena design in .ai/.
loop_js.node.pt2.runtest: jsoo.pt2.download jsoo.build
	node $(JS_BUILD)/jsoo/loop_js_pt2/loop_js_pt2.bc.js $(JS_PT2_RUN_ARGS) \
	  --nodes --shadow --strict --arena

# Same model, same compiled-kernel/arena checks as above, but --direct: the
# raw, untransformed graph (415 nodes here, against canonical's 100 after
# DCE/fold) through Native_interp.run instead of .evaluate on
# Pipeline.canonical's output -- the jsoo/node counterpart of
# native-infer-verify-direct. loop_js.pt2.run's own --direct already covers
# this combination on fastvit_sa12, for its Region-authored ops, but stays
# MANUAL there because fastvit alone is minutes under node (see its own doc
# comment); JS_PT2_MODEL has none of those ops, and direct measured ~100s
# here, the same order as the canonical target above, so it is cheap enough
# for every push.
loop_js.node.pt2.direct.runtest: jsoo.pt2.download jsoo.build
	node $(JS_BUILD)/jsoo/loop_js_pt2/loop_js_pt2.bc.js $(JS_PT2_RUN_ARGS) \
	  --direct --nodes --shadow --strict --arena

# The whole model as ONE generated-JavaScript entry call over prepared arena
# pools (Loop_bundle_exec) on the raw graph, --shadow requiring every output to
# be bitwise equal to Eval_direct.run's per-node result. Dominated by that
# reference run (~90s); the bundle's own prepare/run times go to stderr.
loop_js.bundle.pt2.runtest: jsoo.pt2.download jsoo.build
	node $(JS_BUILD)/jsoo/loop_js_pt2/loop_js_pt2.bc.js $(JS_PT2_RUN_ARGS) \
	  --bundle --shadow --strict

# The whole model through the structured SSA backend's generated JavaScript
# (js/jsoo/ssa_js_pt2, over the ordinary libraries): each invocation's kernel is
# made by the SSA pipeline instead of the Loop emitter, run in-process under node
# in one entry call, every output bitwise equal to Eval_direct.run's (--reference)
# and the ranking equal to the release's. The JavaScript emitter refuses vectors
# and binary32, so `planned` here is the scalar binary64 plan. Dominated by that
# reference run (~90s per pipeline).
loop_js.bundle.pt2.ssa.runtest: jsoo.pt2.download jsoo.build
	for p in $(SSA_PIPELINES); do \
	  echo "== $(JS_PT2_MODEL) (ssa $$p)" && \
	  node $(JS_BUILD)/jsoo/ssa_js_pt2/ssa_js_pt2.bc.js $(JS_PT2_RUN_ARGS) \
	    --shadow --reference --strict --ssa=$$p || exit 1; \
	done

# The same two through the Native4D dialect (see c.pt2.native4d.runtest): the
# model after the canonical passes and the four-axis lowering, every output
# bitwise equal to Eval_direct4.run's. The Loop runner shadows Eval_direct
# directly and takes no --reference; the SSA runner's --reference selects that
# independent evaluator over a Loop-bundle shadow. Neither poisons: the JS
# executor has no workspace fill.
loop_js.bundle.pt2.native4d.runtest: jsoo.pt2.download jsoo.build
	node $(JS_BUILD)/jsoo/loop_js_pt2/loop_js_pt2.bc.js $(JS_PT2_RUN_ARGS) \
	  --bundle --dialect=native4d --shadow --strict

loop_js.bundle.pt2.native4d.ssa.runtest: jsoo.pt2.download jsoo.build
	for p in $(SSA_PIPELINES); do \
	  echo "== $(JS_PT2_MODEL) (native4d, ssa $$p)" && \
	  node $(JS_BUILD)/jsoo/ssa_js_pt2/ssa_js_pt2.bc.js $(JS_PT2_RUN_ARGS) \
	    --dialect=native4d --shadow --reference --strict --ssa=$$p || exit 1; \
	done

# The bundle against the matched per-node baseline (same graph, constants and
# input, every node its own generated-JS kernel): prepare, cold and warm run
# times, source size and pool sizes to stderr. Depends on the verification
# target, so nothing is timed that has not first matched bitwise. MANUAL: no
# speed assertion, so no CI job -- CI's noise would not be a correctness signal.
loop_js.bundle.pt2.bench: loop_js.bundle.pt2.runtest
	node $(JS_BUILD)/jsoo/loop_js_pt2/loop_js_pt2.bc.js $(JS_PT2_RUN_ARGS) \
	  --bundle --baseline --strict

# The whole-model verification through GENERATED JAVASCRIPT (not just the
# reference path jsoo.pt2.run/jsoo.pt2.runtest exercise): a real model's
# Region-authored nodes (RmsNorm/LayerNorm/Softmax/Sdpa/Lstm) run through
# Loop_js_exec-compiled JavaScript, in-process, checked against the
# release's own results.json.
#
# fastvit_sa12, not JS_PT2_MODEL: it is the smallest model in PT2_MODELS_CRAM
# with an SDPA node (a pure-CNN model like mobilenetv2_050 has ZERO
# Region-authored nodes and would exercise nothing new). Already downloaded
# by pt2.download-cram, so this needs no separate download plumbing of its
# own -- if it is missing, `make pt2.download-cram` fetches it same as every
# other PT2_MODELS_CRAM entry.
#
# ONE sample only ([Infer_report]'s own [~max_samples]), and MANUAL --
# further from CI than jsoo.pt2.run itself: one fastvit_sa12 sample measured
# at ~103s through the native evaluator, so even a single sample under node
# is minutes, and results.json holds ten.
#
# --direct: canonical (Pipeline.canonical's output) is loop_js_pt2's DEFAULT
# as of 2026-09-23 -- this target opts back into the raw, untransformed
# graph so the direct PT2-to-Native conversion path stays exercised
# end-to-end on at least one model, not only its canonicalized result.
# fastvit_sa12 alone carries that job; loop_js.node.pt2.runtest below (and
# every other PT2_MODELS_CRAM model, verified manually) runs canonical.
LOOP_JS_PT2_MODEL := fastvit_sa12
LOOP_JS_PT2_DIR := $(PT2_DIR)/$(LOOP_JS_PT2_MODEL)
LOOP_JS_PT2_RUN_ARGS = $(LOOP_JS_PT2_DIR)/$(LOOP_JS_PT2_MODEL).pt2 \
	$(LOOP_JS_PT2_DIR)/inputs.pt $(LOOP_JS_PT2_DIR)/expected.json \
	$(LOOP_JS_PT2_DIR)/outputs.pt

loop_js.pt2.run: jsoo.build
	@test -f $(LOOP_JS_PT2_DIR)/$(LOOP_JS_PT2_MODEL).pt2 || \
	  $(MAKE) pt2.download PT2_MODEL=$(LOOP_JS_PT2_MODEL)
	node $(JS_BUILD)/jsoo/loop_js_pt2/loop_js_pt2.bc.js \
	  $(LOOP_JS_PT2_RUN_ARGS) --strict --direct

# Cache vars for LOOP_JS_PT2_MODEL, same shape as jsoo.pt2.vars and for the
# same reason (a dedicated key, not pt2.vars' all-models one) -- needed
# because, unlike loop_js.pt2.run above, the two fast targets below ARE
# wired into CI (ci.yml), so a cold run must not re-download this model's
# 96MB zip on every push.
loop_js.pt2.vars:
	@echo "loop_js_pt2_zip_glob=$(PT2_DIR)/$(LOOP_JS_PT2_MODEL)/*.zip"
	@echo "loop_js_pt2_cache_key=pt2-loop-js-functional-$(PT2_RELEASE)-v$(PT2_MANIFEST_VERSION)-$(LOOP_JS_PT2_MODEL)"
	@echo "loop_js_pt2_cache_restore_key=pt2-loop-js-functional-$(PT2_RELEASE)-v$(PT2_MANIFEST_VERSION)-"

loop_js.pt2.download:
	$(MAKE) pt2.download PT2_MODEL=$(LOOP_JS_PT2_MODEL)

# The FAST counterpart of loop_js.pt2.run: no --shadow, so
# Loop_node_executor's default (shadow:false,
# js/jsoo/loop_js_exec_js/loop_node_executor.ml) trusts each compiled kernel
# directly instead of also running the reference interpreter and comparing
# bitwise. Verified only by --strict's ranking check against the release,
# not per-node -- loop_js.pt2.run (WITH --shadow) stays the bitwise-verified,
# MANUAL counterpart.
#
# This is what makes fastvit_sa12 affordable here at all: measured at ~25s
# (canonical) / ~15s (direct) once the shadow double-run is removed, against
# "did not finish in 300s" with it on -- see
# the whole-model JS design in .ai/. Region-authored ops
# (RmsNorm/LayerNorm/Softmax/Sdpa) get no other CI coverage under generated
# JS: mobilenetv2_050 (loop_js.node.pt2.runtest) has none.
loop_js.node.pt2.fast.runtest: loop_js.pt2.download jsoo.build
	node $(JS_BUILD)/jsoo/loop_js_pt2/loop_js_pt2.bc.js \
	  $(LOOP_JS_PT2_RUN_ARGS) --nodes --strict --arena

# Same, --direct (the raw, untransformed graph) -- the fastvit_sa12 sibling
# of loop_js.node.pt2.direct.runtest above.
loop_js.node.pt2.fast.direct.runtest: loop_js.pt2.download jsoo.build
	node $(JS_BUILD)/jsoo/loop_js_pt2/loop_js_pt2.bc.js \
	  $(LOOP_JS_PT2_RUN_ARGS) --direct --nodes --strict --arena

# Melange lives behind `--profile melange` so that `dune build` and `make build`
# never compile it -- a melange.emit stanza is otherwise attached to @all and
# would drag the whole JS toolchain into every ordinary build.
#
# The melange probe covers only the pure half of the engine (walk_core + core);
# Bigarray and Jsont_bytesrw are out of reach, so it is diffed against
# subset_probe.exe rather than native_probe.exe. Both sides are still one
# program built two ways.
#
# melange.build.scaffold is the floor: shim + fmt + jsont_base, no probe. It is
# what to run when diagnosing whether a melange failure is in the vendored
# libraries or in what sits on top of them.

MEL_OUT := _build/default/js/melange/output/js/melange

melange.build:
	opam exec -- dune build --profile melange @melange

melange.build.scaffold:
	opam exec -- dune build --profile melange @melange-scaffold

melange.runtest: melange.build
	@opam exec -- dune build js/probe/subset_probe.exe
	@_build/default/js/probe/subset_probe.exe > _build/default/js/subset_native.txt
	@node $(MEL_OUT)/subset_probe.js > _build/default/js/subset_melange.txt
	@diff -u _build/default/js/subset_native.txt _build/default/js/subset_melange.txt \
	  && echo "melange: output matches native ($$(wc -l < _build/default/js/subset_native.txt) lines)"

# The build-side aggregate, mirroring js.runtest. Composed of the two existing
# build targets rather than a bare `dune build js`, which would defeat the
# profile gate that keeps melange.emit off @all.
js.build: jsoo.build melange.build

# The Loop IR's generated-code gate: the emitted JavaScript, run under node,
# must print what the Loop interpreter says the same program does. Needs node,
# so it is not part of `runtest`; a dune alias of its own (not `runtest-js`,
# which is the inline-test alias) keeps the two selectable separately.
loop.js.runtest:
	NO_COLOR=1 opam exec -- dune build @test/loop_ir/loop-js-gate

js.runtest: jsoo.runtest jsoo.inline-runtest melange.runtest loop.js.runtest

# The Wasm backend (lib/wasm_ir, Loop_wasm): the op table and a structural
# fixture executed under node, then every Loop_check fixture and the op sweep
# run through the emitted module under node (test/loop_wasm). Needs node, so it
# is outside `runtest`; MLTORCH_WASM enables the node-backed suites, and a
# missing node fails them. The pure expect suites (module bytes and digests)
# also run under js_of_ocaml here, so native and 32-bit-int output must agree.
wasm.runtest: wasm.toolchain
	MLTORCH_WASM=1 MLTORCH_WASI_SYSROOT="$(WASI_SYSROOT)" NO_COLOR=1 opam exec -- dune build --force \
	  @test/wasm_ir/runtest @test/wasm_ir/runtest-js \
	  @test/loop_wasm/runtest @test/loop_wasm_vector/runtest @test/loop_native4d_wasm/runtest \
	  @test/ssa_projection/wasm/runtest @test/ssa_fuzz_wasm/runtest \
	  @test/loop_ir/runtest-js

# The wasm32 C library and compiler runtime the C-to-Wasm baseline links with:
# the installed Clang and wasm-ld already target wasm32 but ship no libc, so
# stock generated C stops at math.h. WASI_SYSROOT is the usr directory holding
# include/wasm32-wasi and lib/wasm32-wasi: where the Debian packages wasi-libc
# and libclang-rt-<N>-dev-wasm32 install (WASI_SYSROOT=/usr after an apt
# install, as CI does), or where scripts/wasi-sysroot-userland.sh unpacks them
# without root. A missing library is an error, never a skip.
WASI_SYSROOT ?= $(CURDIR)/.toolchains/wasi/root/usr

wasm.toolchain:
	@if [ ! -f "$(WASI_SYSROOT)/include/wasm32-wasi/math.h" ]; then \
	  echo "wasm toolchain: no wasm32 libc under $(WASI_SYSROOT); unpacking it"; \
	  scripts/wasi-sysroot-userland.sh .toolchains/wasi && \
	  test -f "$(WASI_SYSROOT)/include/wasm32-wasi/math.h"; \
	fi

# The Wasm backend generated AND run inside the JavaScript build of the compiler
# (js/loop_wasm_host): the in-process host's fixtures under node, the
# promise-based preparation path, and the node-vs-jsoo agreement of the
# generated module. wasm.jsoo.pt2.runtest runs one real model (JS_PT2_MODEL,
# already downloaded for jsoo.pt2.runtest) through the JS build with --strict
# and warm repeats on one instance, and requires the module it emitted to be
# byte-identical (same digest) to the native compiler's.
wasm.jsoo.runtest:
	NO_COLOR=1 opam exec -- dune build @js/loop_wasm_host/test/runtest-js \
	  @js/loop_wasm_host/test/wasm-jsoo-gate

wasm.jsoo.pt2.runtest: jsoo.pt2.download
	opam exec -- dune build js/jsoo/loop_wasm_pt2_js/loop_wasm_pt2_js.bc.js bin/loop_wasm_pt2.exe
	cd $(JS_PT2_DIR) && \
	  node $(CURDIR)/_build/default/js/jsoo/loop_wasm_pt2_js/loop_wasm_pt2_js.bc.js \
	    $(JS_PT2_MODEL).pt2 inputs.pt expected.json outputs.pt --strict --repeat=3 --samples=1 \
	    | grep '^module identity' > $(CURDIR)/_build/wasm_jsoo.identity && \
	  $(CURDIR)/$(WASM_PT2_EXE) $(JS_PT2_MODEL).pt2 inputs.pt expected.json outputs.pt --reference --samples=1 \
	    2>/dev/null | grep '^module identity' > $(CURDIR)/_build/wasm_native.identity
	diff -u _build/wasm_native.identity _build/wasm_jsoo.identity
	@echo "wasm jsoo: $(JS_PT2_MODEL) generated in JavaScript, byte-identical to the native module, ranking verified"

# The Wasm backend in a real browser (Chromium via playwright): the fixtures
# generated in the page by the JavaScript build of the compiler and compiled
# through the promise API, a real model generated natively (loop_wasm_pt2
# --export) and run in the page twice on one instance with a dirty workspace,
# outputs byte-identical to node's, and the deployment limits (a CSP without
# 'wasm-unsafe-eval' is a typed compile error). Needs the playwright browser
# (`cd web && npm ci && npm run install:chromium`); its system libraries come
# with the devcontainer image.

wasm.browser.runtest: jsoo.pt2.download
	opam exec -- dune build js/loop_wasm_host/test/browser_probe.bc.js bin/loop_wasm_pt2.exe
	cd $(JS_PT2_DIR) && $(CURDIR)/$(WASM_PT2_EXE) $(JS_PT2_MODEL).pt2 inputs.pt expected.json outputs.pt \
	  --samples=1 --reference --export=$(CURDIR)/_build/wasm_export
	cd $(JS_PT2_DIR) && $(CURDIR)/$(WASM_PT2_EXE) $(JS_PT2_MODEL).pt2 inputs.pt expected.json outputs.pt \
	  --samples=1 --simd --export=$(CURDIR)/_build/wasm_export_simd
	cd web && PLAYWRIGHT_BROWSERS_PATH="$(abspath web/.playwright-browsers)" \
	  node scripts/wasm-browser-check.mjs $(CURDIR)/_build/default/js/loop_wasm_host/test/browser_probe.bc.js \
	  $(CURDIR)/_build/wasm_export $(CURDIR)/_build/wasm_export_simd

# The whole-model Wasm backend (Loop_bundle_wasm, lib/loop_wasm_exec) on real
# downloaded models, under node. wasm.pt2.runtest is the gate: every CI model
# (the same set as c.pt2.runtest) through model_run with every graph output
# bitwise equal to the per-node reference (--shadow), the release ranking
# (--strict) and the workspace and outputs poisoned first so a read of stale
# memory shows. There is no fallback in this backend, so a model that runs has
# every scheduled invocation generated. wasm.pt2.run is fastvit_sa12 alone
# (Region-authored ops; the reference alone is ~100s), manual. wasm.pt2.bench
# runs the schedule repeatedly on one instance and reports the phases.
WASM_PT2_EXE = _build/default/bin/loop_wasm_pt2.exe

# The whole-model target family shared by the C and Wasm backends, written once.
# PT2_BACKEND takes the backend name (c|wasm), the NAME of its executable
# variable, and its model list as unexpanded text, so the generated recipes keep
# the same $(...) references a hand-written rule would. Inside the template a
# make variable is $$(X) and a shell variable $$$$m. Per backend it makes:
#   pt2.exe              build the executable
#   pt2.runtest          every model, bitwise against the reference (--shadow),
#                        the release ranking (--strict), workspace poisoned
#   pt2.perf             the default policy within the frozen tolerance
#                        (--shadow-numeric, see c.pt2.perf)
#   pt2.ssa.runtest      the same through the structured SSA backend, every
#                        pipeline in SSA_PIPELINES (see c.pt2.ssa.runtest)
#   pt2.ssa.perf         the planned pipeline under the default policy
#   pt2.native4d.runtest, pt2.native4d.ssa.runtest
#                        the Native4D dialect on NATIVE4D_PT2_MODEL (see
#                        c.pt2.native4d.runtest)
#   pt2.run              fastvit_sa12 alone, manual
# pt2.bench and the san/simd/c variants differ between backends and stay written
# out beside the backend that has them.
# $(PT2_BACKSLASH) is one backslash: $(call) collapses a backslash-newline in a
# template body, which would join the recipe lines, so the template ends its
# continuation lines with the variable instead.
PT2_BACKSLASH := $(patsubst %x,%,\x)
define PT2_BACKEND
$(1).pt2.exe:
	opam exec -- dune build bin/loop_$(1)_pt2.exe

$(1).pt2.runtest: $(1).pt2.exe
	for m in $(3); do $(PT2_BACKSLASH)
	  $$(MAKE) pt2.download PT2_MODEL=$$$$m && $(PT2_BACKSLASH)
	  (cd $$(PT2_DIR)/$$$$m && echo "== $$$$m" && $$(CURDIR)/$$($(2)) $$$$m.pt2 inputs.pt expected.json outputs.pt --reference --strict --shadow --poison --samples=1) || exit 1; $(PT2_BACKSLASH)
	done

$(1).pt2.perf: $(1).pt2.exe
	for m in $(3); do $(PT2_BACKSLASH)
	  $$(MAKE) pt2.download PT2_MODEL=$$$$m && $(PT2_BACKSLASH)
	  (cd $$(PT2_DIR)/$$$$m && echo "== $$$$m" && $$(CURDIR)/$$($(2)) $$$$m.pt2 inputs.pt expected.json outputs.pt --strict --shadow-numeric --poison --samples=1) || exit 1; $(PT2_BACKSLASH)
	done

$(1).pt2.ssa.runtest: $(1).pt2.exe
	for m in $(3); do $(PT2_BACKSLASH)
	  $$(MAKE) pt2.download PT2_MODEL=$$$$m && $(PT2_BACKSLASH)
	  for p in $$(SSA_PIPELINES); do $(PT2_BACKSLASH)
	    (cd $$(PT2_DIR)/$$$$m && echo "== $$$$m (ssa $$$$p)" && $$(CURDIR)/$$($(2)) $$$$m.pt2 inputs.pt expected.json outputs.pt --reference --strict --shadow --poison --samples=1 --ssa=$$$$p) || exit 1; $(PT2_BACKSLASH)
	  done; $(PT2_BACKSLASH)
	done

$(1).pt2.ssa.perf: $(1).pt2.exe
	for m in $(3); do $(PT2_BACKSLASH)
	  $$(MAKE) pt2.download PT2_MODEL=$$$$m && $(PT2_BACKSLASH)
	  (cd $$(PT2_DIR)/$$$$m && echo "== $$$$m (ssa planned)" && $$(CURDIR)/$$($(2)) $$$$m.pt2 inputs.pt expected.json outputs.pt --strict --shadow-numeric --poison --samples=1 --ssa=planned) || exit 1; $(PT2_BACKSLASH)
	done

$(1).pt2.native4d.runtest: $(1).pt2.exe
	$$(MAKE) pt2.download PT2_MODEL=$$(NATIVE4D_PT2_MODEL) && $(PT2_BACKSLASH)
	(cd $$(PT2_DIR)/$$(NATIVE4D_PT2_MODEL) && echo "== $$(NATIVE4D_PT2_MODEL) (native4d)" && $$(CURDIR)/$$($(2)) $$(NATIVE4D_PT2_MODEL).pt2 inputs.pt expected.json outputs.pt --dialect=native4d --reference --strict --shadow --poison --samples=1)

$(1).pt2.native4d.ssa.runtest: $(1).pt2.exe
	$$(MAKE) pt2.download PT2_MODEL=$$(NATIVE4D_PT2_MODEL) && $(PT2_BACKSLASH)
	for p in $$(SSA_PIPELINES); do $(PT2_BACKSLASH)
	  (cd $$(PT2_DIR)/$$(NATIVE4D_PT2_MODEL) && echo "== $$(NATIVE4D_PT2_MODEL) (native4d, ssa $$$$p)" && $$(CURDIR)/$$($(2)) $$(NATIVE4D_PT2_MODEL).pt2 inputs.pt expected.json outputs.pt --dialect=native4d --reference --strict --shadow --poison --samples=1 --ssa=$$$$p) || exit 1; $(PT2_BACKSLASH)
	done

$(1).pt2.run: $(1).pt2.exe
	$$(MAKE) pt2.download PT2_MODEL=fastvit_sa12
	cd $$(PT2_DIR)/fastvit_sa12 && $$(CURDIR)/$$($(2)) fastvit_sa12.pt2 inputs.pt expected.json outputs.pt --reference --strict --shadow --poison --samples=1
endef

$(eval $(call PT2_BACKEND,wasm,WASM_PT2_EXE,$$(PT2_MODELS_CRAM) csatv2))

wasm.simd.pt2.runtest: wasm.pt2.exe
	for m in $(PT2_MODELS_CRAM) csatv2; do \
	  $(MAKE) pt2.download PT2_MODEL=$$m && \
	  (cd $(PT2_DIR)/$$m && echo "== $$m (simd)" && $(CURDIR)/$(WASM_PT2_EXE) $$m.pt2 inputs.pt expected.json outputs.pt --reference --simd --strict --shadow --poison --samples=1) || exit 1; \
	done

# Binary32 for every kernel (the Fp32_ordered policy): each CI model through
# generated C and Wasm, Loop and SSA kernels, within the frozen tolerance of the
# binary64 reference (--shadow-numeric, 1e-4), then every pair of fp32 engines
# exactly equal, unit by unit (the comparison tool's default between two fp32
# engines is exact). FP32_COMPARE_MODELS narrows the exact pairs, which run a
# full reference graph each.
FP32_COMPARE_MODELS ?= $(PT2_MODELS_CRAM)
FP32_PAIRS = loop-c-fp32:ssa-c-fp32 loop-c-fp32:loop-wasm-fp32 \
	loop-wasm-fp32:ssa-wasm-fp32
# The Rivet AArch64 engines refuse on any other host.
ifeq ($(shell uname -m),aarch64)
FP32_PAIRS += loop-c-fp32:rivet-fp32 \
	rivet-fp32:rivet-table-fp32 rivet-scanned-fp32:rivet-table-scanned-fp32 \
	rivet-fp32:rivet-fp32s
endif
# The two halves are separate targets so CI can run them as separate jobs; run
# here in sequence, since model.compare's dune build must not race the other's.
fp32.pt2.runtest:
	$(MAKE) fp32.pt2.shadow
	$(MAKE) fp32.pt2.exact
fp32.pt2.shadow: c.pt2.exe wasm.pt2.exe
	for m in $(PT2_MODELS_CRAM) csatv2; do \
	  $(MAKE) pt2.download PT2_MODEL=$$m && \
	  for exe in $(CURDIR)/$(C_PT2_EXE) $(CURDIR)/$(WASM_PT2_EXE); do \
	    for ssa in "" "--ssa=planned"; do \
	      (cd $(PT2_DIR)/$$m && echo "== $$m: $$(basename $$exe) $$ssa" && \
	       $$exe $$m.pt2 inputs.pt expected.json outputs.pt --strict --numerics=fp32_ordered --shadow-numeric --poison --samples=1 $$ssa) || exit 1; \
	    done; \
	  done; \
	done
fp32.pt2.exact:
	for m in $(FP32_COMPARE_MODELS); do \
	  for p in $(FP32_PAIRS); do \
	    l=$${p%%:*}; r=$${p##*:}; \
	    echo "== $$m: $$l | $$r (exact)"; \
	    $(MAKE) --no-print-directory model.compare MODEL=$$m LEFT=native.canonical:$$l RIGHT=native.canonical:$$r > /tmp/fp32_pair.log 2>&1 \
	      || { cat /tmp/fp32_pair.log; exit 1; }; \
	    grep -E "^left |^comparisons:" /tmp/fp32_pair.log; \
	  done; \
	done

# The binary64 census of every CI model under Fp32_ordered with vectors on:
# the SSA Wasm module (instructions and imports), the generic Machine IR and
# the Rivet AArch64 assembly must each be zero in every role. Lowering and
# planning only, plus one quick node run per model for the module.
FP32_CENSUS_ZERO_WASM = arithmetic 0, conversion 0, helper_call 0, memory_move 0; imports 0
FP32_CENSUS_ZERO_MIR = arithmetic 0, conversion 0, helper_call 0, memory_move 0; helpers []
FP32_CENSUS_ZERO_ASM = arithmetic 0, conversion 0, memory_move 0
fp32.pt2.census: wasm.pt2.exe
	opam exec -- dune build bin/machine_model_census.exe bin/machine_rivet_a64_census.exe
	for m in $(PT2_MODELS_CRAM) csatv2; do \
	  $(MAKE) pt2.download PT2_MODEL=$$m && \
	  echo "== $$m" && \
	  (cd $(PT2_DIR)/$$m && $(CURDIR)/$(WASM_PT2_EXE) $$m.pt2 inputs.pt expected.json outputs.pt --numerics=fp32_ordered --ssa=planned --samples=1 2>&1) \
	    | grep "binary64 census" | tee /dev/stderr | grep -qF "$(FP32_CENSUS_ZERO_WASM)" || exit 1; \
	  _build/default/bin/machine_model_census.exe $(PT2_DIR)/$$m/$$m.pt2 --ssa=fp32 --f64 \
	    | grep "binary64 instructions" | tee /dev/stderr | grep -qF "$(FP32_CENSUS_ZERO_MIR)" || exit 1; \
	  _build/default/bin/machine_rivet_a64_census.exe $(PT2_DIR)/$$m/$$m.pt2 --planned=fp32 --asm --run=0 \
	    | grep "binary64 assembly" | tee /dev/stderr | grep -qF "$(FP32_CENSUS_ZERO_ASM)" || exit 1; \
	done

wasm.pt2.bench: wasm.pt2.exe
	for m in mobilenetv2_050 fastvit_sa12; do \
	  $(MAKE) pt2.download PT2_MODEL=$$m && \
	  (cd $(PT2_DIR)/$$m && echo "== $$m" && $(CURDIR)/$(WASM_PT2_EXE) $$m.pt2 inputs.pt expected.json outputs.pt --samples=1 --bench=20) || exit 1; \
	done

# The baseline route: the C backend's unit compiled to Wasm (strict scalar
# flags) over the same payload files, every output bitwise equal to the
# per-node reference. Compare its phases with wasm.pt2.bench's.
wasm.c.pt2.runtest: wasm.pt2.exe wasm.toolchain
	for m in $(PT2_MODELS_CRAM) csatv2; do \
	  $(MAKE) pt2.download PT2_MODEL=$$m && \
	  (cd $(PT2_DIR)/$$m && echo "== $$m" && MLTORCH_WASI_SYSROOT="$(WASI_SYSROOT)" $(CURDIR)/$(WASM_PT2_EXE) $$m.pt2 inputs.pt expected.json outputs.pt --via-c --strict --shadow --poison --samples=1 --bench=3) || exit 1; \
	done

wasm.c.pt2.run: wasm.pt2.exe wasm.toolchain
	$(MAKE) pt2.download PT2_MODEL=fastvit_sa12
	cd $(PT2_DIR)/fastvit_sa12 && MLTORCH_WASI_SYSROOT="$(WASI_SYSROOT)" $(CURDIR)/$(WASM_PT2_EXE) fastvit_sa12.pt2 inputs.pt expected.json outputs.pt --via-c --strict --shadow --poison --samples=1

# The in-process host through an embedded CompCert (lib/loop_c_embed_compcert):
# rivet and rivet_compcert are installed as opam packages from the
# vendored/rivet and vendored/rivet-compcert submodules (so Dependabot tracks
# them); rivet_compcert builds the host ISA's embedding and downloads the
# CompCert artifacts pinned in its compcert.lock. The same tests as
# test/loop_c_embed run with the CompCert loader in place of the gcc one.
COMPCERT_ISA := $(shell uname -m | sed -e 's/^amd64$$/x86_64/' -e 's/^arm64$$/aarch64/')
# The switch belongs to root (the image installs as root, and only its log
# directory is re-owned for the user), so the install runs under sudo.
OPAM_SUDO = sudo env "PATH=$$PATH" "OPAMROOT=$$(opam var root)" "OPAMSWITCH=$$(opam switch show)" OPAMROOTISOK=1
# rivet and rivet-native-exec come from one checkout. Pinned after rivet_compcert,
# whose pin-depends would otherwise re-pin them to the commit it records.
RIVET_PIN = $(OPAM_SUDO) opam pin add --yes --no-action --kind=path rivet vendored/rivet \
	&& $(OPAM_SUDO) opam pin add --yes --no-action --kind=path rivet-native-exec vendored/rivet
compcert.embed.install:
	$(OPAM_SUDO) opam pin add --yes --no-action --kind=path rivet_compcert vendored/rivet-compcert
	$(RIVET_PIN)
	$(OPAM_SUDO) opam install --yes --working-dir rivet rivet-native-exec rivet_compcert

# Rivet alone, from the vendored checkout: the typed AArch64 route
# (lib/machine_rivet_aarch64) needs the assembler, image planner and loader, not
# CompCert. Its libraries and tests are built wherever the package is installed.
rivet.install:
	$(RIVET_PIN)
	$(OPAM_SUDO) opam install --yes --working-dir rivet rivet-native-exec

# Published AArch64 artifacts as typed Rivet modules, run on this CPU against
# the physical interpreter. Needs an AArch64 host.
machine.rivet.a64.runtest: rivet.install
	opam exec -- dune build @test/machine_rivet_aarch64/runtest --force

# Published x86-64 artifacts as typed Rivet modules, run as static processes
# against the physical interpreter: on the CPU of an x86-64 host, under qemu-user
# (emulation) elsewhere, where it needs qemu-x86_64.
machine.rivet.x64.runtest: rivet.install
	opam exec -- dune build @test/machine_rivet_x86_64/runtest @test/machine_rivet_x86_64_native/runtest --force

# The x86-64 per-form conformance: each admitted form made as typed Rivet
# instructions and run as a batch process (on an x86-64 CPU, else under
# qemu-user) against the interpreter's semantics, with the model and mapping
# mutations that must be caught.
RIVET_X64_CONFORMANCE = _build/default/test/machine_rivet_x86_64/conformance/rivet_x64_conformance.exe
MACHINE_X64_MUTATIONS = cmp-carry fma-unfused max-zero pcmp-lt ucomi-nan
machine.rivet.x64.conformance: rivet.install
	opam exec -- dune build test/machine_rivet_x86_64/conformance
	$(RIVET_X64_CONFORMANCE)
	$(RIVET_X64_CONFORMANCE) --gnu
	set -e; for m in $(MACHINE_X64_MUTATIONS); do $(RIVET_X64_CONFORMANCE) --mutate $$m > /dev/null; done
	set -e; for m in dropped-disp inverted-cond; do $(RIVET_X64_CONFORMANCE) --map-mutate $$m > /dev/null; done

# The per-form conformance again, through Rivet: the 240 scalar forms of
# machine.a64.conformance and the NEON forms, each made as typed Rivet
# instructions and run on this CPU against the interpreter's semantics, with the
# model and mapping mutations that must be caught. Needs an AArch64 host.
RIVET_CONFORMANCE = _build/default/test/machine_rivet_aarch64/conformance/rivet_conformance.exe
machine.rivet.a64.conformance: rivet.install
	opam exec -- dune build test/machine_rivet_aarch64/conformance
	$(RIVET_CONFORMANCE)
	set -e; for m in $(MACHINE_A64_MUTATIONS); do $(RIVET_CONFORMANCE) --mutate $$m; done
	set -e; for m in commuted-sub wrong-lane; do $(RIVET_CONFORMANCE) --map-mutate $$m; done

# Typed Rivet RV32 images written as ELF and run under qemu-riscv32: the mmap
# harness over hand-built kernels, and the RV32 Machine IR route (source
# kernels, i64 programs and binary32 bundles, each a process), the typed kernel
# AST and the Coral peak kernels' bytes pinned without the Coral data. RV32
# cannot run on any host CPU here, so qemu-riscv32 must be on the path; its
# absence fails the run.
machine.rivet.rv32.runtest: rivet.install
	command -v qemu-riscv32
	opam exec -- dune build @test/machine_rivet_riscv32/runtest @test/machine_rivet_riscv32_mir/runtest @test/coralnpu_peak/baseline/runtest @test/rv32_kernel/runtest --force

# The RV32 Machine IR route on real models (MANUAL, needs `make
# pt2.download` for each): every invocation an ELF process under qemu-riscv32,
# the scalar binary32 plan and the Zve32f one at VLEN 128 and 1024, each
# model's output bitwise against the binary32 oracle. The oracle dominates:
# about a minute for mobilenetv2_050, fourteen for fastvit_sa12.
RV32_PT2_MODELS ?= 1000 1000PT2_MODELS_FIXTURES)
RV32_CENSUS = _build/default/bin/machine_rivet_rv32_census.exe
rv32.pt2.runtest:
	command -v qemu-riscv32
	opam exec -- dune build bin/machine_rivet_rv32_census.exe
	set -e; for m in 1000 1000RV32_PT2_MODELS); do \
	  test -f 1000 1000PT2_DIR)//.pt2 || { echo "rv32.pt2.runtest: missing 1000 1000PT2_DIR)//.pt2" >&2; exit 1; }; \
	  1000 1000RV32_CENSUS) 1000 1000PT2_DIR)//.pt2; \
	  1000 1000RV32_CENSUS) 1000 1000PT2_DIR)//.pt2 --planned=zve32f --vlen=128; \
	  1000 1000RV32_CENSUS) 1000 1000PT2_DIR)//.pt2 --planned=zve32f --vlen=1024; \
	done

# The F32 ABI CompCert extraction for riscv32 beside the host's
# (riscv32_fp32, rv32imf/ILP32F). Its pinned artifacts are fetched, its
# extraction built and installed, then rivet_compcert is built with the host
# and F32 ABI embeddings enabled, so they link into one program.
# Building the extraction
# preprocesses CompCert's runtime helper sources with the configuration's
# `riscv32-linux-gnu-gcc`; scripts/rv32-prepro stands in for it with the host
# gcc, so no cross toolchain is installed. RV32 code cannot run on this CPU:
# qemu-riscv32 runs the ELF the loader writes.
RIVET_COMPCERT_DIR = vendored/rivet-compcert
COMPCERT_ISA_GATE = RIVET_COMPCERT_EMBED_$(shell echo $(COMPCERT_ISA) | tr a-z A-Z)=true
COMPCERT_RV32_VARIANTS = riscv32_fp32
COMPCERT_RV32_GATES = RIVET_COMPCERT_EMBED_RISCV32=false RIVET_COMPCERT_EMBED_RISCV32_FP32=true
compcert.rv32.install: compcert.embed.install
	command -v qemu-riscv32
	set -e; for v in $(COMPCERT_RV32_VARIANTS); do \
	  (cd $(RIVET_COMPCERT_DIR) && scripts/fetch-compcert.sh $$v && PATH="$(CURDIR)/scripts/rv32-prepro:$$PATH" scripts/compcert-embed-sync.sh $$v); \
	  (cd $(RIVET_COMPCERT_DIR)/_compcert/$$v/embed && opam exec -- dune build --root . @install); \
	  (cd $(RIVET_COMPCERT_DIR)/_compcert/$$v/embed && sudo env "PATH=$$PATH" "$$(opam exec -- which dune)" install --root . --prefix "$$(opam var prefix)" compcert_$${v}_embed); \
	done
	cd $(RIVET_COMPCERT_DIR) && env -u COMPCERT_CONFIG RIVET_NATIVE_EXEC=true RIVET_COMPCERT_EMBED=true $(COMPCERT_ISA_GATE) $(COMPCERT_RV32_GATES) opam exec -- dune build --root . --only-packages rivet_compcert @install
	cd $(RIVET_COMPCERT_DIR) && env -u COMPCERT_CONFIG RIVET_NATIVE_EXEC=true RIVET_COMPCERT_EMBED=true $(COMPCERT_ISA_GATE) $(COMPCERT_RV32_GATES) sudo env "PATH=$$PATH" "$$(opam exec -- which dune)" install --root . --only-packages rivet_compcert --prefix "$$(opam var prefix)" rivet_compcert

# The host and F32 ABI CompCert extractions linked together, and the binary32
# embedding tests under qemu with D disabled, bitwise equal to the oracle.
compcert.rv32.runtest: compcert.rv32.install
	opam exec -- dune build @test/compcert_rv32/runtest @test/loop_c_embed_compcert_rv32_fp32/runtest @test/inference_compare_rv32/runtest --force

# The Coral NPU emulators release (devcontainer.coralnpu), pinned per host
# architecture in coralnpu.lock and extracted under data/coralnpu/<tag>/.
# coralnpu.runtest decodes its manifest (every configuration ID recomputed) and
# verifies the baseline simulators' hashes; it fails, never skips, without the
# download.
.PHONY: coralnpu.download coralnpu.runtest
CORALNPU_DIR := data/coralnpu
CORALNPU_ARCH := $(shell uname -m | sed -e 's/^amd64$$/x86_64/' -e 's/^arm64$$/aarch64/')
CORALNPU_DATA = $(abspath $(CORALNPU_DIR)/$(shell sed -n 's/^tag //p' coralnpu.lock)/coralnpu-emulators-linux-$(CORALNPU_ARCH))
coralnpu.download:
	scripts/coralnpu-download.sh coralnpu.lock $(CORALNPU_DIR)

# The full-subsystem archive of the same release (chip_verilator SoC: SRAM,
# DMA engine), for the DMA suites; pinned in the same lock file.
.PHONY: coralnpu.subsystem.download
CORALNPU_SUBSYSTEM_DATA = $(abspath $(CORALNPU_DIR)/$(shell sed -n 's/^tag //p' coralnpu.lock)/coralnpu-subsystem-linux-$(CORALNPU_ARCH))
coralnpu.subsystem.download:
	scripts/coralnpu-download.sh coralnpu.lock $(CORALNPU_DIR) subsystem

# The repeatable whole-model profile on a Coral NPU simulator: each model's
# canonical graph, contractions and prepacking on, ordered binary32, every
# invocation's cycles and every output bitwise against the oracle (the run
# exits 1 on a difference). MANUAL, needs the emulators download and the
# models' data/pt2-functional archives. Logs land in $(CORAL_PROFILE_OUT).
.PHONY: coral.model.profile
CORAL_PROFILE_MODELS ?= test_convnext2 regnetx_002 mobilenetv3_small_050
CORAL_PROFILE_CONFIGURATION ?= rvv-core-mini-highmem-axi
CORAL_PROFILE_OUT ?= _build/coral-profile
CORAL_PROFILE_DEADLINE ?= 3600
coral.model.profile:
	@test -f $(CORALNPU_DATA)/hardware-configurations.json || { \
		echo "coral.model.profile: missing $(CORALNPU_DATA) -- run 'make coralnpu.download' first" >&2; \
		exit 1; \
	}
	opam exec -- dune build bin/machine_rivet_coral_model.exe
	@mkdir -p $(CORAL_PROFILE_OUT)
	@for m in $(CORAL_PROFILE_MODELS); do \
		echo "== $$m"; \
		_build/default/bin/machine_rivet_coral_model.exe data/pt2-functional/$$m/$$m.pt2 \
			--dir=$(CORALNPU_DATA) --configuration=$(CORAL_PROFILE_CONFIGURATION) \
			--contractions --prepack --deadline=$(CORAL_PROFILE_DEADLINE) > $(CORAL_PROFILE_OUT)/$$m.txt; status=$$?; \
		cat $(CORAL_PROFILE_OUT)/$$m.txt; \
		test $$status -eq 0 || exit $$status; \
	done

# Per-call cycles of a traced Coral RTL run (scripts/coral-window.sh): one row
# per call, inclusive and exclusive of its callees. coral.window.plan writes
# the commits-only trace selection a simulator takes as
# --trace_select=$(CORAL_WINDOW_PLAN)/select; coral.window prints the table of
# CORAL_WINDOW_FST, traced from CORAL_WINDOW_ELF (CORAL_WINDOW_REGEX filters
# the functions; CORAL_WINDOW_ARGS='--pc-range NAME' also times the code
# between NAME_begin and NAME_end). MANUAL, needs the emulators download and
# coralview.
.PHONY: coral.window coral.window.plan
CORAL_WINDOW_CONFIGURATION ?= rvv-core-mini-highmem-axi
CORAL_WINDOW_PLAN ?= _build/coral-window-plan
coral.window.plan:
	@test -f $(CORALNPU_DATA)/hardware-configurations.json || { \
		echo "coral.window.plan: missing $(CORALNPU_DATA) -- run 'make coralnpu.download' first" >&2; \
		exit 1; \
	}
	opam exec -- coralview plan -p $(CORAL_WINDOW_CONFIGURATION) \
		--catalog=$(CORALNPU_DATA)/catalogs/$(subst -,_,$(CORAL_WINDOW_CONFIGURATION))_sim.catalog.fst \
		--model=commits -o $(CORAL_WINDOW_PLAN)
coral.window:
	@test -n "$(CORAL_WINDOW_ELF)" && test -n "$(CORAL_WINDOW_FST)" || { \
		echo "coral.window: set CORAL_WINDOW_ELF and CORAL_WINDOW_FST" >&2; \
		exit 2; \
	}
	opam exec -- dune build bin/coral_window.exe
	opam exec -- scripts/coral-window.sh $(CORAL_WINDOW_CONFIGURATION) $(CORAL_WINDOW_ELF) $(CORAL_WINDOW_FST) '$(CORAL_WINDOW_REGEX)' $(CORAL_WINDOW_ARGS)

# Typed kernels on the four subsystem simulators through the mailbox runtime
# (started over the SPI bridge, results checked by guest-computed hashes), and
# the peak suite's kernels rerun there with everything in DTCM. Needs the
# subsystem download; fails, never skips, without it.
.PHONY: coralnpu.soc.runtest
coralnpu.soc.runtest:
	@test -f $(CORALNPU_SUBSYSTEM_DATA)/hardware-configurations.json || { \
		echo "coralnpu.soc.runtest: missing $(CORALNPU_SUBSYSTEM_DATA) -- run 'make coralnpu.subsystem.download' first" >&2; \
		exit 1; \
	}
	CORALNPU_SUBSYSTEM_DATA=$(CORALNPU_SUBSYSTEM_DATA) opam exec -- dune build @test/coralnpu_soc/runtest --force

# The cram tests of test/coralnpu_dma by how long each takes: the long ones
# (the three sweeps each over three minutes on an arm core, the two binary32
# variants of the RVV and Zvt multiplies at 2.5 and 3 minutes) are left out of
# coralnpu.dma.runtest, which has to fit the 60-minute CI step on a runner four
# times slower than a development core.
CORALNPU_DMA_FAST = dma gemm_row_major_a gemm_rvv gemm_split_k gemm_zvt_normal overlay
CORALNPU_DMA_LONG = gemm_resident_a gemm_rvv_float gemm_zvt_bf16 gemm_zvt_f32 gemm_zvt_i8

# Raw transfer speed on the subsystem: the DMA engine against the core's own
# RVV and scalar copies, the DMA beside the core's work, and matrix multiplies
# fed from SRAM by DMA (RVV and Zvt), without the sweeps of
# coralnpu.dma.long.runtest. About 8 minutes on an 8-core development arm core,
# about 35 on a CI runner. Needs the subsystem download.
.PHONY: coralnpu.dma.runtest coralnpu.dma.long.runtest
coralnpu.dma.runtest:
	@test -f $(CORALNPU_SUBSYSTEM_DATA)/hardware-configurations.json || { \
		echo "coralnpu.dma.runtest: missing $(CORALNPU_SUBSYSTEM_DATA) -- run 'make coralnpu.subsystem.download' first" >&2; \
		exit 1; \
	}
	CORALNPU_SUBSYSTEM_DATA=$(CORALNPU_SUBSYSTEM_DATA) opam exec -- dune build $(addprefix @test/coralnpu_dma/,$(CORALNPU_DMA_FAST)) --force

# The matrix-multiply sweeps that each take over three minutes (INT8 and BF16
# Zvt, resident A) and the binary32 RVV and Zvt multiplies: manual, in no CI
# job. About 25 minutes on an arm core.
coralnpu.dma.long.runtest:
	@test -f $(CORALNPU_SUBSYSTEM_DATA)/hardware-configurations.json || { \
		echo "coralnpu.dma.long.runtest: missing $(CORALNPU_SUBSYSTEM_DATA) -- run 'make coralnpu.subsystem.download' first" >&2; \
		exit 1; \
	}
	DMA_BENCH_DEADLINE=3600 CORALNPU_SUBSYSTEM_DATA=$(CORALNPU_SUBSYSTEM_DATA) opam exec -- dune build $(addprefix @test/coralnpu_dma/,$(CORALNPU_DMA_LONG)) --force

coralnpu.runtest:
	@test -f $(CORALNPU_DATA)/hardware-configurations.json || { \
		echo "coralnpu.runtest: missing $(CORALNPU_DATA) -- run 'make coralnpu.download' first" >&2; \
		exit 1; \
	}
	CORALNPU_DATA=$(CORALNPU_DATA) opam exec -- dune build @test/coralnpu_data/runtest @test/coral_capacity/runtest --force

# The binary32 embedding tests of test/loop_c_embed through the F-only CompCert
# on the Coral simulators (mpact-v2, core-mini-highmem-axi), bitwise equal to the
# binary32 oracle, and the Coral comparison engines bitwise equal to loop-c-fp32.
# Needs the download and both riscv32 embeddings.
.PHONY: coralnpu.compcert.runtest
# The RV32 Machine IR route on the Coral simulators: hermetic binary32
# bundles on MPACT (mpact-v2 scalar, mpact-m3 scalar and Zve32f) and on the RTL
# vector core (rvv-core-mini-highmem-axi), with its cycle counts.
coralnpu.rv32.runtest:
	@test -f $(CORALNPU_DATA)/hardware-configurations.json || { \
		echo "coralnpu.rv32.runtest: missing $(CORALNPU_DATA) -- run 'make coralnpu.download' first" >&2; \
		exit 1; \
	}
	CORALNPU_DATA=$(CORALNPU_DATA) opam exec -- dune build @test/machine_rivet_riscv32_coral/runtest --force

# The RV32 Machine IR route on the subsystem: the hermetic bundles bitwise on
# subsystem-vector-normal and on the standalone rvv-core-mini-axi, cycles side
# by side, and two route defects caught. A few minutes. Needs both downloads.
# The VME core suite (vme-core-mini-axi), its own directory so CI can run it as a
# job of its own: about six minutes on an arm core, the tests over three minutes
# left out (see coralnpu.vme.long.runtest). Needs the download.
.PHONY: coralnpu.vme.runtest
coralnpu.vme.runtest:
	@test -f $(CORALNPU_DATA)/hardware-configurations.json || { \
		echo "coralnpu.vme.runtest: missing $(CORALNPU_DATA) -- run 'make coralnpu.download' first" >&2; \
		exit 1; \
	}
	CORALNPU_DATA=$(CORALNPU_DATA) opam exec -- dune build @test/machine_rivet_riscv32_coral_vme/runtest --force

# The compute checks of the RTL suites on MPACT instead: the VME core's on
# mpact-m4 and the RVV core's on mpact-m3, the same graphs through the Coral
# route, bitwise against their references, without cycles (MPACT has no timing
# model; only the RTL suites report them). The sources are derived from the RTL
# suites', so the tests they gate off as slow (generated and granted Sdpa, the
# attention layers, the 64x64 cases) run here too: under a minute. Needs the
# download.
.PHONY: coralnpu.mpact.runtest
coralnpu.mpact.runtest:
	@test -f $(CORALNPU_DATA)/hardware-configurations.json || { \
		echo "coralnpu.mpact.runtest: missing $(CORALNPU_DATA) -- run 'make coralnpu.download' first" >&2; \
		exit 1; \
	}
	CORALNPU_DATA=$(CORALNPU_DATA) opam exec -- dune build @test/machine_rivet_riscv32_coral_mpact/runtest --force

# The tests of the VME suite tagged "disabled", each over three minutes on an arm
# core, which coralnpu.vme.runtest leaves out: run here by the suite's own runner,
# as dune runs it. Manual, in no CI job. Needs the download.
VME_RUNNER = test/machine_rivet_riscv32_coral_vme/.machine_rivet_riscv32_coral_vme_test.inline-tests/inline-test-runner.exe
.PHONY: coralnpu.vme.long.runtest
coralnpu.vme.long.runtest:
	@test -f $(CORALNPU_DATA)/hardware-configurations.json || { \
		echo "coralnpu.vme.long.runtest: missing $(CORALNPU_DATA) -- run 'make coralnpu.download' first" >&2; \
		exit 1; \
	}
	CORALNPU_DATA=$(CORALNPU_DATA) opam exec -- dune build $(VME_RUNNER)
	cd _build/default/test/machine_rivet_riscv32_coral_vme && CORALNPU_RUN_DEADLINE=3600 CORALNPU_DATA=$(CORALNPU_DATA) $(CURDIR)/_build/default/$(VME_RUNNER) inline-test-runner machine_rivet_riscv32_coral_vme_test -source-tree-root ../.. -diff-cmd - -require-tag disabled -strict

.PHONY: coralnpu.soc.rv32.runtest
coralnpu.soc.rv32.runtest:
	@test -f $(CORALNPU_SUBSYSTEM_DATA)/hardware-configurations.json || { \
		echo "coralnpu.soc.rv32.runtest: missing $(CORALNPU_SUBSYSTEM_DATA) -- run 'make coralnpu.subsystem.download' first" >&2; \
		exit 1; \
	}
	@test -f $(CORALNPU_DATA)/hardware-configurations.json || { \
		echo "coralnpu.soc.rv32.runtest: missing $(CORALNPU_DATA) -- run 'make coralnpu.download' first" >&2; \
		exit 1; \
	}
	CORALNPU_DATA=$(CORALNPU_DATA) CORALNPU_SUBSYSTEM_DATA=$(CORALNPU_SUBSYSTEM_DATA) opam exec -- dune build @test/machine_rivet_riscv32_coral_soc/runtest --force

# The tests of the same suite tagged "disabled", each over three minutes on an arm
# core, which coralnpu.soc.rv32.runtest leaves out: run here by the suite's own
# runner, as dune runs it. Manual, in no CI job. Needs both downloads.
SOC_RV32_RUNNER = test/machine_rivet_riscv32_coral_soc/.machine_rivet_riscv32_coral_soc_test.inline-tests/inline-test-runner.exe
.PHONY: coralnpu.soc.rv32.long.runtest
coralnpu.soc.rv32.long.runtest:
	@test -f $(CORALNPU_SUBSYSTEM_DATA)/hardware-configurations.json || { \
		echo "coralnpu.soc.rv32.long.runtest: missing $(CORALNPU_SUBSYSTEM_DATA) -- run 'make coralnpu.subsystem.download' first" >&2; \
		exit 1; \
	}
	@test -f $(CORALNPU_DATA)/hardware-configurations.json || { \
		echo "coralnpu.soc.rv32.long.runtest: missing $(CORALNPU_DATA) -- run 'make coralnpu.download' first" >&2; \
		exit 1; \
	}
	CORALNPU_DATA=$(CORALNPU_DATA) CORALNPU_SUBSYSTEM_DATA=$(CORALNPU_SUBSYSTEM_DATA) opam exec -- dune build $(SOC_RV32_RUNNER)
	cd _build/default/test/machine_rivet_riscv32_coral_soc && CORALNPU_RUN_DEADLINE=3600 CORALNPU_DATA=$(CORALNPU_DATA) CORALNPU_SUBSYSTEM_DATA=$(CORALNPU_SUBSYSTEM_DATA) $(CURDIR)/_build/default/$(SOC_RV32_RUNNER) inline-test-runner machine_rivet_riscv32_coral_soc_test -source-tree-root ../.. -diff-cmd - -require-tag disabled -strict

# The Coral cycle estimate's calibration data: the estimate's cases on the VME
# core's RTL simulator, in parallel under the host CPU pool (about 7 minutes);
# the golden is the dataset test/coral_estimate fits. Wall times go to
# $(CORAL_ESTIMATE_WALL) when it is set. Needs the download.
.PHONY: coral.estimate.calibrate
coral.estimate.calibrate:
	@test -f $(CORALNPU_DATA)/hardware-configurations.json || { \
		echo "coral.estimate.calibrate: missing $(CORALNPU_DATA) -- run 'make coralnpu.download' first" >&2; \
		exit 1; \
	}
	CORALNPU_DATA=$(CORALNPU_DATA) opam exec -- dune build @test/coral_estimate_rtl/runtest --force

# fastvit_sa12's attention layer shape as one granted bfloat16 node on the VME
# core and the subsystem: about three hours of RTL simulation, so manual and
# in no runtest alias. Needs both downloads.
.PHONY: coralnpu.fastvit.run
coralnpu.fastvit.run:
	@test -f $(CORALNPU_SUBSYSTEM_DATA)/hardware-configurations.json || { \
		echo "coralnpu.fastvit.run: missing $(CORALNPU_SUBSYSTEM_DATA) -- run 'make coralnpu.subsystem.download' first" >&2; \
		exit 1; \
	}
	@test -f $(CORALNPU_DATA)/hardware-configurations.json || { \
		echo "coralnpu.fastvit.run: missing $(CORALNPU_DATA) -- run 'make coralnpu.download' first" >&2; \
		exit 1; \
	}
	MLTORCH_CORAL_FASTVIT=1 CORALNPU_DATA=$(CORALNPU_DATA) CORALNPU_SUBSYSTEM_DATA=$(CORALNPU_SUBSYSTEM_DATA) opam exec -- dune build @test/machine_rivet_riscv32_coral_fastvit/runtest --force

# The 64x64 cases of the VME core suite (Sdpa composition, exp and softmax;
# 4.2M simulated cycles each, minutes): manual, in no runtest alias. Needs the download.
.PHONY: coralnpu.large.run
coralnpu.large.run:
	@test -f $(CORALNPU_DATA)/hardware-configurations.json || { \
		echo "coralnpu.large.run: missing $(CORALNPU_DATA) -- run 'make coralnpu.download' first" >&2; \
		exit 1; \
	}
	MLTORCH_CORAL_LARGE=1 CORALNPU_DATA=$(CORALNPU_DATA) opam exec -- dune build @test/machine_rivet_riscv32_coral_large/runtest --force

# The transfer model against the subsystem: every candidate transfer plan of
# three of the 16 matrix products measured beside its prediction, and the plan
# chosen against the measured best. The CI cut, under an hour; the full grid is
# coralnpu.transfer.full.runtest. Needs both downloads.
.PHONY: coralnpu.transfer.runtest
coralnpu.transfer.runtest:
	@test -f $(CORALNPU_SUBSYSTEM_DATA)/hardware-configurations.json || { \
		echo "coralnpu.transfer.runtest: missing $(CORALNPU_SUBSYSTEM_DATA) -- run 'make coralnpu.subsystem.download' first" >&2; \
		exit 1; \
	}
	@test -f $(CORALNPU_DATA)/hardware-configurations.json || { \
		echo "coralnpu.transfer.runtest: missing $(CORALNPU_DATA) -- run 'make coralnpu.download' first" >&2; \
		exit 1; \
	}
	CORALNPU_DATA=$(CORALNPU_DATA) CORALNPU_SUBSYSTEM_DATA=$(CORALNPU_SUBSYSTEM_DATA) opam exec -- dune build --no-buffer @test/machine_rivet_riscv32_coral_transfer/runtest --force

# The same for all 16 products, the tests tagged "disabled": about five hours,
# run here by the suite's own runner. Manual, in no CI job. Needs both downloads.
TRANSFER_RUNNER = test/machine_rivet_riscv32_coral_transfer/.machine_rivet_riscv32_coral_transfer_test.inline-tests/inline-test-runner.exe
.PHONY: coralnpu.transfer.full.runtest
coralnpu.transfer.full.runtest:
	@test -f $(CORALNPU_SUBSYSTEM_DATA)/hardware-configurations.json || { \
		echo "coralnpu.transfer.full.runtest: missing $(CORALNPU_SUBSYSTEM_DATA) -- run 'make coralnpu.subsystem.download' first" >&2; \
		exit 1; \
	}
	@test -f $(CORALNPU_DATA)/hardware-configurations.json || { \
		echo "coralnpu.transfer.full.runtest: missing $(CORALNPU_DATA) -- run 'make coralnpu.download' first" >&2; \
		exit 1; \
	}
	CORALNPU_DATA=$(CORALNPU_DATA) CORALNPU_SUBSYSTEM_DATA=$(CORALNPU_SUBSYSTEM_DATA) opam exec -- dune build $(TRANSFER_RUNNER)
	cd _build/default/test/machine_rivet_riscv32_coral_transfer && CORALNPU_DATA=$(CORALNPU_DATA) CORALNPU_SUBSYSTEM_DATA=$(CORALNPU_SUBSYSTEM_DATA) $(CURDIR)/_build/default/$(TRANSFER_RUNNER) inline-test-runner machine_rivet_riscv32_coral_transfer_test -source-tree-root ../.. -diff-cmd - -require-tag disabled -strict

# How the matrix engine's binary32 tile multiply rounds (vtfmm, tk = 1), on the
# VME core. Seconds.
.PHONY: coralnpu.zvt.numerics.runtest
coralnpu.zvt.numerics.runtest:
	@test -f $(CORALNPU_DATA)/hardware-configurations.json || { \
		echo "coralnpu.zvt.numerics.runtest: missing $(CORALNPU_DATA) -- run 'make coralnpu.download' first" >&2; \
		exit 1; \
	}
	CORALNPU_DATA=$(CORALNPU_DATA) opam exec -- dune build @test/coralnpu_zvt_numerics/runtest --force

# The bfloat16 instruction forms' numerics in raw bits (conversions, scalar
# moves, widening multiply-adds), on the RVV and VME RTL, MPACT m3 and m4, and
# qemu: per-executor goldens, and the approval table checked against them.
.PHONY: coralnpu.bf16.numerics.runtest
coralnpu.bf16.numerics.runtest:
	@test -f $(CORALNPU_DATA)/hardware-configurations.json || { \
		echo "coralnpu.bf16.numerics.runtest: missing $(CORALNPU_DATA) -- run 'make coralnpu.download' first" >&2; \
		exit 1; \
	}
	CORALNPU_DATA=$(CORALNPU_DATA) opam exec -- dune build @test/coralnpu_bf16_numerics/runtest --force

coralnpu.compcert.runtest: compcert.rv32.install
	@test -f $(CORALNPU_DATA)/hardware-configurations.json || { \
		echo "coralnpu.compcert.runtest: missing $(CORALNPU_DATA) -- run 'make coralnpu.download' first" >&2; \
		exit 1; \
	}
	CORALNPU_DATA=$(CORALNPU_DATA) opam exec -- dune build @test/loop_c_embed_compcert_coral/runtest @test/inference_compare_rv32/coral/runtest --force

# Peak arithmetic throughput of the RTL vector core (rvv-core-mini-axi) and the
# VME core's matrix engine (vme-core-mini-axi): typed RVV kernels, elementwise
# per data type and matrix multiplies, and Zvt tile multiplies, run with their
# waveforms traced and measured by coralview (a devcontainer package). Needs
# the download.
.PHONY: coralnpu.peak.runtest
coralnpu.peak.runtest:
	@opam exec -- which coralview >/dev/null || { \
		echo "coralnpu.peak.runtest: coralview is not installed (a devcontainer package); the test would be skipped, not run" >&2; \
		exit 1; \
	}
	@test -f $(CORALNPU_DATA)/hardware-configurations.json || { \
		echo "coralnpu.peak.runtest: missing $(CORALNPU_DATA) -- run 'make coralnpu.download' first" >&2; \
		exit 1; \
	}
	CORALNPU_DATA=$(CORALNPU_DATA) opam exec -- dune build @test/coralnpu_peak/runtest --force

compcert.embed.runtest: compcert.embed.install
	MLTORCH_COMPCERT=$(COMPCERT_ISA) opam exec -- dune build @test/loop_c_embed_compcert/runtest @test/asm_census_compcert/runtest --force

# The embedded CompCert route against the direct assembly route through the
# comparison coordinator (lib/inference_compare_compiled). The hermetic tests
# run anywhere the embedding is installed; the real-model cram also needs
# `make pt2.download-cram`. aarch64 hosts only.
compcert.compare.runtest: compcert.embed.install
	PT2_DATA=$(abspath $(PT2_DIR)) PT2_SAFETENSORS_MODELS=$(abspath $(PT2_JSON_MODELS_DIR)) MLTORCH_COMPCERT=$(COMPCERT_ISA) opam exec -- dune build @test/inference_compare_compiled/runtest @test/inference_compare_compiled/compiled_cram @test/inference_compare_pt2/pair_compcert_cram @test/inference_compare_pt2/pair_rivet_cram @test/inference_compare_rivet/runtest --force

# Every row of the coverage manifest (test/inference_compare_coverage) against
# test_convnext2: each mode of the variant vocabulary and a representative pair, with
# the result it must give. A row whose engine or prerequisite is missing here is
# reported pending with the reason, never passed; MLTORCH_COVERAGE_STRICT=1 fails on
# pending. About four minutes. The Wasm rows need node, the JavaScript rows
# MLTORCH_COMPARE_JS or the built helper, Rivet an AArch64 host and the CompCert rows
# MLTORCH_COMPCERT=<isa>.
model.compare.coverage:
	opam exec -- dune build test/inference_compare_coverage/coverage_walk.exe test/inference_compare_pt2/fixture_pair_run.exe js/jsoo/compare_js_engine
	_build/default/test/inference_compare_coverage/coverage_walk.exe test/inference_compare_coverage/coverage.manifest _build/default/test/inference_compare_pt2/fixture_pair_run.exe $(abspath $(PT2_JSON_MODELS_DIR))/test_convnext2 $(abspath $(PT2_DIR))/test_convnext2/inputs.pt

# The JavaScript engines as comparison variants: the engines through the node
# helper on small bodies and a real model. Needs node and the js_of_ocaml build
# of the helper; never part of `make runtest`.
js.compare.runtest:
	PT2_DATA=$(abspath $(PT2_DIR)) PT2_SAFETENSORS_MODELS=$(abspath $(PT2_JSON_MODELS_DIR)) MLTORCH_JS=1 opam exec -- dune build @test/inference_compare_js/runtest @test/inference_compare_pt2/pair_js_cram --force

# The Rivet AArch64 engines as comparison variants, without CompCert: the engines
# on a small body, and a real model against the direct evaluator. AArch64 hosts only.
rivet.compare.runtest: rivet.install
	PT2_DATA=$(abspath $(PT2_DIR)) PT2_SAFETENSORS_MODELS=$(abspath $(PT2_JSON_MODELS_DIR)) opam exec -- dune build @test/inference_compare_rivet/runtest @test/inference_compare_pt2/pair_rivet_cram --force

# The C backend's differential suites (test/loop_c) run under `runtest` at the
# production flags. These re-run the same suites at -O0 and under the
# sanitizers, which dune does not track: LOOP_C_CFLAGS replaces -O2, hence
# --force. A missing compiler fails; it never skips.
c.runtest.o0:
	LOOP_C_CFLAGS="-O0" opam exec -- dune build @test/loop_c/runtest @test/loop_c_vector/runtest --force

c.runtest.san:
	LOOP_C_CFLAGS="-O1 -fsanitize=address,undefined -fno-sanitize-recover=all" \
	  opam exec -- dune build @test/loop_c/runtest @test/loop_c_vector/runtest --force

# Native per-form conformance for the admitted AArch64 Machine IR forms: each
# form runs on this CPU (inline assembly, gcc) on seeded boundary and random
# operands and is compared with the interpreter's semantics; then every
# deliberately wrong semantic entry must be caught. Needs an AArch64 host: on
# any other host the run reports "unavailable" and fails, never passes.
MACHINE_A64_MUTATIONS = cmp-carry fmadd-unfused fmax-zero nan-flags w-merge
machine.a64.conformance:
	opam exec -- dune exec test/machine_a64_native/a64_conformance.exe
	set -e; for m in $(MACHINE_A64_MUTATIONS); do \
	  opam exec -- dune exec test/machine_a64_native/a64_conformance.exe -- --mutate $$m; \
	done

# Which invocations of each CI model the Machine IR adapter admits through the
# exact SSA pipeline, with every refusal tallied by reason. Lowering only, so
# it is quick; needs the model data, so not part of `runtest`.
machine.pt2.census:
	opam exec -- dune build bin/machine_model_census.exe
	for m in $(C_PT2_CI_MODELS); do \
	  $(MAKE) pt2.download PT2_MODEL=$$m && \
	  _build/default/bin/machine_model_census.exe $(PT2_DIR)/$$m/$$m.pt2 || exit 1; \
	done

# What the binary32 vector planners take of each model: the SSA vectorizer
# on the narrowed and the exact binary32 form, and the Loop planner under
# Fp32_ordered, for neon128 and wasm128. Planning only; needs the model data.
ssa.vector.census:
	opam exec -- dune build bin/ssa_vector_census.exe
	for m in $(PT2_MODELS_ALL); do \
	  $(MAKE) pt2.download PT2_MODEL=$$m && \
	  _build/default/bin/ssa_vector_census.exe $(PT2_DIR)/$$m/$$m.pt2 || exit 1; \
	done

c.runtest.all: c.runtest.o0 c.runtest.san

# The whole-model C backend on real downloaded models (native gcc; needs the
# model data, so not part of `runtest`). c.pt2.runtest is the CI gate:
# every CI model (C_PT2_CI_MODELS) through the compiled standalone binary, every output bitwise
# equal to the per-node reference (--shadow) and the release ranking (--strict),
# workspace poisoned first so a read of stale memory shows. c.pt2.run is
# fastvit_sa12 (Region-authored ops; the reference alone is ~100s), manual.
# c.pt2.san re-runs both with the generated binary under ASan+UBSan, without
# the reference.
C_PT2_EXE = _build/default/bin/loop_c_pt2.exe
C_PT2_SAN = --cc=gcc -std=c11 -O1 -fsanitize=address,undefined -fno-sanitize-recover=all -ffp-contract=off -fno-strict-aliasing -Wall -Wextra -Werror -Wno-psabi

# Every model CI downloads (the cram set plus csatv2): ~3.5 min, dominated by
# the reference evaluator on fastvit_sa12 and efficientnet_b0.
C_PT2_CI_MODELS = $(PT2_MODELS_CRAM) csatv2

# The Native4D dialect: the model after the canonical passes and the four-axis
# lowering, compiled to a host binary, every output bitwise equal to
# Eval_direct4.run's with the workspace poisoned. One model: it is the one known
# to convert, and the hermetic suites (test/loop_native4d_*) carry the breadth,
# the Region-authored operations included. A model outside the dialect is a
# refusal, never a Native run.
NATIVE4D_PT2_MODEL := mobilenetv2_050

# The performance path (the default policy, simd_fp32_relaxed) on every CI model:
# the release ranking, the workspace poisoned, and every graph output within the
# frozen tolerance of the binary64 reference (--shadow-numeric: |actual - ref| <=
# 1e-4 + 1e-4 |ref|, nonfinite cells matched by kind), with the per-precision
# kernel coverage printed. The strict gates stay bitwise on --reference.

# The same models through the structured SSA backend (--ssa=): each invocation's
# kernel lowered to SSA, optimized, and emitted by the direct C consumer instead
# of the Loop emitter. Strict first (every pipeline in SSA_PIPELINES, every output
# bitwise equal to the binary64 reference), then the planned pipeline under the
# default policy against the frozen tolerance. An opt-in comparison path: the
# Loop emitter stays the default.
SSA_PIPELINES = exact planned

# c.pt2.{exe,runtest,perf,ssa.runtest,ssa.perf,native4d.runtest,
# native4d.ssa.runtest,run}, from the template above.
$(eval $(call PT2_BACKEND,c,C_PT2_EXE,$$(C_PT2_CI_MODELS)))

# Binary64 against binary32 SIMD kernels on dense programs (native C): raw
# samples as JSON lines on stdout, a table on stderr. Each result is verified
# against the interpreter at its own precision, so a wrong answer fails the run
# whatever it measured; --selftest also proves the check can fail.
fp32.bench:
	mkdir -p _build
	opam exec -- dune exec bin/loop_fp32_bench.exe -- --selftest --json=$(CURDIR)/_build/fp32-bench-c.jsonl

# The fast binary32 exp (F32_math.Make_fast) against the reference over all 2^32
# inputs, as native C (about a minute), then the same with a wrong exponent bias,
# which must fail: the check is shown able to fail on every run.
.PHONY: f32.exhaustive
f32.exhaustive:
	opam exec -- dune build ./test/f32_math/exhaustive_c.exe ./test/f32_math/tanh_approx_c.exe
	./_build/default/test/f32_math/exhaustive_c.exe
	! ./_build/default/test/f32_math/exhaustive_c.exe --bias 128
	./_build/default/test/f32_math/tanh_approx_c.exe

# The same programs through the direct Wasm backend under node: modules lowered for
# standard SIMD (and relaxed SIMD where node validates it), instantiated once,
# warmed past the engine's baseline tier, timed in nine batches inside node.
fp32.bench.wasm:
	mkdir -p _build
	opam exec -- dune exec bin/loop_fp32_bench.exe -- --wasm --selftest --json=$(CURDIR)/_build/fp32-bench-wasm.jsonl

# Phases of one run apart, then 20 warm repeats inside the binary (stderr).
c.pt2.bench: c.pt2.exe
	for m in mobilenetv2_050 fastvit_sa12; do \
	  $(MAKE) pt2.download PT2_MODEL=$$m && \
	  (cd $(PT2_DIR)/$$m && $(CURDIR)/$(C_PT2_EXE) $$m.pt2 inputs.pt expected.json outputs.pt --samples=1 --bench=20) || exit 1; \
	done

c.pt2.san: c.pt2.exe
	for m in mobilenetv2_050 fastvit_sa12; do \
	  $(MAKE) pt2.download PT2_MODEL=$$m && \
	  (cd $(PT2_DIR)/$$m && $(CURDIR)/$(C_PT2_EXE) $$m.pt2 inputs.pt expected.json outputs.pt --strict --poison --samples=1 "$(C_PT2_SAN)") || exit 1; \
	done

# Compares Loop_interp.run's wall-clock cost natively (ocamlopt) against
# itself and the generated-code executor under node (jsoo), on the same
# elementwise kernel (test/loop_ir/loop_bench_program.ml) -- the tradeoff
# the Loop IR JavaScript backend design doc's Outcome leaves unmeasured
# (only emitted code size was). Manual, not part of runtest/js.runtest -- a
# timing report, not a gate.
loop_js.bench:
	opam exec -- dune build test/loop_ir/loop_bench_native.exe \
	  js/loop_js_exec/bench/loop_bench_jsoo.bc.js
	_build/default/test/loop_ir/loop_bench_native.exe
	node _build/default/js/loop_js_exec/bench/loop_bench_jsoo.bc.js

clean:
	opam exec -- dune clean
	git submodule foreach --recursive git clean -xdf

# --- the Model Explorer visualizer bundle -----------------------------------
#
# Built from the submodule that also pins the OCaml schema, so ONE commit fixes
# both halves of the integration. There is no published release that can: npm's
# `ai-edge-model-explorer-visualizer` is stuck at 0.1.2 (2025-06-23) while
# `Graph.tasksData`, `EdgeOverlaysData.graphName`, `EdgeOverlay.visibleEdgeHops`
# and `SyncNavigationData.showDiffHighlights` all landed upstream after it --
# every one of them emitted by `lib/model_explorer_export` and, against 0.1.2,
# silently dropped. `tasksData` was the visible cost: the fusion overlay on
# `g/kernel/000` rendered nothing at all.
#
# `scripts/build_npm.sh` is upstream's own release script and emits exactly the
# `dist/` layout the npm package had, so consumers below changed only their
# source path. It builds `model_explorer` too, and must: `worker_service.ts`
# constructs its worker from a runtime string rather than `new URL(...)`, so the
# `custom_element` target emits no worker chunk of its own.
#
# See the `.ai/` model explorer design and `patches/` for why the patch exists.

MODEL_EXPLORER   := vendored/ocaml-model-explorer/model-explorer
VISUALIZER_SRC   := $(MODEL_EXPLORER)/src/ui
VISUALIZER_DIST  := $(VISUALIZER_SRC)/custom_element_npm/dist
VISUALIZER_PATCH := $(abspath patches/model-explorer-custom-element-worker.patch)

# CI checks submodules out top-level only, by deliberate policy (ci.yml), so
# the nested one is named here the same way pytorch's two are.
#
# Guarded on the checkout already existing rather than run unconditionally: the
# CI jobs initialise it on the RUNNER, before the cache step that needs its
# commit for a key, and this target then runs again inside the devcontainer
# against the same bind-mounted tree. Re-running `git submodule update` across
# that boundary is work at best and a `dubious ownership` failure at worst.
visualizer.submodule:
	@test -f $(VISUALIZER_SRC)/package.json || { \
		git submodule update --init --depth 1 vendored/ocaml-model-explorer && \
		git -C vendored/ocaml-model-explorer submodule update --init --depth 1 model-explorer; }

# Idempotent, and it REFUSES rather than skips. A tree that silently went
# unpatched fails later, in an Angular type error that says nothing about the
# submodule having moved.
visualizer.patch: visualizer.submodule
	@cd $(MODEL_EXPLORER) && \
	if git apply --reverse --check $(VISUALIZER_PATCH) 2>/dev/null; then \
		echo "visualizer: patch already applied"; \
	elif git apply --check $(VISUALIZER_PATCH) 2>/dev/null; then \
		git apply $(VISUALIZER_PATCH) && echo "visualizer: patch applied"; \
	else \
		echo "visualizer: $(VISUALIZER_PATCH)" >&2; \
		echo "  no longer applies at $$(git rev-parse --short HEAD)." >&2; \
		echo "  Re-derive it against the new custom_element stand-in, or drop it" >&2; \
		echo "  if upstream has fixed the target. See patches/ for the rationale." >&2; \
		exit 1; \
	fi

# File-targeted, with EVERY step inside the recipe, so an existing bundle costs
# nothing at all: no npm ci, no patch, no Angular build. That is what makes the
# CI cache worth having -- keyed on the submodule commit, a hit skips a
# 1191-package install and two Angular builds outright. A prerequisite on
# node_modules would defeat it, since a cached bundle with no node_modules would
# reinstall and then rebuild against the newer timestamp.
#
# There is no dep-tracking on the submodule source, the same caveat `data/dune`
# carries: after bumping the submodule, `rm -rf $(VISUALIZER_DIST)` to rebuild.
$(VISUALIZER_DIST)/main_browser.js:
	$(MAKE) visualizer.patch
	cd $(VISUALIZER_SRC) && npm ci --no-audit --no-fund
	cd $(VISUALIZER_SRC) && PATH="$$PWD/node_modules/.bin:$$PATH" ./scripts/build_npm.sh

visualizer.build: $(VISUALIZER_DIST)/main_browser.js

# --- Contract spike -----------------------------------------------
#
# Drives the real Model Explorer element to settle the questions the browser
# coordinator design assumes. Needs node, npm and a downloaded Chromium, so it
# is outside every other target; its ANSWERS are recorded in
# the `.ai/` model explorer design and do not need re-deriving to read.

spike.setup: visualizer.build
	cd web && npm ci --no-audit --no-fund
	cd web && PLAYWRIGHT_BROWSERS_PATH="$(abspath web/.playwright-browsers)" \
		npm run install:chromium
	mkdir -p web/src/vendor
	cp -r $(VISUALIZER_DIST)/* web/src/vendor/

# Five specs, deliberately different in what they check. The contract spike drives a
# hand-authored fixture to settle questions about the RENDERER; the session gate
# drives the session `visualize` actually produced, to settle a question about
# US -- whether a document [Me_session.validate] accepts is a document the
# renderer accepts. Our validator is our own reading of the schema. The Path B
# gate settles whether the cancellation LIFECYCLE is real, the comparison gate
# whether the two-pane surface is -- panes, a supplied correspondence, and
# per-pane data -- and the flow gate what the SELECTED-NODE event actually
# emits: `NodeInfo` carries no origin bit, so the flow adapter can only separate
# a user's click from its own setup `selectNode` by the identity and order of
# the events, and this enumerates that sequence rather than assuming it. The
# last three assert nearly everything they record: they are the premises their
# designs rest on, not observations about a third party we must accommodate.
spike.runtest:
	opam exec -- dune exec test/model_explorer/spike/gen_fixture.exe -- web/src
	opam exec -- dune exec bin/native_graph.exe -- visualize \
		--model modules/devcontainer.pytorch-image-models/models/mobilenetv2_050/models/model.json \
		--verify-symbolic quick --output web/src/session.json
	@detail_value=$$(jq -er 'first(.graphCollections[] | .graphs[] | select(.id == "g/kernel/000") | .nodes[] | .id | select(test("^v[0-9]+$$")) | ltrimstr("v"))' web/src/session.json); \
	opam exec -- dune exec bin/native_graph.exe -- detail \
		--model modules/devcontainer.pytorch-image-models/models/mobilenetv2_050/models/model.json \
		--graph g/kernel/000 --value "$$detail_value" --output web/src/detail-delta.json
	cd web && PLAYWRIGHT_BROWSERS_PATH="$(abspath web/.playwright-browsers)" \
		npm run spike

webapp.npm-install:
	cd web && npm ci --no-audit --no-fund

# The lowering worker links the vendored Rivet (lowering_view's assembly family),
# and the devcontainer's own copy is coralview's pin-depends one, so every build
# of the site -- pages.yml included -- pins vendored/rivet first.
webapp.build: webapp.npm-install visualizer.build rivet.install
	opam exec -- dune build js/webapp/webapp_worker.bc.js js/webapp/lowering_worker.bc.js js/webapp/webapp_bridge.bc.js
	node web/scripts/build-webapp.mjs

webapp.serve: webapp.build
	cd webapp-dist && ../web/node_modules/.bin/http-server -p 8123 -c-1

webapp.runtest:
	node --check web/app/app.js
	node --check web/app/code_pane.js
	node --check web/app/coordinator.js
	node --check web/app/inspector.js
	node --check web/app/panels.js
	node --check web/app/presentation.js
	node --check web/app/renderer.js
	node --check web/app/source_store.js
	node --test web/test/renderer-unit.test.mjs web/test/webapp-unit.test.mjs \
	  web/test/presentation-unit.test.mjs web/test/inspector-unit.test.mjs web/test/code-pane-unit.test.mjs web/test/edge-diff-unit.test.mjs

# The jsoo bridge itself, driven the way the page drives it. Separate from
# webapp.runtest because it reads the dune output, which that target
# deliberately does not build -- and it is the only place the `Js.Unsafe`
# options decoder, its normalised echo, and a malformed raw JS value can be
# reached at all: test/model_explorer links model_explorer_export, not this
# executable.
webapp.bridge-runtest: webapp.build
	opam exec -- dune build bin/native_graph.exe
	node --test web/test/bridge-unit.test.mjs web/test/lowering-worker.test.mjs web/test/session-worker.test.mjs

# nf_regnet_b0 is in the gate's catalogue because its expression graphs outgrow
# the session, so the page's request for an omitted one has a real case. The
# recipe assembles that catalogue itself: a target-specific MODELS would reach
# `webapp.build` only when this target is the first to need it, and in CI's
# `make webapp.bridge-runtest webapp.browser-runtest` it is not.
webapp.browser-runtest: webapp.build
	MODELS="mobilenetv2_050 nf_regnet_b0" node web/scripts/build-webapp.mjs
	cd web && PLAYWRIGHT_BROWSERS_PATH="$(abspath web/.playwright-browsers)" npm run webapp

check: build format runtest melange.build melange.runtest
	git diff --check HEAD

# The local pre-commit gate: every check that needs no extra toolchain or
# downloaded model data (the JS backends and the pt2/inference suites are
# excluded -- see make js.runtest / make pt2.runtest). check.doc-refs,
# check.exceptions and check.file-size run first since, like in CI, they need no build. Deliberately excludes
# verify.pristine: that target asserts NO uncommitted changes, which is
# never true of the changes precommit is meant to check.
precommit: build runtest format check.whitespace check.doc-refs \
	check.exceptions check.file-size check.int-signatures check.libraries \
	check.loop-freeze check.variant-order
