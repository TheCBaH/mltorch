/* What the page knows about a session, and nothing it does not.
 *
 * Pure: no DOM, no fetch, no renderer. Everything here is a function of a
 * bridge-validated session document plus the browser's own control state, which
 * is what makes it testable under `node --test` without a fake DOM.
 *
 * The one rule this module exists to enforce: a *navigable graph* comes from a
 * `View`, never from a capability. `feature:flow` is `available` today and names
 * `g/flow`, a graph no collection holds and no view points at -- so a page that
 * treated a capability's graph id as somewhere it could go would offer a
 * destination that does not exist.
 */

/* The stage vocabulary, in `Me_session.Capability.all_stages` order. Source,
 * Initial Native and Canonical are export backbones rather than choices: the
 * exporter builds them for every session, every comparison rests on them, and
 * `Me_request.Options.create` normalises by filtering this order without ever
 * ADDING to it -- so if the page did not send them, nothing would. */
export const BACKBONE_STAGES = Object.freeze(['source', 'initial_native', 'canonical']);
export const OPTIONAL_STAGES = Object.freeze(['native4d', 'stage_program', 'kernel', 'fusion']);
export const ALL_STAGES = Object.freeze([...BACKBONE_STAGES, ...OPTIONAL_STAGES]);
export const EFFORTS = Object.freeze(['quick', 'standard', 'thorough']);

/* Whether a constant boundary node renders at namespace "" (`explicit`, the
 * exporter's own output) or inside the longest common namespace of its
 * consumers (`grouped`, via the bridge's `groupConstants`). `grouped` is the
 * default: it is the one that gives a large model's initial fit a readable
 * architectural summary, and `explicit` is for a reader after the exporter's
 * own boundary graph. Independent of `stages`/`verify` -- it changes no
 * request, only which document text the renderer installs. */
export const CONSTANTS_MODES = Object.freeze(['explicit', 'grouped']);
export const DEFAULT_CONSTANTS = 'grouped';

const SOURCE_VIEW = 'v/source';
const STAGE_KIND = 'stage:';

const canonicalStages = (stages) => {
  const wanted = new Set(Array.isArray(stages) ? stages : []);
  return ALL_STAGES.filter((stage) => wanted.has(stage));
};

/* ------------------------------------------------------------ rank buckets */

/* `Map_verify.Verdict.rank` is HOW WEAK a verdict is: 0 vacuous, 1-2 proved,
 * 3-4 tested, 5 unproved, 6 refuted. Bucketing keys on that number and never on
 * the label text -- the label carries strength and coverage (`proved
 * (structural) [sampled 4]`) and is displayed verbatim, so parsing it back into
 * a category would be re-deriving something the rank already states exactly.
 *
 * Vacuous is neutral, not positive: a creation or a deletion claims nothing.
 * It sits below proved only so a claimless cluster cannot mask a real verdict
 * when a node's outputs are joined. */
export const RANK_BUCKETS = Object.freeze([
  { name: 'vacuous', ranks: [0], bg: '#e0e3e7', title: 'Vacuous', meaning: 'creation or deletion; no equivalence claim' },
  { name: 'proved', ranks: [1, 2], bg: '#a5d6a7', title: 'Proved', meaning: 'symbolic equality at the stated strength and coverage' },
  { name: 'tested', ranks: [3, 4], bg: '#90caf9', title: 'Tested', meaning: 'deterministic probe evidence; not a proof' },
  { name: 'unproved', ranks: [5], bg: '#ffcc80', title: 'Unproved', meaning: 'no claim established, often a budget or an unsupported tier' },
  { name: 'refuted', ranks: [6], bg: '#e53935', title: 'Refuted', meaning: 'a counterexample was found' },
]);

/** The bucket for a rank, or `null` for a value outside the known scale. */
export function bucketOfRank(rank) {
  if (!Number.isInteger(rank)) return null;
  return RANK_BUCKETS.find((bucket) => bucket.ranks.includes(rank)) ?? null;
}

/* ------------------------------------------------------------ capabilities */

const KEY_NAMES = Object.freeze({
  'stage:source': 'Exported Program',
  'stage:initial_native': 'Initial Native',
  'stage:canonical': 'Canonical Native',
  'stage:native4d': 'Native4D',
  'stage:stage_program': 'Stage Program',
  'stage:kernel': 'Kernel',
  'stage:fusion': 'Kernel fusion',
  'feature:flow': 'Export flow',
  'feature:verification': 'Symbolic verification',
  'feature:pass_audits': 'Per-pass audits',
  'feature:fold': 'Constant/payload folding',
  'feature:expression_detail': 'Expression detail',
  'feature:loop_ir': 'Loop IR',
  'feature:codegen': 'Code generation',
});

/* `Capability.reason`, spelled for a reader. A reason the exporter adds later
 * falls through to its own wire tag rather than being described wrongly. */
const REASONS = Object.freeze({
  unsupported_operator: 'an operator this build does not support',
  unsupported_input: 'an input this build does not support',
  unsupported_graph_shape: 'a graph shape this build does not support',
  outside_dialect_domain: 'the graph is outside that dialect’s domain',
  over_limit: 'a resource limit was reached',
  requires_payloads: 'this source carries no constant payloads',
  prerequisite_unavailable: 'a prerequisite output is unavailable',
  not_implemented: 'not implemented',
});

/* Scoped: the whole-model output does not exist, but a single operator's Loop IR
 * and code do, behind Show lowering. Saying only "not implemented" read as
 * "this build cannot lower anything". */
const WHOLE_MODEL_NOT_IMPLEMENTED = 'Whole-model export \u2014 not implemented. '
  + 'Per-operator Loop IR and code: select a Canonical Native operator, then Show lowering.';

/* Never `Available`, and never `Not_requested` either -- there is nothing to
 * ask for. Saying "not requested" here would read as "you did not ask". */
const PERMANENTLY_ABSENT = new Set(['feature:loop_ir', 'feature:codegen']);

/**
 * How one capability row should read. Four states, deliberately distinct:
 * `available`, `not_requested` (you can ask for this), `unavailable` (you did,
 * and here is the exporter's own reason), `unimplemented` (it does not exist).
 */
export function capabilityWording(capability) {
  const key = capability?.key ?? '';
  const name = KEY_NAMES[key] ?? key;
  const status = capability?.status ?? {};
  if (PERMANENTLY_ABSENT.has(key)) {
    return { key, name, state: 'unimplemented', title: 'Not implemented', detail: WHOLE_MODEL_NOT_IMPLEMENTED };
  }
  if (status.state === 'available') return { key, name, state: 'available', title: 'Available', detail: '' };
  if (status.state === 'not_requested') {
    return { key, name, state: 'not_requested', title: 'Not requested', detail: 'this output was left out of the request' };
  }
  const reason = REASONS[status.reason] ?? status.reason ?? 'no reason given';
  const detail = status.detail ? `${reason} — ${status.detail}` : reason;
  return { key, name, state: 'unavailable', title: 'Unavailable', detail };
}

/**
 * The report's three groups, in reading order: a setting the user left off
 * (`not_requested`), the exporter's own reason (`unavailable`), and outputs
 * that do not exist for a whole model (`unimplemented`). Available rows are
 * not listed. Each group keeps the order the session declared.
 */
export const CAPABILITY_GROUPS = Object.freeze([
  { state: 'not_requested', title: 'Not requested' },
  { state: 'unavailable', title: 'Unavailable' },
  { state: 'unimplemented', title: 'Whole-model outputs not implemented' },
]);

export function groupCapabilities(capabilities) {
  const rows = capabilities.map(capabilityWording);
  return CAPABILITY_GROUPS
    .map((group) => ({ ...group, rows: rows.filter((r) => r.state === group.state) }))
    .filter((group) => group.rows.length > 0);
}

/**
 * Verification outcomes per stage graph: the `verification` node data set, one
 * entry per graph that carries results, as `{graph, nodes, labels}` where
 * `labels` is `[{label, count}]` in first-seen order. A graph with no results
 * has no entry, so a stage never claims it was checked when nothing says so.
 */
export function verificationByGraph(index) {
  const out = new Map();
  for (const set of index?.nodeDataSets ?? []) {
    if (set?.name !== 'verification' || !Array.isArray(set.results) || set.results.length === 0) continue;
    const counts = new Map();
    for (const r of set.results) {
      const label = r?.value?.label ?? String(r?.value?.value ?? '');
      counts.set(label, (counts.get(label) ?? 0) + 1);
    }
    out.set(set.graph, { graph: set.graph, nodes: set.results.length, labels: [...counts].map(([label, count]) => ({ label, count })) });
  }
  return out;
}

/** The stage picker's text for one view: its label, then what verification found there. */
export function stageOptionLabel(view, outcomes) {
  const found = outcomes?.get(view.graph);
  return found ? `${view.label} \u00b7 verified: ${found.nodes} node${found.nodes === 1 ? '' : 's'}` : view.label;
}

/* --------------------------------------------------------------- model support */

/**
 * Whether `stage` (one of `OPTIONAL_STAGES`) is known to work for a catalogue
 * model, from the payload-free sweep `build-webapp.mjs` embeds as each
 * model's `support`. `support` is `null` when the model was not in that
 * sweep; callers must then treat every stage as `known: false` and never
 * filter or disable on it -- absence of evidence is not evidence of failure.
 *
 * `stage_program` tracks `nativeBuilds` alone: `Me_export` gives it no
 * `Unavailable` reason of its own (a failure there is Fatal, not a gradeable
 * capability -- see the `.ai/` pt2 model support doc), so once Native import
 * succeeds the stage program always builds. `kernel` and `fusion` share one
 * signal because Fusion is a view over the same kernel graph and always
 * mirrors its Ready/Refused outcome.
 */
export function stageSupport(support, stage) {
  if (!support) return { known: false, available: true, blocker: null };
  if (support.nativeBuilds !== true) {
    const blocker = support.native4dBlocker ?? support.kernelBlocker ?? 'Native import fails for this model.';
    return { known: true, available: false, blocker };
  }
  if (stage === 'native4d') {
    const available = support.native4dConverts === true;
    return { known: true, available, blocker: available ? null : support.native4dBlocker };
  }
  if (stage === 'stage_program') return { known: true, available: true, blocker: null };
  const available = support.kernelConverts === true;
  return { known: true, available, blocker: available ? null : support.kernelBlocker };
}

/**
 * Whether a model should stay in the catalogue selector while `optional` is
 * requested. A model is filtered out only when the sweep KNOWS a requested
 * stage will not work; an unknown answer never hides a model.
 */
export function modelMatchesStages(support, optional) {
  return (optional ?? []).every((stage) => {
    const info = stageSupport(support, stage);
    return !info.known || info.available;
  });
}

/* --------------------------------------------------------------- the index */

const isDetailView = (view) => view?.kind === 'detail' && typeof view.id === 'string' && typeof view.graph === 'string';
const isStageView = (view) => typeof view?.kind === 'string' && view.kind.startsWith(STAGE_KIND);

/* Only when the row is `available` AND carries the payload its key requires.
 * `Capability.compatible` guarantees that pairing on the producing side; this
 * re-checks it because reading `.verificationSummary` off an `unavailable` row
 * would otherwise quietly yield `undefined` and render as "no findings". */
function payload(capability, kind) {
  const status = capability?.status;
  if (status?.state !== 'available') return null;
  return status.payload?.kind === kind ? status.payload : null;
}

/* Declared comparisons, in session order, keyed by their own id.
 *
 * `Session.validate` already guarantees the ids are unique and both panes
 * resolve, so this re-reads rather than re-validates -- but it DROPS a record
 * whose id is absent, non-string or repeated instead of letting one silently
 * win. That cannot arrive from the bridge today; if the boundary ever changes,
 * an absent comparison is a selector entry that does not appear, while a
 * silently chosen one is a pane pair nobody asked for.
 *
 * A pane's shape is checked here too, for the same reason: the selector must
 * not offer a comparison the renderer will then refuse before connection.
 */
const pane = (p) =>
  p && typeof p.collection === 'string' && typeof p.graph === 'string';

function indexComparisons(raw) {
  const comparisons = [];
  const comparisonById = new Map();
  for (const c of Array.isArray(raw) ? raw : []) {
    if (!c || typeof c.id !== 'string' || c.id === '') continue;
    if (comparisonById.has(c.id)) continue;
    if (!pane(c.left) || !pane(c.right)) continue;
    comparisonById.set(c.id, c);
    comparisons.push(c);
  }
  return { comparisons, comparisonById };
}

/* The flow spine, retained ONLY when every link it needs resolves.
 *
 * `Me_session.validate` now binds the destination -- the spine's graph, its one
 * `View.Flow`, and the `feature:flow` capability -- so the bridge has already
 * proved all of this. This re-reads rather than re-validates, for the reason
 * `indexComparisons` does: if that boundary ever changes, a broken link should
 * make one node non-actionable, never route by graph name, layer, label or
 * transition order.
 *
 * A capability is never consulted. `feature:flow` is `available` on sessions
 * that carry no navigable flow at all, which is exactly the trap this module
 * exists to avoid.
 */
function indexFlow(raw, { flowView, viewById, comparisonById }) {
  if (!raw || !flowView) return { flow: null, stateById: new Map(), transitionById: new Map() };
  if (typeof raw.graph !== 'string' || raw.graph !== flowView.graph) {
    return { flow: null, stateById: new Map(), transitionById: new Map() };
  }
  const stateById = new Map();
  for (const st of Array.isArray(raw.states) ? raw.states : []) {
    if (!st || typeof st.id !== 'string' || stateById.has(st.id)) continue;
    // A state opens its DECLARED view, and only if that view is a stage view
    // over the state's own graph -- the same three facts `Session.validate`
    // checks, re-read so a broken one is merely non-actionable here.
    const view = typeof st.view === 'string' ? viewById.get(st.view) : undefined;
    if (!view || view.graph !== st.graph) continue;
    stateById.set(st.id, st);
  }
  const transitionById = new Map();
  for (const tr of Array.isArray(raw.transitions) ? raw.transitions : []) {
    if (!tr || typeof tr.id !== 'string' || transitionById.has(tr.id)) continue;
    // `comparison` is optional; when present it must resolve. An unpaired
    // transition is honest absence and stays actionable-as-nothing, which is a
    // different thing from a transition naming a comparison that is gone.
    if (tr.comparison !== undefined && tr.comparison !== null
        && !comparisonById.has(tr.comparison)) continue;
    transitionById.set(tr.id, tr);
  }
  return { flow: raw, stateById, transitionById };
}

/* One graph's nodes by id, the consumers of each node's outputs and the node
 * data values naming it, read from the raw session. Built on first use and kept
 * (`index.graph`): grouping changes only namespaces, never ids or edges, so the
 * answer is the same for every constants mode. `consumers` maps a node id to
 * `{ node, input, output }` rows -- the consumer, the input id on it and the
 * output slot of this node it reads. `values` maps a node id to
 * `{ set, value, label }` rows, one per node data set of the graph. */
function indexGraph(session, graphId) {
  const byId = new Map();
  const consumers = new Map();
  const values = new Map();
  for (const c of Array.isArray(session?.graphCollections) ? session.graphCollections : []) {
    for (const g of Array.isArray(c?.graphs) ? c.graphs : []) {
      if (g?.id !== graphId) continue;
      for (const n of Array.isArray(g.nodes) ? g.nodes : []) {
        if (typeof n?.id === 'string' && !byId.has(n.id)) byId.set(n.id, n);
      }
      for (const n of byId.values()) {
        for (const e of Array.isArray(n.incomingEdges) ? n.incomingEdges : []) {
          const row = { node: n.id, input: e?.targetNodeInputId ?? '', output: e?.sourceNodeOutputId ?? '' };
          const list = consumers.get(e?.sourceNodeId);
          if (list) list.push(row); else consumers.set(e?.sourceNodeId, [row]);
        }
      }
    }
  }
  for (const set of Array.isArray(session?.nodeDataSets) ? session.nodeDataSets : []) {
    if (set?.graph !== graphId) continue;
    for (const r of Array.isArray(set.results) ? set.results : []) {
      const row = { set: set.name, value: r?.value?.value, label: r?.value?.label ?? null };
      const list = values.get(r?.nodeId);
      if (list) list.push(row); else values.set(r?.nodeId, [row]);
    }
  }
  return { byId, consumers, values };
}

/**
 * The defensive index. The document has already passed
 * `Me_session.Session.validate` in the bridge, so this re-reads rather than
 * re-validates: a missing or malformed field becomes absent, never a throw,
 * because a panel that cannot render is not a reason to lose the graph.
 */
/* Each stage node's expression graph, as the session links it: `{ linked,
 * operator, detailView }` keyed by `graph + '\u0000' + node`; `detailView` is the
 * linked `expr/...` graph id (also its declared view's id), or null. `operator` is the canonical
 * Native node id it computes (`n<k>`): a canonical node's own id, or a Stage or
 * Kernel value's `canonical_native_node`; `linked` is whether an expression
 * graph is installed for it. A node with neither is absent. */
function indexComputations(session, views) {
  const stageGraphs = new Set(views.map((v) => v.graph));
  const canonical = views.find((v) => v.kind === 'stage:canonical')?.graph ?? null;
  const out = new Map();
  for (const c of Array.isArray(session?.graphCollections) ? session.graphCollections : []) {
    for (const g of Array.isArray(c?.graphs) ? c.graphs : []) {
      if (!stageGraphs.has(g?.id)) continue;
      for (const n of Array.isArray(g.nodes) ? g.nodes : []) {
        const origin = (n.attrs || []).find((a) => a?.key === 'canonical_native_node')?.value;
        const operator = g.id === canonical && /^n\d+$/.test(n.id) ? n.id
          : typeof origin === 'string' && /^n\d+$/.test(origin) ? origin : null;
        if (!operator) continue;
        const detailView = (n.subgraphIds || []).find((id) => typeof id === 'string' && id.startsWith('expr/')) ?? null;
        out.set(`${g.id}\u0000${n.id}`, { linked: detailView !== null, operator, detailView });
      }
    }
  }
  return { canonicalGraph: canonical, computationByNode: out };
}

export function buildIndex(sessionText) {
  const session = typeof sessionText === 'string' ? JSON.parse(sessionText) : sessionText;
  const capabilities = Array.isArray(session?.capabilities) ? session.capabilities : [];
  const capabilityByKey = new Map(capabilities.map((c) => [c?.key, c]));
  /* `flow` and `compare` kinds are excluded: neither is a single-graph
   * destination this delivery can open. */
  const views = (Array.isArray(session?.views) ? session.views : []).filter(isStageView);
  const verification = payload(capabilityByKey.get('feature:verification'), 'verification_summary');
  const audits = payload(capabilityByKey.get('feature:pass_audits'), 'pass_audit_status');
  const { comparisons, comparisonById } = indexComparisons(session?.comparisons);
  const viewById = new Map(views.map((v) => [v.id, v]));
  /* A detail view is the expression graph of one operator, declared once it is
   * installed. It is a single-graph destination like a stage view, but never a
   * stage: no selector lists it and no stage-only rule admits it. */
  const detailViews = (Array.isArray(session?.views) ? session.views : []).filter(isDetailView);
  const detailViewById = new Map(detailViews.map((v) => [v.id, v]));
  const graphs = new Map();
  /* Separate from `viewById` on purpose. A flow view must never satisfy a
   * `{kind:'single'}` descriptor: the renderer's stage-only route would then be
   * reachable by a typo, which is the one failure the strict route exists to
   * prevent. Exactly one, or none -- `Session.validate` guarantees uniqueness,
   * and a second here means the document changed under us. */
  const flowViews = (Array.isArray(session?.views) ? session.views : [])
    .filter((v) => v?.kind === 'flow' && typeof v.id === 'string' && typeof v.graph === 'string');
  const flowView = flowViews.length === 1 ? flowViews[0] : null;
  const { flow, stateById, transitionById } =
    indexFlow(session?.flow, { flowView, viewById, comparisonById });
  const { canonicalGraph, computationByNode } = indexComputations(session, views);
  return {
    model: session?.model ?? null,
    defaultView: typeof session?.defaultView === 'string' ? session.defaultView : null,
    views,
    viewById,
    detailViewById,
    /* Lazy and memoised per index: a graph nobody selects in is never walked. */
    graph: (graphId) => {
      if (!graphs.has(graphId)) graphs.set(graphId, indexGraph(session, graphId));
      return graphs.get(graphId);
    },
    /* Null unless the whole destination resolves, so a control can key on it
     * directly rather than re-deriving the condition. */
    flowView: flow ? flowView : null,
    flow,
    stateById,
    transitionById,
    /* A comparison names only `{collection, graph}` per pane, and its own label
     * is prose ("exported program -> initial"). Pane HEADINGS come from the
     * stage view that declares the same graph, which is a lookup rather than a
     * derivation -- no graph id is ever built from a stage name. First
     * declaration wins; a graph no view names falls back to its own id. */
    viewByGraph: new Map(views.map((v) => [v.graph, v]).reverse()),
    canonicalGraph,
    computationByNode,
    capabilities,
    capabilityByKey,
    diagnostics: Array.isArray(session?.diagnostics) ? session.diagnostics : [],
    comparisons,
    comparisonById,
    nodeDataSets: Array.isArray(session?.nodeDataSets) ? session.nodeDataSets : [],
    /* Arrays of `{label, count}` where `count` is a DECIMAL STRING
     * (`int64_as_string`): displayed verbatim, never parsed through `Number`,
     * which loses exactness past 2^53. */
    verification: verification?.verificationSummary ?? null,
    passAudits: audits?.passAuditStatus ?? null,
  };
}

/* ------------------------------------------------------------- selection */

/**
 * The ordered view preference for a load. The renderer resolves it against the
 * arriving document and enforces stage-only at every rung; this only says what
 * the page would like. Source first is a browser default for reading order --
 * the exporter keeps Canonical as its own `defaultView` for the CLI.
 */
export function preferredViews(urlView) {
  return urlView && urlView !== SOURCE_VIEW ? [urlView, SOURCE_VIEW] : [SOURCE_VIEW];
}

/* ---------------------------------------------------------- presentation */

/**
 * What the page is showing, as a closed sum with exactly one branch active.
 *
 * This replaces "the current view id" at the app boundary. A comparison is not
 * a view and cannot be encoded as one: it names two graphs, and `View` names
 * one. Phase 4 adds a third branch (`flow`), which is why every consumer
 * switches on `kind` rather than testing for the presence of a field.
 */
export const singlePresentation = (view) => ({ kind: 'single', view });
export const comparisonPresentation = (comparison) => ({ kind: 'comparison', comparison });
export const flowPresentation = (view) => ({ kind: 'flow', view });

/** The browser's own default: source first, for reading order. */
export const defaultPresentation = () => singlePresentation(SOURCE_VIEW);

/**
 * A descriptor resolved against a session, or `null` if it names nothing the
 * document declares. `null` is the whole error vocabulary on purpose: every
 * caller's response is the same -- fall back and say so -- and a richer result
 * would invite a caller to render a destination that does not exist.
 */
export function resolvePresentation(index, presentation) {
  if (!index || !presentation) return null;
  if (presentation.kind === 'single') {
    return index.viewById.has(presentation.view) || index.detailViewById.has(presentation.view)
      ? presentation : null;
  }
  if (presentation.kind === 'comparison') {
    return index.comparisonById.has(presentation.comparison) ? presentation : null;
  }
  if (presentation.kind === 'flow') {
    // Against the ONE resolved flow view, never against `viewById`: a stage
    // view id must not become a flow presentation any more than the reverse.
    return index.flowView && index.flowView.id === presentation.view ? presentation : null;
  }
  return null;
}

/* Views whose nodes the lowering pane can describe (alphabetical). */
const LOWERING_VIEW_KINDS = Object.freeze(['stage:canonical', 'stage:native4d']);

/**
 * The workspace mode, derived from what is on screen and never stored beside
 * it: a flow or a comparison is Transformations; a single canonical or Native4D
 * view with the lowering pane open is Lowering; everything else is Graph. There
 * is no URL key for it -- the presentation and the lowering destination already
 * say everything it would. `index` resolves a view id to its kind.
 */
export function modeOf(presentation, lowerState, index = null) {
  if (presentation?.kind === 'flow' || presentation?.kind === 'comparison') return 'transformations';
  if (presentation?.kind === 'single' && lowerState
    && LOWERING_VIEW_KINDS.includes(index?.viewById.get(presentation.view)?.kind)) return 'lowering';
  return 'graph';
}

/* ------------------------------------------------------- transformations */

/* The stage views in PIPELINE order -- the order the export builds them in
 * (`ALL_STAGES`) -- rather than the order a session happens to declare them in,
 * which is alphabetical by view id (`v/canonical, v/initial, v/source, ...`) and
 * reads as a shuffle. The order is deliberately not alphabetical: it carries
 * meaning (each stage is produced from the one before it), so it has one source,
 * `ALL_STAGES`. A view whose stage is not in that list keeps its declared place
 * after the known ones. */
export function pipelineViews(views) {
  const rank = (view) => {
    const at = ALL_STAGES.indexOf(String(view?.kind ?? '').slice(STAGE_KIND.length));
    return at < 0 ? ALL_STAGES.length : at;
  };
  return views.map((view, order) => ({ view, order }))
    .sort((a, b) => rank(a.view) - rank(b.view) || a.order - b.order)
    .map(({ view }) => view);
}

/* The flow's transitions as a picker lists them: `before -> after`, from the
 * states the flow declares, with `comparison` set only when the transition names
 * a comparison the session resolves. An unpaired transition stays listed -- its
 * absence of a comparison is something to read, not something to hide. */
export function transitionChoices(index) {
  const states = new Map((Array.isArray(index?.flow?.states) ? index.flow.states : []).map((s) => [s.id, s]));
  return (Array.isArray(index?.flow?.transitions) ? index.flow.transitions : []).map((t) => {
    const name = (id) => states.get(id)?.label ?? id;
    const comparison = typeof t.comparison === 'string' && index.comparisonById.has(t.comparison) ? t.comparison : null;
    return { id: t.id, label: `${name(t.before)} \u2192 ${name(t.after)}`, comparison };
  });
}

/* ------------------------------------------------------------- edge diff */

/* What a changed input is, as the two sides were OBSERVED. Alphabetical. A tag
 * says what differs between the two graphs; it never says which pass caused it,
 * because the session carries no per-pass evidence for a node (that would need
 * the exporter to say so). */
export const CHANGE_TAGS = Object.freeze([
  'became_constant', 'input_added', 'input_removed', 'no_longer_constant', 'producer_changed', 'same',
]);

const isConstantId = (id) => typeof id === 'string' && id.startsWith('const:');

/* The nodes of the other pane that correspond to `nodeId` on `side`, and how the
 * comparison says so: `mapping` -- every correspondence component containing it,
 * kept as a list because a component may hold several nodes on a side;
 * `same_id` -- no component names it, the comparison declares that equal ids
 * correspond (`matchNodeIdFallback`) and the other graph has the id; `none`. */
function counterpartsOf(index, comparison, side, nodeId) {
  const other = side === 'left' ? 'right' : 'left';
  const entries = Array.isArray(comparison?.sync?.entries) ? comparison.sync.entries : [];
  const ids = [];
  for (const entry of entries) {
    if (Array.isArray(entry?.[side]) && entry[side].includes(nodeId)) {
      for (const id of Array.isArray(entry?.[other]) ? entry[other] : []) if (!ids.includes(id)) ids.push(id);
    }
  }
  if (ids.length > 0) return { kind: 'mapping', ids };
  if (comparison?.sync?.matchNodeIdFallback === true && index.graph(comparison[other].graph).byId.has(nodeId)) {
    return { kind: 'same_id', ids: [nodeId] };
  }
  return { kind: 'none', ids: [] };
}

/**
 * How the inputs of `nodeId` (on `side` of `comparison`) differ from those of
 * its counterparts, from the retained session alone -- no request.
 *
 * Inputs are paired by POSITION in each node's incoming edge list, never by
 * tensor id: a tensor id is renumbered between graphs (the Linear weight is
 * `t728` on both Initial and Canonical but its input is `t727` on one and `t725`
 * on the other), so an id is not a stable key, while an operator's input order
 * is. A producer is `{ id, label, tensor, constant }`, `tensor` being the input
 * id on that node. `left`/`right` always name the comparison's own panes,
 * whichever side was selected. `same` needs the two producers to correspond by
 * the comparison's own rule, not merely to look alike.
 *
 * `counterparts` holds one entry per counterpart (a one-to-many component gives
 * several), each paired on its own; nothing is merged across them.
 */
export function edgeDiff(index, comparison, side, nodeId) {
  const other = side === 'left' ? 'right' : 'left';
  const graphs = { left: index.graph(comparison.left.graph), right: index.graph(comparison.right.graph) };
  const node = graphs[side].byId.get(nodeId) ?? null;
  const found = counterpartsOf(index, comparison, side, nodeId);
  const producer = (graph, edge) => {
    if (!edge) return null;
    const p = graph.byId.get(edge.sourceNodeId);
    return { id: edge.sourceNodeId, label: p?.label ?? edge.sourceNodeId, tensor: edge.targetNodeInputId ?? '', constant: isConstantId(edge.sourceNodeId) };
  };
  const edgesOf = (n) => (Array.isArray(n?.incomingEdges) ? n.incomingEdges : []);
  const corresponds = (leftId, rightId) => counterpartsOf(index, comparison, 'left', leftId).ids.includes(rightId);
  const classify = (left, right) => {
    if (!left) return 'input_added';
    if (!right) return 'input_removed';
    if (right.constant && !left.constant) return 'became_constant';
    if (left.constant && !right.constant) return 'no_longer_constant';
    return corresponds(left.id, right.id) ? 'same' : 'producer_changed';
  };
  const counterparts = found.ids.map((id) => {
    const there = graphs[other].byId.get(id) ?? null;
    const pair = side === 'left' ? [node, there] : [there, node];
    const [leftEdges, rightEdges] = [edgesOf(pair[0]), edgesOf(pair[1])];
    const rows = Array.from({ length: Math.max(leftEdges.length, rightEdges.length) }, (_, position) => {
      const left = producer(graphs.left, leftEdges[position]);
      const right = producer(graphs.right, rightEdges[position]);
      return { position, left, right, change: classify(left, right) };
    });
    return { id, label: there?.label ?? id, found: there !== null, rows, changed: rows.filter((r) => r.change !== 'same').length };
  });
  return { side, nodeId, label: node?.label ?? nodeId, found: node !== null, correspondence: found.kind, counterparts };
}

/* The comparisons that involve a graph, for a node's "Compare with ..." offers:
 * `{ id, label, other }` where `other` is the graph on the opposite pane. */
export function comparisonsOf(index, graphId) {
  return index.comparisons.flatMap((c) => (c.left.graph === graphId ? [{ id: c.id, label: c.label, other: c.right.graph }]
    : c.right.graph === graphId ? [{ id: c.id, label: c.label, other: c.left.graph }] : []));
}

/* Which pane of `comparison` a graph is on, or null; the left one when both are. */
export const sideOfGraph = (comparison, graphId) =>
  (comparison?.left?.graph === graphId ? 'left' : comparison?.right?.graph === graphId ? 'right' : null);

/** True when two descriptors name the same thing; used to skip no-op changes. */
export const samePresentation = (a, b) =>
  a?.kind === b?.kind
  && (a?.kind === 'comparison' ? a.comparison === b.comparison : a?.view === b?.view);

/**
 * Non-fatal text when a URL asked for a comparison this session does not
 * declare. Separate from `staleNotice` rather than a generalisation of it: the
 * two say different things -- a stale view falls back to another view, a stale
 * comparison falls back out of compare mode entirely -- and merging them would
 * make one sentence describe two different retreats.
 */
export function staleComparisonNotice(urlComparison, resolved) {
  if (!urlComparison || resolved) return '';
  return `This model has no comparison “${urlComparison}”; showing a single view instead.`;
}

/**
 * Non-fatal text when a URL asked for a flow this session does not carry. Its
 * own function for the same reason as the comparison one: a stale flow falls
 * back out of flow mode entirely, and the sentence has to say so. A capability
 * is never mentioned -- `feature:flow` can be available on a session with no
 * navigable flow, and quoting it would explain the wrong thing.
 */
export function staleFlowNotice(urlFlow, resolved) {
  if (!urlFlow || resolved) return '';
  return `This model has no export flow “${urlFlow}”; showing a single view instead.`;
}

/**
 * Non-fatal text when a URL asked for a view it did not get. No flag is needed
 * and none exists: staleness is exactly "a view was requested and a different
 * one is showing", which is two strings the caller already holds.
 */
export function staleNotice(urlView, viewId) {
  if (!urlView || urlView === viewId) return '';
  return `This model has no view “${urlView}”; showing ${viewId ? `“${viewId}”` : 'the default view'} instead.`;
}

/* --------------------------------------------------- controls and requests */

/**
 * The one place control state becomes a request. The backbones are appended
 * unconditionally, so the list is never empty and they can never be switched
 * off; optional stages are filtered through `OPTIONAL_STAGES` so the result is
 * already in `all_stages` order.
 *
 * `fold` is always false: no source this UI accepts can make folding available
 * (`feature:fold` is `unavailable requires_payloads` for every `model.json`),
 * so the control is inert and sending anything else would request a
 * configuration the page cannot display or reproduce.
 */
export function optionsFromControls({ optional = [], effort = null } = {}) {
  const wanted = new Set(optional);
  return {
    stages: [...BACKBONE_STAGES, ...OPTIONAL_STAGES.filter((s) => wanted.has(s))],
    fold: false,
    verifySymbolic: EFFORTS.includes(effort) ? effort : null,
  };
}

/**
 * The identity of a request, for deciding load-versus-present on a history
 * transition. Stages are canonicalised so a differently-spelled but equal
 * selection compares equal, exactly as `Options.create` treats it.
 */
export function requestKey(model, options) {
  return JSON.stringify([
    model ?? null,
    canonicalStages(options?.stages),
    options?.fold === true,
    EFFORTS.includes(options?.verifySymbolic) ? options.verifySymbolic : null,
  ]);
}

/* --------------------------------------------------------------- the URL */

/**
 * Catalogue sources only. `fold` is deliberately absent from this vocabulary:
 * the control is inert, so a decoded `fold=1` could not survive the next
 * `optionsFromControls()` and would make both the reproducible URL and
 * `requestKey` unstable. It joins when PT2 sources make the control real.
 *
 * An unusable value is treated as absent rather than as an error: an unknown
 * stage name is dropped, and a `stages` that names nothing known falls back to
 * the default rather than to a request for nothing.
 */
/* The lowering pane's destination: `node=nN`, `lower=<spelling>` and optionally
 * `lowercmp=<spelling>`. A preference rather than a destination, so a malformed
 * piece is dropped without a word. Only the SHAPE is checked here -- whether
 * the spelling names a real family and variant is the bridge's grammar, applied
 * where the bridge is (`app.js`). `node` and `lower` open the pane together; a
 * lone one opens nothing, and `lowercmp` means nothing without them. */
const NODE_SPELLING = /^n(0|[1-9][0-9]{0,8})$/;
const VARIANT_SPELLING = /^[a-z][a-z0-9_]*(:[A-Za-z0-9_,./-]+)?$/;
/* `dialect=` names the graph the node id belongs to; absent means Native. Only
 * the shape is checked here, the bridge's vocabulary says which are real. */
export const DEFAULT_DIALECT = 'native';
/* The stage view whose graph a dialect's node ids belong to, by the exporter's
 * stable view id (the one `?view=` already carries). Alphabetical. */
const LOWERING_VIEW_ID = Object.freeze({ native: 'v/canonical', native4d: 'v/native4d' });
export const loweringViewId = (dialect) => LOWERING_VIEW_ID[dialect] ?? null;
const DIALECT_SPELLING = /^[a-z][a-z0-9_]{0,30}$/;
export const isNodeSpelling = (text) => typeof text === 'string' && NODE_SPELLING.test(text);
export const isVariantSpelling = (text) => typeof text === 'string' && text.length <= 200 && VARIANT_SPELLING.test(text);

export function decodeLowering(query) {
  const node = query.get('node');
  const left = query.get('lower');
  if (!isNodeSpelling(node) || !isVariantSpelling(left)) return null;
  const right = query.get('lowercmp');
  const dialect = query.get('dialect');
  return {
    dialect: DIALECT_SPELLING.test(dialect ?? '') ? dialect : DEFAULT_DIALECT,
    node, left, right: isVariantSpelling(right) ? right : null,
  };
}

export const sameLowering = (a, b) =>
  (a === null || a === undefined) ? (b === null || b === undefined)
    : !!b && (a.dialect ?? DEFAULT_DIALECT) === (b.dialect ?? DEFAULT_DIALECT) && a.node === b.node && a.left === b.left && (a.right ?? null) === (b.right ?? null);

/* Same standing as a view the model does not have: the one malformed-looking
 * input that IS a destination, because it names a node of this model. */
export const staleNodeNotice = (node) =>
  `This model has no node “${node}”; the lowering pane was not opened.`;

export function decodeUrl(search) {
  const query = new URLSearchParams(search);
  const rawStages = query.get('stages');
  const stages = rawStages === null ? null : canonicalStages(rawStages.split(','));
  const verify = query.get('verify');
  const constants = query.get('constants');
  /* One closed choice, so a URL carrying ANY TWO of these names NEITHER: no
   * rule for picking a winner is non-arbitrary, and guessing would open a
   * presentation the link did not unambiguously ask for. */
  const branches = [
    ['comparison', query.get('comparison'), comparisonPresentation],
    ['flow', query.get('flow'), flowPresentation],
    ['view', query.get('view'), singlePresentation],
  ].filter(([, value]) => value);
  return {
    model: query.get('model'),
    presentation: branches.length === 1
      ? branches[0][2](branches[0][1])
      : null,
    stages: stages && stages.length > 0 ? stages : null,
    verify: EFFORTS.includes(verify) ? verify : null,
    constants: CONSTANTS_MODES.includes(constants) ? constants : null,
    lowering: decodeLowering(query),
  };
}

/** The constants mode a decoded URL implies -- `DEFAULT_CONSTANTS` absent a
 * recognised value, exactly as an unusable `stages`/`verify` falls back
 * rather than becoming an error. */
export const constantsFromUrl = (decoded) => decoded?.constants ?? DEFAULT_CONSTANTS;

/**
 * The query string for a reproducible catalogue selection, leading `?` included.
 *
 * Exactly one presentation key is ever written, and it is written from the
 * BRANCH rather than from two optional arguments -- which is what makes the
 * exclusivity above structural instead of a rule each caller has to remember.
 */
export function encodeUrl({ model, options, presentation, constants, lowering } = {}) {
  const query = new URLSearchParams();
  if (model) query.set('model', model);
  const stages = canonicalStages(options?.stages);
  if (stages.length > 0) query.set('stages', stages.join(','));
  if (EFFORTS.includes(options?.verifySymbolic)) query.set('verify', options.verifySymbolic);
  // Written only away from the default, so a plain shared link stays the
  // short, common case rather than always naming both toggle values.
  if (CONSTANTS_MODES.includes(constants) && constants !== DEFAULT_CONSTANTS) {
    query.set('constants', constants);
  }
  if (presentation?.kind === 'comparison' && presentation.comparison) {
    query.set('comparison', presentation.comparison);
  } else if (presentation?.kind === 'flow' && presentation.view) {
    query.set('flow', presentation.view);
  } else if (presentation?.kind === 'single' && presentation.view) {
    query.set('view', presentation.view);
  }
  if (lowering && isNodeSpelling(lowering.node) && isVariantSpelling(lowering.left)) {
    query.set('node', lowering.node);
    query.set('lower', lowering.left);
    if (lowering.dialect && lowering.dialect !== DEFAULT_DIALECT && DIALECT_SPELLING.test(lowering.dialect)) query.set('dialect', lowering.dialect);
    if (isVariantSpelling(lowering.right)) query.set('lowercmp', lowering.right);
  }
  const text = query.toString();
  return text ? `?${text}` : '';
}

/** Decoded URL options as the object `load()` takes. */
export function optionsFromUrl(decoded) {
  return {
    stages: decoded?.stages ?? [...ALL_STAGES],
    fold: false,
    verifySymbolic: decoded?.verify ?? null,
  };
}

/**
 * The control state an options object implies. Used both to restore the
 * checkboxes from a URL and to make them follow the bridge's NORMALISED echo
 * after a load, so what is ticked is always what was actually requested.
 */
export function controlsFromOptions(options) {
  const stages = options?.stages ?? [...ALL_STAGES];
  return {
    optional: OPTIONAL_STAGES.filter((stage) => stages.includes(stage)),
    effort: EFFORTS.includes(options?.verifySymbolic) ? options.verifySymbolic : null,
  };
}

/** The control state a decoded URL implies. */
export const controlsFromUrl = (decoded) => controlsFromOptions(optionsFromUrl(decoded));
