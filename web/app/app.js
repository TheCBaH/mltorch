import { Coordinator } from './coordinator.js';
import { Renderer } from './renderer.js';
import { SourceStore, validateCatalog } from './source_store.js';
import * as P from './presentation.js';
import * as panels from './panels.js';
import * as inspector from './inspector.js';
import * as codePane from './code_pane.js';

const $ = (id) => document.getElementById(id);
const status = $('status'), error = $('error'), notice = $('notice');
const select = $('catalogue'), file = $('local-file'), viewSelect = $('view');
const compareSelect = $('comparison');
const constantsSelect = $('constants');
const reload = $('reload'), clearLocal = $('clear-local');
const flowButton = $('flow-open');
const pane = $('code-pane');
const bridge = globalThis.mltorch;

/* The status bar line is one row tall, so the full text also goes to the report
 * drawer, where it wraps. */
function showError(message) {
  error.textContent = message; error.title = message; error.hidden = false;
  $('report-error').textContent = message; $('report-error').hidden = false;
  $('building').hidden = true;
}
function clearError() {
  error.hidden = true; error.textContent = ''; error.removeAttribute('title');
  $('report-error').hidden = true; $('report-error').textContent = '';
  $('building').hidden = true;
}
function showNotice(message) { notice.textContent = message; notice.hidden = false; }
function clearNotice() { notice.hidden = true; notice.textContent = ''; }

async function main() {
  if (!bridge?.hard || !bridge?.request?.buildDetail || !bridge?.session?.applyDetail || !bridge?.lowering?.vocabulary) throw new Error('MLTorch bridge did not load');
  const store = new SourceStore({ hard: bridge.hard });
  // The quarantine ceiling is the OCaml one: `Me_limits.response_live_bytes`
  // budgets the browser's retained elements against exactly this number.
  /* Selection only updates the flow chrome. Expression navigation is native
   * Model Explorer subgraph navigation: every initial Stage/Kernel value owns
   * its link, so selection never replaces the rendered document. */
  const renderer = new Renderer({
    mount: $('visualizer'),
    hardMaxQuarantined: bridge.hard.maxQuarantinedElements,
    onFlowSelect: (selection) => {
      flowSelection = selection;
      requestNodeInfo();
      followSelection();
      renderFlowChrome();
    },
    onPaneSelect: (event) => paneSelected(event),
  });

  /* Browser-owned state. `index` is derived from the coordinator's retained
   * session and never from anything else; `controls` is what the user has
   * chosen, which is only the same as the effective options between requests. */
  let index = null;
  let controls = { optional: [...P.OPTIONAL_STAGES], effort: null };
  /* The build-settings DRAFT: edited freely in the drawer and only sent by
   * Apply. `controls` stays the applied configuration -- what the next load
   * requests and what filters the catalogue -- so editing two options starts no
   * export and cannot change which models the selector offers. */
  let draft = controls;
  let shownName = '';       // the model behind the graph: a catalogue name or a local filename
  let lastComparison = null;
  let loadedModel = null;   // catalogue id behind the retained session; null for a local file
  let pending = null;       // { model, presentation, push } of the load in flight
  /* The single view to return to when a comparison is closed. A comparison is
   * not a view, so while one is on screen the view selector has nothing true to
   * show; remembering the last single view is what makes "Single view" a
   * well-defined destination rather than a guess. */
  let lastView = null;
  /* The flow node the user last selected, or null. Browser-only state: it is not
   * part of any presentation, so it never reaches the URL. */
  let flowSelection = null;
  /* The node pane: the last stage node asked about and its answer, or null.
   * Its key is the selection's, so a late answer for an older node is not
   * shown. */
  let nodeInfo = null;
  const requestNodeInfo = () => {
    const selection = asView(coordinator.presentation) ? flowSelection : null;
    if (!inspector.isStageSelection(index, selection)) return;
    if (nodeInfo?.graph === selection.graphId && nodeInfo?.node === selection.nodeId) return;
    const key = { graph: selection.graphId, node: selection.nodeId };
    nodeInfo = { ...key, state: 'loading' };
    coordinator.openNodeInfo(key).catch((e) => {
      if (nodeInfo?.graph !== key.graph || nodeInfo?.node !== key.node) return;
      nodeInfo = { ...key, state: 'error', message: e.message };
      renderFlowChrome();
    });
  };

  /* The lowering pane. `lowerState` is the destination -- `{ node, left, right }`
   * with spellings in the bridge's own grammar -- or null while the pane is
   * closed. Everything shown is derived from it and the cache below; the
   * coordinator holds the one live request. The cache is keyed on the full
   * request (node, spelling), so it cannot be stale within a model, and is
   * dropped with the model. */
  const vocabulary = bridge.lowering.vocabulary();
  const DEFAULT_LOWERING_FAMILY = 'js';
  let lowerState = null;
  let lowerInflight = null;
  const lowerCache = new Map();
  const lowerFailed = new Set();
  const lowerKey = (dialect, node, spelling) => `${dialect}|${node}|${spelling}`;
  const dialects = bridge.lowering.dialects();
  const metrics = bridge.lowering.metrics();
  /* The whole-graph overlay: what the pane's "Colour graph by" asked for and
   * what came of it. `shown` is the last answer and `installedOn` the renderer
   * entry it was added to, so a view switch re-adds it to the new element
   * without a request and without a re-export. */
  let overlay = { metric: null, state: 'idle', text: '', shown: null, installedOn: null };
  const overlaySetName = (metric) => `lowering: ${metric}`;
  const overlayData = (values) => ({
    results: Object.fromEntries(Object.entries(values).filter(([, v]) => typeof v === 'number').map(([id, v]) => [id, { value: v }])),
    gradient: [{ stop: 0, bgColor: '#e8f5e9' }, { stop: 1, bgColor: '#ffcdd2' }],
  });
  const applyOverlay = () => {
    const shown = overlay.shown;
    if (!shown || !index || renderer.current === overlay.installedOn) return;
    const view = index.views.find((v) => v.kind === inspector.LOWERING_STAGE[shown.dialect]);
    if (view && renderer.installNodeData(view.id, overlaySetName(shown.metric), overlayData(shown.values))) {
      overlay.installedOn = renderer.current;
      overlay.text = Object.values(shown.values).some((v) => typeof v === 'number')
        ? `Colouring by ${shown.metric}` : `No node has a ${shown.metric} value in the ${shown.dialect} dialect.`;
    } else if (!view) {
      overlay.text = `The ${shown.dialect} stage view is not in this export.`;
    } else {
      overlay.text = `Open ${view.label ?? view.id} to colour by ${shown.metric}`;
    }
    renderColour();
  };
  /* The toolbar control: metric, the range of what was installed, and how many
   * nodes of that view have no value. The range is shown only while the answer is
   * on the view on screen; elsewhere the sentence says where to open it. */
  const renderColour = () => {
    const shown = overlay.shown;
    const presentation = coordinator.presentation;
    const range = shown && overlay.installedOn !== null && overlay.installedOn === renderer.current ? (() => {
      const view = index?.views.find((v) => v.kind === inspector.LOWERING_STAGE[shown.dialect]);
      const numbers = Object.values(shown.values).filter((v) => typeof v === 'number');
      if (!view || numbers.length === 0) return null;
      const graph = index.graph(view.graph);
      return { min: Math.min(...numbers), max: Math.max(...numbers),
        missing: [...graph.byId.keys()].filter((id) => typeof shown.values[id] !== 'number').length };
    })() : null;
    panels.renderColourBy($('colour-by'), {
      visible: !!index && presentation?.kind === 'single', metrics, metric: overlay.metric,
      state: overlay.state, text: overlay.text, range,
    }, setOverlayMetric);
  };
  const setOverlayMetric = (metric) => {
    coordinator.cancelLoweringSummary();
    overlay = { metric, state: metric ? 'running' : 'idle', text: metric ? 'Starting…' : '', shown: null, installedOn: null };
    renderColour();
    if (!metric) return;
    coordinator.openLoweringSummary({ dialect: lowerState?.dialect ?? P.DEFAULT_DIALECT, metric }).catch((e) => {
      overlay = { ...overlay, state: 'failed', text: e.message };
      renderColour();
    });
  };

  /* A selection survives a re-presentation only on the graph it was made on:
   * equal node ids on different graphs name different operators (n414 is Linear
   * on Canonical and Conv2D on Native4D). `graphId` is the graph that will be on
   * screen; the result is the focus to ask the renderer for, or null. */
  const carriedFocus = (graphId) =>
    (flowSelection && graphId && flowSelection.graphId === graphId
      && (asView(coordinator.presentation) || asFlow(coordinator.presentation))
      ? { nodeId: flowSelection.nodeId, graphId }
      : null);
  /* The comparison on screen, or null. */
  const currentComparison = () => {
    const id = asComparison(coordinator.presentation);
    return id && index ? index.comparisonById.get(id) ?? null : null;
  };
  /* The focus a comparison opens with, from the selection: the selected node on
   * its own pane and its first counterpart (by the comparison's own rule) on the
   * other, each only where that graph has the node. `side` is where the
   * selection is; the renderer takes `focus` alone. */
  const comparisonFocus = (comparison) => {
    const side = flowSelection ? P.sideOfGraph(comparison, flowSelection.graphId) : null;
    if (!side) return null;
    const other = side === 'left' ? 'right' : 'left';
    const counterpart = P.edgeDiff(index, comparison, side, flowSelection.nodeId).counterparts[0]?.id;
    return { side, node: flowSelection.nodeId,
      focus: { [side]: flowSelection.nodeId, ...(counterpart ? { [other]: counterpart } : {}) } };
  };
  /* Adopts a comparison install's own answer, as `adoptFocus` does for one
   * graph: the selection stays only where the renderer selected it. */
  const adoptComparisonFocus = (carried, before) => {
    const focus = coordinator.focus;
    if (focus !== null && focus === before) return null;
    const kept = carried ? focus?.shown?.[carried.side] ?? null : null;
    flowSelection = kept;
    compareStep = -1; ownReveals.clear();
    renderFlowChrome();
    return carried && !kept ? `The selected node ${carried.node} is not in this comparison.` : null;
  };
  /* The comparison inspector's state: which changed row "Step to next changed
   * input" last landed on, and the nodes the page itself asked a pane to select
   * (so that their reports are not read as the user choosing something else). */
  let compareStep = -1;
  /* key -> time after which it no longer counts. Sync navigation reports an echo
   * seconds after the selection that caused it, so the window is generous, and
   * it ends: a node the user later chooses for themselves is theirs. */
  const ownReveals = new Map();
  const OWN_REVEAL_MS = 15_000;
  const ownReveal = (graphId, nodeId) => ownReveals.set(`${graphId}|${nodeId}`, Date.now() + OWN_REVEAL_MS);
  const isOwnReveal = (graphId, nodeId) => (ownReveals.get(`${graphId}|${nodeId}`) ?? 0) > Date.now();
  /* A selection reported by a comparison pane. Two things are not the user
   * choosing: the setup target (flagged by the renderer), and sync navigation's
   * echo -- selecting a node in one pane reports its counterpart in the other,
   * seconds later, as an ordinary event -- recognised by being a counterpart of
   * the selection already held. Anything else is a new selection. */
  const paneSelected = ({ pane, nodeId, graphId, collectionLabel, setup }) => {
    const comparison = currentComparison();
    if (!comparison || setup) return;
    if (isOwnReveal(graphId, nodeId)) return;
    const held = flowSelection;
    if (held && held.graphId === graphId && held.nodeId === nodeId) return;
    const heldSide = held ? P.sideOfGraph(comparison, held.graphId) : null;
    const side = pane ?? 'left';
    if (heldSide && pane !== null && heldSide !== side
        && P.edgeDiff(index, comparison, heldSide, held.nodeId).counterparts.some((c) => c.id === nodeId)) return;
    ownReveals.clear(); compareStep = -1;
    flowSelection = { nodeId, graphId, collectionLabel };
    renderFlowChrome();
  };
  /* A jump button: the producer becomes the selection, in its own pane. */
  const revealInPane = (side, nodeId) => {
    const comparison = currentComparison();
    if (!comparison) return;
    const pane = comparison[side];
    ownReveals.clear(); compareStep = -1;
    flowSelection = { nodeId, graphId: pane.graph, collectionLabel: pane.collection };
    if (!renderer.revealInPane(side, nodeId)) showNotice(`${nodeId} cannot be selected in this comparison.`);
    renderFlowChrome();
  };
  const comparisonModel = () => inspector.comparisonInspectorModel({ index, comparison: currentComparison(), selection: flowSelection });
  /* Lands on the next changed input and selects both of its producers, each in
   * its own pane. The selection stays on the node being inspected. */
  const stepChanged = () => {
    const comparison = currentComparison();
    const model = comparisonModel();
    if (!comparison || model.kind !== 'pair' || model.changes.length === 0) return;
    compareStep = (compareStep + 1) % model.changes.length;
    const { row } = model.changes[compareStep];
    ownReveals.clear();
    for (const side of ['left', 'right']) {
      if (!row[side]) continue;
      // The producer, and where sync navigation will echo it in the other pane.
      const other = side === 'left' ? 'right' : 'left';
      ownReveal(comparison[side].graph, row[side].id);
      for (const c of P.edgeDiff(index, comparison, side, row[side].id).counterparts) ownReveal(comparison[other].graph, c.id);
      renderer.revealInPane(side, row[side].id);
    }
    renderFlowChrome();
  };

  /* A single presentation names a stage view or a declared detail view. */
  const singleView = (presentation) =>
    index.viewById.get(presentation.view) ?? index.detailViewById.get(presentation.view) ?? null;
  const graphOf = (presentation) =>
    (presentation.kind === 'single' ? singleView(presentation)?.graph
      : presentation.kind === 'flow' ? index.flowView?.graph : null) ?? null;
  const viewName = (presentation) =>
    (presentation.kind === 'flow' ? 'the export flow'
      : singleView(presentation)?.label ?? presentation.view);
  /* Adopts the install's own answer: the selection is kept when the renderer
   * selected the carried node on the same graph, and otherwise cleared with a
   * message. Returns that message (or null) so the caller can show it after
   * whatever notice handling it does itself. An install that did not happen
   * (cancelled or refused, `focus` unchanged) leaves the selection alone. */
  const adoptFocus = (carried, before, where) => {
    const focus = coordinator.focus;
    if (focus !== null && focus === before) return null;
    const kept = carried && focus?.requested === carried.nodeId
      && focus.shown?.graphId === carried.graphId ? focus.shown : null;
    flowSelection = kept;
    if (kept) { requestNodeInfo(); followSelection(); }
    renderFlowChrome();
    return carried && !kept && !carried.quiet ? `The selected node ${carried.nodeId} is not in ${where}.` : null;
  };

  const asView = (presentation) =>
    (presentation?.kind === 'single' ? presentation.view : null);
  const asComparison = (presentation) =>
    (presentation?.kind === 'comparison' ? presentation.comparison : null);
  const asFlow = (presentation) =>
    (presentation?.kind === 'flow' ? presentation.view : null);
  /* A load resolves a VIEW: `prefer` is an ordered list of view ids, and a
   * comparison names two graphs rather than one. So a URL that asks for a
   * comparison still loads a single view first, and the comparison is opened on
   * top of the document as a presentation change. */
  const preferFor = (presentation) => P.preferredViews(asView(presentation));

  /* The catalogue id whose capability signal should govern the stage controls
   * and stay selected in the dropdown right now: the model behind the
   * retained session, or -- before any session exists -- whatever the
   * selector already shows. */
  const currentCatalogueId = () => loadedModel ?? select.value ?? null;

  const renderControls = (selectedId = currentCatalogueId()) => {
    const support = catalog.models.find((m) => m.id === selectedId)?.support ?? null;
    panels.renderStageControls($('stage-controls'), $('backbone-note'), draft, support, (optional) => {
      draft = { ...draft, optional };
      renderBuildState();
    });
    panels.renderEffortControls($('effort-controls'), draft, (effort) => {
      draft = { ...draft, effort };
      renderBuildState();
    });
    panels.renderFoldControl($('fold'), $('fold-note'), index);
    panels.renderEffectiveOptions($('effective-options'), coordinator.effectiveOptions);
    panels.renderCatalogueOptions(select, catalog, controls.optional, selectedId);
    renderConstantsControl();
    renderBuildState();
  };

  const sameControls = (a, b) => a.effort === b.effort
    && [...a.optional].sort().join() === [...b.optional].sort().join();
  const renderBuildState = () => {
    const dirty = !sameControls(draft, controls);
    const applied = $('effective-options').textContent.replace(/^Requested: /, '');
    $('build-summary').textContent = dirty ? `${applied} · unapplied changes` : applied;
    $('build-apply').disabled = !dirty;
    $('build-discard').disabled = !dirty;
  };
  /* The applied options changed under the page (a load, a URL): the draft was
   * edits against the old ones, so it restarts from the new. */
  const setApplied = (next) => { controls = next; draft = next; };

  /* Reflects the coordinator's OWN mode, never a browser-local copy of it --
   * `coordinator.constants` already defaults to `P.DEFAULT_CONSTANTS` before
   * any load, so there is nothing this control needs to track on its own. */
  const renderConstantsControl = () => { constantsSelect.value = coordinator.constants; };

  /* Everything that describes WHAT IS ON SCREEN, from the presentation actually
   * opened. The pane headings and the comparison summary are rendered from the
   * same value as the selectors, so the chrome cannot describe one presentation
   * while another is showing. */
  /* The flow half, re-rendered on its own whenever a selection changes -- a
   * selection is not a presentation change, so nothing else moves. */
  const renderFlowChrome = () => {
    if (!index) return;
    const presentation = coordinator.presentation;
    const active = asFlow(presentation) !== null;
    const view = presentation?.kind === 'single' ? singleView(presentation)
      : active ? index.flowView : null;
    const shown = view ? { graphId: view.graph, label: view.label ?? view.id, kind: active ? 'flow' : 'single' } : null;
    const model = inspector.inspectorModel({ index, selection: flowSelection, nodeInfo, shown });
    const context = inspector.codeContext({ index, lowerState, selection: flowSelection });
    inspector.renderInspector({
      header: $('inspector-header'), summary: $('inspector-summary'),
      lowering: $('lowering-action'), compare: $('compare-action'), computation: $('computation-action'), flow: $('flow-selection'),
      inputs: $('inspector-inputs'), outputs: $('inspector-outputs'), details: $('node-info'),
    }, model, index, {
      onReveal: (nodeId) => { if (!renderer.reveal(nodeId)) showNotice(`${nodeId} cannot be selected in this view.`); },
      onLowering: (node, dialect, origin) => openLowering(node, dialect, origin),
      onCanonical: (operator, viewId) => changeFromControl(P.singlePresentation(viewId), operator),
      pinnedTo: context?.note?.kind === 'pinned' ? contextName(context) : null,
      onShowLinked: (viewId) => changeFromControl(P.singlePresentation(viewId)),
      onShowOmitted: (operator) => coordinator.openDetail({ parentGraph: index.canonicalGraph, node: Number(operator.slice(1)) })
        .catch((e) => showError(e.message)),
      onFlowAction: (next) => changeFromControl(next),
      onCompare: (id) => changeFromControl(P.comparisonPresentation(id)),
    });
    inspector.renderComparisonInspector($('comparison-inspector'), comparisonModel(), {
      onRevealPane: revealInPane,
      onStep: stepChanged,
      onLowering: (node, dialect) => openLowering(node, dialect, null),
    }, compareStep);
    panels.renderFlowControl(flowButton, $('flow-note'), index, active);
    panels.renderFlowLegend($('flow-legend'), index, active);
    panels.renderSelectionPlaceholder($('selection-placeholder'),
      [$('flow-selection'), $('lowering-action'), $('compare-action'), $('computation-action'), $('comparison-inspector')]);
    // The code pane's own row about the selection: redrawn alone, so the code
    // text, its scroll position and the focused tab stay as they are.
    const row = pane.querySelector('.code-context');
    if (lowerState && row) codePane.renderContext(row, context, codeHandlers);
  };
  const contextName = (context) =>
    [context.label ? `${context.label} · ${context.node}` : context.node, context.view].filter(Boolean).join(' · ');

  const renderSession = (presentation) => {
    if (!index) return;
    const comparisonId = asComparison(presentation);
    const comparison = comparisonId ? index.comparisonById.get(comparisonId) ?? null : null;
    panels.renderViewSelector(viewSelect, index, index.viewById.has(asView(presentation)) ? asView(presentation) : lastView);
    panels.renderComparisonSelector(compareSelect, index, comparisonId);
    panels.renderPaneLabels($('pane-labels'), index, comparison);
    panels.renderViewLabel($('view-label'), index, comparison ? null : asFlow(presentation) ? index.flowView : presentation?.kind === 'single' ? singleView(presentation) : null);
    panels.renderComparisonSummary($('presentation-note'), comparison);
    renderFlowChrome();
    panels.renderTransformationBar({
      viewWrap: $('view-wrap'), transitionWrap: $('transition-wrap'), transition: $('transition'), back: $('transform-back'),
    }, {
      choices: P.transitionChoices(index), comparisonId,
      transformations: P.modeOf(presentation, lowerState, index) === 'transformations',
      back: index.viewById.get(lastView)?.label ?? null,
    }, onTransition);
    applyOverlay();
    renderColour();
    panels.renderUnavailable($('unavailable-list'), $('unavailable').firstElementChild, index);
    panels.renderDiagnostics($('diagnostics-list'), $('diagnostics').firstElementChild, index);
    panels.renderValidation($('validation-body'), $('validation').firstElementChild, index);
    panels.renderLegend($('legend'), index);
    if (comparisonId) lastComparison = comparisonId;
    renderChrome();
  };

  /* The transition picker: a paired transition opens its comparison; an unpaired
   * one only says so (a statement, never a navigation); the first entry is the
   * whole export pipeline. */
  const onTransition = (choice) => {
    if (!choice) { if (index.flowView) changeFromControl(P.flowPresentation(index.flowView.id)); return; }
    if (choice.comparison === null) {
      showNotice(`No exported comparison is available for ${choice.label}.`);
      renderSession(coordinator.presentation);
      return;
    }
    changeFromControl(P.comparisonPresentation(choice.comparison));
  };

  /* The pieces of chrome derived from what is on screen. */
  const renderChrome = () => {
    renderMode();
    $('status-diagnostics').textContent = $('diagnostics').firstElementChild.textContent;
    $('status-outputs').textContent = $('unavailable').firstElementChild.textContent;
    for (const [toggle, legend] of [['legend-toggle', 'legend'], ['flow-legend-toggle', 'flow-legend']]) {
      $(toggle).hidden = $(legend).hidden;
    }
    $('source-name').textContent = shownName;
    $('copy-link').disabled = !loadedModel;
    $('copy-link').title = loadedModel ? 'Copy a link that reopens this model and view'
      : 'A local file cannot be reopened from a link';
  };

  /* Mode is read off the presentation and the lowering destination, never kept. */
  const canonicalView = () => index?.views.find((v) => v.kind === 'stage:canonical') ?? null;
  const renderMode = () => {
    const mode = P.modeOf(coordinator.presentation, lowerState, index);
    for (const [id, name] of [['mode-graph', 'graph'], ['mode-lowering', 'lowering'], ['mode-transformations', 'transformations']]) {
      $(id).setAttribute('aria-pressed', String(mode === name));
    }
    $('mode-graph').disabled = !index;
    $('mode-transformations').disabled = !index || !(index.flowView || index.comparisonById.size > 0);
    $('mode-lowering').disabled = !canonicalView();
    /* Code lives on the Canonical Native graph, which the Exported Program view
     * gives no hint of: offer the way there, in the one place it is not obvious. */
    const here = asView(coordinator.presentation);
    $('inspect-code').hidden = !(mode === 'graph' && canonicalView() && index.viewById.get(here)?.kind === 'stage:source');
  };

  const coordinator = new Coordinator({
    hard: bridge.hard, bridge, render: renderer,
    workerFactory: () => new Worker(new URL('./worker.js', document.baseURI)),
    /* Spawned by the first `openLowering`, which is the first time the pane
     * has something to ask for -- never at startup. */
    loweringWorkerFactory: () => new Worker(new URL('./lowering_worker.js', document.baseURI)),
    onLowering: ({ node, key, artifact }) => lowered(key.dialect, `n${node}`, key.variant, artifact),
    onSummaryProgress: ({ metric, phase, done, total }) => {
      if (metric !== overlay.metric) return;
      overlay.text = `${phase}: ${done}${total ? `/${total}` : ''}`;
      status.textContent = overlay.text;
      renderColour();
    },
    onSummary: ({ dialect, metric, values }) => {
      if (metric !== overlay.metric) return;
      overlay = { ...overlay, state: 'ready', text: '', shown: { dialect, metric, values }, installedOn: null };
      applyOverlay();
      renderColour();
    },
    onSummaryError: ({ metric, message }) => {
      if (metric !== overlay.metric) return;
      overlay = { ...overlay, state: 'failed', text: message };
      renderColour();
    },
    onStatus: (text) => { status.textContent = text; },
    onError: (message) => {
      showError(message);
      if (lowerInflight) { lowerFailed.add(lowerInflight); lowerInflight = null; renderLowering(); pump(); }
    },
    /* The one completion point. Everything that describes a session -- the
     * index, the controls, the URL -- is built here and nowhere else, because
     * `load()` returns as soon as the worker has been posted to and cannot say
     * whether the model was ever shown. */
    onNodeInfo: ({ graph, node, attrs, outputs }) => {
      if (nodeInfo?.graph !== graph || nodeInfo?.node !== node) return;
      nodeInfo = { graph, node, state: 'ready', attrs, outputs };
      renderFlowChrome();
    },
    onNodeInfoError: ({ graph, node, message }) => {
      if (nodeInfo?.graph !== graph || nodeInfo?.node !== node) return;
      nodeInfo = { graph, node, state: 'error', message };
      renderFlowChrome();
    },
    onSession: ({ sessionText, effectiveOptions, viewId }) => {
      index = P.buildIndex(sessionText);
      nodeInfo = null;
      loadedModel = pending?.model ?? null;
      shownName = pending?.name ?? shownName;
      $('building').hidden = true;
      // A new document: nothing lowered before it says anything about it.
      lowerCache.clear(); lowerFailed.clear(); lowerInflight = null;
      overlay = { metric: null, state: 'idle', text: '', shown: null, installedOn: null };
      if (pending) lowerState = pending.lowering ?? null;
      // The controls follow the NORMALISED options, so what is ticked is what
      // was actually requested rather than what was typed.
      setApplied(P.controlsFromOptions(effectiveOptions));
      renderControls();
      const shown = coordinator.presentation;
      if (viewId) lastView = viewId;
      // A new document: a selection from the previous one is gone unless the
      // renderer re-selected it on the same graph.
      const carried = pending?.focus
        ? { ...pending.focus, graphId: pending.focus.graphId ?? index.viewById.get(pending.focus.view)?.graph ?? null }
        : null;
      const lost = adoptFocus(carried, null, shown ? viewName(shown) : 'the new export');
      renderSession(shown);
      const wanted = pending?.presentation ?? null;
      const push = pending?.push ?? false;
      pending = null;
      // Resolved against the document that actually arrived: a comparison this
      // export does not declare is stale in exactly the way a missing view is.
      const resolved = P.resolvePresentation(index, wanted);
      // A declared detail view is a destination of its own that a load cannot
      // `prefer`, so it is opened on top like a comparison and is not stale.
      const detail = resolved?.kind === 'single' && index.detailViewById.has(resolved.view);
      const stale = wanted?.kind === 'comparison'
        ? P.staleComparisonNotice(wanted.comparison, resolved)
        : wanted?.kind === 'flow'
          ? P.staleFlowNotice(wanted.view, resolved)
          : detail ? '' : P.staleNotice(asView(wanted), viewId);
      if (stale) showNotice(stale); else if (lost) showNotice(lost); else clearNotice();
      // A user-originated selection -- a model or an option -- earns a history
      // entry; a reload, a normalisation and a history restoration do not.
      // Either way the URL written is the ECHOED options and the presentation
      // actually shown, never what a control spelled or a stale URL asked for.
      writeUrl(push ? 'push' : 'replace', shown);
      // Neither a comparison NOR a flow can be reached by a load's view
       // preference -- `prefer` is a list of stage view ids, and these name two
       // graphs and a flow graph respectively. Both are opened on top of the
       // document just installed, replacing the URL just written rather than
       // pushing: one navigation, one entry.
      if (resolved && (resolved.kind !== 'single' || detail)) {
        changePresentation(resolved, 'replace').catch((e) => showError(e.message));
      }
      renderLowering();
      pump();
    },
    onDetail: ({ sessionText, viewId }) => {
      index = P.buildIndex(sessionText);
      if (viewId && index.viewById.has(viewId)) lastView = viewId;
      // The operator selected on the parent graph is not selected on this one.
      const shownGraph = coordinator.presentation ? graphOf(coordinator.presentation) : null;
      if (flowSelection && flowSelection.graphId !== shownGraph) flowSelection = null;
      renderSession(coordinator.presentation);
      writeUrl('push', coordinator.presentation);
    },
  });

  /* ---------------------------------------------------------- lowering pane */

  /* A URL spelling is a preference, so an unusable one is dropped: the pane's
   * grammar is the bridge's, never a second parser here. */
  function normalizeLowering(wanted) {
    if (!wanted) return null;
    const left = bridge.lowering.canonical(wanted.left);
    if (left === null) return null;
    const right = wanted.right === null ? null : bridge.lowering.canonical(wanted.right);
    const dialect = wanted.dialect ?? P.DEFAULT_DIALECT;
    if (!dialects.includes(dialect)) return null;
    return { dialect, node: wanted.node, left, right };
  }

  const sideOf = (spelling) => {
    const id = lowerKey(lowerState.dialect, lowerState.node, spelling);
    const artifact = lowerCache.get(id);
    if (artifact) return { spelling, state: 'ready', artifact };
    return { spelling, state: lowerFailed.has(id) ? 'failed' : 'loading' };
  };

  /* A code comparison covers the canvas and the inspector (the mount stays laid
   * out underneath), and below the width two columns need shows one of Left,
   * Right and Diff. Both are browser chrome, never part of the destination. */
  let compareView = 'left';
  function renderLowering() {
    renderMode();
    $('workspace').classList.toggle('workspace--code-compare', lowerState?.right != null);
    if (!lowerState) return codePane.renderCodePane(pane, null);
    const left = sideOf(lowerState.left);
    const right = lowerState.right === null ? null : sideOf(lowerState.right);
    const text = (side) => (side.artifact?.body.kind === 'text' ? side.artifact.body.text : null);
    const diff = right && text(left) !== null && text(right) !== null
      ? bridge.lowering.diff(text(left), text(right), left.spelling, right.spelling)
      : null;
    const context = inspector.codeContext({ index, lowerState, selection: flowSelection });
    codePane.renderCodePane(pane, {
      vocabulary, dialect: lowerState.dialect, node: lowerState.node, label: context?.label ?? null,
      origin: lowerState.origin ?? null, context, left, right, diff, compareView,
    }, codeHandlers);
  }

  const codeHandlers = {
    onSelect: (side, spelling) => setLowering({ ...lowerState, [side]: spelling }, 'push'),
    onCompare: (on) => setLowering({ ...lowerState, right: on ? codePane.comparePartner(lowerState.left, vocabulary, bridge.lowering.canonical) : null }, 'push'),
    onCompareWith: (spelling) => setLowering({ ...lowerState, right: spelling }, 'push'),
    onCompareView: (view) => { compareView = view; renderLowering(); },
    onCopyKey: (spelling) => navigator.clipboard.writeText(spelling).then(
      () => showNotice(`Copied ${spelling}`), () => showNotice('The key could not be copied; select it in the pane.')),
    onClose: () => setLowering(null, 'push'),
    onPin: (pinned) => {
      lowerState = { ...lowerState, pinned };
      // Following again means catching up with the selection at once.
      if (!followSelection()) renderLowering();
      renderFlowChrome();
    },
    onReveal: () => revealLowered(),
  };

  /* The code follows the selection unless it is pinned. This is not a
   * navigation: it is served from the cache keyed by node (or asks the one live
   * request), and rewrites the URL with `replaceState`, so no history entry is
   * made for a click on the graph. A selection with no lowering (a constant, a
   * node of another graph) leaves the code where it was; the pane says so. */
  function followSelection() {
    if (!lowerState || lowerState.pinned === true || !index) return false;
    const node = inspector.eligibleLowering(index, flowSelection, lowerState.dialect);
    if (node === null || (node === lowerState.node && !lowerState.origin)) return false;
    setLowering({ ...lowerState, node, origin: null }, 'replace');
    return true;
  }

  /* Selects the lowered node in the graph: where that dialect's view is on
   * screen the element is told to; otherwise the view is presented with the node
   * as its focus. */
  function revealLowered() {
    const view = lowerState && index?.views.find((v) => v.kind === inspector.LOWERING_STAGE[lowerState.dialect]);
    if (!view) return;
    if (asView(coordinator.presentation) === view.id) {
      if (!renderer.reveal(lowerState.node)) showNotice(`${lowerState.node} cannot be selected in this view.`);
    } else {
      changeFromControl(P.singlePresentation(view.id), lowerState.node);
    }
  }

  /* Ask for whatever the pane shows and does not yet have, one request at a
   * time: the coordinator keeps a single live request and silences an older
   * one, which is the supersession the pane wants when the user clicks on. */
  function pump() {
    if (!lowerState) return;
    const wanted = [lowerState.left, lowerState.right].filter((s) => s !== null)
      .map((s) => lowerKey(lowerState.dialect, lowerState.node, s));
    if (lowerInflight && wanted.includes(lowerInflight)) return;
    const missing = [lowerState.left, lowerState.right].find((s) => s !== null
      && !lowerCache.has(lowerKey(lowerState.dialect, lowerState.node, s)) && !lowerFailed.has(lowerKey(lowerState.dialect, lowerState.node, s)));
    if (!missing) { lowerInflight = null; return; }
    const id = lowerKey(lowerState.dialect, lowerState.node, missing);
    lowerInflight = id;
    coordinator.openLowering(Number(lowerState.node.slice(1)), { dialect: lowerState.dialect, variant: missing }).catch((e) => {
      showError(e.message);
      lowerFailed.add(id);
      if (lowerInflight === id) lowerInflight = null;
      renderLowering();
    });
  }

  function lowered(dialect, node, spelling, artifact) {
    const id = lowerKey(dialect, node, spelling);
    if (lowerInflight === id) lowerInflight = null;
    const checked = bridge.lowering.validate(JSON.stringify(artifact));
    if (!checked.ok) {
      showError(`the lowering reply is not a valid artifact (${checked.error})`);
      lowerFailed.add(id);
    } else if (codePane.isUnknownNode(artifact) && lowerState?.node === node && lowerState?.dialect === dialect) {
      // A node the model does not have is a destination gone stale, not a
      // refusal the pane should keep showing.
      showNotice(P.staleNodeNotice(node));
      setLowering(null, 'replace');
      return;
    } else {
      lowerCache.set(id, artifact);
    }
    renderLowering();
    pump();
  }

  function setLowering(next, mode) {
    // Choosing what is already shown is not a navigation.
    if (mode === 'push' && P.sameLowering(next, lowerState)) return;
    lowerState = next;
    if (mode) writeUrl(mode, coordinator.presentation);
    renderLowering();
    pump();
  }

  /* Asking for a node's lowering chooses it, so the pane is no longer pinned to
   * an earlier one. `origin` is the Kernel or Stage Program value the operator
   * was reached from; it is browser state and never reaches the URL. */
  const openLowering = (node, dialect = P.DEFAULT_DIALECT, origin = null) => {
    const family = vocabulary.find((f) => f.name === DEFAULT_LOWERING_FAMILY) ?? vocabulary[0];
    setLowering({ left: family.name, right: null, ...(lowerState ?? {}), dialect, node, pinned: false, origin }, 'push');
  };

  const writeUrl = (mode, presentation) => {
    // A local file cannot be reproduced from a URL, so its URL claims nothing.
    const url = loadedModel
      ? `${location.pathname}${P.encodeUrl({
        model: loadedModel, options: coordinator.effectiveOptions, presentation, constants: coordinator.constants,
        lowering: lowerState,
      })}`
      : location.pathname;
    if (mode === 'push') history.pushState({}, '', url);
    else history.replaceState({}, '', url);
  };

  const startLoad = async (source, { model = null, options, presentation = null, push = false, lowering = null, focus = null }) => {
    clearError(); clearNotice();
    coordinator.cancel();
    lowerInflight = null;
    pending = { model, presentation, push, lowering, focus, name: source.name ?? model ?? '' };
    $('building').textContent = `Building ${pending.name}…`;
    $('building').hidden = false;
    await coordinator.load({ ...source, readBytes: () => store.freshBytes() },
      { options, prefer: preferFor(presentation), focus: focus && { nodeId: focus.nodeId } });
  };

  /* Rebuilding the model on screen keeps its selection when the graph is the
   * same; the renderer then decides whether the node still exists. */
  const sameModelFocus = () => (flowSelection ? carriedFocus(flowSelection.graphId) : null);

  /* Every construction-control change starts a new export, keeping whatever is
   * currently on screen -- view or comparison -- as a preference. */
  const reexport = () => {
    const source = store.source;
    if (!source) return showError('choose a model first');
    startLoad(source, {
      model: loadedModel, options: P.optionsFromControls(controls),
      presentation: coordinator.presentation, push: true, lowering: lowerState,
      focus: sameModelFocus(),
    }).catch((e) => showError(e.message));
  };

  const loadCatalog = async (id, options, presentation, push, lowering = null) => {
    const entry = catalog.models.find((model) => model.id === id);
    if (!entry) return showError('unknown catalogue model');
    clearError(); clearNotice();
    coordinator.cancel();
    const source = await store.fetchCatalog({ ...entry, sourceRef: catalog.sourceRef });
    // A link that opens a dialect's own view with the code of one of its nodes
    // focuses that node, so the graph and the code name the same operator. The
    // graph is resolved against the session that arrives (`view`), and a node
    // the model lacks is reported by the code pane, not twice.
    const focus = lowering && presentation?.kind === 'single' && presentation.view === P.loweringViewId(lowering.dialect)
      ? { nodeId: lowering.node, view: presentation.view, quiet: true } : null;
    await startLoad(source, { model: id, options, presentation, push, lowering, focus });
  };

  /* Presentation only: no worker message, no bridge call, no rewritten session
   * document -- the renderer replays the text the coordinator already holds.
   *
   * The descriptor is translated into the renderer's selection here and nowhere
   * else, so `presentation.js`'s closed sum is the only vocabulary the rest of
   * the page speaks. */
  const changePresentation = async (presentation, mode, focusNode = null) => {
    clearError(); clearNotice();
    const before = coordinator.presentation;
    // A node the caller names outranks the selection that would be carried.
    const target = graphOf(presentation);
    /* A selection made in a comparison pane is carried out of it like any other. */
    const fromComparison = flowSelection && asComparison(before) && target && flowSelection.graphId === target
      ? { nodeId: flowSelection.nodeId, graphId: target } : null;
    const carried = focusNode && target ? { nodeId: focusNode, graphId: target } : fromComparison ?? carriedFocus(target);
    const intoComparison = presentation.kind === 'comparison' ? index.comparisonById.get(presentation.comparison) ?? null : null;
    const carriedPair = intoComparison ? comparisonFocus(intoComparison) : null;
    const focusBefore = coordinator.focus;
    coordinator.cancel();
    /* The one place a descriptor becomes a renderer selection. A flow must NOT
     * fall through to `{view}`: the stage-only route would refuse it, and the
     * page would report a failure for a destination it declares. */
    const kept = carried ? { focus: { nodeId: carried.nodeId } } : {};
    await coordinator.present(presentation.kind === 'comparison'
      ? { comparison: presentation.comparison, ...(carriedPair ? { focus: carriedPair.focus } : {}) }
      : presentation.kind === 'flow'
        ? { flow: presentation.view, ...kept }
        : { view: presentation.view, ...kept });
    const shown = coordinator.presentation;
    if (shown?.kind === 'single' && index.viewById.has(shown.view)) lastView = shown.view;
    // A selection belongs to the graph it was made on: kept only when the
    // renderer re-selected it there, never carried to another graph.
    const lost = shown?.kind === 'comparison'
      ? adoptComparisonFocus(carriedPair, focusBefore)
      : adoptFocus(carried, focusBefore, shown ? viewName(shown) : 'this view');
    // Always: a refused change must not leave a control claiming a destination
    // the page never reached.
    renderSession(shown);
    // But only when something actually moved. A cancelled or refused change
    // leaves the previous presentation on screen, and a history entry for it
    // would record a navigation that never happened.
    if (!P.samePresentation(before, shown)) writeUrl(mode, shown);
    if (lost) showNotice(lost);
  };

  const response = await fetch(new URL('./catalog.json', document.baseURI));
  if (!response.ok) throw new Error(`catalogue unavailable (${response.status})`);
  const catalog = validateCatalog(await response.json());
  // The build's `defaultModel` is an arbitrary pick with no capability signal
  // of its own -- it must go through the same filter as everything else in
  // the selector, never bypass it via `keepId`. Falling back to the raw
  // `defaultModel` only when nothing in the catalogue passes keeps a model on
  // screen instead of an empty selector.
  const initialModel = catalog.models.find((m) => P.modelMatchesStages(m.support, controls.optional))?.id
    ?? catalog.defaultModel;
  renderControls(initialModel);

  select.addEventListener('change', () => {
    loadCatalog(select.value, P.optionsFromControls(controls), null, true, null)
      .catch((e) => showError(e.message));
  });
  file.addEventListener('change', () => {
    if (!file.files[0]) return;
    clearError(); clearNotice(); coordinator.cancel();
    const source = store.setLocal(file.files[0]);
    loadedModel = null;
    // No history entry, and no query: a local file cannot be reproduced from a
    // URL, so the one written must not look as though it could be.
    startLoad(source, { model: null, options: P.optionsFromControls(controls), presentation: null })
      .catch((e) => showError(e.message));
  });
  reload.addEventListener('click', () => {
    closeMenus();
    const source = store.source;
    if (!source) return showError('choose a model first');
    // The controls are browser state now, so a reload rebuilds the
    // configuration on screen rather than the bridge's defaults.
    startLoad(source, {
      model: loadedModel, options: P.optionsFromControls(controls),
      presentation: coordinator.presentation, lowering: lowerState,
      focus: sameModelFocus(),
    }).catch((e) => showError(e.message));
  });
  clearLocal.addEventListener('click', () => {
    closeMenus();
    if (store.source?.kind !== 'local') return;
    coordinator.cancel(); store.clear(); file.value = ''; clearError(); status.textContent = 'Local file cleared';
  });
  $('copy-link').addEventListener('click', () => {
    closeMenus();
    if (!loadedModel) return;
    navigator.clipboard.writeText(location.href).then(
      () => showNotice('Link copied'), () => showNotice('The link could not be copied; copy it from the address bar.'));
  });

  /* Menus (More, View options) close when an item is used or the page is clicked
   * elsewhere. */
  const closeMenus = () => { for (const m of document.querySelectorAll('details.menu')) m.open = false; };
  document.addEventListener('click', (e) => {
    for (const m of document.querySelectorAll('details.menu')) if (!m.contains(e.target)) m.open = false;
  });

  /* Drawers cover the workspace and never replace the mount. One at a time. */
  const drawers = { build: $('build-drawer'), report: $('report-drawer') };
  const showDrawer = (name) => {
    for (const [key, drawer] of Object.entries(drawers)) drawer.hidden = key !== name;
    $('build-open').setAttribute('aria-expanded', String(name === 'build'));
  };
  $('build-open').addEventListener('click', () => showDrawer(drawers.build.hidden ? 'build' : null));
  $('build-close').addEventListener('click', () => showDrawer(null));
  $('report-close').addEventListener('click', () => showDrawer(null));
  addEventListener('keydown', (e) => { if (e.key === 'Escape') showDrawer(null); });
  for (const [button, section] of [['status-diagnostics', 'diagnostics'], ['status-outputs', 'unavailable'], ['status-report', null]]) {
    $(button).addEventListener('click', () => {
      showDrawer('report');
      if (section) $(section).open = true;
    });
  }
  $('build-apply').addEventListener('click', () => {
    controls = draft;
    showDrawer(null);
    reexport();
  });
  $('build-discard').addEventListener('click', () => { draft = controls; renderControls(); });
  for (const [toggle, legend] of [['legend-toggle', 'legend'], ['flow-legend-toggle', 'flow-legend']]) {
    $(toggle).addEventListener('click', () => {
      const collapsed = $(legend).classList.toggle('legend--collapsed');
      $(toggle).setAttribute('aria-expanded', String(!collapsed));
    });
  }

  /* The mode switch maps a mode onto a presentation; the mode itself is derived
   * from the result (`modeOf`), never set here. */
  $('mode-graph').addEventListener('click', () => {
    const view = lastView ?? asView(coordinator.presentation) ?? viewSelect.value;
    const target = P.singlePresentation(view);
    if (lowerState) setLowering(null, null);
    if (P.samePresentation(target, coordinator.presentation)) { writeUrl('push', coordinator.presentation); renderChrome(); return; }
    changeFromControl(target);
  });
  $('transform-back').addEventListener('click', () => $('mode-graph').click());
  $('mode-transformations').addEventListener('click', () => {
    const target = index.flowView ? P.flowPresentation(index.flowView.id)
      : P.comparisonPresentation(lastComparison && index.comparisonById.has(lastComparison)
        ? lastComparison : [...index.comparisonById.keys()][0]);
    if (!P.samePresentation(target, coordinator.presentation)) changeFromControl(target);
  });
  $('inspect-code').addEventListener('click', () => $('mode-lowering').click());
  $('mode-lowering').addEventListener('click', async () => {
    const view = canonicalView();
    if (!view) return;
    try {
      if (!(asView(coordinator.presentation) === view.id)) {
        await changePresentation(P.singlePresentation(view.id), 'push');
      }
      const eligible = flowSelection && inspector.CANONICAL_NODE.test(flowSelection.nodeId)
        && flowSelection.graphId === view.graph ? flowSelection.nodeId : null;
      if (eligible) openLowering(eligible, 'native');
      else showNotice('Select an operator on the Canonical Native graph, then choose Show lowering.');
    } catch (e) { showError(e.message); renderSession(coordinator.presentation); }
  });
  /* Both selectors fail the same way: on error the chrome is re-rendered from
   * what the coordinator is still showing, so a control can never claim a
   * presentation the page failed to open. */
  const changeFromControl = (presentation, focusNode = null) => {
    changePresentation(presentation, 'push', focusNode).catch((e) => {
      showError(e.message);
      renderSession(coordinator.presentation);
    });
  };
  viewSelect.addEventListener('change', () => {
    changeFromControl(P.singlePresentation(viewSelect.value));
  });
  flowButton.addEventListener('click', () => {
    // A toggle: into the flow, or back to the single view the selector shows.
    changeFromControl(asFlow(coordinator.presentation)
      ? P.singlePresentation(viewSelect.value)
      : P.flowPresentation(index.flowView.id));
  });
  compareSelect.addEventListener('change', () => {
    const id = compareSelect.value;
    // "Single view" returns to the view the selector is showing, which is the
    // last single view opened -- not a fresh default, and never a guess.
    changeFromControl(id === panels.NO_COMPARISON
      ? P.singlePresentation(viewSelect.value)
      : P.comparisonPresentation(id));
  });
  /* No worker, no bridge `prepare`/`commit` -- only `groupConstants` -- and no
   * change to which graph or view is on screen. The same failure handling as
   * `changeFromControl`: on error the control reverts to what is actually
   * showing rather than keeping the selection the page failed to reach. */
  constantsSelect.addEventListener('change', () => {
    clearError(); clearNotice();
    coordinator.cancel();
    setConstantsKeepingSelection(constantsSelect.value).then(() => {
      writeUrl('push', coordinator.presentation);
    }, (e) => showError(e.message)).finally(renderConstantsControl);
  });

  /* Same graph, same view: only how it is built changes, so the selected node
   * must still be the selected node afterwards. `run` receives the focus to ask
   * the renderer for. */
  const keepingSelection = async (run) => {
    const comparison = currentComparison();
    if (comparison) {
      const pair = comparisonFocus(comparison);
      const was = coordinator.focus;
      await run(pair ? pair.focus : null);
      const lostPair = adoptComparisonFocus(pair, was);
      if (lostPair) showNotice(lostPair);
      return;
    }
    const carried = flowSelection ? carriedFocus(flowSelection.graphId) : null;
    const before = coordinator.focus;
    await run(carried ? { nodeId: carried.nodeId } : null);
    const shown = coordinator.presentation;
    const lost = adoptFocus(carried, before, shown ? viewName(shown) : 'this view');
    if (lost) showNotice(lost);
  };
  const setConstantsKeepingSelection = (mode) =>
    keepingSelection((focus) => coordinator.setConstants(mode, { focus }));

  /* The visualizer's own info panel is a config of the element, fixed when it is
   * created, so showing or hiding it presents the same graph again with the
   * selection kept. */
  const infoPanel = $('info-panel');
  infoPanel.addEventListener('change', () => {
    clearError(); clearNotice();
    coordinator.cancel();
    const on = infoPanel.checked;
    renderer.showInfoPanel = on;
    keepingSelection((focus) => coordinator.represent({ focus })).catch((e) => {
      renderer.showInfoPanel = !on;
      infoPanel.checked = !on;
      showError(e.message);
    });
  });

  /* Startup and history share one rule: compare the request the URL describes
   * with the request behind the retained session. A difference is a load; an
   * equal request naming a different, RESOLVING presentation is a presentation
   * change; anything else is nothing at all. `popstate` never pushes -- it is
   * already navigating. */
  const applyUrl = async (mode) => {
    const decoded = P.decodeUrl(location.search);
    const desiredConstants = P.constantsFromUrl(decoded);
    const id = decoded.model ?? initialModel;
    if (!catalog.models.some((model) => model.id === id)) return showError('unknown catalogue model');
    const options = P.optionsFromUrl(decoded);
    const retained = coordinator.session && loadedModel
      ? P.requestKey(loadedModel, coordinator.effectiveOptions)
      : null;
    if (P.requestKey(id, options) !== retained) {
      // No re-present: the plain setter, since the load about to start (never
      // the session on screen right now, which `cancel()` is about to tear
      // down anyway) is what will pick this mode up.
      coordinator.constants = desiredConstants;
      setApplied(P.controlsFromOptions(options));
      // Renders the selector with `id` kept and reselected, ahead of the load
      // this triggers below -- the model about to load must already be the one
      // on screen, not whatever the previous filtering left selected.
      renderControls(id);
      // Never a push: startup has no entry to add to, and a `popstate` is
      // already navigating.
      return loadCatalog(id, options, decoded.presentation, false, normalizeLowering(decoded.lowering));
    }
    // Same document already on screen: a changed `constants` is a
    // presentation change of its own, independent of which view/comparison
    // the rest of this function goes on to resolve.
    if (desiredConstants !== coordinator.constants) {
      await setConstantsKeepingSelection(desiredConstants);
      renderConstantsControl();
    }
    const desired = normalizeLowering(decoded.lowering);
    if (!P.sameLowering(desired, lowerState)) setLowering(desired, null);
    const wanted = P.resolvePresentation(index, decoded.presentation);
    if (wanted) {
      // A link to a dialect's own view with the code of one of its nodes names
      // that node in the graph too.
      const linked = desired && wanted.kind === 'single' && wanted.view === P.loweringViewId(desired.dialect)
        ? desired.node : null;
      if (P.samePresentation(wanted, coordinator.presentation)) {
        if (linked && flowSelection?.nodeId !== linked) renderer.reveal(linked);
        return;
      }
      return changePresentation(wanted, mode, linked);
    }
    // The URL named something this session does not declare. Nothing is opened
    // and nothing is torn down; the URL is corrected to what is on screen so a
    // second `popstate` cannot keep re-asking for it.
    if (decoded.presentation) {
      const notice = decoded.presentation.kind === 'comparison'
        ? P.staleComparisonNotice(decoded.presentation.comparison, null)
        : decoded.presentation.kind === 'flow'
          ? P.staleFlowNotice(decoded.presentation.view, null)
          : P.staleNotice(decoded.presentation.view, coordinator.view);
      if (notice) showNotice(notice);
      writeUrl('replace', coordinator.presentation);
    }
  };

  addEventListener('popstate', () => { applyUrl('replace').catch((e) => showError(e.message)); });
  await applyUrl('replace');
}

main().catch((e) => showError(e.message || String(e)));
