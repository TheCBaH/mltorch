import * as P from './presentation.js';

/* The inspector: one place for the selected node's identity, what can be done
 * with it, where its inputs come from and who reads its outputs.
 *
 * DOM only, like `panels.js`. Every value that came from a model is written with
 * `textContent`; this module owns no lifecycle, never touches `#visualizer`,
 * never starts a request, and reports what the user pressed to its caller.
 *
 * Two halves. `inspectorModel` is pure: it reads the index (and its lazy
 * per-graph lookups) and the selection, and returns plain data a test can
 * compare. `renderInspector` turns that data into DOM.
 */

/* The action offered on a selected canonical node: select-then-act, so the
 * selection alone starts nothing. Only a node of a canonical stage view
 * qualifies, and the lowering of any other graph's node is not a question this
 * page can ask. */
export const CANONICAL_NODE = /^n(0|[1-9][0-9]{0,8})$/;
/* The stage view a lowering dialect's node ids belong to. */
export const LOWERING_STAGE = Object.freeze({ native: 'stage:canonical', native4d: 'stage:native4d' });

/* The node of the dialect's stage view that a selection offers the lowering of,
 * or null: the selection must be on that view's graph and canonical-shaped. */
export function eligibleLowering(index, selection, dialect) {
  const view = index?.views?.find((v) => v.kind === LOWERING_STAGE[dialect]);
  return view && selection && selection.graphId === view.graph && CANONICAL_NODE.test(selection.nodeId)
    ? selection.nodeId : null;
}

/**
 * How the code pane's destination relates to the selection, as data. The pane
 * either follows the selection or is pinned; `note` is what the header must say
 * when the two differ:
 *   - `pinned`: the code stays on its node although another is selected;
 *   - `ineligible`: following, but the selection has no lowering (a constant, a
 *     node of another graph), so the code still shows its last node.
 * A destination reached from a Kernel or Stage Program value (`origin`) agrees
 * with a selection of that value.
 */
export function codeContext({ index, lowerState, selection }) {
  if (!lowerState || !index) return null;
  const view = index.views.find((v) => v.kind === LOWERING_STAGE[lowerState.dialect]) ?? null;
  const label = view ? index.graph(view.graph).byId.get(lowerState.node)?.label ?? null : null;
  const base = {
    node: lowerState.node, label, view: view?.label ?? view?.id ?? null,
    pinned: lowerState.pinned === true, origin: lowerState.origin ?? null, note: null,
  };
  if (!selection) return base;
  const selected = { id: selection.nodeId, label: index.graph(selection.graphId).byId.get(selection.nodeId)?.label ?? selection.nodeId };
  const fromOrigin = base.origin !== null && base.origin.node === selection.nodeId
    && index.viewByGraph.get(selection.graphId)?.label === base.origin.view;
  const eligible = eligibleLowering(index, selection, lowerState.dialect);
  if (fromOrigin || (eligible === lowerState.node && base.origin === null)) return base;
  if (base.pinned) return { ...base, note: { kind: 'pinned', selected } };
  return eligible === null ? { ...base, note: { kind: 'ineligible', selected } } : base;
}

/* The inspector's comparison half: what changed around one node, as the two
 * exported graphs show it. Everything is OBSERVED from the session -- the export
 * carries no per-pass evidence for a node, so nothing here says which
 * transformation did it. */

const constantName = (id) => (id.startsWith('const:') ? id.slice('const:'.length) : id);
/* A producer as a reader names it: a constant by its tensor, anything else by
 * label and id. */
export const producerName = (p) => (p.constant ? `constant ${constantName(p.id)}` : `${p.label} ${p.id}`);

/* One row's sentence. `left` and `right` are the comparison's panes, the earlier
 * graph on the left, so "now" reads from the left to the right. Tags are the
 * closed `CHANGE_TAGS` set, matched alphabetically. */
export function changeSentence(row) {
  const { left, right } = row;
  switch (row.change) {
    case 'became_constant': return `now comes from ${producerName(right)} (was ${producerName(left)})`;
    case 'input_added': return `added: it reads ${producerName(right)}`;
    case 'input_removed': return `removed (it read ${producerName(left)})`;
    case 'no_longer_constant': return `now comes from ${producerName(right)} (was ${producerName(left)})`;
    case 'producer_changed': return `now comes from ${producerName(right)} (was ${producerName(left)})`;
    default: return `same producer: ${producerName(left)}`;
  }
}

/**
 * What the comparison inspector says, as data. `selection` is the node selected
 * in either pane (`{ nodeId, graphId }`); a selection on neither pane's graph is
 * no selection here. `changes` is every changed row across the counterparts,
 * flattened for "Step to next changed input".
 */
export function comparisonInspectorModel({ index, comparison, selection }) {
  if (!index || !comparison) return { kind: 'none' };
  const side = selection ? P.sideOfGraph(comparison, selection.graphId) : null;
  const label = (pane) => index.viewByGraph.get(pane.graph)?.label ?? pane.graph;
  const labels = { left: label(comparison.left), right: label(comparison.right) };
  if (!side) return { kind: 'summary', comparison: comparison.label, labels };
  const diff = P.edgeDiff(index, comparison, side, selection.nodeId);
  const other = side === 'left' ? 'right' : 'left';
  const changes = diff.counterparts.flatMap((c) => c.rows.filter((r) => r.change !== 'same').map((row) => ({ counterpart: c.id, row })));
  /* The canonical operator, from whichever pane is the canonical graph: the
   * lowering pane describes canonical nodes only. */
  const onCanonical = (graph, id) => (graph === index.canonicalGraph && CANONICAL_NODE.test(id) ? id : null);
  const lowering = onCanonical(comparison[side].graph, selection.nodeId)
    ?? diff.counterparts.map((c) => onCanonical(comparison[other].graph, c.id)).find((id) => id !== null) ?? null;
  return { kind: 'pair', comparison: comparison.label, labels, side, sideLabel: labels[side], otherLabel: labels[other], diff, changes, lowering };
}

/* Long fan-outs are cut, with the remainder counted, so one hub node cannot make
 * the panel the height of the graph. */
export const MAX_LINKS = 24;

const el = (tag, text, className) => {
  const node = document.createElement(tag);
  if (text !== undefined && text !== null) node.textContent = String(text);
  if (className) node.className = className;
  return node;
};

/* A node of a stage view: only these have pane-only metadata to ask for. */
export function isStageSelection(index, selection) {
  const view = selection ? index?.viewByGraph?.get(selection.graphId) : null;
  return typeof view?.kind === 'string' && view.kind.startsWith('stage:');
}

const attrText = (value) => (typeof value === 'string' ? value : JSON.stringify(value));
const attrValue = (attrs, key) => (Array.isArray(attrs) ? attrs : []).find((a) => a?.key === key)?.value ?? null;

/* What a node's output slot `id` carries, from the eager attributes the session
 * keeps (`dtype`, `shape`). */
function slotOf(node, id) {
  const slot = (Array.isArray(node?.outputsMetadata) ? node.outputsMetadata : []).find((m) => String(m?.id) === String(id));
  return { dtype: attrValue(slot?.attrs, 'dtype'), shape: attrValue(slot?.attrs, 'shape') };
}

/* The name of the view a graph is shown by, whatever kind of view it is. */
function viewLabelOf(index, graphId) {
  const view = index.viewByGraph.get(graphId)
    ?? [...index.detailViewById.values()].find((v) => v.graph === graphId)
    ?? (index.flowView?.graph === graphId ? index.flowView : null);
  return view?.label ?? view?.id ?? graphId;
}

/**
 * What the inspector says, as data.
 *
 * `shown` is `{ graphId, label, kind }` for the single graph on screen, or `null`
 * for a comparison, where nothing is selectable here. A selection made on
 * another graph is not this graph's selection and reads as none.
 */
export function inspectorModel({ index, selection, nodeInfo, shown }) {
  if (!index || !shown) return { kind: 'none' };
  const mine = selection && selection.graphId === shown.graphId ? selection : null;
  if (!mine) {
    const graph = index.graph(shown.graphId);
    return {
      kind: 'summary',
      model: index.model?.name ?? null,
      view: shown.label,
      nodes: graph.byId.size,
      verification: index.verification !== null,
    };
  }
  const graph = index.graph(mine.graphId);
  const node = graph.byId.get(mine.nodeId) ?? null;
  const state = index.stateById.get(mine.nodeId);
  const transition = index.transitionById.get(mine.nodeId);
  const flow = shown.kind === 'flow' && (state || transition) ? mine : null;
  const label = state?.label ?? node?.label ?? mine.nodeId;

  const inputs = (Array.isArray(node?.incomingEdges) ? node.incomingEdges : []).map((e) => {
    const producer = graph.byId.get(e?.sourceNodeId) ?? null;
    return {
      input: e?.targetNodeInputId ?? '',
      producer: producer ? { id: producer.id, label: producer.label ?? producer.id, namespace: producer.namespace ?? '' } : null,
      producerId: e?.sourceNodeId ?? '',
      ...slotOf(producer, e?.sourceNodeOutputId),
    };
  });
  const consumers = graph.consumers.get(mine.nodeId) ?? [];
  const outputs = (Array.isArray(node?.outputsMetadata) ? node.outputsMetadata : []).map((m) => {
    const readers = consumers.filter((c) => String(c.output) === String(m.id));
    return {
      id: String(m.id),
      ...slotOf(node, m.id),
      consumers: readers.slice(0, MAX_LINKS).map((c) => ({ id: c.node, label: graph.byId.get(c.node)?.label ?? c.node, input: c.input })),
      more: Math.max(0, readers.length - MAX_LINKS),
    };
  });

  const view = index.viewByGraph.get(mine.graphId);
  const dialect = Object.keys(LOWERING_STAGE).find((d) => LOWERING_STAGE[d] === view?.kind);
  const lowering = shown.kind === 'single' && dialect && CANONICAL_NODE.test(mine.nodeId)
    ? { node: mine.nodeId, dialect } : null;
  const entry = shown.kind === 'single' && isStageSelection(index, mine) && index.canonicalGraph
    ? index.computationByNode.get(`${mine.graphId}\u0000${mine.nodeId}`) ?? null : null;
  const computation = entry ? {
    operator: entry.operator,
    linked: entry.linked,
    // A linked graph opens as a declared view; the session saying it is linked
    // while declaring no view for it is a broken link, never a button.
    detailView: entry.linked && index.detailViewById.has(entry.detailView) ? entry.detailView : null,
  } : null;

  // A Stage Program or Kernel value computes one canonical operator, which the
  // canonical view can show and the lowering pane can describe.
  const canonicalView = index.views.find((v) => v.kind === 'stage:canonical') ?? null;
  const canonical = entry && canonicalView && entry.operator !== mine.nodeId && mine.graphId !== canonicalView.graph
    && index.graph(canonicalView.graph).byId.has(entry.operator)
    ? { operator: entry.operator, view: canonicalView.id, from: { view: viewLabelOf(index, mine.graphId), node: mine.nodeId } }
    : null;

  const info = nodeInfo && nodeInfo.graph === mine.graphId && nodeInfo.node === mine.nodeId ? nodeInfo : null;
  let details = null;
  if (isStageSelection(index, mine)) {
    if (!info || info.state === 'loading') details = { state: 'loading', rows: [] };
    else if (info.state === 'error') details = { state: 'error', message: info.message, rows: [] };
    else {
      details = {
        state: 'ready',
        rows: [
          ...info.attrs.map((a) => [a.key, attrText(a.value)]),
          ...info.outputs.flatMap((m) => m.attrs.map((a) => [`output ${m.id}: ${a.key}`, a.value])),
        ],
      };
    }
  }
  return {
    kind: 'node',
    id: mine.nodeId,
    found: node !== null,
    label,
    namespace: node?.namespace ?? '',
    view: viewLabelOf(index, mine.graphId),
    inputs,
    outputs,
    values: graph.values.get(mine.nodeId) ?? [],
    lowering,
    canonical,
    computation,
    flow,
    /* "Compare with ..." for each exported comparison this graph is on one side
     * of, from a node of a stage view. */
    compare: shown.kind === 'single' && isStageSelection(index, mine)
      ? P.comparisonsOf(index, mine.graphId).map((c) => ({ id: c.id, other: viewLabelOf(index, c.other) })) : [],
    details,
  };
}

/* ------------------------------------------------------------------ render */

const slotText = (slot) => [slot.dtype, slot.shape].filter((v) => v !== null && v !== '').join(' ');

function nodeLink(id, text, onReveal) {
  const button = el('button', text, 'inspector-link');
  button.type = 'button';
  button.dataset.node = id;
  button.title = `Select ${id} in the graph`;
  button.addEventListener('click', () => onReveal(id));
  return button;
}

function renderHeader(container, model, pinnedTo) {
  container.replaceChildren();
  if (model.kind !== 'node') { container.hidden = true; return; }
  container.hidden = false;
  container.append(el('h2', `${model.label} · ${model.id} · ${model.view}`));
  if (pinnedTo) container.append(el('p', `Selected. The code pane is pinned to ${pinnedTo}.`, 'note inspector-pinned'));
  if (model.namespace) container.append(el('p', model.namespace, 'note'));
  if (!model.found) container.append(el('p', 'This node is not in the graph on screen.', 'note'));
}

function renderSummary(container, model) {
  container.replaceChildren();
  if (model.kind !== 'summary') { container.hidden = true; return; }
  container.hidden = false;
  container.append(el('h2', model.model ? `Model ${model.model}` : 'Model'));
  const list = el('dl', null, 'rows');
  list.append(el('dt', 'View'), el('dd', model.view));
  list.append(el('dt', 'Nodes'), el('dd', model.nodes));
  list.append(el('dt', 'Verification'), el('dd', model.verification ? 'reported (see Validation evidence in the report)' : 'not requested'));
  container.append(list);
}

function renderInputs(container, model, onReveal) {
  container.replaceChildren();
  if (model.kind !== 'node' || !model.found) { container.hidden = true; return; }
  container.hidden = false;
  container.append(el('h3', `Inputs (${model.inputs.length})`));
  if (model.inputs.length === 0) { container.append(el('p', 'No inputs.', 'note')); return; }
  const list = el('ol', null, 'inspector-list');
  for (const input of model.inputs) {
    const item = el('li');
    item.append(el('span', `${input.input} ← `));
    item.append(input.producer ? nodeLink(input.producer.id, `${input.producer.label} (${input.producer.id})`, onReveal)
      : el('span', input.producerId));
    const detail = [slotText(input), input.producer?.namespace].filter(Boolean).join(' · ');
    if (detail) item.append(el('span', ` ${detail}`, 'note'));
    list.append(item);
  }
  container.append(list);
}

function renderOutputs(container, model, onReveal) {
  container.replaceChildren();
  if (model.kind !== 'node' || !model.found) { container.hidden = true; return; }
  container.hidden = false;
  container.append(el('h3', `Outputs (${model.outputs.length})`));
  if (model.outputs.length === 0) { container.append(el('p', 'No outputs.', 'note')); return; }
  const list = el('ol', null, 'inspector-list');
  for (const output of model.outputs) {
    const item = el('li');
    item.append(el('span', `${output.id}: ${slotText(output) || 'no shape or dtype'}`));
    if (output.consumers.length === 0) item.append(el('span', ' · no consumer', 'note'));
    for (const c of output.consumers) {
      item.append(el('span', ' → '));
      item.append(nodeLink(c.id, `${c.label} (${c.id})`, onReveal));
    }
    if (output.more > 0) item.append(el('span', ` … and ${output.more} more`, 'note'));
    list.append(item);
  }
  container.append(list);
  if (model.values.length > 0) {
    const values = el('dl', null, 'rows');
    for (const v of model.values) {
      values.append(el('dt', v.set), el('dd', v.label ?? v.value));
    }
    container.append(el('h3', 'Node data'), values);
  }
}

function renderLowering(container, model, handlers) {
  container.replaceChildren();
  if (model.kind !== 'node' || !(model.lowering || model.canonical)) { container.hidden = true; return; }
  container.hidden = false;
  const button = (label, onClick) => {
    const b = el('button', label, 'flow-action');
    b.type = 'button';
    b.addEventListener('click', onClick);
    container.append(b);
  };
  if (model.lowering) {
    const { node, dialect } = model.lowering;
    container.append(el('p', `Selected: ${node} — ${dialect === 'native' ? 'canonical' : dialect} node`, 'note'));
    button('Show lowering', () => handlers.onLowering(node, dialect, null));
  }
  if (model.canonical) {
    const { operator, view, from } = model.canonical;
    container.append(el('p', `Selected: ${from.node} — computes canonical operator ${operator}`, 'note'));
    button(`Inspect canonical operator ${operator}`, () => handlers.onCanonical(operator, view));
    button(`Show lowering of ${operator}`, () => handlers.onLowering(operator, 'native', from));
  }
}

function renderCompare(container, model, handlers) {
  container.replaceChildren();
  if (model.kind !== 'node' || model.compare.length === 0) { container.hidden = true; return; }
  container.hidden = false;
  for (const c of model.compare) {
    const b = el('button', `Compare with ${c.other}`, 'flow-action');
    b.type = 'button';
    b.dataset.comparison = c.id;
    b.addEventListener('click', () => handlers.onCompare(c.id));
    container.append(b);
  }
}

function renderComputation(container, model, handlers) {
  container.replaceChildren();
  const c = model.kind === 'node' ? model.computation : null;
  if (!c) { container.hidden = true; return; }
  container.hidden = false;
  if (c.linked && !c.detailView) {
    container.append(el('p', `Computation of ${c.operator}: its subgraph link is not declared by this session.`, 'note'));
    return;
  }
  container.append(el('p', c.linked
    ? `The computation of ${c.operator} is part of this session.`
    : `The computation of ${c.operator} was left out of this session.`, 'note'));
  const button = el('button', 'Show computation', 'flow-action');
  button.type = 'button';
  button.addEventListener('click', () => (c.linked
    ? handlers.onShowLinked(c.detailView)
    : handlers.onShowOmitted(c.operator)));
  container.append(button);
}

/* What the selected flow node offers. Selection and action are two steps: this
 * renders the offer, and the caller acts only when the button is pressed.
 *
 * A single click is what the visualizer reports, so routing on selection alone
 * would make a mis-click destructive and put a node's own attributes out of
 * reach. It also lets the unpaired-transition case be a visible statement
 * rather than a click that silently does nothing. */
function renderFlow(container, model, index, onAction) {
  container.replaceChildren();
  if (model.kind !== 'node' || !model.flow) { container.hidden = true; return; }
  container.hidden = false;
  const { nodeId } = model.flow;
  const state = index.stateById.get(nodeId);
  const transition = index.transitionById.get(nodeId);
  const offer = (label, presentation) => {
    const button = el('button', label, 'flow-action');
    button.type = 'button';
    button.addEventListener('click', () => onAction(presentation));
    container.append(button);
  };
  if (state) {
    const view = index.viewById.get(state.view);
    container.append(el('p', `Selected: ${state.label} — representation`, 'note'));
    if (view) offer(`Open ${view.label}`, { kind: 'single', view: view.id });
    return;
  }
  const kind = transition.kind?.kind ?? 'transformation';
  container.append(el('p', `Selected: ${transition.id} — ${kind}`, 'note'));
  const comparison = transition.comparison ? index.comparisonById.get(transition.comparison) : null;
  if (comparison) {
    offer(`Open comparison ${comparison.label}`, { kind: 'comparison', comparison: comparison.id });
    return;
  }
  /* Honest absence, never an identity claim and never a failed comparison. */
  container.append(el('p', 'No exported comparison is available for this transition.', 'note'));
}

/* The selected stage node's pane-only metadata, which the session no longer
 * carries. */
function renderDetails(container, model) {
  container.replaceChildren();
  const details = model.kind === 'node' ? model.details : null;
  if (!details) { container.hidden = true; return; }
  container.hidden = false;
  container.append(el('p', `Node details: ${model.id}`, 'note'));
  if (details.state === 'loading') { container.append(el('p', 'Loading node details…', 'note')); return; }
  if (details.state === 'error') { container.append(el('p', `Node details unavailable: ${details.message}`, 'note')); return; }
  if (details.rows.length === 0) { container.append(el('p', 'No further details.', 'note')); return; }
  const list = el('dl', null, 'node-info');
  for (const [key, value] of details.rows) {
    list.append(el('dt', key));
    const dd = el('dd');
    dd.append(el('pre', value));
    list.append(dd);
  }
  container.append(list);
}

/**
 * Renders `model` into the inspector's sections. `parts` names the containers
 * (`header`, `summary`, `inputs`, `outputs`, `lowering`, `computation`, `flow`,
 * `details`); `handlers` is `{ onReveal(nodeId), onLowering(node, dialect),
 * onShowLinked(viewId), onShowOmitted(operator), onFlowAction(presentation) }`, with
 * `onCanonical(operator, viewId)` and an optional `pinnedTo` text. `onLowering`'s
 * third argument is the origin (`{ view, node }`) of a lowering reached from a
 * Stage Program or Kernel value, or null.
 */
/* The comparison half. `handlers`: `onRevealPane(side, nodeId)`, `onStep()`,
 * `onLowering(node, dialect)`; `step` is the index of the changed row the last
 * step landed on, or -1. */
export function renderComparisonInspector(container, model, handlers, step = -1) {
  container.replaceChildren();
  if (model.kind === 'none') { container.hidden = true; return; }
  container.hidden = false;
  if (model.kind === 'summary') {
    container.append(el('h2', `Comparison ${model.comparison}`));
    container.append(el('p', `Left is ${model.labels.left}; right is ${model.labels.right}. `
      + 'Select a node in either pane to see how its inputs differ across the two.', 'note'));
    return;
  }
  const { diff } = model;
  container.append(el('h2', `${diff.label} · ${diff.nodeId} · ${model.sideLabel}`));
  if (!diff.found) { container.append(el('p', 'This node is not in the graph on screen.', 'note')); return; }
  if (diff.counterparts.length === 0) {
    container.append(el('p', `No correspondence supplied: this comparison does not say which node in ${model.otherLabel} this one became.`, 'note'));
    return;
  }
  const how = diff.correspondence === 'mapping' ? 'an exported correspondence' : 'the same identifier, which this comparison declares to correspond';
  const other = diff.side === 'left' ? 'right' : 'left';
  container.append(el('p', `Counterpart${diff.counterparts.length > 1 ? 's' : ''} in ${model.otherLabel}, by ${how}: `
    + `${diff.counterparts.map((c) => `${c.label} ${c.id}`).join(', ')}.`, 'note'));
  const actions = el('div', null, 'comparison-actions');
  const button = (text, onClick, className) => {
    const b = el('button', text, className ?? 'flow-action');
    b.type = 'button';
    b.addEventListener('click', onClick);
    actions.append(b);
    return b;
  };
  if (model.changes.length > 0) button('Step to next changed input', () => handlers.onStep(), 'flow-action step-changed');
  if (model.lowering) button('Open canonical lowering', () => handlers.onLowering(model.lowering, 'native'), 'flow-action open-lowering');
  container.append(actions);
  let at = 0;
  for (const c of diff.counterparts) {
    container.append(el('h3', `${diff.side === 'left' ? 'Left' : 'Right'} ${diff.nodeId} against ${other} ${c.id}: `
      + `${c.changed === 0 ? 'no input differs' : `${c.changed} of ${c.rows.length} inputs differ`}`));
    if (!c.found) { container.append(el('p', 'This counterpart is not in the graph on screen.', 'note')); continue; }
    const list = el('ol', null, 'inspector-list edge-rows');
    for (const row of c.rows) {
      const item = el('li', null, `edge-row edge-${row.change}`);
      if (row.change !== 'same') { if (at === step) item.classList.add('edge-row--current'); at += 1; }
      item.append(el('span', `Input ${row.position + 1} `));
      item.append(el('strong', changeSentence(row)));
      const jumps = el('span', ' ', 'edge-jumps');
      for (const [side, producer] of [['left', row.left], ['right', row.right]]) {
        if (!producer) continue;
        const b = el('button', `${side === 'left' ? 'Left' : 'Right'}: ${producer.id}`, 'inspector-link');
        b.type = 'button';
        b.dataset.node = producer.id;
        b.dataset.pane = side;
        b.title = `Select ${producer.id} in the ${side} pane`;
        b.addEventListener('click', () => handlers.onRevealPane(side, producer.id));
        jumps.append(b, ' ');
      }
      item.append(jumps);
      list.append(item);
    }
    container.append(list);
  }
  container.append(el('p', 'Observed in the two exported graphs, with inputs paired by position. '
    + 'The export does not say which transformation changed an input.', 'note edge-observed'));
}

export function renderInspector(parts, model, index, handlers) {
  renderHeader(parts.header, model, handlers.pinnedTo ?? null);
  renderSummary(parts.summary, model);
  renderLowering(parts.lowering, model, handlers);
  renderCompare(parts.compare, model, handlers);
  renderComputation(parts.computation, model, handlers);
  renderFlow(parts.flow, model, index, handlers.onFlowAction);
  renderInputs(parts.inputs, model, handlers.onReveal);
  renderOutputs(parts.outputs, model, handlers.onReveal);
  renderDetails(parts.details, model);
}
