import assert from 'node:assert/strict';
import test from 'node:test';
import { buildIndex } from '../app/presentation.js';
import { changeSentence, codeContext, comparisonInspectorModel, eligibleLowering, inspectorModel, MAX_LINKS } from '../app/inspector.js';

const edge = (source, output, input) => ({ sourceNodeId: source, sourceNodeOutputId: output, targetNodeInputId: input });
const slot = (id, dtype, shape) => ({ id, attrs: [{ key: 'dtype', value: dtype }, { key: 'shape', value: shape }] });
const view = (id, kind, graph, label = id) => ({ id, label, kind, collection: 'c', graph });

/* A canonical graph shaped like the exporter's: Linear (n414) reads a pooled
 * activation, a weight constant and a bias constant, and feeds `output`. */
const SESSION = {
  model: { name: 'tiny' },
  views: [
    view('v/canonical', 'stage:canonical', 'g/native/001', 'Canonical Native'),
    view('expr/g/native/001/n414', 'detail', 'expr/g/native/001/n414', 'expression'),
  ],
  graphCollections: [{ label: 'c', graphs: [
    { id: 'g/native/001', nodes: [
      { id: 'n410', label: 'Adaptive_avg_pool2d', namespace: 'pool', outputsMetadata: [slot('0', 'f32', '[C=1280]')], incomingEdges: [] },
      { id: 'const:t728', label: 'constant', namespace: 'lin', outputsMetadata: [slot('0', 'f32', '[N=1000]')], incomingEdges: [] },
      { id: 'n414', label: 'Linear', namespace: 'lin', subgraphIds: ['expr/g/native/001/n414'],
        outputsMetadata: [slot('0', 'f32', '[C=1000]')],
        incomingEdges: [edge('n410', '0', 't725'), edge('const:t728', '0', 't728'), edge('gone', '0', 't9')] },
      { id: 'output', label: 'output', namespace: '', outputsMetadata: [], incomingEdges: [edge('n414', '0', 't729')] },
    ] },
    { id: 'expr/g/native/001/n414', nodes: [{ id: 'e0', label: 'add', incomingEdges: [] }] },
  ] }],
  nodeDataSets: [{ name: 'verification', graph: 'g/native/001', results: [{ nodeId: 'n414', value: { value: 3, label: 'proved' } }] }],
  capabilities: [],
};
const index = buildIndex(SESSION);
const shown = { graphId: 'g/native/001', label: 'Canonical Native', kind: 'single' };
const at = (nodeId, extra = {}) => inspectorModel({
  index, selection: { nodeId, graphId: 'g/native/001', collectionLabel: 'c' }, nodeInfo: null, shown, ...extra,
});

test('with nothing selected the inspector summarises the model and view', () => {
  const m = inspectorModel({ index, selection: null, nodeInfo: null, shown });
  assert.deepEqual(m, { kind: 'summary', model: 'tiny', view: 'Canonical Native', nodes: 4, verification: false });
});

test('a selection on another graph is no selection here', () => {
  const m = inspectorModel({ index, selection: { nodeId: 'n414', graphId: 'g/native/000' }, nodeInfo: null, shown });
  assert.equal(m.kind, 'summary');
});

test('a comparison has nothing to inspect', () => {
  assert.equal(inspectorModel({ index, selection: null, nodeInfo: null, shown: null }).kind, 'none');
});

test('inputs name their producers, with the producer slot dtype and shape; a missing producer is text', () => {
  const m = at('n414');
  assert.equal(m.label, 'Linear');
  assert.equal(m.view, 'Canonical Native');
  assert.deepEqual(m.inputs.map((i) => [i.input, i.producer?.id ?? null, i.producerId, i.dtype, i.shape]), [
    ['t725', 'n410', 'n410', 'f32', '[C=1280]'],
    ['t728', 'const:t728', 'const:t728', 'f32', '[N=1000]'],
    ['t9', null, 'gone', null, null],
  ]);
});

test('outputs carry dtype, shape and the consumers that read that slot', () => {
  const m = at('n414');
  assert.deepEqual(m.outputs, [{
    id: '0', dtype: 'f32', shape: '[C=1000]', consumers: [{ id: 'output', label: 'output', input: 't729' }], more: 0,
  }]);
  assert.deepEqual(at('n410').outputs[0].consumers.map((c) => c.id), ['n414']);
});

test('a long fan-out is cut and the rest counted', () => {
  const readers = Array.from({ length: MAX_LINKS + 5 }, (_, i) => ({ id: `r${i}`, label: 'Relu', incomingEdges: [edge('src', '0', 't')] }));
  const big = buildIndex({ ...SESSION, graphCollections: [{ label: 'c', graphs: [
    { id: 'g/native/001', nodes: [{ id: 'src', label: 'Conv', outputsMetadata: [slot('0', 'f32', '[1]')] }, ...readers] },
  ] }] });
  const m = inspectorModel({ index: big, selection: { nodeId: 'src', graphId: 'g/native/001' }, nodeInfo: null, shown });
  assert.equal(m.outputs[0].consumers.length, MAX_LINKS);
  assert.equal(m.outputs[0].more, 5);
});

test('node data values and a missing node are reported', () => {
  assert.deepEqual(at('n414').values, [{ set: 'verification', value: 3, label: 'proved' }]);
  const missing = at('n999');
  assert.equal(missing.found, false);
  assert.deepEqual(missing.inputs, []);
});

test('actions: lowering on a canonical node, computation for linked and omitted alike', () => {
  const m = at('n414');
  assert.deepEqual(m.lowering, { node: 'n414', dialect: 'native' });
  assert.deepEqual(m.computation, { operator: 'n414', linked: true, detailView: 'expr/g/native/001/n414' });
  // Not canonical-shaped, so no lowering, and not an operator, so no computation.
  assert.equal(at('const:t728').lowering, null);
  assert.equal(at('const:t728').computation, null);
  // Omitted: the session left it out, and the action is still there.
  const omitted = at('n410');
  assert.deepEqual(omitted.computation, { operator: 'n410', linked: false, detailView: null });
});

test('a linked computation whose view is not declared offers no way to open it', () => {
  const undeclared = buildIndex({ ...SESSION, views: [SESSION.views[0]] });
  const m = inspectorModel({ index: undeclared, selection: { nodeId: 'n414', graphId: 'g/native/001' }, nodeInfo: null, shown });
  assert.deepEqual(m.computation, { operator: 'n414', linked: true, detailView: null });
});

test('details follow the node info for this node only', () => {
  assert.deepEqual(at('n414').details, { state: 'loading', rows: [] });
  const info = { graph: 'g/native/001', node: 'n414', state: 'ready', attrs: [{ key: 'params', value: 'x' }], outputs: [{ id: '0', attrs: [{ key: 'tensor_id', value: 't729' }] }] };
  assert.deepEqual(at('n414', { nodeInfo: info }).details, { state: 'ready', rows: [['params', 'x'], ['output 0: tensor_id', 't729']] });
  assert.deepEqual(at('n414', { nodeInfo: { ...info, node: 'n410' } }).details, { state: 'loading', rows: [] }, 'an older node\'s answer is not shown');
  assert.equal(at('n414', { nodeInfo: { ...info, state: 'error', message: 'boom' } }).details.message, 'boom');
});

test('a node of an expression graph has inputs and outputs but no stage actions or details', () => {
  const m = inspectorModel({
    index, selection: { nodeId: 'e0', graphId: 'expr/g/native/001/n414' }, nodeInfo: null,
    shown: { graphId: 'expr/g/native/001/n414', label: 'expression', kind: 'single' },
  });
  assert.equal(m.view, 'expression');
  assert.equal(m.lowering, null);
  assert.equal(m.computation, null);
  assert.equal(m.details, null);
});

test('a flow node offers its flow action and nothing for a stage', () => {
  const flowIndex = buildIndex({
    ...SESSION,
    views: [...SESSION.views, view('v/flow', 'flow', 'g/flow', 'Export flow')],
    graphCollections: [{ label: 'c', graphs: [...SESSION.graphCollections[0].graphs,
      { id: 'g/flow', nodes: [{ id: 's0', label: 'Canonical', incomingEdges: [], outputsMetadata: [{ id: '0', attrs: [] }] }] }] }],
    flow: { graph: 'g/flow', states: [{ id: 's0', label: 'Canonical', graph: 'g/native/001', view: 'v/canonical' }], transitions: [] },
  });
  const m = inspectorModel({
    index: flowIndex, selection: { nodeId: 's0', graphId: 'g/flow' }, nodeInfo: null,
    shown: { graphId: 'g/flow', label: 'Export flow', kind: 'flow' },
  });
  assert.equal(m.label, 'Canonical');
  assert.deepEqual(m.flow, { nodeId: 's0', graphId: 'g/flow' });
  assert.equal(m.lowering, null);
});

/* ------------------------------------------------------- code follows selection */

const sel = (nodeId, graphId = 'g/native/001') => ({ nodeId, graphId, collectionLabel: 'c' });
const code = (extra = {}) => ({ dialect: 'native', node: 'n414', left: 'js', right: null, ...extra });

test('only a canonical-shaped node of the dialect\'s own graph is eligible for lowering', () => {
  assert.equal(eligibleLowering(index, sel('n410'), 'native'), 'n410');
  assert.equal(eligibleLowering(index, sel('const:t728'), 'native'), null);
  assert.equal(eligibleLowering(index, sel('n410', 'g/native/000'), 'native'), null);
  assert.equal(eligibleLowering(index, sel('n410'), 'native4d'), null, 'no native4d view in this session');
  assert.equal(eligibleLowering(index, null, 'native'), null);
});

test('the code context labels the operator and says nothing while selection and code agree', () => {
  const ctx = codeContext({ index, lowerState: code(), selection: sel('n414') });
  assert.deepEqual(ctx, { node: 'n414', label: 'Linear', view: 'Canonical Native', pinned: false, origin: null, note: null });
  assert.equal(codeContext({ index, lowerState: code(), selection: null }).note, null);
  assert.equal(codeContext({ index, lowerState: null, selection: sel('n414') }), null);
});

test('an ineligible selection leaves a note; a pinned one differing from the code leaves another', () => {
  const constant = codeContext({ index, lowerState: code(), selection: sel('const:t728') });
  assert.deepEqual(constant.note, { kind: 'ineligible', selected: { id: 'const:t728', label: 'constant' } });
  const pinned = codeContext({ index, lowerState: code({ pinned: true }), selection: sel('n410') });
  assert.equal(pinned.pinned, true);
  assert.deepEqual(pinned.note, { kind: 'pinned', selected: { id: 'n410', label: 'Adaptive_avg_pool2d' } });
  // Pinned on the very node that is selected: nothing to explain.
  assert.equal(codeContext({ index, lowerState: code({ pinned: true }), selection: sel('n414') }).note, null);
  // Following and eligible: the page is about to follow, so there is nothing to say.
  assert.equal(codeContext({ index, lowerState: code(), selection: sel('n410') }).note, null);
});

/* A Kernel value computing canonical operator n414. */
const KERNEL = {
  ...SESSION,
  views: [...SESSION.views, view('v/kernel', 'stage:kernel', 'g/kernel/000', 'Kernel')],
  graphCollections: [{ label: 'c', graphs: [...SESSION.graphCollections[0].graphs,
    { id: 'g/kernel/000', nodes: [
      { id: 'v315', label: 'Linear_kernel', attrs: [{ key: 'canonical_native_node', value: 'n414' }], incomingEdges: [] },
      { id: 'v316', label: 'Other', attrs: [{ key: 'canonical_native_node', value: 'n999' }], incomingEdges: [] },
    ] }] }],
};
const kernelIndex = buildIndex(KERNEL);
const kernelAt = (nodeId) => inspectorModel({
  index: kernelIndex, selection: { nodeId, graphId: 'g/kernel/000' }, nodeInfo: null,
  shown: { graphId: 'g/kernel/000', label: 'Kernel', kind: 'single' },
});

test('a Kernel value offers its canonical operator, with the origin that explains the code', () => {
  const m = kernelAt('v315');
  assert.deepEqual(m.canonical, { operator: 'n414', view: 'v/canonical', from: { view: 'Kernel', node: 'v315' } });
  assert.equal(m.lowering, null, 'a Kernel value is not itself lowerable');
  assert.equal(kernelAt('v316').canonical, null, 'an operator the canonical graph lacks offers nothing');
  assert.equal(at('n414').canonical, null, 'a canonical operator is its own');
});

test('a destination reached from a Kernel value agrees with that value\'s selection only', () => {
  const lowerState = code({ origin: { view: 'Kernel', node: 'v315' } });
  const kernel = { nodeId: 'v315', graphId: 'g/kernel/000', collectionLabel: 'c' };
  assert.equal(codeContext({ index: kernelIndex, lowerState, selection: kernel }).note, null);
  assert.equal(codeContext({ index: kernelIndex, lowerState, selection: { ...kernel, nodeId: 'v316' } }).note?.kind, 'ineligible');
  // Selecting the operator itself no longer needs the origin to explain anything,
  // but the page still catches the code up (the origin is dropped when it follows).
  assert.equal(codeContext({ index: kernelIndex, lowerState, selection: sel('n414') }).note, null);
});

/* ------------------------------------------------- the comparison inspector */

const pairEdge = (source, input) => ({ sourceNodeId: source, sourceNodeOutputId: '0', targetNodeInputId: input });
const PAIR = {
  model: { name: 'pair' },
  views: [view('v/initial', 'stage:initial_native', 'g/native/000', 'Initial Native'), view('v/canonical', 'stage:canonical', 'g/native/001', 'Canonical Native')],
  graphCollections: [{ label: 'c', graphs: [
    { id: 'g/native/000', nodes: [
      { id: 'n412', label: 'Reshape', incomingEdges: [] }, { id: 'n413', label: 'Permute', incomingEdges: [] },
      { id: 'const:t157', label: 'constant', incomingEdges: [] },
      { id: 'n414', label: 'Linear', incomingEdges: [pairEdge('n412', 't727'), pairEdge('n413', 't728'), pairEdge('const:t157', 't157')] },
    ] },
    { id: 'g/native/001', nodes: [
      { id: 'n410', label: 'Adaptive_avg_pool2d', incomingEdges: [] }, { id: 'const:t728', label: 'constant', incomingEdges: [] },
      { id: 'const:t157', label: 'constant', incomingEdges: [] },
      { id: 'n414', label: 'Linear', incomingEdges: [pairEdge('n410', 't725'), pairEdge('const:t728', 't728'), pairEdge('const:t157', 't157')] },
    ] },
  ] }],
  comparisons: [{ id: 'c/canonical', label: 'initial -> canonical', left: { collection: 'c', graph: 'g/native/000' },
    right: { collection: 'c', graph: 'g/native/001' }, sync: { entries: [], matchNodeIdFallback: true } }],
  capabilities: [],
};
const pairIndex = buildIndex(PAIR);
const pairComparison = pairIndex.comparisonById.get('c/canonical');

test('with nothing selected the comparison inspector says what the panes are', () => {
  const m = comparisonInspectorModel({ index: pairIndex, comparison: pairComparison, selection: null });
  assert.deepEqual(m, { kind: 'summary', comparison: 'initial -> canonical', labels: { left: 'Initial Native', right: 'Canonical Native' } });
  assert.equal(comparisonInspectorModel({ index: pairIndex, comparison: null, selection: null }).kind, 'none');
});

test('a selected node carries its edge diff, the changed rows and the canonical operator to lower', () => {
  const m = comparisonInspectorModel({ index: pairIndex, comparison: pairComparison, selection: { nodeId: 'n414', graphId: 'g/native/001' } });
  assert.equal(m.kind, 'pair');
  assert.equal(m.side, 'right');
  assert.equal(m.sideLabel, 'Canonical Native');
  assert.equal(m.otherLabel, 'Initial Native');
  assert.deepEqual(m.changes.map((c) => [c.counterpart, c.row.position, c.row.change]), [['n414', 0, 'producer_changed'], ['n414', 1, 'became_constant']]);
  assert.equal(m.lowering, 'n414');
  assert.deepEqual(m.changes.map((c) => changeSentence(c.row)), [
    'now comes from Adaptive_avg_pool2d n410 (was Reshape n412)',
    'now comes from constant t728 (was Permute n413)',
  ]);
});

test('the lowering offered from the Initial pane is the counterpart on the canonical graph', () => {
  const m = comparisonInspectorModel({ index: pairIndex, comparison: pairComparison, selection: { nodeId: 'n414', graphId: 'g/native/000' } });
  assert.equal(m.lowering, 'n414');
  const none = comparisonInspectorModel({ index: pairIndex, comparison: pairComparison, selection: { nodeId: 'n413', graphId: 'g/native/000' } });
  assert.equal(none.lowering, null);
});

test('a stage node offers a comparison with the view opposite', () => {
  const shownCanonical = { graphId: 'g/native/001', label: 'Canonical Native', kind: 'single' };
  const m = inspectorModel({ index: pairIndex, selection: { nodeId: 'n414', graphId: 'g/native/001' }, nodeInfo: null, shown: shownCanonical });
  assert.deepEqual(m.compare, [{ id: 'c/canonical', other: 'Initial Native' }]);
});
