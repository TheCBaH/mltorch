import assert from 'node:assert/strict';
import test from 'node:test';
import { buildIndex } from '../app/presentation.js';
import { inspectorModel, MAX_LINKS } from '../app/inspector.js';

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
