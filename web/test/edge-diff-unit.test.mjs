import assert from 'node:assert/strict';
import test from 'node:test';
import { buildIndex, CHANGE_TAGS, comparisonsOf, edgeDiff, pipelineViews, sideOfGraph, transitionChoices } from '../app/presentation.js';

/* Fixtures cut from sessions the CLI exported for the catalogue models
 * (`native_graph visualize`): the Linear n414 of mobilenetv2_050 on Initial and
 * Canonical, and a one-to-many correspondence component of nf_regnet_b0's
 * `c/import` (its 54 `1x2` entries; mobilenetv2_050's 152 are all `1x1`). */
const edge = (source, input) => ({ sourceNodeId: source, sourceNodeOutputId: '0', targetNodeInputId: input });
const node = (id, label, ...edges) => ({ id, label, incomingEdges: edges });
const pane = (graph) => ({ collection: 'c', graph });
const session = (graphs, comparisons) => ({
  model: { name: 'fixture' }, views: [], capabilities: [], comparisons,
  graphCollections: [{ label: 'c', graphs }],
});

const initial = { id: 'g/native/000', nodes: [
  node('n412', 'Reshape'), node('n413', 'Permute'), node('const:t157', 'constant'),
  node('n414', 'Linear', edge('n412', 't727'), edge('n413', 't728'), edge('const:t157', 't157')),
] };
const canonical = { id: 'g/native/001', nodes: [
  node('n410', 'Adaptive_avg_pool2d'), node('const:t728', 'constant'), node('const:t157', 'constant'),
  node('n414', 'Linear', edge('n410', 't725'), edge('const:t728', 't728'), edge('const:t157', 't157')),
] };
const canonicalComparison = { id: 'c/canonical', label: 'initial -> canonical', left: pane('g/native/000'), right: pane('g/native/001'),
  sync: { entries: [], matchNodeIdFallback: true, showDiffHighlights: true } };

const summarise = (diff) => diff.counterparts.map((c) => [c.id, c.rows.map((r) => [r.position, r.left?.id ?? null, r.right?.id ?? null, r.change])]);

test('Linear n414, Initial to Canonical: the weight becomes a constant and the input changes producer', () => {
  const index = buildIndex(session([initial, canonical], [canonicalComparison]));
  const diff = edgeDiff(index, index.comparisonById.get('c/canonical'), 'left', 'n414');
  assert.equal(diff.correspondence, 'same_id');
  assert.deepEqual(summarise(diff), [['n414', [
    [0, 'n412', 'n410', 'producer_changed'],
    [1, 'n413', 'const:t728', 'became_constant'],
    [2, 'const:t157', 'const:t157', 'same'],
  ]]]);
  const [input, weight, bias] = diff.counterparts[0].rows;
  assert.deepEqual([input.left.tensor, input.right.tensor], ['t727', 't725'], 'the input was renumbered');
  assert.deepEqual([weight.left, weight.right], [
    { id: 'n413', label: 'Permute', tensor: 't728', constant: false },
    { id: 'const:t728', label: 'constant', tensor: 't728', constant: true },
  ]);
  assert.equal(bias.change, 'same');
  assert.equal(diff.counterparts[0].changed, 2);
});

test('the same pair read from the right pane has the same rows, with left and right kept as the panes', () => {
  const index = buildIndex(session([initial, canonical], [canonicalComparison]));
  const diff = edgeDiff(index, index.comparisonById.get('c/canonical'), 'right', 'n414');
  assert.deepEqual(summarise(diff), summarise(edgeDiff(index, index.comparisonById.get('c/canonical'), 'left', 'n414')));
});

/* A component with one node on the left and two on the right (nf_regnet_b0's
 * `root#63 -> n109, n110`). Each counterpart is paired on its own. */
const root = { id: 'pt2/root', nodes: [
  node('const:p_stages_1_0_conv2_weight', 'constant'), node('root#61', 'torch.ops.aten.mul.Tensor'),
  node('root#60', 'torch.ops.aten.view.default', edge('const:p_stages_1_0_conv2_weight', 'self')),
  node('root#62', 'torch.ops.aten.view.default', edge('root#61', 'self')),
  node('root#63', 'torch.ops.aten._native_batch_norm_legit.no_stats', edge('root#60', 'input'), edge('root#62', 'weight')),
] };
const native = { id: 'g/native/000', nodes: [
  node('n105', 'Reshape'), node('n106', 'Mul_scalar'),
  node('n107', 'Reshape', edge('n106', 't349')), node('n108', 'Permute', edge('n105', 't348')),
  node('n109', 'Batch_norm_no_stats', edge('n108', 't351'), edge('n107', 't350')),
  node('n110', 'Permute', edge('n109', 't352')),
] };
const importComparison = { id: 'c/import', label: 'source -> initial', left: pane('pt2/root'), right: pane('g/native/000'),
  sync: { entries: [
    { left: ['root#60'], right: ['n105'] }, { left: ['root#62'], right: ['n107'] },
    { left: ['root#63'], right: ['n109', 'n110'] },
  ], matchNodeIdFallback: false } };

test('a one-to-many component lists every counterpart and pairs each on its own', () => {
  const index = buildIndex(session([root, native], [importComparison]));
  const diff = edgeDiff(index, index.comparisonById.get('c/import'), 'left', 'root#63');
  assert.equal(diff.correspondence, 'mapping');
  assert.deepEqual(summarise(diff), [
    ['n109', [[0, 'root#60', 'n108', 'producer_changed'], [1, 'root#62', 'n107', 'same']]],
    ['n110', [[0, 'root#60', 'n109', 'producer_changed'], [1, 'root#62', null, 'input_removed']]],
  ]);
  // Read from the many side, the one node is the counterpart of each.
  const back = edgeDiff(index, index.comparisonById.get('c/import'), 'right', 'n110');
  assert.deepEqual(back.counterparts.map((c) => c.id), ['root#63']);
});

test('a node no component names, with the fallback off, has no correspondence and no rows', () => {
  const index = buildIndex(session([root, native], [importComparison]));
  const diff = edgeDiff(index, index.comparisonById.get('c/import'), 'right', 'n106');
  assert.equal(diff.correspondence, 'none');
  assert.deepEqual(diff.counterparts, []);
});

test('with the fallback on, an id the other graph lacks has no correspondence either', () => {
  const index = buildIndex(session([initial, canonical], [canonicalComparison]));
  const diff = edgeDiff(index, index.comparisonById.get('c/canonical'), 'left', 'n413');
  assert.equal(diff.correspondence, 'none');
});

test('every change tag a row can carry is in the closed alphabetical vocabulary', () => {
  assert.deepEqual([...CHANGE_TAGS], [...CHANGE_TAGS].sort());
  const index = buildIndex(session([root, native, initial, canonical], [importComparison, canonicalComparison]));
  const seen = new Set();
  for (const [id, side, nodeId] of [['c/import', 'left', 'root#63'], ['c/canonical', 'left', 'n414']]) {
    for (const c of edgeDiff(index, index.comparisonById.get(id), side, nodeId).counterparts) for (const r of c.rows) seen.add(r.change);
  }
  for (const tag of seen) assert.ok(CHANGE_TAGS.includes(tag), tag);
});

test('a producer that stopped being a constant, and an added input, are tagged', () => {
  const left = { id: 'l', nodes: [node('const:a', 'constant'), node('x', 'Add', edge('const:a', 't1'))] };
  const right = { id: 'r', nodes: [node('p', 'Mul'), node('q', 'Mul'), node('x', 'Add', edge('p', 't1'), edge('q', 't2'))] };
  const comparison = { id: 'c', label: 'l -> r', left: pane('l'), right: pane('r'), sync: { entries: [], matchNodeIdFallback: true } };
  const index = buildIndex(session([left, right], [comparison]));
  const diff = edgeDiff(index, index.comparisonById.get('c'), 'left', 'x');
  assert.deepEqual(diff.counterparts[0].rows.map((r) => r.change), ['no_longer_constant', 'input_added']);
});

test('the pipeline order lists stage views by stage, not by declaration order', () => {
  const view = (id, stage) => ({ id, kind: `stage:${stage}` });
  const declared = [view('v/canonical', 'canonical'), view('v/initial', 'initial_native'), view('v/kernel', 'kernel'),
    view('v/source', 'source'), view('v/native4d', 'native4d'), view('v/unknown', 'zzz')];
  assert.deepEqual(pipelineViews(declared).map((v) => v.id),
    ['v/source', 'v/initial', 'v/canonical', 'v/native4d', 'v/kernel', 'v/unknown']);
});

test('transition choices read before -> after and say where there is no comparison', () => {
  const states = [{ id: 's0', label: 'initial' }, { id: 's1', label: 'canonical' }, { id: 's2', label: 'native4d' }];
  const flow = { graph: 'g/flow', states, transitions: [
    { id: 't0', before: 's0', after: 's1', comparison: 'c/canonical' },
    { id: 't1', before: 's1', after: 's2' },
    { id: 't2', before: 's1', after: 's2', comparison: 'c/gone' },
  ] };
  const index = buildIndex({ ...session([], [canonicalComparison]), views: [{ id: 'v/flow', kind: 'flow', graph: 'g/flow' }], flow });
  assert.deepEqual(transitionChoices(index), [
    { id: 't0', label: 'initial \u2192 canonical', comparison: 'c/canonical' },
    { id: 't1', label: 'canonical \u2192 native4d', comparison: null },
    { id: 't2', label: 'canonical \u2192 native4d', comparison: null },
  ]);
});

test('comparisons of a graph name the graph opposite, and the pane a graph is on', () => {
  const index = buildIndex(session([initial, canonical], [canonicalComparison]));
  assert.deepEqual(comparisonsOf(index, 'g/native/001'), [{ id: 'c/canonical', label: 'initial -> canonical', other: 'g/native/000' }]);
  assert.deepEqual(comparisonsOf(index, 'nowhere'), []);
  assert.equal(sideOfGraph(canonicalComparison, 'g/native/001'), 'right');
  assert.equal(sideOfGraph(canonicalComparison, 'nowhere'), null);
});
