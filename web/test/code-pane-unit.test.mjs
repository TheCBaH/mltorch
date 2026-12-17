import assert from 'node:assert/strict';
import test from 'node:test';
import { FAMILY_TITLES, comparePartner, familyTitle, nextFamily, partialDiffNotes, variantGroup } from '../app/code_pane.js';

/* A vocabulary shaped like the bridge's; the real one is pinned in bridge-unit. */
const VOCAB = ['asm', 'c', 'js', 'loop', 'machine_ir', 'ssa'].map((name) => ({ name, dialects: ['native'], variants: [name] }));
const canonical = (s) => s;

test('the partner table: each family\'s default pairing', () => {
  const partner = (s) => comparePartner(s, VOCAB, canonical);
  assert.equal(partner('js'), 'js:ssa');
  assert.equal(partner('js:ssa'), 'js');
  assert.equal(partner('js:loop/raw'), 'js:ssa');
  assert.equal(partner('c'), 'c:ssa');
  assert.equal(partner('loop'), 'loop:raw');
  assert.equal(partner('loop:raw'), 'loop');
  assert.equal(partner('loop:fold'), 'loop:raw');
  assert.equal(partner('machine_ir'), 'machine_ir:allocated');
  assert.equal(partner('machine_ir:aarch64/scanned'), 'machine_ir:aarch64/allocated');
  assert.equal(partner('machine_ir:aarch64/allocated'), 'machine_ir:aarch64/generic');
  assert.equal(partner('machine_ir:allocated'), 'machine_ir:generic');
  assert.equal(partner('machine_ir:aarch64'), 'machine_ir:aarch64/allocated');
  assert.equal(partner('ssa'), 'ssa:exact');
  assert.equal(partner('ssa:direct'), 'ssa:direct/exact');
  assert.equal(partner('ssa:direct/exact'), 'ssa:direct');
  assert.equal(partner('ssa:exact'), 'ssa');
  assert.equal(partner('asm'), 'asm:aarch64');
  assert.equal(partner('asm:aarch64'), 'asm');
  assert.equal(partner('asm:riscv32'), 'asm:riscv32_grouped');
});

test('a family with no rule, and a candidate the bridge refuses, fall back to the next family', () => {
  assert.equal(comparePartner('coral', VOCAB, canonical), nextFamily('coral', VOCAB));
  assert.equal(nextFamily('ssa', VOCAB), 'asm', 'wraps');
  const refusing = (s) => (s === 'loop:raw' ? null : s);
  assert.equal(comparePartner('loop', VOCAB, refusing), 'machine_ir');
  // A candidate equal to the spelling after canonicalisation is no partner.
  assert.equal(comparePartner('loop', VOCAB, () => 'loop'), 'machine_ir');
});

test('the title table is alphabetical, and an unknown family shows its raw name', () => {
  const keys = Object.keys(FAMILY_TITLES);
  assert.deepEqual(keys, [...keys].sort());
  assert.equal(familyTitle('js'), 'JavaScript');
  assert.equal(familyTitle('newfangled'), 'newfangled');
});

test('variants group by target or route, and the rest stay flat', () => {
  assert.deepEqual(variantGroup('machine_ir'), { group: 'x86_64', label: 'realized' });
  assert.deepEqual(variantGroup('machine_ir:allocated'), { group: 'x86_64', label: 'allocated' });
  assert.deepEqual(variantGroup('machine_ir:riscv32_grouped/selected'), { group: 'riscv32_grouped', label: 'selected' });
  assert.deepEqual(variantGroup('machine_ir:aarch64'), { group: 'aarch64', label: 'realized' });
  assert.deepEqual(variantGroup('js:loop/raw'), { group: 'Loop IR route', label: 'raw' });
  assert.deepEqual(variantGroup('js'), { group: 'Loop IR route', label: 'default' });
  assert.deepEqual(variantGroup('js:ssa/direct/exact'), { group: 'SSA route', label: 'direct/exact' });
  assert.equal(variantGroup('asm:aarch64'), null);
  assert.equal(variantGroup('loop:raw'), null);
});

test('a diff over cut text says which side is cut and at how many bytes', () => {
  const side = (spelling, text, truncated) => ({ spelling, artifact: { body: { kind: 'text', text, truncated } } });
  assert.deepEqual(partialDiffNotes({ left: side('js', 'abc', false), right: side('loop', 'abcd', false) }), []);
  assert.deepEqual(partialDiffNotes({ left: side('js', 'abc', false), right: side('loop', 'é12', true) }),
    ['Partial diff: right (loop) is cut at 4 bytes.']);
  assert.equal(partialDiffNotes({ left: side('js', 'a', true), right: side('loop', 'b', true) }).length, 2);
  // A loading side has no artifact and no claim.
  assert.deepEqual(partialDiffNotes({ left: { spelling: 'js' }, right: side('loop', 'x', true) }).length, 1);
});
