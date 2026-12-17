/* The lowering pane: what a backend family makes of one canonical node.
 *
 * DOM only, like `panels.js`: it renders the model it is given and reports
 * choices to its caller; it starts no request and owns no state. Every string
 * from an artifact is written with `textContent`.
 *
 * The family and variant names are NOT written here. The tabs and the variant
 * bar are built from `vocabulary` (the bridge's, which reads `Lowering_key`),
 * so a family added in OCaml appears here with no edit. What this file does own
 * is the wording: a refusal or note arrives as `{ kind, data }`, a tag with
 * arguments, and becomes text here and only here.
 */

const el = (tag, text, className) => {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (className) node.className = className;
  return node;
};

export const familyOf = (spelling) => spelling.split(':', 1)[0];

/* `data` is the producer's own rendering of the payload for every kind that
 * carries more than an id; the sentence around it is the page's. */
const REFUSALS = {
  asm_aarch64: ([why]) => `The AArch64 artifact has no assembly module: ${why}`,
  asm_riscv32: ([why]) => `The RV32 artifact has no assembly module: ${why}`,
  asm_x86_64: ([why]) => `The x86-64 artifact has no assembly module: ${why}`,
  coral_kernel: ([why]) => `The Coral NPU has no generated kernel for this contraction: ${why}`,
  coral_transfer: ([why]) => `The Coral transfer plan does not fit: ${why}`,
  granted: ([node]) => `Node ${node} is granted: no Loop body realizes it, so no family has code to show.`,
  loop_c: ([why]) => `The C emitter refused this kernel: ${why}`,
  loop_lowering: ([why]) => `Re-lowering the kernel under this pass selection failed: ${why}`,
  loop_wasm: ([why]) => `The WebAssembly emitter refused this kernel: ${why}`,
  mir_lowering: ([why]) => `This node has no Machine IR kernel: ${why}`,
  mir_stage: ([why]) => `This Machine IR stage refused the kernel: ${why}`,
  not_a_contraction: () => 'This node holds no matrix product, so there is no Coral kernel or transfer plan for it.',
  ssa_backends: ([why]) => `The SSA backends refused this kernel: ${why}`,
  ssa_lowering: ([why]) => `This kernel has no SSA program: ${why}`,
  unknown_node: ([node]) => `The model has no node ${node}.`,
  unsupported_dialect: ([dialect, family]) => `The ${family} family has no committed gate for the ${dialect} dialect, so it shows nothing for this node.`,
  unsupported_family: ([family]) => `The ${family} family has no artifact for a node yet.`,
  unsupported_policy: ([why]) => `This numerical policy is not available for the family: ${why}`,
};

const NOTES = {
  code_bytes: ([text]) => text,
  coral_region_assumed: ([text]) => text,
  coral_transfer_budget: ([text]) => text,
  fp32_refusal: ([why]) => `Left in binary64: ${why}`,
  fused_multiply_adds: () => 'The plan holds fused multiply-adds.',
  helper_bindings: ([text]) => text,
  helpers: ([text]) => text,
  local_doubles: ([text]) => text,
  loop_target: ([text]) => text,
  mir_summary: ([text]) => text,
  numerics: ([text]) => text,
  numerics_not_applicable: ([text]) => `Not applied (the family has no numerical policy): ${text}`,
  relocations: ([text]) => text,
  row_blocking: () => 'The plan blocked row loops around a vector loop.',
  ssa_fp32_refusal: ([why]) => `Left in binary64: ${why}`,
  ssa_target: ([text]) => text,
  symbols: ([text]) => text,
  vectorization: ([text]) => text,
  working_precision: ([text]) => text,
};

const tagText = (table, tag) => {
  const data = Array.isArray(tag?.data) ? tag.data.map(String) : [];
  const words = table[tag?.kind];
  // A kind this page has no sentence for is still shown, never dropped.
  return words ? words(data) : [String(tag?.kind), ...data].join(': ');
};
export const refusalText = (tag) => tagText(REFUSALS, tag);
export const noteText = (tag) => tagText(NOTES, tag);
export const isUnknownNode = (artifact) =>
  artifact?.body?.kind === 'refused' && artifact.body.refusal?.kind === 'unknown_node';

function renderBody(column, status) {
  if (status.state === 'loading') { column.append(el('p', 'Lowering…', 'note')); return; }
  if (status.state === 'failed') { column.append(el('p', 'Lowering failed; the reason is reported above.', 'code-refusal')); return; }
  const { body, notes } = status.artifact;
  if (body.kind === 'refused') {
    column.append(el('p', refusalText(body.refusal), 'code-refusal'));
  } else {
    const pre = el('pre', null, 'code-text');
    pre.dataset.scroll = `${status.spelling}|${body.text.length}`;
    pre.append(el('code', body.text));
    column.append(pre);
    if (body.truncated) {
      column.append(el('p',
        `This artifact is longer than the size limit; the text above is cut after ${new TextEncoder().encode(body.text).length} bytes.`,
        'code-truncated'));
    }
  }
  if (notes.length > 0) {
    const list = el('ul', null, 'code-notes');
    for (const note of notes) list.append(el('li', noteText(note)));
    column.append(list);
  }
}

/* Display names. Alphabetical by family name, which is the order of the
 * bridge's vocabulary. A family this table does not name is shown by its raw
 * name, so one added in OCaml still appears without an edit here. */
export const FAMILY_TITLES = {
  asm: 'Assembly',
  c: 'C',
  coral: 'Coral NPU',
  js: 'JavaScript',
  loop: 'Loop IR',
  machine_ir: 'Machine IR',
  ssa: 'SSA',
  wat: 'WebAssembly text',
};
export const familyTitle = (name) => FAMILY_TITLES[name] ?? name;

/* The family after `spelling`'s, wrapping: a comparison is never the same text
 * twice, and no family is named. The fallback of `comparePartner`. */
export const nextFamily = (spelling, vocabulary) => {
  const at = vocabulary.findIndex((f) => f.name === familyOf(spelling));
  return vocabulary[(at + 1) % vocabulary.length].name;
};

/* What a spelling is most usefully compared with. Each rule maps what follows
 * the family and its colon to the partner's suffix (null: no opinion), and the
 * table is alphabetical by family. The suffix grammar is `Lowering_key`'s, and
 * `bridge-unit` pins every rule against the real vocabulary so a spelling cannot
 * drift from it:
 *   asm        another target (x86-64 <-> AArch64, RV32 <-> RV32 grouped)
 *   c, js, wat the other route: the Loop IR route <-> the SSA route (the same
 *              language from two emitters, which is what a reader of generated
 *              code compares; the Loop IR text itself is one tab away)
 *   loop       raw <-> optimized
 *   machine_ir the allocated stage, or the generic one when already allocated
 *   ssa        the planned pipeline <-> the exact one */
const MIR_STAGES = ['allocated', 'generic', 'realized', 'scanned', 'selected'];
const ASM_PARTNER = { aarch64: '', riscv32: 'riscv32_grouped', riscv32_grouped: 'riscv32', x86_64: 'aarch64' };
const byRoute = (rest) => (rest.startsWith('ssa') ? '' : 'ssa');
const PARTNER_RULES = {
  asm: (rest) => ASM_PARTNER[rest === '' ? 'x86_64' : rest] ?? null,
  c: byRoute,
  js: byRoute,
  loop: (rest) => (rest === 'raw' ? '' : 'raw'),
  machine_ir: (rest) => {
    const parts = rest === '' ? [] : rest.split('/');
    const staged = parts.length > 0 && MIR_STAGES.includes(parts[parts.length - 1]);
    const stage = staged ? parts[parts.length - 1] : 'realized';
    const target = staged ? parts.slice(0, -1) : parts;
    return [...target, stage === 'allocated' ? 'generic' : 'allocated'].join('/');
  },
  ssa: (rest) => {
    const parts = rest === '' ? [] : rest.split('/');
    const last = parts[parts.length - 1];
    return last === 'exact' || last === 'representation' ? parts.slice(0, -1).join('/') : [...parts, 'exact'].join('/');
  },
  wat: byRoute,
};
/* `canonical` is the bridge's own check (null for a spelling it refuses); a
 * candidate it refuses, or that is the spelling itself, falls back to the next
 * family. */
export function comparePartner(spelling, vocabulary, canonical) {
  const family = familyOf(spelling);
  const suffix = PARTNER_RULES[family]?.(spelling.slice(family.length + 1)) ?? null;
  const candidate = suffix === null ? null : canonical(suffix === '' ? family : `${family}:${suffix}`);
  return candidate !== null && candidate !== (canonical(spelling) ?? spelling) ? candidate : nextFamily(spelling, vocabulary);
}

/* The variant select's grouping for one spelling, or null when it is flat: a
 * Machine IR variant by target (the default is x86-64, stage realized) and a
 * route family's by route. The exact key is shown beside the select, so a label
 * here only has to be readable. */
export function variantGroup(spelling) {
  const family = familyOf(spelling);
  const rest = spelling.slice(family.length + 1);
  if (family === 'machine_ir') {
    const parts = rest === '' ? [] : rest.split('/');
    const staged = parts.length > 0 && MIR_STAGES.includes(parts[parts.length - 1]);
    const stage = staged ? parts[parts.length - 1] : 'realized';
    const target = (staged ? parts.slice(0, -1) : parts)[0] ?? 'x86_64';
    return { group: target, label: stage };
  }
  if (family === 'c' || family === 'js' || family === 'wat') {
    const ssa = rest.startsWith('ssa');
    const inner = rest.replace(/^(loop|ssa)\/?/, '');
    return { group: ssa ? 'SSA route' : 'Loop IR route', label: inner === '' ? 'default' : inner };
  }
  return null;
}

/* "Partial diff" notes: a diff of text that was cut compares prefixes, which is
 * not what its header says unless it is said. One sentence per cut side. */
export function partialDiffNotes(model) {
  return ['left', 'right']
    .map((side) => [side, model[side]])
    .filter(([, status]) => status?.artifact?.body?.truncated === true && status.artifact.body.kind === 'text')
    .map(([side, status]) =>
      `Partial diff: ${side} (${status.spelling}) is cut at ${new TextEncoder().encode(status.artifact.body.text).length} bytes.`);
}

const button = (text, className, key, onClick) => {
  const node = el('button', text, className);
  node.type = 'button';
  node.dataset.key = key;
  node.addEventListener('click', onClick);
  return node;
};

/* A tablist is one tab stop: the selected tab is tabbable and the others are
 * reached with the arrow keys. Arrows, Home and End only MOVE focus; Enter or
 * Space activates it, so arrowing across fourteen families does not start
 * fourteen lowerings. The pane rebuilds on every selection and restores focus
 * by `data-key`, so focus survives the activation. */
function roveTabs(tabs) {
  const items = [...tabs.children];
  const selected = items.find((t) => t.getAttribute('aria-selected') === 'true') ?? items[0];
  for (const tab of items) tab.tabIndex = tab === selected ? 0 : -1;
  tabs.addEventListener('keydown', (event) => {
    const at = items.indexOf(event.target);
    if (at < 0) return;
    const last = items.length - 1;
    const to = event.key === 'ArrowRight' ? (at === last ? 0 : at + 1)
      : event.key === 'ArrowLeft' ? (at === 0 ? last : at - 1)
      : event.key === 'Home' ? 0 : event.key === 'End' ? last : null;
    if (to === null) return;
    event.preventDefault();
    for (const tab of items) tab.tabIndex = tab === items[to] ? 0 : -1;
    items[to].focus();
  });
}

function renderColumn(model, side, handlers) {
  const status = model[side];
  const column = el('section', null, 'code-column');
  column.dataset.side = side;
  column.id = `code-column-${side}`;
  const current = familyOf(status.spelling);
  const tabs = el('div', null, 'code-tabs');
  tabs.setAttribute('role', 'tablist');
  for (const family of model.vocabulary) {
    const tab = button(familyTitle(family.name), 'code-tab', `tab:${side}:${family.name}`, () => handlers.onSelect(side, family.name));
    tab.dataset.family = family.name;
    tab.setAttribute('role', 'tab');
    tab.setAttribute('aria-selected', String(family.name === current));
    tab.setAttribute('aria-controls', `code-body-${side}`);
    // A family the dialect has no gate for is still a tab: choosing it shows
    // the worker's typed refusal rather than a control with no explanation.
    if (!family.dialects.includes(model.dialect)) tab.dataset.unreached = 'true';
    tabs.append(tab);
  }
  roveTabs(tabs);
  column.append(tabs);

  const family = model.vocabulary.find((f) => f.name === current);
  const choices = family ? [...family.variants] : [];
  // A spelling that is valid but not offered (a numerics policy typed into the
  // URL) must still be what the bar shows, not silently another variant.
  if (!choices.includes(status.spelling)) choices.push(status.spelling);
  const bar = el('select', null, 'code-variant');
  bar.dataset.key = `variant:${side}`;
  bar.setAttribute('aria-label', `${side} variant`);
  const groups = new Map();
  for (const choice of choices) {
    const grouped = variantGroup(choice);
    const option = el('option', grouped ? grouped.label : choice);
    option.value = choice;
    if (!grouped) { bar.append(option); continue; }
    if (!groups.has(grouped.group)) {
      const group = document.createElement('optgroup');
      group.label = grouped.group;
      groups.set(grouped.group, group);
      bar.append(group);
    }
    groups.get(grouped.group).append(option);
  }
  bar.value = status.spelling;
  bar.addEventListener('change', () => handlers.onSelect(side, bar.value));
  column.append(bar);
  const key = el('p', null, 'code-key');
  key.append(el('code', status.spelling), ' ',
    button('Copy key', 'code-copy-key', `copy:${side}`, () => handlers.onCopyKey(status.spelling)));
  column.append(key);
  const body = el('div', null, 'code-body');
  body.id = `code-body-${side}`;
  body.setAttribute('role', 'tabpanel');
  renderBody(body, status);
  column.append(body);
  return column;
}

/* What the header calls the lowered operator: "Linear · n414", the bare id when
 * the graph has no label for it, and the canonical operator a Kernel or Stage
 * Program value computes when the lowering was reached from one. */
export function titleOf({ node, label, dialect, origin }) {
  const named = label ? `${label} · ${node}` : node;
  const suffix = dialect === 'native' ? '' : ` (${dialect})`;
  return origin
    ? `Lowering of canonical operator ${named} (from ${origin.view} ${origin.node})${suffix}`
    : `Lowering of ${named}${suffix}`;
}

/* Fills the context row: whether the pane follows the selection or is pinned,
 * and the one sentence that says so when they differ. Separate from the pane so
 * a selection change redraws this row alone and leaves the code, its scroll
 * position and the focused tab untouched. `context` is `codeContext`'s answer. */
export function renderContext(row, context, handlers) {
  row.replaceChildren();
  const note = context?.note ?? null;
  row.hidden = note === null;
  if (note === null) return;
  const named = `${context.label ? `${context.label} · ` : ''}${context.node}`;
  const kind = note.selected.id.startsWith('const:') ? 'constant' : 'node';
  const sentence = note.kind === 'pinned'
    ? `Pinned to ${named}${context.view ? ` · ${context.view}` : ''}. Selected ${note.selected.label} · ${note.selected.id}.`
    : `Showing ${named}. The selected ${kind} ${note.selected.id} has no lowering.`;
  row.append(el('span', sentence, 'note'));
  const reveal = el('button', note.kind === 'pinned' ? 'Reveal pinned node' : `Reveal ${context.node}`, 'code-reveal');
  reveal.type = 'button';
  reveal.addEventListener('click', () => handlers.onReveal());
  row.append(reveal);
}

/* The focus and scroll a rebuild would otherwise lose. A progress tick or the
 * other side's reply redraws the pane; the user's focused tab and the text they
 * scrolled must be where they left them. Elements are matched by `data-key` (focus)
 * and `data-scroll` (a text box, keyed by what it shows: a different artifact
 * starts at the top). */
function capture(root) {
  const active = document.activeElement;
  return {
    focus: active && root.contains(active) ? active.dataset?.key ?? null : null,
    scrolls: new Map([...root.querySelectorAll('[data-scroll]')].map((n) => [n.dataset.scroll, [n.scrollTop, n.scrollLeft]])),
    root: [root.dataset.shows, root.scrollTop, root.scrollLeft],
  };
}
function restore(root, saved) {
  if (saved.root[0] === root.dataset.shows) { root.scrollTop = saved.root[1]; root.scrollLeft = saved.root[2]; }
  for (const n of root.querySelectorAll('[data-scroll]')) {
    const at = saved.scrolls.get(n.dataset.scroll);
    if (at) { n.scrollTop = at[0]; n.scrollLeft = at[1]; }
  }
  if (saved.focus === null) return;
  const target = [...root.querySelectorAll('[data-key]')].find((n) => n.dataset.key === saved.focus);
  if (target) target.focus({ preventScroll: true });
}

/* model: { vocabulary, dialect, node, label, context, origin, compareView, left, right|null, diff|null } where a side is
 * { spelling, state: 'loading'|'ready'|'failed', artifact? }. */
export function renderCodePane(root, model, handlers) {
  if (!model) { root.replaceChildren(); root.hidden = true; root.classList.remove('code-pane--compare'); return; }
  const saved = capture(root);
  root.replaceChildren();
  root.hidden = false;
  root.classList.toggle('code-pane--compare', model.right !== null);
  root.dataset.shows = `${model.dialect}|${model.node}|${model.right === null ? 1 : 2}`;
  const comparing = model.right !== null;
  if (comparing) root.dataset.view = model.compareView ?? 'left'; else delete root.dataset.view;
  const head = el('div', null, 'code-head');
  head.append(el('h3', titleOf(model)));
  const pinned = model.context?.pinned === true;
  const pin = button(pinned ? 'Follow selection' : 'Pin', 'code-pin', 'pin', () => handlers.onPin(!pinned));
  pin.setAttribute('aria-pressed', String(pinned));
  pin.title = pinned ? 'Show the lowering of whatever is selected' : 'Keep this node\'s lowering while other nodes are selected';
  // While comparing, the one way out names where it leads: the graph is only
  // covered, never changed, so leaving restores the docked pane and nothing else.
  const compare = button(comparing ? 'Back to graph' : 'Compare', 'code-compare', 'compare', () => handlers.onCompare(!comparing));
  head.append(pin, compare);
  if (!comparing) {
    const choose = el('select', null, 'code-compare-with');
    choose.dataset.key = 'compare-with';
    choose.setAttribute('aria-label', 'Compare with');
    const none = el('option', 'Compare with…');
    none.value = '';
    choose.append(none);
    for (const family of model.vocabulary) {
      const group = document.createElement('optgroup');
      group.label = familyTitle(family.name);
      for (const variant of family.variants) {
        const option = el('option', variant);
        option.value = variant;
        group.append(option);
      }
      choose.append(group);
    }
    choose.addEventListener('change', () => { if (choose.value !== '') handlers.onCompareWith(choose.value); });
    head.append(choose);
  }
  head.append(button('Close', 'code-close', 'close', () => handlers.onClose()));
  root.append(head);
  if (comparing) {
    const named = `${model.label ? `${model.label} · ` : ''}${model.node}`;
    const titled = (spelling) => `${familyTitle(familyOf(spelling))}${spelling.includes(':') ? ` (${spelling})` : ''}`;
    root.append(el('p', `${named} · ${titled(model.left.spelling)} ↔ ${titled(model.right.spelling)}`, 'code-breadcrumb'));
    // Below the width the columns need, one of the three at a time.
    const views = el('div', null, 'code-compare-tabs');
    views.setAttribute('role', 'tablist');
    for (const [id, text] of [['left', 'Left'], ['right', 'Right'], ['diff', 'Diff']]) {
      const tab = button(text, 'code-compare-tab', `view:${id}`, () => handlers.onCompareView(id));
      tab.dataset.view = id;
      tab.setAttribute('role', 'tab');
      tab.setAttribute('aria-selected', String(model.compareView === id));
      tab.setAttribute('aria-controls', id === 'diff' ? 'code-diff' : `code-column-${id}`);
      views.append(tab);
    }
    roveTabs(views);
    root.append(views);
  }
  const context = el('div', null, 'code-context');
  renderContext(context, model.context, handlers);
  root.append(context);

  const columns = el('div', null, 'code-columns');
  columns.append(renderColumn(model, 'left', handlers));
  if (model.right) columns.append(renderColumn(model, 'right', handlers));
  root.append(columns);

  if (model.right) {
    const diff = el('section', null, 'code-diff');
    diff.id = 'code-diff';
    diff.append(el('h4', `Diff: ${model.left.spelling} → ${model.right.spelling}`));
    for (const note of partialDiffNotes(model)) diff.append(el('p', note, 'code-truncated code-partial'));
    if (model.diff === null) {
      diff.append(el('p', 'A comparison needs the text of both artifacts.', 'note'));
    } else if (model.diff === '') {
      diff.append(el('p', 'The two artifacts are identical.', 'note'));
    } else {
      const pre = el('pre', null, 'code-diff-text');
      pre.dataset.scroll = `diff|${model.left.spelling}|${model.right.spelling}|${model.diff.length}`;
      for (const line of model.diff.split('\n')) {
        const row = el('span', line + '\n', line.startsWith('+') ? 'diff-add' : line.startsWith('-') ? 'diff-del' : line.startsWith('@') ? 'diff-hunk' : null);
        pre.append(row);
      }
      diff.append(pre);
    }
    root.append(diff);
  }
  restore(root, saved);
}
