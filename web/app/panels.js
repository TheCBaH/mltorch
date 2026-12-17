/* The chrome around the mount: controls, disclosures, evidence, legend.
 *
 * DOM only. Every value that came from a model, a capability or a diagnostic is
 * written with `textContent`, never `innerHTML` -- these strings are bounded by
 * `Me_limits` but they are not trusted markup.
 *
 * This module owns no lifecycle. It never touches `#visualizer`, never calls
 * the renderer, and never starts a request; it renders what it is given and
 * reports control changes to its caller.
 */

import {
  BACKBONE_STAGES, OPTIONAL_STAGES, EFFORTS, RANK_BUCKETS,
  capabilityWording, groupCapabilities, modelMatchesStages, pipelineViews, stageOptionLabel, stageSupport,
  transitionChoices, verificationByGraph,
} from './presentation.js';

const STAGE_NAMES = {
  source: 'Exported Program',
  initial_native: 'Initial Native',
  canonical: 'Canonical Native',
  native4d: 'Native4D',
  stage_program: 'Stage Program',
  kernel: 'Kernel',
  fusion: 'Kernel fusion',
};

const EFFORT_NAMES = { quick: 'Quick', standard: 'Standard', thorough: 'Thorough' };

function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined && text !== null) node.textContent = String(text);
  if (className) node.className = className;
  return node;
}

const clear = (node) => { while (node.firstChild) node.removeChild(node.firstChild); };

function checkbox(id, labelText, checked, disabled, onChange) {
  const label = el('label', null, 'option');
  const input = document.createElement('input');
  input.type = 'checkbox';
  input.id = id;
  input.checked = checked;
  input.disabled = !!disabled;
  input.addEventListener('change', () => onChange(input.checked));
  label.append(input, el('span', labelText));
  return label;
}

/* --------------------------------------------------------------- controls */

/** Optional stages only. The three backbones are stated, never offered.
 *
 * `support` is the currently selected catalogue model's capability signal
 * (`null` for a local file, or a model the sweep never covered) -- a stage
 * the sweep KNOWS this model cannot reach is disabled and carries its
 * blocker as a tooltip, never hidden: the box still names the output, and
 * requesting it anyway is harmless (the exporter reports it `Unavailable`
 * with the same reason). */
export function renderStageControls(container, backboneNote, controls, support, onChange) {
  clear(container);
  backboneNote.textContent =
    `Always built: ${BACKBONE_STAGES.map((s) => STAGE_NAMES[s]).join(', ')}. `
    + 'Every comparison and every later stage rests on these, so they are not optional.';
  const selected = new Set(controls.optional);
  /* Read back from the boxes rather than from `selected`, which is only a
   * snapshot: a second click before the re-render that follows the first would
   * otherwise compute its change against a stale set and drop one. */
  const current = () => OPTIONAL_STAGES.filter((s) => container.querySelector(`#stage-${s}`)?.checked);
  for (const stage of OPTIONAL_STAGES) {
    const info = stageSupport(support, stage);
    const disabled = info.known && !info.available;
    const box = checkbox(`stage-${stage}`, STAGE_NAMES[stage], selected.has(stage), disabled,
      () => onChange(current()));
    if (disabled) box.title = `Unavailable for this model: ${info.blocker ?? 'not supported'}`;
    container.append(box);
  }
}

/**
 * The catalogue selector's option list, filtered to models the sweep does not
 * already know will fail every currently requested optional stage.
 * `keepId`, when it names a catalogue model, is always kept and reselected --
 * the model behind the retained session, or the one about to be loaded, must
 * never silently drop out of its own selector. */
export function renderCatalogueOptions(select, catalog, optional, keepId) {
  clear(select);
  for (const model of catalog.models) {
    if (model.id !== keepId && !modelMatchesStages(model.support, optional)) continue;
    select.add(new Option(model.displayName, model.id));
  }
  if (keepId && catalog.models.some((m) => m.id === keepId)) select.value = keepId;
}

/** Off, Quick, Standard, Thorough — mapped exactly to `verifySymbolic`. */
export function renderEffortControls(container, controls, onChange) {
  clear(container);
  const add = (value, text) => {
    const label = el('label', null, 'option');
    const input = document.createElement('input');
    input.type = 'radio';
    input.name = 'effort';
    input.value = value ?? '';
    input.checked = controls.effort === value;
    input.addEventListener('change', () => { if (input.checked) onChange(value); });
    label.append(input, el('span', text));
    container.append(label);
  };
  add(null, 'Off');
  for (const effort of EFFORTS) add(effort, EFFORT_NAMES[effort]);
}

/* Folding is inert for every source this build accepts, and the capability the
 * exporter returned is what says so -- the control reflects it rather than
 * asserting anything of its own. */
export function renderFoldControl(input, note, index) {
  const capability = index?.capabilityByKey.get('feature:fold');
  const wording = capability ? capabilityWording(capability) : null;
  input.checked = false;
  input.disabled = true;
  note.textContent = wording && wording.state !== 'available'
    ? `Unavailable: ${wording.detail}. A PT2 archive can supply constant payloads; a bare model.json cannot.`
    : 'A PT2 archive can supply constant payloads; a bare model.json cannot.';
}

/* The NORMALISED options, echoed by the bridge. Shown because request-stage
 * ordering and duplicates are not user choices: what was asked for is what
 * OCaml made of the request, not how a control spelled it. */
export function renderEffectiveOptions(node, options) {
  if (!options) { node.textContent = ''; return; }
  const stages = (options.stages ?? []).map((s) => STAGE_NAMES[s] ?? s).join(', ');
  const verification = options.verifySymbolic
    ? `symbolic verification ${options.verifySymbolic}`
    : 'symbolic verification off';
  node.textContent =
    `Requested: ${stages} · folding ${options.fold ? 'on' : 'off'} · ${verification}`;
}

/* ---------------------------------------------------------- presentation */

/** Exactly the session's stage views, in pipeline order (see `pipelineViews`:
 * the order is the export's own, not alphabetical and not the declaration
 * order). */
export function renderViewSelector(select, index, currentViewId) {
  clear(select);
  const outcomes = verificationByGraph(index);
  for (const view of pipelineViews(index.views)) {
    const option = new Option(stageOptionLabel(view, outcomes), view.id);
    option.selected = view.id === currentViewId;
    select.add(option);
  }
  select.disabled = index.views.length <= 1;
}

/* Exactly the session's declared comparisons, in the order it declared them,
 * with `Comparison.label` verbatim -- `Session.comparisons` is the sole
 * authority for what is selectable, and no capability is consulted.
 *
 * The leading empty option is the only entry not from the session, and it has
 * to exist: without it the control could enter compare mode but never leave,
 * since choosing the view selector is a different control. Its value is the
 * empty string, which is not a legal comparison id, so it cannot collide.
 */
export const NO_COMPARISON = '';

export function renderComparisonSelector(select, index, currentId) {
  clear(select);
  select.add(new Option('Single view', NO_COMPARISON));
  for (const comparison of index.comparisons) {
    const option = new Option(comparison.label, comparison.id);
    option.selected = comparison.id === currentId;
    select.add(option);
  }
  if (!currentId) select.value = NO_COMPARISON;
  select.disabled = index.comparisons.length === 0;
}

/* What the two panes are, named from the session's own stage views.
 *
 * Rendered only for a comparison that is ON SCREEN. A heading written while a
 * replacement was still being prepared would label the graph still showing with
 * the name of one it may never be replaced by.
 */
export function renderPaneLabels(node, index, comparison) {
  clear(node);
  if (!comparison) { node.hidden = true; return; }
  node.hidden = false;
  const heading = (side) => index.viewByGraph.get(side.graph)?.label ?? side.graph;
  node.append(el('span', `Left: ${heading(comparison.left)}`, 'pane-label'));
  node.append(el('span', `Right: ${heading(comparison.right)}`, 'pane-label'));
}

/* The Transformations half of the mode bar: the transition picker (it replaces
 * the stage picker there), and the named way back. `choices` is
 * `transitionChoices(index)`; `comparisonId` the comparison on screen or null;
 * `back` is the destination's name ("Canonical Native") or null when there is no
 * single view to return to. */
export function renderTransformationBar(parts, { choices, comparisonId, transformations, back }, onTransition) {
  parts.viewWrap.hidden = transformations;
  parts.transitionWrap.hidden = !transformations || choices.length === 0;
  const select = parts.transition;
  clear(select);
  const none = new Option('All transformations (export pipeline)', '');
  select.add(none);
  for (const choice of choices) {
    const text = choice.comparison === null ? `${choice.label} (no comparison)` : choice.label;
    const option = new Option(text, choice.id);
    option.selected = comparisonId !== null && choice.comparison === comparisonId;
    select.add(option);
  }
  if (comparisonId === null) select.value = '';
  select.onchange = () => onTransition(choices.find((c) => c.id === select.value) ?? null);
  parts.back.hidden = !transformations;
  parts.back.textContent = back ? `Back to ${back}` : 'Back to graph';
}

/* The one-line name of what the graph shows, kept in a row of its own so the
 * heading is always present and never changes the height of the page. */
export function renderViewLabel(node, index, view) {
  node.textContent = view?.label ?? view?.id ?? '';
}

/* The selection bar is one reserved row: when none of its three occupants has
 * anything to say, a placeholder says so, so the row is never an unexplained
 * gap. Hidden containers are the only input -- no second copy of their logic. */
export function renderSelectionPlaceholder(node, containers) {
  node.hidden = containers.some((c) => !c.hidden);
}

/* What the comparison on screen actually claims, said from the session and
 * nothing else. The count is exact and is never described as complete: the
 * exporter emits the correspondence components it computed, and a node in
 * neither pane's component is simply unclaimed.
 */
export function renderComparisonSummary(node, comparison) {
  clear(node);
  if (!comparison) { node.hidden = true; return; }
  node.hidden = false;
  /* A disclosure, closed by default: the inspector says what changed around the
   * selected node, and this is only the answer to "how does it know which node
   * is which", for a reader who asks. */
  const disclosure = el('details', null, 'pairing');
  disclosure.append(el('summary', 'How nodes are paired'));
  node.append(disclosure);
  const sync = comparison.sync ?? {};
  const count = Array.isArray(sync.entries) ? sync.entries.length : 0;
  const say = (line) => disclosure.append(el('p', line, 'note'));

  if (count > 0) {
    say(`Navigation uses the ${count} exported correspondence components. `
      + 'Nodes outside them are not claimed to correspond.');
  } else {
    // The two regimes an empty list can mean are distinguished on the wire, not
    // guessed here -- see `matchNodeIdFallback` in `Me_session.Sync_navigation`.
    say('No explicit changed-node mapping was exported.');
    say(sync.matchNodeIdFallback === true
      ? 'This comparison declares that nodes sharing an identifier correspond, '
        + 'so navigation pairs them and only the nodes whose identifiers changed are marked.'
      : 'Nothing pairs the two panes, so selecting a node on one side moves nothing on the other.');
  }

  if (sync.showDiffHighlights === true) {
    say('Nodes with no counterpart are outlined: removed nodes on the left, '
      + 'added nodes on the right.');
  }

  const overlays = (list, side) => {
    const n = Array.isArray(list) ? list.length : 0;
    if (n > 0) say(`The ${side} pane carries ${n} supplied edge overlays.`);
  };
  overlays(comparison.overlaysLeft, 'left');
  overlays(comparison.overlaysRight, 'right');
}

/* ------------------------------------------------------------------- flow */

/* The one sentence that says what this graph is and is not. Fixed text: it is a
 * claim about the export, not about any particular model. */
export const FLOW_NOTE =
  'Coarse export flow — representations and declared transformations, '
  + 'not individual pass execution.';

/* Shown only when the index resolved a whole flow destination. Never keyed on
 * `feature:flow`: that capability is `available` on sessions carrying no
 * navigable flow at all. */
export function renderFlowControl(button, note, index, active) {
  const has = !!index.flowView;
  button.hidden = !has;
  button.disabled = !has;
  button.textContent = 'Export pipeline';
  button.setAttribute('aria-pressed', String(!!active));
  note.hidden = !(has && active);
  note.textContent = has && active ? FLOW_NOTE : '';
}

/* State nodes and transition nodes are told apart only by which declared list
 * holds their id -- never by label, shape or position -- so the legend says so
 * rather than describing a colour the visualizer chose. */
export function renderFlowLegend(container, index, active) {
  clear(container);
  if (!active || !index.flow) { container.hidden = true; return; }
  container.hidden = false;
  const list = el('dl', null, 'rows');
  list.append(el('dt', `Representations (${index.stateById.size})`));
  list.append(el('dd', 'each opens the stage view the export declares for it'));
  list.append(el('dt', `Transformations (${index.transitionById.size})`));
  list.append(el('dd', 'each opens its exported comparison, when one exists'));
  const paired = transitionChoices(index).filter((t) => t.comparison !== null).length;
  list.append(el('dt', `Highlighted (${paired})`));
  list.append(el('dd', 'transformations that carry an exported comparison; the others have none'));
  container.append(list);
}

/* Every capability that is not a navigable view, with its own state kept
 * distinct: "not requested" is a choice, "unavailable" is the exporter's typed
 * reason, and Loop IR and Code generation stay visibly unimplemented rather
 * than silently disappearing. */
export function renderUnavailable(container, summary, index) {
  clear(container);
  const groups = groupCapabilities(index.capabilities);
  const count = groups.reduce((n, g) => n + g.rows.length, 0);
  summary.textContent = `Unavailable outputs (${count})`;
  if (count === 0) {
    container.append(el('p', 'Every declared output is available.', 'note'));
    return;
  }
  for (const group of groups) {
    container.append(el('h3', `${group.title} (${group.rows.length})`, 'capability-group'));
    const list = el('dl', null, 'rows');
    for (const row of group.rows) {
      list.append(el('dt', `${row.name} \u2014 ${row.title}`, `state-${row.state}`));
      list.append(el('dd', row.detail));
    }
    container.append(list);
  }
}

export function renderDiagnostics(container, summary, index) {
  clear(container);
  summary.textContent = `Diagnostics (${index.diagnostics.length})`;
  if (index.diagnostics.length === 0) {
    container.append(el('p', 'No diagnostics were reported.', 'note'));
    return;
  }
  const list = el('dl', null, 'rows');
  for (const d of index.diagnostics) {
    const where = d.graph ? ` · ${d.graph}` : '';
    list.append(el('dt', `${d.code}${where}`));
    list.append(el('dd', d.truncated ? `${d.message} (truncated)` : d.message));
  }
  container.append(list);
}

/* -------------------------------------------------------------- evidence */

/* Counts are `int64_as_string` on the wire and are rendered VERBATIM: parsing
 * one through `Number` would lose exactness past 2^53, and nothing here needs
 * their numeric value. */
function countList(bindings) {
  const list = el('dl', null, 'rows');
  for (const binding of bindings) {
    list.append(el('dt', binding.label));
    list.append(el('dd', binding.count));
  }
  return list;
}

/* Two keys, said as two things. `feature:verification` is a composed report
 * counted in verifier clusters; `feature:pass_audits` counts audit REPORTS.
 * Either may be bounded without invalidating the other evidence. */
export function renderValidation(container, summary, index) {
  clear(container);
  const verification = index.capabilityByKey.get('feature:verification');
  const wording = verification ? capabilityWording(verification) : null;

  if (!index.verification) {
    summary.textContent = 'Validation evidence — none';
    const why = wording && wording.state !== 'available'
      ? `${wording.title}: ${wording.detail}`
      : 'Symbolic verification was not requested for this export.';
    container.append(el('p', why, 'note'));
    container.append(el('p',
      'No verification provider is installed on the graph. Nothing here claims that this transformation was checked.',
      'note'));
    return;
  }

  summary.textContent = 'Validation evidence';
  container.append(el('h3', 'Symbolic transformation verification'));
  const globalBudgetExhausted = index.verification.some((binding) =>
    binding.label.includes('global verification budget exhausted'));
  container.append(el('p',
    globalBudgetExhausted
      ? 'A composed report bounded by the global verification-work budget. The '
        + 'unproved budget entry marks verifier clusters left unchecked; every '
        + 'other label carries its own strength and coverage.'
      : 'A composed, whole-pipeline report, counted in verifier clusters. Each '
        + 'label carries its strength and coverage; neither is shortened.',
    'note'));
  container.append(countList(index.verification));
  const byStage = verificationByGraph(index);
  if (byStage.size > 0) {
    container.append(el('h3', 'By stage'));
    const rows = el('dl', null, 'rows');
    for (const view of pipelineViews(index.views)) {
      const found = byStage.get(view.graph);
      if (!found) continue;
      rows.append(el('dt', view.label));
      rows.append(el('dd', found.labels.map((l) => `${l.label} \u00d7 ${l.count}`).join(', ')));
    }
    container.append(rows);
  }

  container.append(el('h3', 'Per-pass audits'));
  if (!index.passAudits) {
    container.append(el('p', 'No per-pass audit reports were retained.', 'note'));
    return;
  }
  const audits = index.passAudits;
  container.append(el('p',
    `Retained ${audits.retainedReports} audit reports; omitted ${audits.omittedReports}. `
    + 'These count reports, not clusters — omitted reports were either retained only as a summary or skipped when the verification-work budget was exhausted; neither invalidates the composed summary above.',
    'note'));
  if ((audits.omittedCounts ?? []).length > 0) {
    container.append(el('p', 'Clusters in the omitted reports:', 'note'));
    container.append(countList(audits.omittedCounts));
  }
}

/* The named rank buckets, repeated beside the mount so a colour on a node has a
 * meaning on screen rather than in a commit message. Shown only when a
 * verification provider was actually installed. */
export function renderLegend(container, index) {
  clear(container);
  if (!index.verification) { container.hidden = true; return; }
  container.hidden = false;
  container.append(el('h3', 'Verification outcome'));
  const list = el('dl', null, 'legend-rows');
  for (const bucket of RANK_BUCKETS) {
    const term = el('dt', bucket.title);
    term.style.backgroundColor = bucket.bg;
    list.append(term, el('dd', bucket.meaning));
  }
  container.append(list);
  container.append(el('p',
    'A node shows the weakest outcome over its outputs, with the exporter’s own label.', 'note'));
}

/* "Colour by" in the canvas toolbar. Built once and then updated in place, so a
 * progress tick changes a status span and never rebuilds the select (and the
 * focus on it). `model` is { visible, metrics, metric, state, text, range } where
 * `range` is { min, max, missing } once an answer is installed on the view on
 * screen, else null; the sentence about a view that is not the dialect's is the
 * caller's `text`. */
export function renderColourBy(root, model, onMetric) {
  root.hidden = !model.visible;
  let select = root.querySelector('select');
  if (!select) {
    const label = document.createElement('label');
    label.append('Colour by ');
    select = document.createElement('select');
    select.className = 'colour-metric';
    const none = document.createElement('option');
    none.value = '';
    none.textContent = 'none';
    select.append(none);
    for (const metric of model.metrics) {
      const option = document.createElement('option');
      option.value = metric;
      option.textContent = metric;
      select.append(option);
    }
    select.addEventListener('change', () => onMetric(select.value === '' ? null : select.value));
    label.append(select);
    const status = document.createElement('span');
    status.className = 'colour-status';
    status.setAttribute('role', 'status');
    const range = document.createElement('span');
    range.className = 'colour-range note';
    root.append(label, status, range);
  }
  select.value = model.metric ?? '';
  const status = root.querySelector('.colour-status');
  status.textContent = model.text;
  status.className = `colour-status colour-${model.state}`;
  root.querySelector('.colour-range').textContent = model.range
    ? `${model.range.min}–${model.range.max}${model.range.missing > 0 ? ` · ${model.range.missing} without a value` : ''}` : '';
}
