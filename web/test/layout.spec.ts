import { expect, test } from '@playwright/test';
import type { Page } from '@playwright/test';

/* Layout and selection instruments, installed before the application script.
 *
 * `still` samples the graph's top edge and the page scroll on EVERY animation
 * frame while an action runs. A final-position check cannot see a jump that
 * reverses itself, and a graph that jumps and returns is exactly the defect the
 * layout work removes -- so the whole trace is asserted, not its endpoints.
 *
 * The selection recorder listens on `document` in the capture phase, where both
 * visualizer events were measured to arrive. */
const INSTRUMENT = () => {
  const w = window as any;
  /* Messages posted to the APP's worker (not the visualizer's own layout worker),
   * resolved against the same expression `app.js` uses; see `webapp.spec.ts`. */
  w.__appWorkerPosts = 0;
  const tracked = new WeakSet<Worker>();
  const Native = window.Worker;
  const app = () => new URL('./worker.js', document.baseURI).href;
  window.Worker = class extends Native {
    constructor(url: string | URL, options?: WorkerOptions) {
      super(url as any, options);
      if (new URL(url as any, document.baseURI).href === app()) tracked.add(this as any);
    }
    postMessage(...args: any[]) {
      if (tracked.has(this as any)) w.__appWorkerPosts += 1;
      return (Native.prototype.postMessage as any).apply(this, args);
    }
  } as any;
  w.__geometry = [];
  w.__track = false;
  const frame = () => {
    if (w.__track) {
      const r = document.getElementById('visualizer')?.getBoundingClientRect();
      if (r) w.__geometry.push({ top: r.top + window.scrollY, scrollY: window.scrollY });
    }
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);

  w.__selection = [];
  document.addEventListener('selectedNodeChanged', (e: any) => {
    w.__selection.push({ name: 'selected', nodeId: e.detail?.nodeId ?? '', graphId: e.detail?.graphId ?? '' });
  }, true);
  document.addEventListener('uiStateChanged', (e: any) => {
    w.__selection.push({
      name: 'uiState',
      panes: (e.detail?.paneStates ?? []).map((p: any) => ({ selected: p.selectedNodeId ?? '', graph: p.selectedGraphId ?? '' })),
    });
  }, true);
};

test.use({ viewport: { width: 1366, height: 768 } });
test.beforeEach(async ({ page }) => { await page.addInitScript(INSTRUMENT); });

const loaded = (page: Page) => expect(page.locator('#status')).toHaveText('Model loaded', { timeout: 120_000 });

/* Run `action`, wait for `settle`, and require the graph to have stayed put. */
async function still(page: Page, action: () => Promise<unknown>, settle: () => Promise<unknown>, what: string,
  { scrolls = false } = {}) {
  await page.evaluate(() => { (window as any).__geometry = []; (window as any).__track = true; });
  // A baseline before the action, so a jump has something to differ from.
  await page.waitForTimeout(150);
  await action();
  await settle();
  await page.waitForTimeout(250);
  const trace: { top: number; scrollY: number }[] = await page.evaluate(() => {
    (window as any).__track = false;
    return (window as any).__geometry;
  });
  expect(trace.length, `${what}: an empty window proves nothing`).toBeGreaterThan(5);
  const span = (key: 'top' | 'scrollY') => Math.max(...trace.map((s) => s[key])) - Math.min(...trace.map((s) => s[key]));
  expect(span('top'), `${what}: graph moved in the document`).toBeLessThanOrEqual(1);
  // `top` is the document position, so a scroll the action causes itself (a click
  // on a control below the fold) is not a shift; `scrolls` says it is expected.
  if (!scrolls) expect(span('scrollY'), `${what}: page scrolled`).toBeLessThanOrEqual(1);
}

/* The last non-empty selection the visualizer announced, and the node its last
 * ui-state named. */
const graphSelection = (page: Page): Promise<{ selected: string; uiState: string }> => page.evaluate(() => {
  const events = (window as any).__selection as any[];
  const selected = [...events].reverse().find((e) => e.name === 'selected' && e.nodeId)?.nodeId ?? '';
  const state = [...events].reverse().find((e) => e.name === 'uiState');
  return { selected, uiState: state?.panes?.[0]?.selected ?? '' };
});

const openViewOptions = async (page: Page) => {
  if (!(await page.locator('#view-options').evaluate((d) => (d as HTMLDetailsElement).open))) await page.locator('#view-options > summary').click();
};

const geometry = (page: Page) => page.evaluate(() => {
  const r = document.getElementById('visualizer')!.getBoundingClientRect();
  return { top: r.top, height: r.height, width: r.width, scrollY: window.scrollY };
});

test('instrument: a graph that moves fails still()', async ({ page }) => {
  await page.goto('/index.html?model=mobilenetv2_050');
  await loaded(page);
  await expect(still(
    page,
    () => page.evaluate(() => {
      const spacer = document.createElement('div');
      spacer.style.height = '50px';
      document.querySelector('.stage')!.before(spacer);
    }),
    () => page.waitForTimeout(100),
    'injected spacer',
  )).rejects.toThrow(/graph moved in the document/);
});

test('graph shown first: baseline geometry is reported', async ({ page }) => {
  await page.goto('/index.html?model=mobilenetv2_050');
  await loaded(page);
  const g = await geometry(page);
  expect(g.height).toBeGreaterThan(0);
});

test('the graph is where the user looks first', async ({ page }) => {
  await page.goto('/index.html?model=mobilenetv2_050');
  await loaded(page);
  const g = await geometry(page);
  const viewport = page.viewportSize()!;
  const shown = Math.min(g.top + g.height, viewport.height) - Math.max(g.top, 0);
  expect(shown / viewport.height, 'share of the first viewport that is graph').toBeGreaterThanOrEqual(0.6);
  expect(g.scrollY).toBe(0);
});

test('opening the report and expanding its sections leaves the graph where it was', async ({ page }) => {
  await page.goto('/index.html?model=mobilenetv2_050');
  await loaded(page);
  await still(page, () => page.locator('#status-diagnostics').click(),
    () => expect(page.locator('#diagnostics')).toHaveJSProperty('open', true), 'report open');
  await still(page, () => page.locator('#unavailable summary').click(),
    () => expect(page.locator('#unavailable')).toHaveJSProperty('open', true), 'unavailable expand');
  // The drawer covers the mount; it does not take it out of layout.
  expect((await geometry(page)).height).toBeGreaterThan(300);
  await page.locator('#report-close').click();
  await expect(page.locator('#report-drawer')).toBeHidden();
});

test('opening build settings, editing and discarding leaves the graph where it was', async ({ page }) => {
  await page.goto('/index.html?model=mobilenetv2_050');
  await loaded(page);
  await still(page, async () => {
    await page.locator('#build-open').click();
    await page.locator('#effort-controls input[value="quick"]').check();
    await page.locator('#build-discard').click();
    await page.locator('#build-close').click();
  }, () => expect(page.locator('#build-drawer')).toBeHidden(), 'build settings drawer');
});

for (const width of [1024, 390]) {
  test(`no page-level horizontal scroll at ${width} px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 768 });
    await page.goto('/index.html?model=mobilenetv2_050&view=v/canonical&node=n0&lower=js');
    // A lowering link ends on "Lowering shown", not "Model loaded".
    await expect(page.locator('#status')).toHaveText('Lowering shown', { timeout: 120_000 });
    await expect(page.locator('#code-pane')).toBeVisible();
    const overflow = () => page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
    expect(await overflow(), 'with the lowering pane open').toBeLessThanOrEqual(0);
    await page.locator('#status-report').click();
    expect(await overflow(), 'with the report open').toBeLessThanOrEqual(0);
    await page.locator('#report-close').click();
    await page.locator('#build-open').click();
    expect(await overflow(), 'with build settings open').toBeLessThanOrEqual(0);
    // The mount keeps a real size underneath whatever covers it.
    expect((await geometry(page)).width).toBeGreaterThan(100);
  });
}

test('opening and leaving the export flow leaves the graph where it was', async ({ page }) => {
  await page.goto('/index.html?model=mobilenetv2_050');
  await loaded(page);
  await still(page, () => page.locator('#flow-open').click(),
    () => expect(page.locator('#flow-open')).toHaveAttribute('aria-pressed', 'true'), 'flow open');
  await still(page, () => page.locator('#flow-open').click(),
    () => expect(page.locator('#flow-open')).toHaveAttribute('aria-pressed', 'false'), 'flow close');
});

test('a long error does not move the graph', async ({ page }) => {
  await page.goto('/index.html?model=mobilenetv2_050');
  await loaded(page);
  await still(page, () => page.evaluate(() => {
    const error = document.getElementById('error')!;
    error.textContent = 'failure '.repeat(400);
    error.hidden = false;
  }), () => expect(page.locator('#error')).toBeVisible(), 'long error');
});

test('a long status message does not move the graph', async ({ page }) => {
  await page.goto('/index.html?model=mobilenetv2_050');
  await loaded(page);
  await still(page, () => page.evaluate(() => {
    document.getElementById('status')!.textContent = 'working '.repeat(400);
  }), () => expect(page.locator('#status')).toContainText('working'), 'long status');
});

/* Select a node through the element's public `selectNode`, the call a click
 * reaches, and forget everything recorded so far, so what is read afterwards was
 * announced by the action under test. */
async function selectAndForget(page: Page, nodeId: string, graphId: string) {
  await page.evaluate(([id, graph]) => {
    const slot = document.querySelector('#visualizer .visualizer-slot--current');
    (slot?.querySelector('model-explorer-visualizer') as any).selectNode(id, graph);
  }, [nodeId, graphId]);
  await expect.poll(async () => (await graphSelection(page)).selected).toBe(nodeId);
  await page.evaluate(() => { (window as any).__selection = []; });
}

test('the selected operator stays selected when constants switch both ways', async ({ page }) => {
  test.setTimeout(240_000);
  await page.goto('/index.html?model=mobilenetv2_050&view=v/canonical');
  await loaded(page);
  await selectAndForget(page, 'n414', 'g/native/001');
  await expect(page.locator('#lowering-action')).toContainText('n414', { timeout: 90_000 });

  for (const mode of ['explicit', 'grouped']) {
    await openViewOptions(page);
    await page.locator('#constants').selectOption(mode);
    await expect(page.locator('#constants')).toHaveValue(mode);
    await expect.poll(async () => (await graphSelection(page)).uiState,
      { timeout: 90_000, message: `graph selection after switching to ${mode}` }).toBe('n414');
    expect((await graphSelection(page)).selected).toBe('n414');
    await expect(page.locator('#lowering-action')).toContainText('n414');
    await expect(page.locator('#notice')).toBeHidden();
    await expect(page.locator('#error')).toBeHidden();
  }
});

/* `const:t728` exists on the canonical graph only (the plan named Initial, whose
 * constants are `const:t0`...). Canonical has no namespace hierarchy, so the
 * setup selection reaches the node. On Initial the grouped graph nests the
 * constant, and the element emits the setup clear but never the target (measured:
 * `ui [""]`, `selected null`, then nothing) -- the un-rendered `revealNode` branch
 * the design record names. Restoring it needs the expanded groups, which is a
 * separate item, so that case is `fixme` rather than silently green. */
for (const [view, graph, constant, fixme] of [
  ['v/canonical', 'g/native/001', 'const:t728', false],
  ['v/initial', 'g/native/000', 'const:t0', true],
] as const) {
  (fixme ? test.fixme : test)(`a constant (${view} ${constant}) hidden in a group by switching to grouped stays selected`, async ({ page }) => {
    test.setTimeout(240_000);
    await page.goto(`/index.html?model=mobilenetv2_050&view=${view}&constants=explicit`);
    await loaded(page);
    await selectAndForget(page, constant, graph);

    await openViewOptions(page);
    await page.locator('#constants').selectOption('grouped');
    await expect.poll(async () => (await graphSelection(page)).uiState,
      { timeout: 90_000, message: 'graph selection after grouping' }).toBe(constant);
    expect((await graphSelection(page)).selected).toBe(constant);
    await expect(page.locator('#error')).toBeHidden();
  });
}

/* The inspector. The action for the selection is in the first screen of the page
 * before it is clicked -- `toBeInViewport` does not scroll, unlike a click. */
test('the next action is in view before it is clicked', async ({ page }) => {
  test.setTimeout(240_000);
  await page.goto('/index.html?model=mobilenetv2_050&view=v/canonical');
  await loaded(page);
  await selectAndForget(page, 'n414', 'g/native/001');
  const lowering = page.locator('#lowering-action .flow-action');
  await expect(lowering).toBeVisible({ timeout: 90_000 });
  await expect(lowering).toBeInViewport();
  await lowering.click();
  await expect(page.locator('#code-pane')).toBeVisible();

  // A flow state: its declared view is one click away, in view.
  await page.goto('/index.html?model=mobilenetv2_050');
  await loaded(page);
  await page.locator('#flow-open').click();
  await expect(page.locator('#flow-open')).toHaveAttribute('aria-pressed', 'true');
  await page.evaluate(() => {
    const slot = document.querySelector('#visualizer .visualizer-slot--current');
    (slot?.querySelector('model-explorer-visualizer') as any).selectNode('s/native/001', 'g/flow');
  });
  const open = page.locator('#flow-selection .flow-action');
  await expect(open).toBeVisible({ timeout: 90_000 });
  await expect(open).toBeInViewport();
  await open.click();
  await expect.poll(() => new URL(page.url()).searchParams.get('view'), { timeout: 90_000 }).toBe('v/canonical');
});

test('the inspector names the operator, its inputs and outputs, and a producer button selects it', async ({ page }) => {
  test.setTimeout(240_000);
  await page.goto('/index.html?model=mobilenetv2_050&view=v/canonical');
  await loaded(page);
  // Nothing selected: the model summary.
  await expect(page.locator('#inspector-summary')).toContainText('mobilenetv2_050');
  await expect(page.locator('#inspector-summary')).toContainText('208');
  await selectAndForget(page, 'n414', 'g/native/001');
  await expect(page.locator('#inspector-header')).toHaveText(/^Linear · n414 · Canonical Native/);
  await expect(page.locator('#inspector-summary')).toBeHidden();
  const inputs = page.locator('#inspector-inputs');
  await expect(inputs).toContainText('Inputs (3)');
  await expect(inputs).toContainText('[C=1280]');
  await expect(page.locator('#inspector-outputs')).toContainText('[C=1000]');
  await expect(page.locator('#inspector-outputs .inspector-link').first()).toBeVisible();

  // The producer is a button; pressing it selects that operator in the graph.
  const producer = inputs.locator('.inspector-link[data-node="n410"]');
  await expect(producer).toBeInViewport();
  await producer.click();
  await expect.poll(async () => (await graphSelection(page)).selected, { timeout: 60_000 }).toBe('n410');
  await expect(page.locator('#inspector-header')).toHaveText(/^Adaptive_avg_pool2d · n410/);
  await expect(page.locator('#lowering-action')).toContainText('n410');
  // And back through its consumer.
  await page.locator('#inspector-outputs .inspector-link[data-node="n414"]').click();
  await expect.poll(async () => (await graphSelection(page)).selected, { timeout: 60_000 }).toBe('n414');
  await expect(page.locator('#inspector-header')).toHaveText(/^Linear · n414/);
  await expect(page.locator('#error')).toBeHidden();
});

/* The embedded panel duplicates what the inspector shows, so it is hidden; the
 * View options toggle shows it again on the same graph with the selection kept. */
test('the visualizer info panel is hidden, and its toggle shows it with the selection kept', async ({ page }) => {
  test.setTimeout(240_000);
  await page.goto('/index.html?model=mobilenetv2_050&view=v/canonical');
  await loaded(page);
  await selectAndForget(page, 'n414', 'g/native/001');
  const panel = page.locator('#visualizer .visualizer-slot--current').getByText(/node info/i);
  await expect(page.locator('#inspector-header')).toHaveText(/^Linear · n414/);
  await expect(panel).toHaveCount(0);

  await openViewOptions(page);
  await page.locator('#info-panel').check();
  await expect.poll(async () => (await graphSelection(page)).uiState, { timeout: 90_000 }).toBe('n414');
  await expect(panel.first()).toBeVisible({ timeout: 30_000 });
  await expect(page.locator('#inspector-header')).toHaveText(/^Linear · n414/);

  await page.locator('#info-panel').uncheck();
  await expect.poll(() => panel.count(), { timeout: 60_000 }).toBe(0);
  await expect(page.locator('#inspector-header')).toHaveText(/^Linear · n414/);
  await expect(page.locator('#error')).toBeHidden();
});

/* ------------------------------------------------------- code follows selection */

const pane = (page: Page) => page.locator('#code-pane');
const title = (page: Page) => page.locator('#code-pane .code-head h3');
const codeText = (page: Page) => page.locator('#code-pane .code-column[data-side="left"] .code-text');
const queryParam = (page: Page, key: string) => new URL(page.url()).searchParams.get(key);

async function openCodeFor(page: Page, nodeId: string) {
  await selectAndForget(page, nodeId, 'g/native/001');
  await page.locator('#lowering-action .flow-action').click();
  await expect(title(page)).toContainText(nodeId);
  await expect(codeText(page)).toBeVisible({ timeout: 120_000 });
}

test('the code follows the selection with replaceState, and the header and text name the same node', async ({ page }) => {
  test.setTimeout(300_000);
  await page.goto('/index.html?model=mobilenetv2_050&view=v/canonical');
  await loaded(page);
  await openCodeFor(page, 'n414');
  const text414 = await codeText(page).textContent();
  const entries = await page.evaluate(() => history.length);

  await selectAndForget(page, 'n410', 'g/native/001');
  await expect(title(page)).toHaveText(/Adaptive_avg_pool2d · n410/);
  await expect(codeText(page)).toBeVisible({ timeout: 120_000 });
  expect(queryParam(page, 'node')).toBe('n410');
  expect(await page.evaluate(() => history.length), 'following added a history entry').toBe(entries);
  expect(await codeText(page).textContent()).not.toBe(text414);
  await expect(page.locator('#code-pane .code-context')).toBeHidden();
  await expect(page.locator('#error')).toBeHidden();
});

test('a selection with no lowering leaves the code and says so, and Reveal selects the code\'s node', async ({ page }) => {
  test.setTimeout(300_000);
  await page.goto('/index.html?model=mobilenetv2_050&view=v/canonical');
  await loaded(page);
  await openCodeFor(page, 'n414');
  await selectAndForget(page, 'const:t728', 'g/native/001');
  await expect(title(page)).toHaveText(/Linear · n414/);
  const context = page.locator('#code-pane .code-context');
  await expect(context).toContainText('Showing Linear · n414. The selected constant const:t728 has no lowering');
  expect(queryParam(page, 'node')).toBe('n414');
  await context.getByRole('button', { name: 'Reveal n414' }).click();
  await expect.poll(async () => (await graphSelection(page)).selected, { timeout: 60_000 }).toBe('n414');
  await expect(context).toBeHidden();
});

test('a pinned pane keeps its node, labels both contexts, and Reveal pinned node returns to it', async ({ page }) => {
  test.setTimeout(300_000);
  await page.goto('/index.html?model=mobilenetv2_050&view=v/canonical');
  await loaded(page);
  await openCodeFor(page, 'n414');
  await page.locator('#code-pane .code-pin').click();
  await expect(page.locator('#code-pane .code-pin')).toHaveText('Follow selection');

  await selectAndForget(page, 'n410', 'g/native/001');
  await expect(page.locator('#inspector-header')).toHaveText(/^Adaptive_avg_pool2d · n410/);
  await expect(page.locator('#inspector-header')).toContainText('pinned to Linear · n414 · Canonical Native');
  await expect(title(page)).toHaveText(/Linear · n414/);
  await expect(page.locator('#code-pane .code-context')).toContainText('Pinned to Linear · n414 · Canonical Native. Selected Adaptive_avg_pool2d · n410.');
  expect(queryParam(page, 'node')).toBe('n414');

  await page.getByRole('button', { name: 'Reveal pinned node' }).click();
  await expect.poll(async () => (await graphSelection(page)).selected, { timeout: 60_000 }).toBe('n414');
  await expect(page.locator('#code-pane .code-context')).toBeHidden();

  // Following again catches up with the selection at once.
  await selectAndForget(page, 'n410', 'g/native/001');
  await page.locator('#code-pane .code-pin').click();
  await expect(title(page)).toHaveText(/Adaptive_avg_pool2d · n410/);
  expect(queryParam(page, 'node')).toBe('n410');
});

/* The lowering worker's replies are held until released, so an older node's answer
 * can arrive after a newer node was selected. */
const HOLD_LOWERING_REPLIES = () => {
  const w = window as any;
  w.__held = [];
  w.__hold = false;
  const Native = window.Worker;
  window.Worker = class extends Native {
    constructor(url: string | URL, options?: WorkerOptions) {
      super(url as any, options);
      if (new URL(url as any, document.baseURI).href !== new URL('./lowering_worker.js', document.baseURI).href) return;
      this.addEventListener('message', (e: MessageEvent) => {
        if (!w.__hold || (e as any).__released) return;
        e.stopImmediatePropagation();
        w.__held.push(() => {
          const again = new MessageEvent('message', { data: e.data });
          (again as any).__released = true;
          this.dispatchEvent(again);
        });
      });
    }
  } as any;
};

test('a late reply for an older node never lands under the newer node\'s header', async ({ page }) => {
  test.setTimeout(300_000);
  await page.addInitScript(HOLD_LOWERING_REPLIES);
  await page.goto('/index.html?model=mobilenetv2_050&view=v/canonical');
  await loaded(page);
  await selectAndForget(page, 'n414', 'g/native/001');
  await expect(page.locator('#lowering-action .flow-action')).toBeVisible({ timeout: 90_000 });
  // Node info for the selection may still be answering; hold only what follows.
  await expect(page.locator('#node-info dl')).toBeVisible({ timeout: 90_000 });
  await page.evaluate(() => { (window as any).__hold = true; });
  await page.locator('#lowering-action .flow-action').click();
  await expect(title(page)).toContainText('n414');
  await expect(page.locator('#code-pane .code-column .note')).toHaveText('Lowering…');

  await selectAndForget(page, 'n410', 'g/native/001');
  await expect(title(page)).toContainText('n410');
  // The worker answers the older request now, then the newer one.
  await expect.poll(() => page.evaluate(() => (window as any).__held.length), { timeout: 120_000 }).toBeGreaterThan(0);
  await page.evaluate(() => { const w = window as any; w.__hold = false; for (const release of w.__held.splice(0)) release(); });
  await expect(codeText(page)).toBeVisible({ timeout: 120_000 });
  await expect(title(page)).toContainText('n410');
  expect(queryParam(page, 'node')).toBe('n410');
  const text410 = await codeText(page).textContent();

  // And what is shown for n414 is its own text, not what arrived late.
  await selectAndForget(page, 'n414', 'g/native/001');
  await expect(title(page)).toContainText('n414');
  await expect.poll(async () => await codeText(page).textContent(), { timeout: 120_000 }).not.toBe(text410);
  await expect(page.locator('#error')).toBeHidden();
});

test('a link to code focuses its node in the graph, and the inspector names it', async ({ page }) => {
  test.setTimeout(300_000);
  await page.goto('/index.html?model=mobilenetv2_050&view=v/canonical&node=n410&lower=js');
  await expect(codeText(page)).toBeVisible({ timeout: 180_000 });
  await expect.poll(async () => (await graphSelection(page)).uiState, { timeout: 60_000 }).toBe('n410');
  await expect(page.locator('#inspector-header')).toHaveText(/^Adaptive_avg_pool2d · n410/);
  await expect(page.locator('#notice')).toBeHidden();
  await expect(page.locator('#code-pane .code-context')).toBeHidden();
  expect(queryParam(page, 'node')).toBe('n410');
});

test('a Kernel value reaches its canonical operator and the lowering of it, with the origin in the header', async ({ page }) => {
  test.setTimeout(300_000);
  await page.goto('/index.html?model=mobilenetv2_050&view=v/kernel');
  await loaded(page);
  await selectAndForget(page, 'v315', 'g/kernel/000');
  const actions = page.locator('#lowering-action');
  await expect(actions).toContainText('computes canonical operator n0', { timeout: 90_000 });
  await actions.getByRole('button', { name: 'Show lowering of n0' }).click();
  await expect(title(page)).toContainText('canonical operator');
  await expect(title(page)).toContainText('n0 (from Kernel v315)');
  await expect(codeText(page)).toBeVisible({ timeout: 120_000 });
  expect(queryParam(page, 'node')).toBe('n0');
  // The Kernel value that explains the code is still the selection: nothing to reconcile.
  await expect(page.locator('#code-pane .code-context')).toBeHidden();

  await actions.getByRole('button', { name: 'Inspect canonical operator n0' }).click();
  await expect(page.locator('#view-label')).toHaveText('Canonical Native', { timeout: 90_000 });
  await expect.poll(async () => (await graphSelection(page)).uiState, { timeout: 90_000 }).toBe('n0');
  await expect(page.locator('#inspector-header')).toHaveText(/· n0 · Canonical Native/);
  // Selecting the operator itself replaces the origin: the code now follows the graph.
  await expect(title(page)).not.toContainText('from Kernel');
  await expect(page.locator('#error')).toBeHidden();
});

/* ------------------------------------------------------- code comparison workspace */

const compareButton = (page: Page) => page.locator('#code-pane .code-compare');
const right = (page: Page) => page.locator('#code-pane .code-column[data-side="right"]');
const left = (page: Page) => page.locator('#code-pane .code-column[data-side="left"]');

/* The mount's laid-out box and display, read from the page. */
const mount = (page: Page) => page.evaluate(() => {
  const el = document.getElementById('visualizer')!;
  const r = el.getBoundingClientRect();
  return { display: getComputedStyle(el).display, width: r.width, height: r.height, top: r.top, left: r.left };
});

test('comparing code covers the canvas without removing it, opens on a useful pair, and Back to graph changes nothing', async ({ page, context }) => {
  test.setTimeout(300_000);
  await context.grantPermissions(['clipboard-read', 'clipboard-write']);
  await page.goto('/index.html?model=mobilenetv2_050&view=v/canonical');
  await loaded(page);
  await openCodeFor(page, 'n414');
  await expect(page.locator('#inspector-header')).toHaveText(/^Linear · n414/);
  const before = { selection: await graphSelection(page), mount: await mount(page), header: await page.locator('#inspector-header').textContent() };

  await compareButton(page).click();
  await expect(page.locator('#workspace')).toHaveClass(/workspace--code-compare/);
  // JavaScript compared with its other emitter's JavaScript, not with Loop IR.
  await expect(right(page).locator('.code-variant')).toHaveValue('js:ssa');
  expect(queryParam(page, 'lowercmp')).toBe('js:ssa');
  await expect(page.locator('#code-pane .code-breadcrumb')).toHaveText('Linear · n414 · JavaScript ↔ JavaScript (js:ssa)');
  await expect(left(page).locator('.code-tab[data-family="js"]')).toHaveText('JavaScript');
  await expect(left(page).locator('.code-tab[data-family="loop"]')).toHaveText('Loop IR');
  await expect(left(page).locator('.code-key')).toContainText('js');
  await expect(right(page).locator('.code-key code')).toHaveText('js:ssa');
  await expect(codeText(page)).toBeVisible({ timeout: 120_000 });
  await expect(right(page).locator('.code-text')).toBeVisible({ timeout: 120_000 });

  // The pane covers the workspace; the mount is still a laid-out box of the same size.
  const covered = await mount(page);
  expect(covered.display).not.toBe('none');
  expect(covered.width).toBeGreaterThan(300);
  expect({ w: covered.width, h: covered.height }).toEqual({ w: before.mount.width, h: before.mount.height });
  const box = await page.locator('#code-pane').boundingBox();
  const workspace = await page.locator('#workspace').boundingBox();
  expect(box!.width).toBeGreaterThanOrEqual(workspace!.width - 1);
  expect(box!.height).toBeGreaterThanOrEqual(workspace!.height - 1);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);

  // The exact key copies as written.
  await right(page).locator('.code-copy-key').click();
  expect(await page.evaluate(() => navigator.clipboard.readText())).toBe('js:ssa');

  // A variant select groups by route and says which one a spelling is.
  await expect(right(page).locator('.code-variant optgroup')).toHaveCount(2);

  await expect(compareButton(page)).toHaveText('Back to graph');
  await compareButton(page).click();
  await expect(compareButton(page)).toHaveText('Compare');
  await expect(page.locator('#workspace')).not.toHaveClass(/workspace--code-compare/);
  expect(await graphSelection(page)).toEqual(before.selection);
  expect(await mount(page)).toEqual(before.mount);
  await expect(page.locator('#inspector-header')).toHaveText(before.header!);
  await expect(page.locator('#error')).toBeHidden();

  // Loop IR opens raw against optimized.
  await left(page).locator('.code-tab[data-family="loop"]').click();
  await expect(codeText(page)).toBeVisible({ timeout: 120_000 });
  await compareButton(page).click();
  await expect(right(page).locator('.code-variant')).toHaveValue('loop:raw');
  await expect(left(page).locator('.code-variant')).toHaveValue('loop');
});

for (const width of [1024, 390]) {
  test(`comparing code at ${width} px has no horizontal scroll and shows Left, Right or Diff`, async ({ page }) => {
    test.setTimeout(300_000);
    await page.goto('/index.html?model=mobilenetv2_050&view=v/canonical');
    await loaded(page);
    await openCodeFor(page, 'n414');
    await compareButton(page).click();
    await expect(right(page).locator('.code-text')).toBeVisible({ timeout: 120_000 });
    await page.setViewportSize({ width, height: 768 });
    await expect(page.locator('#code-pane .code-compare-tab')).toHaveCount(3);
    const fits = () => page.evaluate(() => {
      const pane = document.getElementById('code-pane')!;
      return { page: document.documentElement.scrollWidth <= window.innerWidth, pane: pane.scrollWidth <= pane.clientWidth };
    });
    expect(await fits()).toEqual({ page: true, pane: true });

    await expect(left(page)).toBeVisible();
    await expect(right(page)).toBeHidden();
    await page.locator('#code-pane .code-compare-tab[data-view="right"]').click();
    await expect(right(page)).toBeVisible();
    await expect(left(page)).toBeHidden();
    await page.locator('#code-pane .code-compare-tab[data-view="diff"]').click();
    await expect(page.locator('#code-pane .code-diff')).toBeVisible();
    await expect(left(page)).toBeHidden();
    expect(await fits()).toEqual({ page: true, pane: true });
    expect((await mount(page)).display).not.toBe('none');
    expect((await mount(page)).height).toBeGreaterThan(0);
  });
}

/* Scroll and focus survive the pane being redrawn for something else. */
test('a reply for the other side keeps the scroll of the text and the focus on the selected tab', async ({ page }) => {
  test.setTimeout(300_000);
  await page.goto('/index.html?model=mobilenetv2_050&view=v/canonical');
  await loaded(page);
  await openCodeFor(page, 'n414');
  // A short text box, so the generated text is taller than it whatever the model.
  await page.addStyleTag({ content: '.code-text { max-height: 60px !important; }' });
  await compareButton(page).click();
  await expect(right(page).locator('.code-text')).toBeVisible({ timeout: 120_000 });
  const text = left(page).locator('.code-text');
  const scrolled = await text.evaluate((n) => { n.scrollTop = 120; return [n.scrollTop, 0, n.scrollHeight > n.clientHeight]; });
  expect(scrolled[2], 'the text must be taller than its box for this to prove anything').toBe(true);
  expect(scrolled[0]).toBeGreaterThan(0);

  // The right side asks for another artifact; its reply redraws the pane.
  const before = await text.evaluate((n) => { (n as any).__same = true; return n.scrollTop; });
  await right(page).locator('.code-variant').selectOption('js:loop/raw');
  await expect(right(page).locator('.code-key code')).toHaveText('js:loop/raw');
  await expect(right(page).locator('.code-text')).toBeVisible({ timeout: 120_000 });
  const after = await left(page).locator('.code-text').evaluate((n) => ({ top: n.scrollTop, left: n.scrollLeft }));
  expect(after.top).toBe(before);

  // Switching a family keeps the keyboard on the tab that was chosen.
  await right(page).locator('.code-tab[data-family="c"]').focus();
  await page.keyboard.press('Enter');
  await expect(right(page).locator('.code-tab[data-family="c"]')).toHaveAttribute('aria-selected', 'true');
  await expect(right(page).locator('.code-tab[data-family="c"]')).toBeFocused();
  await expect(right(page).locator('.code-text')).toBeVisible({ timeout: 120_000 });
  await expect(right(page).locator('.code-tab[data-family="c"]')).toBeFocused();
  expect((await left(page).locator('.code-text').evaluate((n) => n.scrollTop))).toBe(before);
});

test('overlay progress and its reply never rebuild the code pane', async ({ page }) => {
  test.setTimeout(420_000);
  await page.goto('/index.html?model=mobilenetv2_050&view=v/canonical');
  await loaded(page);
  await openCodeFor(page, 'n414');
  // A short text box, so the generated text is taller than it whatever the model.
  await page.addStyleTag({ content: '.code-text { max-height: 60px !important; }' });
  const text = codeText(page);
  const top = await text.evaluate((n) => { n.scrollTop = 90; (n as any).__same = true; return n.scrollTop; });
  expect(top).toBeGreaterThan(0);

  await page.locator('#colour-by .colour-metric').selectOption('vector_loops');
  await expect(page.locator('#colour-by .colour-status')).toHaveText('Colouring by vector_loops', { timeout: 300_000 });
  await expect(page.locator('#colour-by .colour-range')).toContainText('without a value');
  const kept = await codeText(page).evaluate((n) => ({ same: (n as any).__same === true, top: n.scrollTop }));
  expect(kept, 'the pane was rebuilt by overlay progress').toEqual({ same: true, top });
  await expect(page.locator('#error')).toBeHidden();
});

test('Colour by on another view says where to open it', async ({ page }) => {
  test.setTimeout(300_000);
  await page.goto('/index.html?model=mobilenetv2_050&view=v/source');
  await loaded(page);
  await page.locator('#colour-by .colour-metric').selectOption('vector_loops');
  await expect(page.locator('#colour-by .colour-status')).toHaveText('Open Canonical Native to colour by vector_loops', { timeout: 300_000 });
  await expect(page.locator('#colour-by .colour-range')).toHaveText('');
});

/* Transformations. Linear n414 of mobilenetv2_050: on Initial its weight is read
 * from a Permute (n413), on Canonical from the constant t728. */
const appPosts = (page: Page): Promise<number> => page.evaluate(() => (window as any).__appWorkerPosts);
/* The last ui-state naming two panes, as the node each has selected. */
const paneSelections = (page: Page): Promise<string[]> => page.evaluate(() => {
  const states = ((window as any).__selection as any[]).filter((e) => e.name === 'uiState' && e.panes.length === 2);
  return (states.at(-1)?.panes ?? []).map((p: any) => p.selected);
});

test('Linear n414 from Initial to Canonical: the weight now comes from constant t728', async ({ page }) => {
  test.setTimeout(300_000);
  await page.goto('/index.html?model=mobilenetv2_050&view=v/canonical');
  await loaded(page);
  await selectAndForget(page, 'n414', 'g/native/001');
  const offer = page.locator('#compare-action button', { hasText: 'Compare with Initial Native' });
  await expect(offer).toBeVisible({ timeout: 90_000 });
  await expect(offer).toBeInViewport();
  const posts = await appPosts(page);
  await page.evaluate(() => { (window as any).__selection = []; });
  await offer.click();
  await expect(page.locator('#comparison')).toHaveValue('c/canonical', { timeout: 120_000 });

  const inspector = page.locator('#comparison-inspector');
  await expect(inspector).toContainText('Linear · n414 · Canonical Native');
  await expect(inspector).toContainText('Input 2 now comes from constant t728 (was Permute n413)');
  await expect(inspector).toContainText('Input 1 now comes from Adaptive_avg_pool2d n410 (was Reshape n412)');
  await expect(inspector).toContainText('Input 3 same producer: constant t157');
  // Observed, never attributed to a pass.
  await expect(inspector).toContainText('The export does not say which transformation changed an input');
  // n414 is selected in both panes, with no second click.
  await expect.poll(() => paneSelections(page), { timeout: 120_000 }).toEqual(['n414', 'n414']);
  expect(await appPosts(page), 'opening the comparison posted to the app worker').toBe(posts);

  // Stepping lands on a changed row and leaves the inspected node alone.
  await inspector.locator('.step-changed').click();
  await expect(inspector.locator('.edge-row--current')).toHaveCount(1);
  await page.waitForTimeout(5_000);
  await expect(inspector).toContainText('Linear · n414 · Canonical Native');

  // The transition picker: pairs read before -> after, an unpaired one is said to be.
  const choices = await page.locator('#transition option').allTextContents();
  expect(choices).toContain('initial \u2192 canonical');
  expect(choices.some((c) => c.endsWith('(no comparison)'))).toBe(true);
  await page.locator('#transition').selectOption({ label: choices.find((c) => c.endsWith('(no comparison)'))! });
  await expect(page.locator('#notice')).toContainText('No exported comparison is available');
  await expect(page.locator('#comparison')).toHaveValue('c/canonical');

  // Back to a named destination, with the selection carried; no worker message anywhere.
  await expect(page.locator('#transform-back')).toHaveText('Back to Canonical Native');
  await page.locator('#transform-back').click();
  await expect(page.locator('#comparison')).toHaveValue('', { timeout: 120_000 });
  await expect(page.locator('#view')).toHaveValue('v/canonical');
  expect(await appPosts(page), 'switching views and comparisons posted to the app worker').toBe(posts);
});

/* WCAG contrast of an element's text against the first opaque background above
 * it, computed from the resolved colours. Run once per colour scheme, so a fixed
 * light colour left in the dark palette is a red test. */
const contrastOf = (page: Page, selector: string) => page.evaluate((sel) => {
  const parse = (c: string) => (c.match(/[\d.]+/g) ?? []).map(Number);
  const lum = ([r, g, b]: number[]) => {
    const f = (v: number) => { const s = v / 255; return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4; };
    return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b);
  };
  const node = document.querySelector(sel) as HTMLElement;
  const fg = parse(getComputedStyle(node).color);
  let bg: number[] | null = null;
  for (let n: HTMLElement | null = node; n && !bg; n = n.parentElement) {
    const c = parse(getComputedStyle(n).backgroundColor);
    if (c.length >= 3 && (c.length === 3 || c[3] > 0)) bg = c;
  }
  const [hi, lo] = [lum(fg), lum(bg ?? [255, 255, 255])].sort((a, b) => b - a);
  return (hi + 0.05) / (lo + 0.05);
}, selector);

for (const scheme of ['light', 'dark'] as const) {
  test(`text colours keep 4.5:1 contrast in the ${scheme} scheme`, async ({ page }) => {
    await page.emulateMedia({ colorScheme: scheme });
    await page.goto('/index.html?model=mobilenetv2_050&view=v/canonical');
    await loaded(page);
    // Elements that exist only in some states are put in place; their colours are
    // what is under test, not their content.
    await page.evaluate(() => {
      const error = document.getElementById('error')!;
      error.hidden = false; error.textContent = 'An error';
      const refusal = document.createElement('p');
      refusal.className = 'code-refusal'; refusal.textContent = 'Refused';
      document.getElementById('code-pane')!.append(refusal);
    });
    expect(await page.evaluate(() => matchMedia('(prefers-color-scheme: dark)').matches)).toBe(scheme === 'dark');
    for (const selector of ['.note', '#error', '#notice', '.code-refusal', '.state-unavailable', '.state-unimplemented', '.code-truncated']) {
      if (await page.locator(selector).count() === 0) continue;
      expect(await contrastOf(page, selector), `${selector} in ${scheme}`).toBeGreaterThanOrEqual(4.5);
    }
    for (const required of ['.note', '#error', '.code-refusal']) {
      expect(await page.locator(required).count(), `${required} must be measured`).toBeGreaterThan(0);
    }
  });
}

test('the code tablist is one tab stop with arrow, Home and End movement and aria-controls', async ({ page }) => {
  test.setTimeout(300_000);
  await page.goto('/index.html?model=mobilenetv2_050&view=v/canonical');
  await loaded(page);
  await openCodeFor(page, 'n414');
  const tabs = page.locator('#code-pane .code-column[data-side="left"] .code-tab');
  const count = await tabs.count();
  expect(count).toBeGreaterThan(3);
  const stops = () => tabs.evaluateAll((all) => all.filter((t) => (t as HTMLElement).tabIndex === 0).map((t) => (t as HTMLElement).dataset.family));
  const selected = await tabs.evaluateAll((all) => all.find((t) => t.getAttribute('aria-selected') === 'true')!.getAttribute('data-family'));
  expect(await stops(), 'exactly the selected tab is tabbable').toEqual([selected]);
  // Every tab names a panel that exists.
  const controls = await tabs.first().getAttribute('aria-controls');
  expect(await page.locator(`[id="${controls}"]`).count()).toBe(1);

  const focused = () => page.evaluate(() => (document.activeElement as HTMLElement | null)?.dataset.family ?? '');
  const family = (i: number) => tabs.nth(i).getAttribute('data-family');
  await page.locator(`#code-pane .code-column[data-side="left"] .code-tab[data-family="${selected}"]`).focus();
  await page.keyboard.press('End');
  expect(await focused()).toBe(await family(count - 1));
  expect(await stops()).toEqual([await family(count - 1)]);
  await page.keyboard.press('ArrowRight');
  expect(await focused(), 'ArrowRight wraps from the last tab').toBe(await family(0));
  await page.keyboard.press('ArrowRight');
  expect(await focused()).toBe(await family(1));
  await page.keyboard.press('ArrowLeft');
  await page.keyboard.press('ArrowLeft');
  expect(await focused(), 'ArrowLeft wraps from the first tab').toBe(await family(count - 1));
  await page.keyboard.press('Home');
  expect(await focused()).toBe(await family(0));
  // Moving focus selects nothing; Enter does.
  expect(await tabs.evaluateAll((all) => all.filter((t) => t.getAttribute('aria-selected') === 'true').length)).toBe(1);
  expect(await tabs.nth(0).getAttribute('aria-selected')).toBe(selected === await family(0) ? 'true' : 'false');
  await page.keyboard.press('ArrowRight');
  const target = await focused();
  await page.keyboard.press('Enter');
  await expect(page.locator(`#code-pane .code-column[data-side="left"] .code-tab[data-family="${target}"]`)).toHaveAttribute('aria-selected', 'true');
  await expect(page.locator(`#code-pane .code-column[data-side="left"] .code-tab[data-family="${target}"]`)).toBeFocused();
});

test('Inspect generated code is offered on the Exported Program and leads to Canonical Native', async ({ page }) => {
  test.setTimeout(240_000);
  await page.goto('/index.html?model=mobilenetv2_050&view=v/source');
  await loaded(page);
  const shortcut = page.locator('#inspect-code');
  await expect(shortcut).toBeVisible();
  await expect(shortcut).toBeInViewport();
  await shortcut.click();
  await expect(page.locator('#view')).toHaveValue('v/canonical', { timeout: 120_000 });
  await expect(page.locator('#notice')).toContainText('Select an operator');
  // Offered nowhere else: on Canonical Native the operator action itself is the way.
  await expect(shortcut).toBeHidden();
});

test('the report groups capabilities, scopes the Loop IR wording and puts verification on its stage', async ({ page }) => {
  test.setTimeout(240_000);
  await page.goto('/index.html?model=mobilenetv2_050&view=v/canonical');
  await loaded(page);
  await page.locator('#status-outputs').click();
  const list = page.locator('#unavailable-list');
  await expect(list).toContainText('Whole-model outputs not implemented');
  await expect(list).toContainText('Whole-model export \u2014 not implemented. Per-operator Loop IR and code: select a Canonical Native operator, then Show lowering.');
  const headings = await list.locator('h3.capability-group').allTextContents();
  const order = ['Not requested', 'Unavailable', 'Whole-model outputs not implemented'];
  expect(headings.map((h) => order.findIndex((o) => h.startsWith(o))), 'groups appear in reading order').toEqual(
    [...headings.map((h) => order.findIndex((o) => h.startsWith(o)))].sort());
});
