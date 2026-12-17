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

test('expanding diagnostics leaves the graph where it was', async ({ page }) => {
  await page.goto('/index.html?model=mobilenetv2_050');
  await loaded(page);
  await still(page, () => page.locator('#diagnostics summary').click(),
    () => expect(page.locator('#diagnostics')).toHaveJSProperty('open', true), 'diagnostics expand', { scrolls: true });
});

test('expanding unavailable outputs leaves the graph where it was', async ({ page }) => {
  await page.goto('/index.html?model=mobilenetv2_050');
  await loaded(page);
  await still(page, () => page.locator('#unavailable summary').click(),
    () => expect(page.locator('#unavailable')).toHaveJSProperty('open', true), 'unavailable expand', { scrolls: true });
});

test('opening and leaving the export flow leaves the graph where it was', async ({ page }) => {
  await page.goto('/index.html?model=mobilenetv2_050');
  await loaded(page);
  await still(page, () => page.locator('#flow-open').click(),
    () => expect(page.locator('#flow-open')).toHaveText('Close export flow'), 'flow open');
  await still(page, () => page.locator('#flow-open').click(),
    () => expect(page.locator('#flow-open')).toHaveText('Export flow'), 'flow close');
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
