import { test, expect, type Page } from './fixtures';

// A real local sheet with light green vegetation, stairs and canopies.
const MAP = 'szu-3', MAP_NAME = '深大定向图 3';
const RANGE = '通行系数须在 0.5–10 之间';

const row = (page: Page, id: string) => page.locator(`.legend-row[data-legend-class="${id}"]`);
const factor = (page: Page, id: string) => row(page, id).locator('input[type=number]');
const forbid = (page: Page, id: string) => row(page, id).locator('input[type=checkbox]');
const chip = (page: Page) => page.locator('#legend-summary');

async function openMap(page: Page) {
  await page.goto('/', { waitUntil: 'domcontentloaded' });
  await page.waitForSelector('.control-row', { state: 'attached' });
  if (await page.locator('#teacher-panel').isHidden()) await page.locator('#mobile-panel').click();
  await page.locator(`[data-map="${MAP}"]`).click();
  await expect(page.locator('#map-title')).toContainText(MAP_NAME);
  if (await page.locator('#teacher-panel').isHidden()) await page.locator('#mobile-panel').click();
}

async function openPanel(page: Page) {
  await expect(page.locator('#legend-settings')).not.toHaveAttribute('open');
  await page.locator('#legend-settings > summary').click();
  await expect(row(page, 'green')).toBeVisible();
}

/** The rules kept for this sheet in the browser; the key carries the sheet's hash. */
async function storedLegend(page: Page) {
  const catalog = await (await page.request.get('/api/catalog')).json();
  const sha = catalog.maps.find((map: any) => map.id === MAP).sha256;
  return page.evaluate(sha => {
    const key = Object.keys(localStorage).find(name => name.endsWith('rules:' + sha));
    return key ? JSON.parse(localStorage.getItem(key)!).legend ?? null : null;
  }, sha);
}

/** Five targets and two teams: a course the solver finishes in seconds. */
async function smallCourse(page: Page) {
  const state = await (await page.request.get(`/api/maps/${MAP}`)).json();
  const kept = new Set(['31', '32', '33', '34', '35']);
  for (const control of state.controls.filter((c: any) => (c.role ?? 'control') === 'control')) {
    await page.locator(`[data-required="${control.id}"]`).setChecked(kept.has(control.label));
  }
  await page.locator('#people').fill('4'); await page.locator('#teams').fill('2');
}

/** Press the plan button; returns what was asked of the server and what it answered. */
async function plan(page: Page) {
  const [request] = await Promise.all([
    page.waitForRequest(r => r.method() === 'POST' && new URL(r.url()).pathname === '/api/plans'),
    page.locator('#plan-button').click(),
  ]);
  await expect(page.locator('.route-card')).toHaveCount(2, { timeout: 60000 });
  const job = await (await request.response())!.json();
  const finished = await (await page.request.get(`/api/jobs/${job.id}`)).json();
  expect(finished.state).toBe('succeeded');
  return { sent: request.postDataJSON(), result: finished.result };
}

test('the panel lists the sheet\'s kinds of ground with their coefficients and what always stays closed', async ({ page }) => {
  const errors: string[] = []; page.on('pageerror', error => errors.push(error.message));
  await openMap(page);
  await expect(chip(page)).toHaveText('按地图默认');
  // Folded like the neighbouring settings, and recognisable as something that unfolds.
  expect(await page.locator('#legend-settings > summary').evaluate(node => getComputedStyle(node).display)).toBe('list-item');
  expect(await page.evaluate(() => document.querySelector('#legend-settings')!.nextElementSibling?.id)).toBe('group-preview');
  await openPanel(page);

  const table = await (await page.request.get(`/api/maps/${MAP}/legend`)).json();
  const adjustable = table.classes.filter((c: any) => c.adjustable && c.pixels > 0), fixed = table.classes.filter((c: any) => !c.adjustable && c.pixels > 0);
  expect(adjustable.map((c: any) => c.id)).toEqual(expect.arrayContaining(['paved', 'green', 'stairs']));
  await expect(page.locator('.legend-row')).toHaveCount(adjustable.length);
  expect(await page.locator('.legend-row').evaluateAll(rows => rows.map(node => (node as HTMLElement).dataset.legendClass))).toEqual(adjustable.map((c: any) => c.id));
  for (const item of adjustable) {
    await expect(row(page, item.id).locator('.legend-name')).toHaveText(item.label);
    await expect(factor(page, item.id)).toHaveValue(String(item.defaultFactor));
    await expect(factor(page, item.id)).toBeEnabled();
    await expect(forbid(page, item.id)).not.toBeChecked();
    await expect(row(page, item.id)).not.toHaveClass(/changed|closed/);
  }
  await expect(row(page, 'green').locator('.legend-name')).toHaveText('浅绿植被');
  await expect(factor(page, 'green')).toHaveValue('1.5');
  await expect(row(page, 'stairs').locator('.legend-name')).toHaveText('台阶');
  await expect(factor(page, 'stairs')).toHaveValue('1.7');
  await expect(factor(page, 'paved')).toHaveValue('1');
  await expect(row(page, 'green').locator('.legend-note')).toContainText(/占可通行地面 \d+%/);
  await expect(row(page, 'stairs').locator('.legend-note')).toContainText('占可通行地面 <1%');

  expect(fixed.length).toBeGreaterThan(0);
  await expect(page.locator('.legend-fixed-list')).toContainText('始终禁行：');
  await expect(page.locator('.legend-fixed')).toHaveText(fixed.map((c: any) => c.label));
  await expect(page.locator('.legend-fixed-list')).toContainText('水体');
  await expect(page.locator('#legend-reset')).toBeDisabled();
  await expect(page.locator('#legend-error')).toBeHidden();

  // In the 356 px sidebar a row is one line of name, number and checkbox; nothing is squeezed into a column of single characters.
  const layout = await page.locator('.legend-row').evaluateAll(rows => rows.map(node => {
    const middle = (selector: string) => { const box = node.querySelector(selector)!.getBoundingClientRect(); return (box.top + box.bottom) / 2; };
    const label = node.querySelector('.legend-factor span')!.getBoundingClientRect(), name = node.querySelector('.legend-name')!.getBoundingClientRect();
    return { id: (node as HTMLElement).dataset.legendClass, clipped: node.scrollWidth > node.clientWidth, labelHeight: label.height, nameHeight: name.height,
      spread: Math.max(...['.legend-name', 'input[type=number]', '.legend-forbid'].map(middle)) - Math.min(...['.legend-name', 'input[type=number]', '.legend-forbid'].map(middle)) };
  }));
  for (const item of layout) {
    expect(item.clipped, item.id).toBe(false);
    expect(item.labelHeight, item.id).toBeLessThan(20);
    expect(item.nameHeight, item.id).toBeLessThan(24);
    expect(item.spread, item.id).toBeLessThan(3);
  }
  await page.locator('#legend-settings').screenshot({ path: '/tmp/dirmap-legend-desktop.png' });
  expect(errors).toEqual([]);
});

test('a coefficient and a closure update the chip, survive a reload and are cleared by the reset', async ({ page }) => {
  await openMap(page); await openPanel(page);
  await factor(page, 'green').fill('3');
  await expect(chip(page)).toHaveText('已调整 1 项');
  await expect(chip(page)).not.toHaveClass(/success/);
  await expect(row(page, 'green')).toHaveClass(/changed/);
  // Typing goes on in the same field: the row is not redrawn under the cursor.
  await expect(factor(page, 'green')).toBeFocused();
  await page.keyboard.type('.5');
  await expect(factor(page, 'green')).toHaveValue('3.5');
  expect(await storedLegend(page)).toEqual([{ classId: 'green', factor: 3.5 }]);
  // Leaving the field keeps the Tab order, and a checkbox keeps the focus after Space.
  await page.keyboard.press('Tab');
  await expect(forbid(page, 'green')).toBeFocused();
  await forbid(page, 'stairs').focus();
  await page.keyboard.press('Space');
  await expect(forbid(page, 'stairs')).toBeChecked();
  await expect(forbid(page, 'stairs')).toBeFocused();
  await expect(chip(page)).toHaveText('已调整 2 项');
  await expect(row(page, 'stairs')).toHaveClass(/closed/);
  await expect(factor(page, 'stairs')).toBeDisabled();
  await expect(page.locator('#legend-reset')).toBeEnabled();
  const rules = [{ classId: 'green', factor: 3.5 }, { classId: 'stairs', forbidden: true }];
  expect(await storedLegend(page)).toEqual(rules);

  await page.reload({ waitUntil: 'domcontentloaded' });
  await expect(page.locator('#map-title')).toContainText(MAP_NAME);
  await expect(chip(page)).toHaveText('已调整 2 项');
  await openPanel(page);
  await expect(factor(page, 'green')).toHaveValue('3.5');
  await expect(row(page, 'green')).toHaveClass(/changed/);
  await expect(forbid(page, 'stairs')).toBeChecked();
  await expect(factor(page, 'stairs')).toBeDisabled();
  await expect(row(page, 'stairs')).toHaveClass(/closed/);
  await expect(factor(page, 'paved')).toHaveValue('1');
  expect(await storedLegend(page)).toEqual(rules);

  // Opening the ground again brings back the map's own coefficient.
  await forbid(page, 'stairs').uncheck();
  await expect(factor(page, 'stairs')).toBeEnabled();
  await expect(factor(page, 'stairs')).toHaveValue('1.7');
  await expect(chip(page)).toHaveText('已调整 1 项');
  await forbid(page, 'stairs').check();

  await page.locator('#legend-reset').click();
  await expect(chip(page)).toHaveText('按地图默认');
  await expect(chip(page)).toHaveClass(/success/);
  await expect(factor(page, 'green')).toHaveValue('1.5');
  await expect(factor(page, 'stairs')).toHaveValue('1.7');
  await expect(factor(page, 'stairs')).toBeEnabled();
  await expect(forbid(page, 'stairs')).not.toBeChecked();
  await expect(page.locator('.legend-row.changed, .legend-row.closed')).toHaveCount(0);
  await expect(page.locator('#legend-reset')).toBeDisabled();
  expect(await storedLegend(page)).toEqual([]);
  // Reset from the keyboard: the button disables itself, so the focus moves to the top of the list instead of getting lost.
  await factor(page, 'white').fill('2');
  await page.locator('#legend-reset').focus();
  await page.keyboard.press('Enter');
  await expect(chip(page)).toHaveText('按地图默认');
  await expect(factor(page, 'white')).toHaveValue('1');
  await expect(page.locator('.legend-row').first().locator('input[type=number]')).toBeFocused();
  expect(await storedLegend(page)).toEqual([]);
  await page.reload({ waitUntil: 'domcontentloaded' });
  await expect(page.locator('#map-title')).toContainText(MAP_NAME);
  await expect(chip(page)).toHaveText('按地图默认');
  await openPanel(page);
  await expect(factor(page, 'green')).toHaveValue('1.5');
});

test('an out-of-range coefficient is refused beside its row and leaves the stored rules alone', async ({ page }) => {
  await openMap(page); await openPanel(page);
  await factor(page, 'green').fill('2');
  expect(await storedLegend(page)).toEqual([{ classId: 'green', factor: 2 }]);
  for (const wrong of ['99', '0.2', '-1']) {
    await factor(page, 'green').fill(wrong);
    await expect(page.locator('#legend-error')).toContainText(RANGE);
    // It says what the next plan will use instead, right under the field.
    await expect(row(page, 'green').locator('#legend-error')).toContainText('现仍按 ×2 规划');
    await expect(factor(page, 'green')).toHaveAttribute('aria-invalid', 'true');
    await expect(chip(page)).toHaveText('已调整 1 项');
    expect(await storedLegend(page)).toEqual([{ classId: 'green', factor: 2 }]);
  }
  // Leaving the field does not quietly accept or drop the number.
  await page.keyboard.press('Tab');
  await expect(page.locator('#legend-error')).toContainText(RANGE);
  expect(await storedLegend(page)).toEqual([{ classId: 'green', factor: 2 }]);
  // Another row can still be changed; the message stays with the wrong one.
  await factor(page, 'paved').fill('1.2');
  await expect(row(page, 'green').locator('#legend-error')).toContainText(RANGE);
  expect(await storedLegend(page)).toEqual([{ classId: 'paved', factor: 1.2 }, { classId: 'green', factor: 2 }]);

  await factor(page, 'green').fill('2.5');
  await expect(page.locator('#legend-error')).toBeHidden();
  await expect(factor(page, 'green')).not.toHaveAttribute('aria-invalid');
  expect(await storedLegend(page)).toEqual([{ classId: 'paved', factor: 1.2 }, { classId: 'green', factor: 2.5 }]);
  // An emptied field is the map's own value again.
  await factor(page, 'green').fill('');
  await factor(page, 'green').blur();
  await expect(factor(page, 'green')).toHaveValue('1.5');
  await expect(row(page, 'green')).not.toHaveClass(/changed/);
  expect(await storedLegend(page)).toEqual([{ classId: 'paved', factor: 1.2 }]);
});

test('a plan carries the rules and names them in its result; after the reset it does neither', async ({ page }) => {
  test.setTimeout(180000);
  const errors: string[] = []; page.on('pageerror', error => errors.push(error.message));
  await openMap(page); await smallCourse(page); await openPanel(page);
  await factor(page, 'green').fill('3');
  await forbid(page, 'stairs').check();
  const rules = [{ classId: 'green', factor: 3 }, { classId: 'stairs', forbidden: true }];
  const ruled = await plan(page);
  expect(ruled.sent.legend).toEqual(rules);
  expect(ruled.result.request.legend).toEqual(rules);
  await expect(page.locator('#legend-result')).toHaveText('本次图例设置：浅绿植被 ×3、台阶禁行');
  await expect(page.locator('#plan-errors')).toBeEmpty();
  // The shown plan and the panel still agree after the result arrived.
  await expect(chip(page)).toHaveText('已调整 2 项');
  await expect(factor(page, 'green')).toHaveValue('3');
  await expect(forbid(page, 'stairs')).toBeChecked();

  // Changing the rules withdraws a result that was calculated under other ones.
  await page.locator('#legend-reset').click();
  await expect(page.locator('.route-card')).toHaveCount(0);
  await expect(page.locator('#legend-result')).toHaveCount(0);
  const plain = await plan(page);
  expect(plain.sent.legend).toEqual([]);
  expect(plain.result.request.legend ?? []).toEqual([]);
  await expect(page.locator('#legend-result')).toHaveCount(0);
  await expect(page.locator('#route-results')).not.toContainText('本次图例设置');
  // The rules are a variant of the map's graph, not the same graph relabelled.
  expect(ruled.result.graphHash).not.toBe(plain.result.graphHash);
  expect(errors).toEqual([]);
});

for (const viewport of [{ width: 390, height: 844 }, { width: 360, height: 640 }, { width: 844, height: 390 }]) {
  test(`the panel is usable on a ${viewport.width} x ${viewport.height} phone`, async ({ page }) => {
    await page.setViewportSize(viewport);
    await openMap(page); await openPanel(page);
    await page.locator('#legend-settings').scrollIntoViewIfNeeded();
    const layout = await page.evaluate(() => {
      const panel = document.querySelector('#legend-settings')!.getBoundingClientRect(), sidebar = document.querySelector('#teacher-panel')!;
      return { pageOverflow: document.documentElement.scrollWidth > innerWidth, sidebarOverflow: sidebar.scrollWidth > sidebar.clientWidth,
        panel: { left: panel.left, right: panel.right },
        rows: Array.from(document.querySelectorAll<HTMLElement>('.legend-row')).map(node => {
          const box = (selector: string) => node.querySelector(selector)!.getBoundingClientRect();
          const self = node.getBoundingClientRect(), input = box('input[type=number]'), label = box('.legend-forbid'), name = box('.legend-name'), note = box('.legend-note');
          return { id: node.dataset.legendClass, clipped: node.scrollWidth > node.clientWidth, left: self.left, right: self.right,
            inputHeight: input.height, inputWidth: input.width, labelHeight: label.height, labelWidth: label.width, nameWidth: name.width,
            furthest: Math.max(input.right, label.right, name.right, note.right), overlap: input.right > label.left || name.right > input.left };
        }) };
    });
    expect(layout.pageOverflow).toBe(false);
    expect(layout.sidebarOverflow).toBe(false);
    expect(layout.panel.left).toBeGreaterThanOrEqual(0);
    expect(layout.panel.right).toBeLessThanOrEqual(viewport.width);
    expect(layout.rows.length).toBeGreaterThan(2);
    for (const item of layout.rows) {
      expect(item.clipped, item.id).toBe(false);
      expect(item.left, item.id).toBeGreaterThanOrEqual(layout.panel.left);
      expect(item.right, item.id).toBeLessThanOrEqual(layout.panel.right);
      expect(item.furthest, item.id).toBeLessThanOrEqual(item.right + .5);
      expect(item.overlap, item.id).toBe(false);
      // Finger-sized: the number field, and the label that toggles the checkbox.
      expect(item.inputHeight, item.id).toBeGreaterThanOrEqual(32);
      expect(item.inputWidth, item.id).toBeGreaterThanOrEqual(44);
      expect(item.labelHeight, item.id).toBeGreaterThanOrEqual(32);
      expect(item.labelWidth, item.id).toBeGreaterThanOrEqual(44);
      expect(item.nameWidth, item.id).toBeGreaterThan(70);
    }
    // No zoom on focus in iOS, which enlarges fields below 16 px.
    expect(await factor(page, 'green').evaluate(node => parseFloat(getComputedStyle(node).fontSize))).toBeGreaterThanOrEqual(16);

    // Tapping the word toggles the box; a wrong number is explained where the thumb is.
    await row(page, 'stairs').locator('.legend-forbid').click();
    await expect(forbid(page, 'stairs')).toBeChecked();
    await expect(chip(page)).toHaveText('已调整 1 项');
    await factor(page, 'paved').fill('40');
    await expect(row(page, 'paved').locator('#legend-error')).toContainText(RANGE);
    await expect(page.locator('#legend-error')).toBeInViewport();
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
    await factor(page, 'paved').fill('1.3');
    await expect(page.locator('#legend-error')).toBeHidden();
    await expect(chip(page)).toHaveText('已调整 2 项');
    await page.locator('#legend-settings').screenshot({ path: `/tmp/dirmap-legend-phone-${viewport.width}.png` });
    await page.locator('#legend-reset').scrollIntoViewIfNeeded();
    await page.locator('#legend-reset').click();
    await expect(chip(page)).toHaveText('按地图默认');
    // A tap on the reset must not raise the keyboard by focusing a field.
    expect(await page.evaluate(() => document.activeElement?.tagName)).not.toBe('INPUT');
  });
}

test('a course published with stairs closed tells students and the printed sheet which ground it avoids', async ({ page }) => {
  test.setTimeout(180000);
  await openMap(page); await smallCourse(page); await openPanel(page);
  await forbid(page, 'stairs').check();
  await factor(page, 'green').fill('2');
  const planned = await plan(page);
  await expect(page.locator('#legend-result')).toHaveText('本次图例设置：浅绿植被 ×2、台阶禁行');
  await page.locator('#review-button').click();
  for (const name of ['registration', 'controls', 'passages']) await page.locator('#review-' + name).check();
  if (await page.locator('#review-approaches').count()) await page.locator('#review-approaches').check();
  await page.locator('#publish-confirm').click();
  const link = page.getByLabel('学生课程链接');
  await expect(link).toBeVisible({ timeout: 30000 });
  const courseId = new URL(await link.inputValue()).searchParams.get('course')!;
  const course = await (await page.request.get(`/api/releases/${courseId}`)).json();
  expect(course.plan.request.legend).toEqual(planned.sent.legend);
  expect(course.plan.request.legend).toEqual([{ classId: 'green', factor: 2 }, { classId: 'stairs', forbidden: true }]);

  // Students use the built application; only closed ground concerns them, not a slower coefficient.
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(`http://127.0.0.1:8768/?course=${courseId}`);
  await expect(page.locator('.student-stop').first()).toBeAttached({ timeout: 20000 });
  await page.locator('#mobile-panel').click();
  await expect(page.locator('#student-legend')).toBeVisible();
  await expect(page.locator('#student-legend')).toHaveText('本课路线不经过：台阶。请按路线行进，不要抄近道穿越。');
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);

  await page.goto(`http://127.0.0.1:8768/?course=${courseId}&print=${encodeURIComponent(course.plan.routes[0].teamId)}`);
  await expect(page.locator('.print-note').first()).toContainText('本课路线不经过：台阶。');
  await expect(page.locator('.print-note').first()).not.toContainText('浅绿植被');
});

test('a sheet that changes while its table is still being read does not leave the panel waiting', async ({ page }) => {
  // Another real sheet; its version changes here, so the planning tests keep theirs.
  const other = 'szu-2', path = `/api/maps/${other}/legend`;
  // The answer for the first version arrives only after the sheet has moved on.
  let asked = 0, answered = 0, release!: () => void;
  const held = new Promise<void>(resolve => { release = resolve; });
  await page.route('**' + path, async route => {
    if (asked++ === 0) await held;
    await route.continue();
  });
  page.on('response', response => { if (new URL(response.url()).pathname === path) answered++; });
  const settle = () => page.evaluate(() => new Promise(resolve => setTimeout(resolve, 200)));
  /** Saving in the source editor gives the sheet a new version. */
  const saveSheet = async () => {
    await page.locator('#edit-controls').click();
    const [saved] = await Promise.all([
      page.waitForResponse(response => response.request().method() === 'PATCH' && new URL(response.url()).pathname === `/api/maps/${other}`),
      page.locator('#save-edits').click(),
    ]);
    expect(saved.ok()).toBe(true);
    await expect(page.locator('#save-edits')).toHaveCount(0);
    await settle();
  };
  await page.goto('/', { waitUntil: 'domcontentloaded' });
  await page.waitForSelector('.control-row', { state: 'attached' });
  await page.locator(`[data-map="${other}"]`).click();
  await expect(page.locator('#map-title')).toContainText('深大定向图 2');
  await page.locator('#legend-settings > summary').click();
  await expect(page.locator('#legend-body')).toHaveText('正在读取这张图的图例类别…');
  await expect(page.locator('.legend-row')).toHaveCount(0);
  await saveSheet();
  await expect(row(page, 'paved')).toBeVisible();
  await expect(factor(page, 'paved')).toHaveValue('1');
  expect(asked).toBe(2);

  // The late answer for the old version must not redraw rows that are in use.
  await factor(page, 'paved').fill('1.4');
  await factor(page, 'paved').evaluate(node => { (node as any).sameField = true; });
  const kept = () => factor(page, 'paved').evaluate(node => (node as any).sameField === true);
  release();
  await expect.poll(() => answered).toBe(2);
  await settle();
  expect(await kept()).toBe(true);
  await expect(factor(page, 'paved')).toBeFocused();
  await expect(factor(page, 'paved')).toHaveValue('1.4');
  await expect(chip(page)).toHaveText('已调整 1 项');

  // A later change of the sheet reads the table once more; the same table leaves the rows as they are.
  await saveSheet();
  await expect.poll(() => answered).toBe(3);
  await settle();
  expect(await kept()).toBe(true);
  await expect(factor(page, 'paved')).toHaveValue('1.4');
  await expect(row(page, 'paved')).toHaveClass(/changed/);
  await expect(chip(page)).toHaveText('已调整 1 项');

  // A folded panel does not ask; it catches up when it is opened.
  await page.locator('#legend-settings > summary').click();
  await saveSheet();
  expect(asked).toBe(3);
  await page.locator('#legend-settings > summary').click();
  await expect.poll(() => answered).toBe(4);
  await expect(factor(page, 'paved')).toHaveValue('1.4');
});

test('a row shows where its ground lies on the map, one class at a time, without touching the rules', async ({ page }) => {
  await openMap(page);
  await openPanel(page);
  const show = (id: string) => row(page, id).locator('[data-legend-show]');
  const overlay = (id: string) => page.waitForResponse(r => new URL(r.url()).pathname === `/assets/maps/${MAP}/legend/${id}.png`, { timeout: 30000 });
  await expect(show('green')).toHaveAttribute('aria-pressed', 'false');
  const [green] = await Promise.all([overlay('green'), show('green').click()]);
  expect(green.status()).toBe(200);
  expect(green.headers()['content-type']).toBe('image/png');
  await expect(show('green')).toHaveAttribute('aria-pressed', 'true');
  // Showing another class replaces the first.
  const [paved] = await Promise.all([overlay('paved'), show('paved').click()]);
  expect(paved.status()).toBe(200);
  await expect(show('paved')).toHaveAttribute('aria-pressed', 'true');
  await expect(show('green')).toHaveAttribute('aria-pressed', 'false');
  // Looking does not change the rules or withdraw a plan.
  await expect(chip(page)).toHaveText('按地图默认');
  expect(await storedLegend(page) ?? []).toEqual([]);
  await show('paved').click();
  await expect(show('paved')).toHaveAttribute('aria-pressed', 'false');
  // A coefficient typed while a class is shown leaves the overlay on.
  await show('green').click();
  await factor(page, 'green').fill('3'); await factor(page, 'green').press('Tab');
  await expect(show('green')).toHaveAttribute('aria-pressed', 'true');
  await expect(chip(page)).toHaveText('已调整 1 项');
});

test('newly added symbol classes accept coefficients and closures and survive reload', async ({ page }) => {
  await openMap(page);
  await openPanel(page);
  await factor(page, 'footpath').fill('1.3');
  await factor(page, 'footpath').blur();
  await expect(factor(page, 'footpath')).toHaveValue('1.3');
  await expect(row(page, 'footpath')).toHaveClass(/changed/);
  await factor(page, 'semi_open').fill('1.4');
  await factor(page, 'semi_open').blur();
  await expect(factor(page, 'semi_open')).toHaveValue('1.4');
  await forbid(page, 'undergrowth').check();
  await expect(forbid(page, 'undergrowth')).toBeChecked();
  await expect(factor(page, 'undergrowth')).toBeDisabled();
  await forbid(page, 'earth_bank').check();
  await expect(forbid(page, 'earth_bank')).toBeChecked();
  await expect(factor(page, 'earth_bank')).toBeDisabled();
  await expect(chip(page)).toHaveText('已调整 4 项');
  const expected = [
    { classId: 'footpath', factor: 1.3 },
    { classId: 'semi_open', factor: 1.4 },
    { classId: 'undergrowth', forbidden: true },
    { classId: 'earth_bank', forbidden: true },
  ];
  expect(await storedLegend(page)).toEqual(expected);
  await page.reload({ waitUntil: 'domcontentloaded' });
  await openPanel(page);
  await expect(factor(page, 'footpath')).toHaveValue('1.3');
  await expect(factor(page, 'semi_open')).toHaveValue('1.4');
  await expect(forbid(page, 'undergrowth')).toBeChecked();
  await expect(forbid(page, 'earth_bank')).toBeChecked();
  expect(await storedLegend(page)).toEqual(expected);
});
