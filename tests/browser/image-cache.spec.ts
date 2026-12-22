import { test, expect } from './fixtures';
import { teachingSheet, openSheet } from './sheet-fixture';

test('checking registration anchors and confirming control numbers do not reload unchanged map images', async ({ page }) => {
  test.setTimeout(90000);
  const requests: { path: string; fmt: string | null; contentType: string }[] = [];
  page.on('response', response => {
    const url = new URL(response.url());
    if (url.pathname.startsWith('/assets/maps/szu-1/')) {
      requests.push({
        path: url.pathname.replace('/assets/maps/szu-1/', ''),
        fmt: url.searchParams.get('fmt'),
        contentType: response.headers()['content-type'] ?? '',
      });
    }
  });
  const count = (name: string) => requests.filter(r => r.path === name).length;

  await page.goto('/');
  await expect(page.locator('.control-row').first()).toBeVisible();
  await expect.poll(() => count('overlay.png')).toBe(1);
  // Real browser requests compact WebP for the large overlay image.
  const overlayReq = requests.find(r => r.path === 'overlay.png')!;
  expect(overlayReq.fmt).toBe('webp');
  expect(overlayReq.contentType).toBe('image/webp');

  // 1. Picking registration anchors repeatedly loads working.jpg once and never loads terrain.png.
  await page.locator('[data-tab="registration"]').click();
  await page.locator('#add-anchor').click();
  await expect(page.locator('.editor-dialog')).toBeVisible();
  await expect.poll(() => count('working.jpg')).toBe(1);
  expect(requests.find(r => r.path === 'working.jpg')!.fmt).toBe('webp');
  expect(count('terrain.png')).toBe(0);
  await page.locator('.editor-dialog [data-close]').click();
  await expect(page.locator('.editor-dialog')).toBeHidden();

  await page.locator('#add-anchor').click();
  await expect(page.locator('.editor-dialog')).toBeVisible();
  await page.waitForTimeout(200);
  expect(count('working.jpg')).toBe(1);
  expect(count('terrain.png')).toBe(0);
  await page.locator('.editor-dialog [data-close]').click();

  // 2. Confirming a control number and saving bumps state.version without reloading overlay.png or working.jpg.
  await page.locator('[data-tab="course"]').click();
  await page.locator('[data-control-edit]').first().click();
  await expect(page.locator('.editor-dialog')).toBeVisible();
  await expect(page.locator('#confirm-control')).toBeVisible();
  await page.locator('#confirm-control').click();
  const saved = page.waitForResponse(r => new URL(r.url()).pathname === '/api/maps/szu-1' && r.request().method() === 'PATCH');
  await page.locator('#save-edits').click();
  expect((await saved).status()).toBe(200);
  await expect(page.locator('.editor-dialog')).toBeHidden();
  await page.waitForTimeout(250);
  expect(count('overlay.png')).toBe(1);

  // Reopening editor on another control after version bump still hits cache (0 extra requests).
  await page.locator('[data-control-edit]').nth(1).click();
  await expect(page.locator('.editor-dialog')).toBeVisible();
  await page.waitForTimeout(200);
  expect(count('working.jpg')).toBe(1);
  expect(count('terrain.png')).toBe(0);

  // 3. Toggling terrain overlay loads terrain.png on demand once and caches it for subsequent opens.
  await page.locator('#editor-terrain').check();
  await expect.poll(() => count('terrain.png')).toBe(1);
  await page.locator('.editor-dialog [data-close]').click();
  await page.locator('[data-control-edit]').first().click();
  await page.locator('#editor-terrain').check();
  await page.waitForTimeout(200);
  expect(count('terrain.png')).toBe(1);
  await page.locator('.editor-dialog [data-close]').click();
});

test('saving reference photo numbers does not reload already fetched sheet photos', async ({ page }) => {
  test.setTimeout(120000);
  const { asset } = await teachingSheet(page);
  const photoRequests: string[] = [];
  page.on('response', response => {
    const url = new URL(response.url());
    if (url.pathname.startsWith(`/assets/maps/${asset.id}/sheet-photos/`)) {
      photoRequests.push(url.pathname);
    }
  });
  try {
    await openSheet(page, asset.id);
    await page.locator('#sheet-photo-album').click();
    await expect(page.locator('.sheet-photo-card')).toHaveCount(3);
    await expect.poll(() => photoRequests.length).toBe(3);
    const beforeSave = photoRequests.length;

    await page.locator('.sheet-photo-card').first().click();
    await expect(page.locator('.sheet-photo-view img')).toBeVisible();
    await expect.poll(() => page.locator('.sheet-photo-view img').evaluate((img: HTMLImageElement) => img.naturalWidth)).toBeGreaterThan(0);

    const patched = page.waitForResponse(r => new URL(r.url()).pathname.startsWith(`/api/maps/${asset.id}/sheet-photos/`) && r.request().method() === 'PATCH');
    await page.locator('.sheet-photo-label input').fill('88');
    await page.locator('.sheet-photo-label button').click();
    expect((await patched).status()).toBe(200);
    await expect(page.locator('.sheet-photo-dialog h2')).toHaveText('目标 88');

    // Stepping to previous photo and back to the full album must not re-fetch any photo.
    await page.locator('[data-previous]').click();
    await page.locator('[data-album]').click();
    await expect(page.locator('.sheet-photo-card')).toHaveCount(3);
    await page.waitForTimeout(200);
    expect(photoRequests.length).toBe(beforeSave);
    await page.getByRole('button', { name: '关闭参考照片' }).click();
  } finally {
    await page.request.delete(`/api/maps/${asset.id}`);
  }
});
