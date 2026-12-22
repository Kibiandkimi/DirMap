import test from 'node:test';
import assert from 'node:assert/strict';
import {
  clearAssetCache,
  loadAssetUrl,
  mapAssetKey,
  mapImageUrl,
  peekAssetUrl,
} from '../web/src/asset-cache.ts';
import { setWorkbench } from '../web/src/workbench.ts';
import type { AccountState, MapState } from '../web/src/types.ts';

function account(id: string): AccountState {
  return {
    user: { id, username: id, createdAt: 1, ownsOriginalWorkbench: false },
    original: { claimed: true, tokenRequired: false, hasData: null },
  };
}

function sampleState(overrides: Partial<MapState> = {}): MapState {
  return {
    assetId: 'upload-abc123',
    name: '测试地图',
    width: 2000,
    height: 1500,
    version: 3,
    sourceHash: 'deadbeef01234567',
    artifacts: {
      'working.jpg': 'derived/aaaa/working.jpg',
      'overlay.png': 'derived/bbbb/overlay.png',
      'terrain.png': 'derived/bbbb/terrain.png',
      'terrain-warp.png': 'derived/bbbb/terrain-warp.png',
      'sheet-photos.zip': 'derived/cccc/sheet-photos.zip',
      'place-1.png': 'derived/dddd/place-1.png',
    },
    controls: [],
    edits: [],
    extent: [100, 200, 300, 400],
    reviewed: false,
    registration: null,
    quality: null,
    warnings: [],
    statistics: { buildingCandidates: 0, waterCandidates: 0, controlCandidates: 0, forbiddenPixelFraction: 0 },
    frame: { crs: 'WGS84', origin: [113.93, 22.53] },
    ...overrides,
  };
}

test('mapAssetKey stays stable across version-only edits and changes when artifacts or workbench change', () => {
  setWorkbench(account('teacher-a'));
  const v3 = sampleState({ version: 3 });
  const v4 = sampleState({ version: 4 });

  // Renaming/confirming controls or photo labels increments version without replacing artifacts.
  for (const name of ['working.jpg', 'overlay.png', 'terrain.png', 'terrain-warp.png', 'sheet-photos/p1.jpg', 'place-1.png', 'original']) {
    assert.equal(mapAssetKey(v3, name), mapAssetKey(v4, name), `${name} key should survive version bump`);
  }

  // Re-registering with anchors replaces overlay.png & terrain-warp.png, leaving working.jpg & sheet-photos untouched.
  const reregistered = sampleState({
    version: 5,
    artifacts: { ...v3.artifacts, 'overlay.png': 'derived/eeee/overlay.png', 'terrain-warp.png': 'derived/eeee/terrain-warp.png' },
  });
  assert.notEqual(mapAssetKey(v3, 'overlay.png'), mapAssetKey(reregistered, 'overlay.png'));
  assert.notEqual(mapAssetKey(v3, 'terrain-warp.png'), mapAssetKey(reregistered, 'terrain-warp.png'));
  assert.equal(mapAssetKey(v3, 'working.jpg'), mapAssetKey(reregistered, 'working.jpg'));
  assert.equal(mapAssetKey(v3, 'sheet-photos/p1.jpg'), mapAssetKey(reregistered, 'sheet-photos/p1.jpg'));

  // Extent changes invalidate warped overlays even if artifacts were mocked identically.
  const shifted = sampleState({ version: 5, extent: [101, 200, 301, 400] });
  assert.notEqual(mapAssetKey(v3, 'overlay.png'), mapAssetKey(shifted, 'overlay.png'));

  // A different account workbench produces a distinct cache key.
  setWorkbench(account('teacher-b'));
  assert.notEqual(mapAssetKey(v3, 'working.jpg'), mapAssetKey({ ...v3 }, 'working.jpg').replace('teacher-b', 'teacher-a'));
});

test('loadAssetUrl deduplicates concurrent fetches, reuses cached blobs across version bumps, and clears on workbench switch', async () => {
  clearAssetCache();
  setWorkbench(account('teacher-a'));
  const originalFetch = globalThis.fetch;
  const originalCreate = URL.createObjectURL;
  const originalRevoke = URL.revokeObjectURL;
  let fetchCount = 0;
  let blobId = 0;
  const revoked: string[] = [];

  globalThis.fetch = (async () => {
    fetchCount++;
    await new Promise(resolve => setTimeout(resolve, 10));
    return new Response(new Uint8Array([1, 2, 3, 4]), { status: 200, headers: { 'Content-Type': 'image/webp' } });
  }) as typeof fetch;
  URL.createObjectURL = () => `blob:test-${++blobId}`;
  URL.revokeObjectURL = (url: string) => { revoked.push(url); };

  try {
    const v3 = sampleState({ version: 3 });
    const v4 = sampleState({ version: 4 });
    const key3 = mapAssetKey(v3, 'working.jpg');
    const key4 = mapAssetKey(v4, 'working.jpg');
    assert.equal(key3, key4);

    // Two concurrent callers share one single network request.
    const [a, b] = await Promise.all([
      loadAssetUrl(key3, mapImageUrl(v3, 'working.jpg')),
      loadAssetUrl(key3, mapImageUrl(v3, 'working.jpg')),
    ]);
    assert.equal(a, b);
    assert.equal(fetchCount, 1);

    // After saving control edits (version 3 -> 4), cache hits synchronously with zero network calls.
    assert.equal(peekAssetUrl(key4), a);
    const c = await loadAssetUrl(key4, mapImageUrl(v4, 'working.jpg'));
    assert.equal(c, a);
    assert.equal(fetchCount, 1);

    // Switching account immediately clears cached blobs and revokes object URLs.
    setWorkbench(account('teacher-b'));
    assert.equal(peekAssetUrl(key4), null);
    assert.deepEqual(revoked, [a]);
  } finally {
    clearAssetCache();
    globalThis.fetch = originalFetch;
    URL.createObjectURL = originalCreate;
    URL.revokeObjectURL = originalRevoke;
  }
});
