import type ImageWrapper from 'ol/Image.js';
import type { MapState } from './types';
import { mapAssetUrl, onWorkbenchReset, workbenchScope } from './workbench.ts';

const MAX_BYTES = 96 * 1024 * 1024;
const MAX_ENTRIES = 250;
const WEBP_ARTIFACT = /^(?:overlay\.png|working\.jpg|place-[1-6]\.png)$/;

interface CacheEntry {
  blobUrl: string;
  size: number;
  image?: HTMLImageElement;
  imagePromise?: Promise<HTMLImageElement>;
}

const entries = new Map<string, CacheEntry>();
const inflight = new Map<string, Promise<CacheEntry>>();
let totalBytes = 0;
let generation = 0;
let webpSupported: boolean | null = null;

export function supportsWebp(): boolean {
  if (webpSupported !== null) return webpSupported;
  if (typeof document === 'undefined') return (webpSupported = false);
  try {
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = 1;
    webpSupported = canvas.toDataURL('image/webp').startsWith('data:image/webp');
  } catch {
    webpSupported = false;
  }
  return webpSupported;
}

/** Stable key for a map raster's actual bytes across metadata-only edits.
 *
 * Renaming or confirming controls increments `state.version`, while the
 * immutable artifact paths under `derived/<uuid>/` and `sourceHash` remain
 * unchanged until a processing/registration/terrain job replaces them.
 */
export function mapAssetKey(state: MapState, name: string): string {
  const scope = workbenchScope() ?? 'anon';
  const artifacts = state.artifacts;
  let token: string;
  if (name === 'original') {
    token = state.sourceHash || `v:${state.version}`;
  } else if (name === 'working.jpg') {
    token = artifacts?.['working.jpg'] ?? (state.sourceHash || `v:${state.version}`);
  } else if (name.startsWith('sheet-photos/')) {
    token = artifacts?.['sheet-photos.zip'] ?? (state.sourceHash || `v:${state.version}`);
  } else if (name === 'overlay.png' || name === 'terrain-warp.png') {
    const base = artifacts?.[name] ?? `v:${state.version}`;
    const extent = state.extent ? state.extent.join(',') : '';
    token = `${base}@${extent}`;
  } else if (artifacts && name in artifacts) {
    token = artifacts[name];
  } else {
    token = `v:${state.version}`;
  }
  return `${scope}|${state.assetId}|${name}|${token}`;
}

/** Asset URL with compact WebP transport for large raster display images. */
export function mapImageUrl(state: MapState, name: string, versioned = true): string {
  const url = mapAssetUrl(state, name, versioned);
  if (!WEBP_ARTIFACT.test(name) || !supportsWebp()) return url;
  return `${url}${url.includes('?') ? '&' : '?'}fmt=webp`;
}

export function releaseOverlayUrl(releaseId: string): string {
  return `/api/releases/${encodeURIComponent(releaseId)}/overlay.png${supportsWebp() ? '?fmt=webp' : ''}`;
}

function touch(key: string, entry: CacheEntry): CacheEntry {
  entries.delete(key);
  entries.set(key, entry);
  return entry;
}

function evict() {
  while (entries.size > MAX_ENTRIES || (totalBytes > MAX_BYTES && entries.size > 1)) {
    const oldest = entries.keys().next().value;
    if (oldest === undefined) break;
    const entry = entries.get(oldest)!;
    entries.delete(oldest);
    totalBytes = Math.max(0, totalBytes - entry.size);
    const url = entry.blobUrl;
    // Delay revocation briefly so any element mid-paint finishes reading it.
    setTimeout(() => URL.revokeObjectURL(url), 30000);
  }
}

export function clearAssetCache() {
  generation++;
  inflight.clear();
  for (const entry of entries.values()) URL.revokeObjectURL(entry.blobUrl);
  entries.clear();
  totalBytes = 0;
}

onWorkbenchReset(clearAssetCache);

function loadEntry(key: string, url: string): Promise<CacheEntry> {
  const hit = entries.get(key);
  if (hit) return Promise.resolve(touch(key, hit));
  const pending = inflight.get(key);
  if (pending) return pending;
  const gen = generation;
  const scope = workbenchScope();
  const headers: Record<string, string> = {};
  if (scope !== null) headers['X-DirMap-Workbench'] = scope;
  const task = (async () => {
    const response = await fetch(url, { credentials: 'same-origin', headers });
    if (!response.ok) throw new Error(`图片加载失败 (${response.status})`);
    const blob = await response.blob();
    if (gen !== generation) throw new Error('工作台已切换');
    const existing = entries.get(key);
    if (existing) return touch(key, existing);
    const entry: CacheEntry = { blobUrl: URL.createObjectURL(blob), size: blob.size };
    entries.set(key, entry);
    totalBytes += entry.size;
    evict();
    return entry;
  })();
  inflight.set(key, task);
  void task.finally(() => { if (inflight.get(key) === task) inflight.delete(key); });
  return task;
}

export function peekAssetUrl(key: string): string | null {
  const hit = entries.get(key);
  return hit ? touch(key, hit).blobUrl : null;
}

export async function loadAssetUrl(key: string, url: string): Promise<string> {
  return (await loadEntry(key, url)).blobUrl;
}

export function peekCachedImage(key: string): HTMLImageElement | null {
  const hit = entries.get(key);
  if (!hit?.image || !hit.image.complete || !hit.image.naturalWidth) return null;
  touch(key, hit);
  return hit.image;
}

function decodeImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => {
      if (typeof image.decode === 'function') image.decode().then(() => resolve(image), () => resolve(image));
      else resolve(image);
    };
    image.onerror = () => reject(new Error('图片解码失败'));
    image.src = src;
  });
}

export async function loadCachedImage(key: string, url: string): Promise<HTMLImageElement> {
  const entry = await loadEntry(key, url);
  if (entry.image && entry.image.complete && entry.image.naturalWidth) return entry.image;
  if (!entry.imagePromise) {
    const gen = generation;
    entry.imagePromise = decodeImage(entry.blobUrl).then(image => {
      if (gen === generation) entry.image = image;
      return image;
    }, error => {
      entry.imagePromise = undefined;
      throw error;
    });
  }
  return entry.imagePromise;
}

/** OpenLayers `ImageStatic` loader backed by the session cache while keeping
 * `source.getUrl()` equal to the server asset URL. */
export function cachedImageLoadFunction(cacheKey: string) {
  return (imageWrapper: ImageWrapper, src: string) => {
    const img = imageWrapper.getImage() as HTMLImageElement;
    const existing = peekAssetUrl(cacheKey);
    if (existing) {
      img.src = existing;
      return;
    }
    void loadAssetUrl(cacheKey, src).then(
      blobUrl => { img.src = blobUrl; },
      () => { img.dispatchEvent(new Event('error')); },
    );
  };
}
