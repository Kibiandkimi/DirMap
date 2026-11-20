import test from 'node:test';
import assert from 'node:assert/strict';
import { orderTracks, trackTime } from '../web/src/track-order.ts';

const track = (id: string, extra: object = {}) => ({ id, name: id, ownerName: 'kibi', createdAt: 100, recordedAt: null as number | null, activity: 'auto', ...extra });
const tracks = [
  track('contours-old', { kind: 'contours', name: '图 2 · 自动等高线', createdAt: 300 }),
  track('uploaded-late-walked-early', { name: '20261009Outdoor walk.gpx', createdAt: 900, recordedAt: 10, activity: 'walk' }),
  track('contours-new', { kind: 'contours', name: '图 1 · 自动等高线', createdAt: 950, ownerName: 'test' }),
  track('ride', { name: '20261110Outdoor cycle(10).gpx', createdAt: 500, recordedAt: 80, activity: 'bicycle', ownerName: 'test' }),
  track('untimed', { name: '20261110Outdoor cycle(2).gpx', createdAt: 50 }),
  track('run', { name: '2026-11-02 20:40:53', createdAt: 400, recordedAt: 60, activity: 'run' }),
];
const ids = (sort?: Parameters<typeof orderTracks>[1]) => orderTracks(tracks, sort).map(t => t.id);

test('contributions list newest recording first, with map contours after the walked tracks', () => {
  assert.equal(trackTime(tracks[1]), 10); assert.equal(trackTime(tracks[4]), 50);
  assert.deepEqual(ids(), ['ride', 'run', 'untimed', 'uploaded-late-walked-early', 'contours-new', 'contours-old']);
  assert.deepEqual(ids('time'), ids());
  // Storage order is left alone.
  assert.equal(tracks[0].id, 'contours-old');
});

test('other sort keys keep the grouping and fall back to recording time', () => {
  // Numbers in names compare as numbers: cycle(2) before cycle(10).
  assert.deepEqual(ids('name'), ['run', 'uploaded-late-walked-early', 'untimed', 'ride', 'contours-new', 'contours-old']);
  assert.deepEqual(ids('activity'), ['run', 'uploaded-late-walked-early', 'ride', 'untimed', 'contours-new', 'contours-old']);
  assert.deepEqual(ids('owner'), ['run', 'untimed', 'uploaded-late-walked-early', 'ride', 'contours-old', 'contours-new']);
});
