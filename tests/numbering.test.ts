import test from 'node:test';
import assert from 'node:assert/strict';
import { numberingNotes } from '../web/src/numbering.ts';
import type { Control, SheetPhoto } from '../web/src/types.ts';

const target = (label: string, extra: Partial<Control> = {}) => ({ id: 'c' + label, label, role: 'control', state: 'candidate', ...extra }) as Control;
const photo = (label: string | null, controlId: string | null = label && 'c' + label) => ({ label, controlId }) as SheetPhoto;
const range = (from: number, to: number) => Array.from({ length: to - from + 1 }, (_, i) => String(from + i));

test('a sheet whose numbers and photos all pair up needs no note', () => {
  const labels = range(31, 62);
  assert.deepEqual(numberingNotes([...labels.map(l => target(l)), target('起终点', { role: 'start_finish' })], labels.map(l => photo(l))), []);
  assert.deepEqual(numberingNotes(range(1, 12).map(l => target(l))), []);
});

test('skipped numbers, photos without a target and targets without a photo are each named', () => {
  // The sheet that prompted this: seven circles in an old town were dropped and four photos missed.
  const found = [...range(31, 50), '55', ...range(59, 62)];
  const photos = [...range(31, 62).filter(l => !['32', '34', '44', '45'].includes(l))]
    .map(l => photo(l, found.includes(l) ? 'c' + l : null));
  assert.deepEqual(numberingNotes(found.map(l => target(l)), photos), [
    '编号 51–54、56–58 没有识别到，图上若有请在“原图校核”中补上',
    '参考照片 51–54、56–58 没有对应的目标',
    '目标 32、34、44、45 没有参考照片',
  ]);
});

test('unread labels are counted, and a course numbered in two blocks is not reported as half lost', () => {
  const controls = [...range(31, 34).map(l => target(l)), target('待核5'), target('待核9')];
  assert.deepEqual(numberingNotes(controls, [photo(null, null), photo('31')]),
    ['2 个目标圈的编号没有读出', '1 张参考照片的编号没有读出', '目标 32–34 没有参考照片']);
  assert.deepEqual(numberingNotes([...range(1, 5), ...range(101, 105)].map(l => target(l))), []);
  // A rejected candidate is not a target; named targets are listed as they are.
  assert.deepEqual(numberingNotes([target('31'), target('32'), target('33', { state: 'rejected' }), target('水塔')], [photo('31')]),
    ['目标 32、水塔 没有参考照片']);
});
