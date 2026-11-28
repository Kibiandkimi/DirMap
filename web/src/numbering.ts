import type { Control, SheetPhoto } from './types';

/** "51–54、56" for a run of numbers; other labels are listed as they are. */
function listed(labels: string[]) {
  const numbers = labels.filter(label => /^\d+$/.test(label)).map(Number).sort((a, b) => a - b);
  const parts: string[] = [];
  for (let i = 0; i < numbers.length;) {
    let j = i;
    while (j + 1 < numbers.length && numbers[j + 1] === numbers[j] + 1) j++;
    parts.push(j - i >= 2 ? `${numbers[i]}–${numbers[j]}` : numbers.slice(i, j + 1).join('、'));
    i = j + 1;
  }
  return [...parts, ...labels.filter(label => !/^\d+$/.test(label))].join('、');
}

/**
 * What the sheet's own numbering says is still missing after recognition.
 *
 * The numbers beside the circles and on the reference photos are one list
 * printed twice, so a number that is skipped, a photo without a target and a
 * target without a photo each name exactly what to look at. Nothing is
 * reported when the count comes out.
 */
export function numberingNotes(controls: Pick<Control, 'id' | 'label' | 'role' | 'state'>[],
  photos: Pick<SheetPhoto, 'label' | 'controlId'>[] = []): string[] {
  const targets = controls.filter(c => (c.role ?? 'control') === 'control' && c.state !== 'rejected');
  const unread = targets.filter(c => c.label.startsWith('待核'));
  const numbers = targets.map(c => c.label).filter(label => /^\d+$/.test(label)).map(Number);
  const notes: string[] = [];
  if (numbers.length >= 3 && numbers.length + unread.length === targets.length) {
    const present = new Set(numbers), skipped: string[] = [];
    for (let n = Math.min(...numbers) + 1; n < Math.max(...numbers); n++) if (!present.has(n)) skipped.push(String(n));
    // A course numbered in two blocks is not a sheet with half its targets lost.
    if (skipped.length && skipped.length <= numbers.length) notes.push(`编号 ${listed(skipped)} 没有识别到，图上若有请在“原图校核”中补上`);
  }
  if (unread.length) notes.push(`${unread.length} 个目标圈的编号没有读出`);
  if (photos.length) {
    const orphans = photos.filter(p => p.label && !p.controlId).map(p => p.label!);
    const blank = photos.filter(p => !p.label).length;
    const pictured = new Set(photos.map(p => p.controlId).filter(Boolean));
    const bare = targets.filter(c => !pictured.has(c.id) && !c.label.startsWith('待核')).map(c => c.label);
    if (orphans.length) notes.push(`参考照片 ${listed(orphans)} 没有对应的目标`);
    if (blank) notes.push(`${blank} 张参考照片的编号没有读出`);
    if (bare.length) notes.push(`目标 ${listed(bare)} 没有参考照片`);
  }
  return notes;
}
