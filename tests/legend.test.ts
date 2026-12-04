import test from 'node:test';
import assert from 'node:assert/strict';
import { changedRule, cleanLegendRules, describeLegendRules, legendSettingsHtml, legendSummary } from '../web/src/legend.ts';
import type { LegendTable } from '../web/src/types.ts';

const table: LegendTable = { schema: 'legend-coefficients-v1', minFactor: .5, maxFactor: 10, editedPixels: 0, classes: [
  { id: 'paved', label: '铺装地面与道路', symbol: '浅棕色铺装', color: '#f0dcc6', defaultFactor: 1, adjustable: true, pixels: 900, share: .6 },
  { id: 'green', label: '浅绿植被', symbol: '浅绿至中绿', color: '#6bb87f', defaultFactor: 1.5, adjustable: true, pixels: 594, share: .396 },
  { id: 'stairs', label: '台阶', symbol: '台阶', color: '#ebcdb8', defaultFactor: 1.7, adjustable: true, pixels: 6, share: .004 },
  { id: 'lower', label: '架空层与有顶通道', color: '#dad9da', defaultFactor: 1, adjustable: true, pixels: 0, share: 0 },
  { id: 'water', label: '水体', color: '#6cc3ec', adjustable: false, pixels: 40 },
  { id: 'olive', label: '禁入区（橄榄绿）', color: '#a4b419', adjustable: false, pixels: 0 },
] };

test('rules are cleaned into the order and form the server stores', () => {
  const rules = cleanLegendRules([{ classId: 'stairs', forbidden: true }, { classId: 'green', factor: 2.004 }, { classId: 'paved', factor: 1 },
    { classId: 'green', factor: 9 }, { classId: 'water', factor: 2 }, { classId: 'lower', factor: 99 }, null, { classId: 'white', factor: 'x' }], table);
  assert.deepEqual(rules, [{ classId: 'green', factor: 2 }, { classId: 'stairs', forbidden: true }]);
  assert.deepEqual(cleanLegendRules('nonsense'), []);
  assert.deepEqual(cleanLegendRules([{ classId: 'green', factor: 1.5 }]), []);
  assert.equal(describeLegendRules(rules), '浅绿植被 ×2、台阶禁行');
  assert.equal(describeLegendRules(undefined), '');
  assert.equal(legendSummary(rules), '已调整 2 项');
  assert.equal(legendSummary([]), '按地图默认');
  const symbols = cleanLegendRules([{ classId: 'earth_bank', forbidden: true }, { classId: 'undergrowth', factor: 2.5 },
    { classId: 'footpath', factor: 1.2 }, { classId: 'semi_open', factor: 1 }, { classId: 'earth_bank', factor: 2 }]);
  assert.deepEqual(symbols, [{ classId: 'footpath', factor: 1.2 }, { classId: 'undergrowth', factor: 2.5 }, { classId: 'earth_bank', forbidden: true }]);
  assert.equal(describeLegendRules(symbols), '小径 ×1.2、矮植被 ×2.5、土崖（土坎）禁行');
  // An adjustable class introduced by the server still works even before a client reloads its bundle.
  const future: LegendTable = { ...table, classes: [...table.classes,
    { id: 'marsh', label: '沼泽', color: '#6cc3ec', defaultFactor: 2.5, adjustable: true, pixels: 120, share: .05 }] };
  assert.deepEqual(cleanLegendRules([{ classId: 'marsh', factor: 4 }], future), [{ classId: 'marsh', factor: 4 }]);
  assert.deepEqual(cleanLegendRules([{ classId: 'marsh', forbidden: true }], future), [{ classId: 'marsh', forbidden: true }]);
  assert.equal(describeLegendRules([{ classId: 'marsh', forbidden: true }], future), '沼泽禁行');
});

test('a row turns into a rule, back into the default, or an error', () => {
  const green = table.classes[1];
  assert.deepEqual(changedRule(green, '3', false), { classId: 'green', factor: 3 });
  assert.deepEqual(changedRule(green, '3', true), { classId: 'green', forbidden: true });
  assert.equal(changedRule(green, '1.5', false), null);
  assert.equal(changedRule(green, '', false), null);
  assert.equal(changedRule(green, '0.2', false), 'invalid');
  assert.equal(changedRule(green, 'abc', false), 'invalid');
});

test('the panel lists only ground the sheet has, marks changes and names what stays closed', () => {
  const html = legendSettingsHtml(table, [{ classId: 'stairs', forbidden: true }, { classId: 'green', factor: 3 }]);
  assert.match(html, /data-legend-class="paved"/);
  assert.doesNotMatch(html, /data-legend-class="lower"/);
  assert.match(html, /legend-row changed closed" data-legend-class="stairs"/);
  assert.match(html, /data-legend-class="green"[\s\S]*?value="3"/);
  assert.match(html, /占可通行地面 40%/);
  assert.match(html, /占可通行地面 &lt;1%|占可通行地面 <1%/);
  assert.match(html, /始终禁行：[\s\S]*水体/);
  assert.doesNotMatch(html, /橄榄绿/);
  // The name stands alone beside the controls; what the class looks like runs underneath.
  assert.match(html, /<span class="legend-name">浅绿植被<\/span>/);
  assert.match(html, /<small class="legend-note">浅绿至中绿 · 占可通行地面 40%<button type="button" class="text-button legend-show" data-legend-show="green" aria-pressed="false">在图上显示<\/button><\/small>/);
  assert.match(legendSettingsHtml(table, [], '', true, 'green'), /data-legend-show="green" aria-pressed="true"/);
  assert.match(html, /data-legend-class="stairs"[\s\S]*?type="number"[^>]* disabled [\s\S]*?type="checkbox" checked/);
  // The list of closed ground ends without a stray full stop after its last swatch.
  assert.doesNotMatch(html, /<\/span>。/);
  assert.match(html, /请到“通行核验”中打开原图修正通行区域。/);
  const learned = legendSettingsHtml({ ...table, classes: table.classes.map(row => row.id === 'green'
    ? { ...row, learned: { status: 'validated' as const, factor: 1.3, windows: 50, tracks: 5, regions: 2, defaultFactor: 1.5 } } : row) }, []);
  assert.match(learned, /class="legend-note">[^<]*<span class="legend-learned">按轨迹学习 ×1.3（5 条轨迹、50 段/);
  // Ground the sheet lacks has nothing to show on the map.
  assert.doesNotMatch(legendSettingsHtml(table, [{ classId: 'lower', forbidden: true }]), /data-legend-show="lower"/);
  assert.match(legendSettingsHtml(null, []), /识别并配准地图后/);
  assert.match(legendSettingsHtml(table, []), /id="legend-reset" class="text-button" disabled/);
  // A rule for ground the sheet lacks is still shown, so it can be removed.
  assert.match(legendSettingsHtml(table, [{ classId: 'lower', forbidden: true }]), /data-legend-class="lower"/);
});

test('coefficients recordings support become the starting value while the plan learns from tracks', async () => {
  const { baselineFactor, learnedNote } = await import('../web/src/legend.ts');
  const learned: LegendTable = { ...table, classes: table.classes.map(row => row.id === 'green'
    ? { ...row, learned: { status: 'validated', factor: 1.3, windows: 50, tracks: 5, regions: 2, defaultFactor: 1.5 } }
    : row.id === 'stairs' ? { ...row, learned: { status: 'insufficient_data', factor: null, windows: 4, tracks: 1, regions: 1, defaultFactor: 1.7 } } : row) };
  const green = learned.classes[1], stairs = learned.classes[2];
  assert.equal(baselineFactor(green, true), 1.3);
  assert.equal(baselineFactor(green, false), 1.5);
  assert.equal(baselineFactor(stairs, true), 1.7);
  // Asking for the learned value is no rule; asking for the map's own value is one.
  assert.deepEqual(cleanLegendRules([{ classId: 'green', factor: 1.3 }], learned, true), []);
  assert.deepEqual(cleanLegendRules([{ classId: 'green', factor: 1.5 }], learned, true), [{ classId: 'green', factor: 1.5 }]);
  assert.deepEqual(cleanLegendRules([{ classId: 'green', factor: 1.5 }], learned, false), []);
  assert.deepEqual(changedRule(green, '1.5', false, true), { classId: 'green', factor: 1.5 });
  assert.equal(changedRule(green, '1.3', false, true), null);
  assert.match(learnedNote(green, true), /按轨迹学习 ×1.3（5 条轨迹、50 段/);
  assert.match(learnedNote(green, false), /已关闭/);
  assert.match(learnedNote(stairs), /尚不足以学习（1 条轨迹、4 段/);
  assert.equal(learnedNote(table.classes[0]), '');
  const html = legendSettingsHtml(learned, [], '', true);
  assert.match(html, /data-legend-class="green"[\s\S]*?value="1.3"/);
  assert.match(legendSettingsHtml(learned, [], '', false), /data-legend-class="green"[\s\S]*?value="1.5"/);
});
