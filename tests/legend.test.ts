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
  assert.match(legendSettingsHtml(null, []), /识别并配准地图后/);
  assert.match(legendSettingsHtml(table, []), /id="legend-reset" class="text-button" disabled/);
  // A rule for ground the sheet lacks is still shown, so it can be removed.
  assert.match(legendSettingsHtml(table, [{ classId: 'lower', forbidden: true }]), /data-legend-class="lower"/);
});
