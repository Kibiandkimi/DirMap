import type { LegendClass, LegendRule, LegendTable } from './types';

/** Names for a stored plan, which has no table of its sheet any more. */
export const LEGEND_LABELS: Record<string, string> = {
  paved: '铺装地面与道路', open: '开阔地（黄色）', white: '白色区域', green: '浅绿植被', green2: '中绿植被', green3: '浓绿植被',
  stairs: '台阶', lower: '架空层与有顶通道', other: '其他可通行地面',
};
const ORDER = Object.keys(LEGEND_LABELS);
const DEFAULTS: Record<string, number> = { paved: 1, open: 1, white: 1, green: 1.5, green2: 1.5, green3: 1.5, stairs: 1.7, lower: 1, other: 1 };
export const LEGEND_MIN = .5, LEGEND_MAX = 10;

const escape = (text: string) => text.replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]!));
const round = (value: number) => Math.round(value * 100) / 100;

/** The coefficient a plan uses for a class when the teacher sets nothing. */
export function baselineFactor(row: Pick<LegendClass, 'defaultFactor' | 'learned'>, useLearned = true): number {
  return useLearned && row.learned?.status === 'validated' && row.learned.factor != null ? row.learned.factor : row.defaultFactor ?? 1;
}

/** The rules a request carries: valid, in a fixed order, without values the plan would use anyway. */
export function cleanLegendRules(rules: unknown, table?: LegendTable | null, useLearned = true): LegendRule[] {
  if (!Array.isArray(rules)) return [];
  const defaults = { ...DEFAULTS, ...Object.fromEntries((table?.classes ?? []).filter(c => c.adjustable).map(c => [c.id, baselineFactor(c, useLearned)])) };
  const chosen = new Map<string, LegendRule>();
  for (const rule of rules as LegendRule[]) {
    if (!rule || typeof rule.classId !== 'string' || !(rule.classId in LEGEND_LABELS) || chosen.has(rule.classId)) continue;
    if (rule.forbidden === true) { chosen.set(rule.classId, { classId: rule.classId, forbidden: true }); continue; }
    const factor = round(Number(rule.factor));
    if (!Number.isFinite(factor) || factor < LEGEND_MIN || factor > LEGEND_MAX || factor === defaults[rule.classId]) continue;
    chosen.set(rule.classId, { classId: rule.classId, factor });
  }
  return ORDER.filter(id => chosen.has(id)).map(id => chosen.get(id)!);
}

export function describeLegendRules(rules: LegendRule[] | undefined): string {
  return cleanLegendRules(rules).map(rule => rule.forbidden ? `${LEGEND_LABELS[rule.classId]}禁行` : `${LEGEND_LABELS[rule.classId]} ×${rule.factor}`).join('、');
}

/** What a student has to know: the ground this course was told to stay off. */
export function closedLegendText(rules: LegendRule[] | undefined): string {
  return cleanLegendRules(rules).filter(rule => rule.forbidden).map(rule => LEGEND_LABELS[rule.classId]).join('、');
}

/** One row's rule after the teacher changed its number or its checkbox. */
export function changedRule(row: Pick<LegendClass, 'id' | 'defaultFactor' | 'learned'>, text: string, forbidden: boolean, useLearned = true): LegendRule | null | 'invalid' {
  if (forbidden) return { classId: row.id, forbidden: true };
  if (text.trim() === '') return null;
  const factor = round(Number(text));
  if (!Number.isFinite(factor) || factor < LEGEND_MIN || factor > LEGEND_MAX) return 'invalid';
  return factor === baselineFactor(row, useLearned) ? null : { classId: row.id, factor };
}

/** What the recordings say about a class, in a few words under its name. */
export function learnedNote(row: Pick<LegendClass, 'defaultFactor' | 'learned'>, useLearned = true): string {
  const learned = row.learned;
  if (!learned) return '';
  const evidence = `${learned.tracks} 条轨迹、${learned.windows} 段`;
  if (learned.status === 'validated') return useLearned ? `按轨迹学习 ×${learned.factor}（${evidence}，留出检验优于地图的 ×${learned.defaultFactor}）`
    : `轨迹学习为 ×${learned.factor}（${evidence}）；已关闭“从轨迹学习耗时”，按地图 ×${learned.defaultFactor}`;
  if (learned.status === 'confirms_map') return `轨迹与地图系数一致（${evidence}）`;
  if (learned.status === 'not_validated') return `轨迹结果未通过留出检验，沿用地图系数（${evidence}）`;
  return learned.windows ? `轨迹尚不足以学习（${evidence}，至少需 3 条独立轨迹）` : '';
}

function share(row: LegendClass) {
  if (!row.share) return '';
  const percent = row.share * 100;
  return `占可通行地面 ${percent < 1 ? '<1' : Math.round(percent)}%`;
}

export function legendSummary(rules: LegendRule[]): string {
  return rules.length ? `已调整 ${rules.length} 项` : '按地图默认';
}

export function legendSettingsHtml(table: LegendTable | null, rules: LegendRule[], message = '', useLearned = true): string {
  if (!table) return `<p class="muted compact">${escape(message || '识别并配准地图后，可在这里调整各类地面的通行系数。')}</p>`;
  const chosen = new Map(rules.map(rule => [rule.classId, rule]));
  const present = table.classes.filter(row => row.adjustable && (row.pixels > 0 || chosen.has(row.id)));
  const fixed = table.classes.filter(row => !row.adjustable && row.pixels > 0);
  const rows = present.map(row => {
    const rule = chosen.get(row.id);
    const factor = rule?.factor ?? baselineFactor(row, useLearned);
    const note = learnedNote(row, useLearned);
    const learned = note ? `<small class="legend-learned">${escape(note)}</small>` : '';
    return `<div class="legend-row${rule ? ' changed' : ''}${rule?.forbidden ? ' closed' : ''}" data-legend-class="${escape(row.id)}">
      <i class="legend-swatch" style="background:${escape(row.color)}"></i>
      <span class="legend-name">${escape(row.label)}<small>${escape([row.symbol, share(row)].filter(Boolean).join(' · '))}</small>${learned}</span>
      <label class="legend-factor"><span>系数</span><input type="number" inputmode="decimal" min="${table.minFactor}" max="${table.maxFactor}" step="0.1" value="${factor}" ${rule?.forbidden ? 'disabled' : ''} aria-label="${escape(row.label)}通行系数"></label>
      <label class="check-label legend-forbid"><input type="checkbox" ${rule?.forbidden ? 'checked' : ''} aria-label="${escape(row.label)}禁行">禁行</label>
    </div>`;
  }).join('');
  return `<p class="muted compact">只影响接下来的规划，不修改地图，已发布的课程也不变。系数是相对平地铺装路面的耗时倍数：1 为正常，2 为慢一倍；勾选“禁行”后路线不经过这类地面。</p>
    <div class="legend-rows">${rows || '<p class="muted compact">这张图没有可调整的地面类别。</p>'}</div>
    <p id="legend-error" class="muted compact danger" role="alert"></p>
    <div class="legend-actions"><button type="button" id="legend-reset" class="text-button" ${rules.length ? '' : 'disabled'}>恢复地图默认</button></div>
    ${fixed.length ? `<p class="muted compact">始终禁行：${fixed.map(row => `<span class="legend-fixed"><i class="legend-swatch" style="background:${escape(row.color)}"></i>${escape(row.label)}</span>`).join('')}。确需开放某处时，请在“原图 → 通行区域”中修正。</p>` : ''}`;
}

/**
 * Draw the table into `container` and report every change of the rules.
 * `onChange` receives the complete, cleaned rule list.
 */
export function bindLegendSettings(container: HTMLElement, table: LegendTable | null, rules: LegendRule[], onChange: (rules: LegendRule[]) => void, message = '', useLearned = true) {
  let current = cleanLegendRules(rules, table, useLearned);
  const draw = () => {
    container.innerHTML = legendSettingsHtml(table, current, message, useLearned);
    if (!table) return;
    const update = (row: HTMLElement) => {
      const info = table.classes.find(item => item.id === row.dataset.legendClass)!;
      const input = row.querySelector<HTMLInputElement>('input[type=number]')!, box = row.querySelector<HTMLInputElement>('input[type=checkbox]')!;
      const next = changedRule(info, input.value, box.checked, useLearned);
      const error = container.querySelector<HTMLElement>('#legend-error')!;
      if (next === 'invalid') { error.textContent = `通行系数须在 ${table.minFactor}–${table.maxFactor} 之间`; input.setAttribute('aria-invalid', 'true'); return false; }
      error.textContent = ''; input.removeAttribute('aria-invalid');
      current = cleanLegendRules([...current.filter(rule => rule.classId !== info.id), ...(next ? [next] : [])], table, useLearned);
      onChange(current);
      return true;
    };
    container.querySelectorAll<HTMLElement>('[data-legend-class]').forEach(row => {
      const input = row.querySelector<HTMLInputElement>('input[type=number]')!, box = row.querySelector<HTMLInputElement>('input[type=checkbox]')!;
      // Typing must not redraw the row under the cursor; leaving the field does.
      input.oninput = () => { update(row); };
      input.onchange = () => { if (update(row)) draw(); };
      box.onchange = () => { if (update(row)) draw(); };
    });
    container.querySelector<HTMLButtonElement>('#legend-reset')!.onclick = () => { current = []; onChange(current); draw(); };
  };
  draw();
}
