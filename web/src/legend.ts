import type { LegendClass, LegendRule, LegendTable } from './types';

/** Names for a stored plan, which has no table of its sheet any more. */
export const LEGEND_LABELS: Record<string, string> = {
  paved: '铺装地面与道路', footpath: '小径', open: '开阔地（黄色）', semi_open: '稀树空旷地', white: '白色区域',
  undergrowth: '矮植被', green: '浅绿植被', green2: '中绿植被', green3: '浓绿植被',
  earth_bank: '土崖（土坎）', stairs: '台阶', lower: '架空层与有顶通道', other: '其他可通行地面',
};
const ORDER = Object.keys(LEGEND_LABELS);
const DEFAULTS: Record<string, number> = {
  paved: 1, footpath: 1, open: 1, semi_open: 1, white: 1,
  undergrowth: 1.5, green: 1.5, green2: 1.5, green3: 1.5,
  earth_bank: 2, stairs: 1.7, lower: 1, other: 1,
};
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
  const adjustable = (table?.classes ?? []).filter(c => c.adjustable);
  const allowed = new Set([...ORDER, ...adjustable.map(c => c.id)]);
  const order = [...ORDER, ...adjustable.map(c => c.id).filter(id => !(id in LEGEND_LABELS))];
  const defaults = { ...DEFAULTS, ...Object.fromEntries(adjustable.map(c => [c.id, baselineFactor(c, useLearned)])) };
  const chosen = new Map<string, LegendRule>();
  for (const rule of rules as LegendRule[]) {
    if (!rule || typeof rule.classId !== 'string' || !allowed.has(rule.classId) || chosen.has(rule.classId)) continue;
    if (rule.forbidden === true) { chosen.set(rule.classId, { classId: rule.classId, forbidden: true }); continue; }
    const factor = round(Number(rule.factor));
    if (!Number.isFinite(factor) || factor < LEGEND_MIN || factor > LEGEND_MAX || factor === defaults[rule.classId]) continue;
    chosen.set(rule.classId, { classId: rule.classId, factor });
  }
  return order.filter(id => chosen.has(id)).map(id => chosen.get(id)!);
}

function labelOf(classId: string, table?: LegendTable | null): string {
  return LEGEND_LABELS[classId] ?? table?.classes.find(c => c.id === classId)?.label ?? classId;
}

export function describeLegendRules(rules: LegendRule[] | undefined, table?: LegendTable | null): string {
  return cleanLegendRules(rules, table).map(rule => rule.forbidden ? `${labelOf(rule.classId, table)}禁行` : `${labelOf(rule.classId, table)} ×${rule.factor}`).join('、');
}

/** What a student has to know: the ground this course was told to stay off. */
export function closedLegendText(rules: LegendRule[] | undefined, table?: LegendTable | null): string {
  return cleanLegendRules(rules, table).filter(rule => rule.forbidden).map(rule => labelOf(rule.classId, table)).join('、');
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

export function legendSettingsHtml(table: LegendTable | null, rules: LegendRule[], message = '', useLearned = true, shown: string | null = null): string {
  if (!table) return `<p class="muted compact">${escape(message || '识别并配准地图后，可在这里调整各类地面的通行系数。')}</p>`;
  const chosen = new Map(rules.map(rule => [rule.classId, rule]));
  const present = table.classes.filter(row => row.adjustable && (row.pixels > 0 || chosen.has(row.id)));
  const fixed = table.classes.filter(row => !row.adjustable && row.pixels > 0);
  const rows = present.map(row => {
    const rule = chosen.get(row.id);
    const factor = rule?.factor ?? baselineFactor(row, useLearned);
    const learned = learnedNote(row, useLearned);
    const note = [row.symbol, share(row)].filter(Boolean).join(' · ');
    // The name and both controls share one line; what the class looks like
    // on the sheet runs underneath at full width instead of in a narrow column.
    return `<div class="legend-row${rule ? ' changed' : ''}${rule?.forbidden ? ' closed' : ''}" data-legend-class="${escape(row.id)}">
      <i class="legend-swatch" style="background:${escape(row.color)}"></i>
      <span class="legend-name">${escape(row.label)}</span>
      <label class="legend-factor"><span>系数</span><input type="number" inputmode="decimal" min="${table.minFactor}" max="${table.maxFactor}" step="0.1" value="${factor}" ${rule?.forbidden ? 'disabled' : ''} aria-label="${escape(row.label)}通行系数"></label>
      <label class="check-label legend-forbid"><input type="checkbox" ${rule?.forbidden ? 'checked' : ''} aria-label="${escape(row.label)}禁行">禁行</label>
      <small class="legend-note">${escape(note)}${learned ? `<span class="legend-learned">${escape(learned)}</span>` : ''}${row.pixels > 0 ? `<button type="button" class="text-button legend-show" data-legend-show="${escape(row.id)}" aria-pressed="${shown === row.id}">在图上显示</button>` : ''}</small>
    </div>`;
  }).join('');
  return `<p class="muted compact">只影响接下来的规划，不修改地图，已发布的课程也不变。系数是相对平地铺装路面的耗时倍数：1 为正常，2 为慢一倍；勾选“禁行”后路线不经过这类地面。</p>
    <div class="legend-rows">${rows || '<p class="muted compact">这张图没有可调整的地面类别。</p>'}</div>
    <p id="legend-error" class="legend-error danger" role="alert"></p>
    <div class="legend-actions"><button type="button" id="legend-reset" class="text-button" ${rules.length ? '' : 'disabled'}>恢复地图默认</button></div>
    ${fixed.length ? `<p class="muted compact legend-fixed-list">始终禁行：${fixed.map(row => `<span class="legend-fixed"><i class="legend-swatch" style="background:${escape(row.color)}"></i>${escape(row.label)}</span>`).join('')}<span class="legend-fixed-note">确需开放某处时，请到“通行核验”中打开原图修正通行区域。</span></p>` : ''}`;
}

/**
 * Draw the table into `container` and report every change of the rules.
 * `onChange` receives the complete, cleaned rule list.
 *
 * The table is drawn once. A change then updates its own row in place: a
 * redraw would take the keyboard focus away from the field or checkbox the
 * teacher is using, and with it the Tab order.
 */
export function bindLegendSettings(container: HTMLElement, table: LegendTable | null, rules: LegendRule[], onChange: (rules: LegendRule[]) => void,
    message = '', useLearned = true, onShow?: (classId: string | null) => void, shown: string | null = null) {
  let current = cleanLegendRules(rules, table, useLearned);
  container.innerHTML = legendSettingsHtml(table, current, message, useLearned, shown);
  if (!table) return;
  const error = container.querySelector<HTMLElement>('#legend-error')!, reset = container.querySelector<HTMLButtonElement>('#legend-reset')!;
  const rows = Array.from(container.querySelectorAll<HTMLElement>('[data-legend-class]')).map(row => ({
    row, info: table.classes.find(item => item.id === row.dataset.legendClass)!,
    input: row.querySelector<HTMLInputElement>('input[type=number]')!, box: row.querySelector<HTMLInputElement>('input[type=checkbox]')!,
  }));
  type Row = typeof rows[number];
  const ruleOf = (item: Row) => current.find(rule => rule.classId === item.info.id);
  const effective = (item: Row) => ruleOf(item)?.factor ?? baselineFactor(item.info, useLearned);
  /** `settle` also rewrites the number, which must not happen under the cursor. */
  const show = (item: Row, settle: boolean) => {
    const rule = ruleOf(item);
    item.row.classList.toggle('changed', !!rule); item.row.classList.toggle('closed', !!rule?.forbidden);
    item.box.checked = !!rule?.forbidden; item.input.disabled = item.box.checked;
    if (settle) item.input.value = String(effective(item));
  };
  /** The message sits under the row it is about; the list can be longer than a phone screen. */
  const report = (preferred?: Row) => {
    const wrong = preferred?.input.getAttribute('aria-invalid') ? preferred : rows.find(item => item.input.getAttribute('aria-invalid'));
    if (!wrong) { error.textContent = ''; return; }
    wrong.row.append(error);
    error.textContent = `通行系数须在 ${table.minFactor}–${table.maxFactor} 之间，现仍按 ×${effective(wrong)} 规划。`;
  };
  const update = (item: Row, settle: boolean) => {
    const next = changedRule(item.info, item.input.value, item.box.checked, useLearned);
    if (next === 'invalid') { item.input.setAttribute('aria-invalid', 'true'); item.input.setAttribute('aria-describedby', 'legend-error'); report(item); return; }
    item.input.removeAttribute('aria-invalid'); item.input.removeAttribute('aria-describedby');
    const before = JSON.stringify(current);
    current = cleanLegendRules([...current.filter(rule => rule.classId !== item.info.id), ...(next ? [next] : [])], table, useLearned);
    show(item, settle); report();
    reset.disabled = !current.length;
    if (JSON.stringify(current) !== before) onChange(current);
  };
  for (const item of rows) {
    item.input.oninput = () => update(item, false);
    item.input.onchange = () => update(item, true);
    item.box.onchange = () => update(item, true);
    const eye = item.row.querySelector<HTMLButtonElement>('[data-legend-show]');
    if (eye) eye.onclick = () => {
      // One class at a time: the overlay answers "where is this ground".
      const on = eye.getAttribute('aria-pressed') !== 'true';
      for (const other of rows) other.row.querySelector('[data-legend-show]')?.setAttribute('aria-pressed', String(on && other === item));
      onShow?.(on ? item.info.id : null);
    };
  }
  reset.onclick = event => {
    current = [];
    for (const item of rows) { item.input.removeAttribute('aria-invalid'); item.input.removeAttribute('aria-describedby'); show(item, true); }
    report();
    // A disabled button cannot keep the focus. After Enter or Space (a click
    // without a pointer) the keyboard goes on from the top of the list; a tap
    // must not open the phone's keyboard.
    if (event.detail === 0) rows[0]?.input.focus();
    reset.disabled = true;
    onChange(current);
  };
}
