/** How a place's grade response was obtained, in words for the shared-terrain page. */
export interface TransferSummary {
  status: string; used: boolean; reason: string; coefficients: number[]; gradeRange: [number, number];
  tracks: number; observations: number; regions: number;
  validation?: { method: string; regions: number; observations: number; priorError: number; transferError: number; changeFraction: number } | null;
  heldOut?: { observations: number; tracks: number; priorError: number; transferError: number; changeFraction: number; contradicts: boolean };
}
export interface GradeProfile { gradeLearned: boolean; gradeTransferred?: boolean; gradeRange: [number, number]; transfer?: TransferSummary }

const percent = (fraction: number) => `${Math.abs(fraction * 100).toFixed(Math.abs(fraction) < .1 ? 1 : 0)}%`;
const change = (fraction: number) => fraction < 0 ? `误差降低 ${percent(fraction)}` : `误差增加 ${percent(fraction)}`;

function checked(validation: NonNullable<TransferSummary['validation']>) {
  return validation.method === 'leave_one_place_out'
    ? `逐个留出 ${validation.regions} 个地区、${validation.observations} 个移动片段检验：相对参考公式${change(validation.changeFraction)}`
    : `目前只有一个地区有足够记录，按记录分组留出 ${validation.observations} 个移动片段检验：相对参考公式${change(validation.changeFraction)}；尚未在其他地区检验`;
}

/** One paragraph about the grade response a place uses. */
export function gradeText(profile: GradeProfile): string {
  const range = `${Math.round(profile.gradeRange[0] * 100)}% 至 ${Math.round(profile.gradeRange[1] * 100)}%`;
  const transfer = profile.transfer;
  if (profile.gradeLearned) return `已学习坡度 ${range}；范围外延续基础坡度估计。`;
  if (profile.gradeTransferred && transfer) {
    const own = transfer.heldOut ? `用本地 ${transfer.heldOut.tracks} 条记录的 ${transfer.heldOut.observations} 个片段对照，${change(transfer.heldOut.changeFraction)}。` : '本地还没有可对照的记录。';
    return `本地坡度记录不足，采用各地区共 ${transfer.tracks} 条记录学到的坡度响应（${range}，范围外延续基础估计）。${transfer.validation ? checked(transfer.validation) + '。' : ''}${own}`;
  }
  if (transfer?.reason === 'local_recordings_disagree' && transfer.heldOut)
    return `坡度变化的独立记录不足。其他地区的坡度响应与本地 ${transfer.heldOut.tracks} 条记录明显不符（${change(transfer.heldOut.changeFraction)}），因此仍用基础估计。`;
  if (transfer?.reason === 'not_validated')
    return `坡度变化的独立记录不足。其他地区的坡度响应${transfer.validation ? `在留出检验中未优于参考公式（${change(transfer.validation.changeFraction)}）` : '尚无法检验'}，坡度仍用基础估计。`;
  return '坡度变化的独立记录不足，坡度仍用基础估计。';
}
