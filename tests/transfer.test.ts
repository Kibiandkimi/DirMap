import test from 'node:test';
import assert from 'node:assert/strict';
import { gradeText, type GradeProfile, type TransferSummary } from '../web/src/transfer.ts';

const transfer: TransferSummary = { status: 'validated', used: true, reason: 'validated', coefficients: [2.1, .3, 3.6], gradeRange: [-.055, .057],
  tracks: 41, observations: 2083, regions: 4,
  validation: { method: 'leave_one_place_out', regions: 4, observations: 2038, priorError: .1377, transferError: .1251, changeFraction: -.0917 },
  heldOut: { observations: 182, tracks: 2, priorError: .1574, transferError: .1332, changeFraction: -.1538, contradicts: false } };

test('a place says where its grade response comes from and how it was checked', () => {
  const own: GradeProfile = { gradeLearned: true, gradeRange: [-.048, .052], transfer: { ...transfer, used: false, reason: 'learned_here' } };
  assert.equal(gradeText(own), '已学习坡度 -5% 至 5%；范围外延续基础坡度估计。');
  const borrowed = gradeText({ gradeLearned: false, gradeTransferred: true, gradeRange: [-.055, .057], transfer });
  assert.match(borrowed, /采用各地区共 41 条记录学到的坡度响应（-5% 至 6%/);
  assert.match(borrowed, /逐个留出 4 个地区、2038 个移动片段检验：相对参考公式误差降低 9.2%/);
  assert.match(borrowed, /用本地 2 条记录的 182 个片段对照，误差降低 15%/);
  const nowhere = gradeText({ gradeLearned: false, gradeTransferred: true, gradeRange: [-.05, .05], transfer: { ...transfer, heldOut: undefined } });
  assert.match(nowhere, /本地还没有可对照的记录/);
  const single = gradeText({ gradeLearned: false, gradeTransferred: true, gradeRange: [-.05, .05],
    transfer: { ...transfer, status: 'validated_in_one_place', heldOut: undefined, validation: { ...transfer.validation!, method: 'leave_recordings_out', regions: 1 } } });
  assert.match(single, /只有一个地区有足够记录[\s\S]*尚未在其他地区检验/);
});

test('a place that does not borrow says why', () => {
  const disagree = gradeText({ gradeLearned: false, gradeRange: [0, 0], transfer: { ...transfer, used: false, reason: 'local_recordings_disagree',
    heldOut: { ...transfer.heldOut!, changeFraction: .31, contradicts: true } } });
  assert.match(disagree, /与本地 2 条记录明显不符（误差增加 31%）/);
  const unproven = gradeText({ gradeLearned: false, gradeRange: [0, 0], transfer: { ...transfer, used: false, status: 'not_validated', reason: 'not_validated',
    validation: { ...transfer.validation!, changeFraction: .004 } } });
  assert.match(unproven, /未优于参考公式（误差增加 0.4%）/);
  assert.equal(gradeText({ gradeLearned: false, gradeRange: [0, 0] }), '坡度变化的独立记录不足，坡度仍用基础估计。');
  assert.equal(gradeText({ gradeLearned: false, gradeRange: [0, 0], transfer: { ...transfer, used: false, status: 'insufficient_data', reason: 'insufficient_data', validation: null } }),
    '坡度变化的独立记录不足，坡度仍用基础估计。');
});
