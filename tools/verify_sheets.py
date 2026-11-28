#!/usr/bin/env python3
"""Recognise every real sheet at hand and compare it with its checked record.

So far each new place has broken something, and a fix for one sheet is only
safe if the others still read the same. The sheets are the teacher's own and
are not in the repository: they are found by content hash among the built-in
images, the local workbenches and `evidence/sheets/` (untracked; put a copy of
a new sheet there). A sheet that is not on this machine is reported as absent,
not as passed.

The record holds what recognition produced when its output was last accepted
for each sheet: the printed numbers, the other course symbols, the reference
cards and where each lies in working pixels. The numbers were compared with
the sheet; the positions are the detector's own. It is a regression reference
for these sheets, not ground truth measured independently and not evidence
about sheets it does not list. `--record` rewrites it from the current output
and should only follow a look at that output.
"""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RECORD = ROOT/'evidence/recognition-sheets.json'


def sheets_at_hand(extra=()):
    from dirmap import store
    folders = [ROOT/'evidence/sheets', *map(Path, extra)]
    paths = [path for folder in folders if folder.is_dir() for path in sorted(folder.iterdir()) if path.is_file()]
    paths += sorted(ROOT.glob('*.jpg'))+sorted(store.DATA.glob('projects/*/source.img'))
    paths += sorted(store.DATA.glob('workspaces/*/projects/*/source.img'))
    found = {}
    for path in paths:
        found.setdefault(hashlib.sha256(path.read_bytes()).hexdigest(), path)
    return found


def recognise(path):
    from dirmap.images import read_map_image
    from dirmap.ocr import label_controls
    from dirmap.vision import analyze
    image, _ = read_map_image(path)
    started = time.perf_counter()
    result = analyze(image, labeler=label_controls)
    controls, photos = result['controls'], result['sheetPhotos']
    linked = {c['id']: c['label'] for c in controls}
    return {'workingSize': [result['width'], result['height']],
            'targets': {c['label']: [round(v, 1) for v in c['pixel']] for c in controls if c.get('role') == 'control'},
            'duplicateNumbers': sorted({c['label'] for c in controls if c.get('role') == 'control'
                                        and sum(o['label'] == c['label'] for o in controls) > 1}),
            'symbols': sorted([c['role'], *(round(v, 1) for v in c['pixel'])] for c in controls if c.get('role') != 'control'),
            'cards': {p['label'] or p['id']: p['pixelBox'] for p in photos},
            'cardsOnTheirTarget': sorted(p['label'] for p in photos if p.get('controlId') and linked[p['controlId']] == p['label']),
            'contours': len(result['contours']), 'blockedFraction': round(float(np.mean(result['blocked'] > 0)), 4),
            'elapsedSec': round(time.perf_counter()-started, 1)}


def overlap(a, b):
    shared = max(0, min(a[2], b[2])-max(a[0], b[0]))*max(0, min(a[3], b[3])-max(a[1], b[1]))
    return shared/max(1, (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-shared)


def differences(expected, actual):
    """What a teacher would notice: numbers, symbols, cards, and anything that moved."""
    found = []
    if expected['workingSize'] != actual['workingSize']:
        return [f"working size {expected['workingSize']} -> {actual['workingSize']}"]
    for kind in ('targets', 'cards'):
        missing, extra = sorted(set(expected[kind])-set(actual[kind])), sorted(set(actual[kind])-set(expected[kind]))
        if missing or extra:
            found.append(f'{kind}: missing {missing}, unexpected {extra}')
    for label, pixel in expected['targets'].items():
        if label in actual['targets'] and np.hypot(*np.subtract(pixel, actual['targets'][label])) > 3:
            found.append(f"target {label} moved {pixel} -> {actual['targets'][label]}")
    for label, box in expected['cards'].items():
        if label in actual['cards'] and overlap(box, actual['cards'][label]) < .95:
            found.append(f"card {label} moved {box} -> {actual['cards'][label]}")
    for key in ('duplicateNumbers', 'cardsOnTheirTarget'):
        if expected[key] != actual[key]:
            found.append(f'{key}: {expected[key]} -> {actual[key]}')
    if len(expected['symbols']) != len(actual['symbols']) or any(
            a[0] != b[0] or np.hypot(a[1]-b[1], a[2]-b[2]) > 3 for a, b in zip(expected['symbols'], actual['symbols'])):
        found.append(f"symbols: {expected['symbols']} -> {actual['symbols']}")
    if expected['contours'] != actual['contours'] or abs(expected['blockedFraction']-actual['blockedFraction']) > .002:
        found.append(f"terrain: {expected['contours']} contours, {expected['blockedFraction']} blocked -> "
                     f"{actual['contours']}, {actual['blockedFraction']}")
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', action='store_true', help='Rewrite the record from the current output, after checking it against the sheets')
    parser.add_argument('--name', action='append', help='Only this sheet of the record (repeatable); with --record, also the name of a new sheet')
    parser.add_argument('--add', type=Path, help='With --record and one --name: a sheet not yet in the record')
    parser.add_argument('--sheets', action='append', default=[], help='Another folder to look for the sheets in')
    parser.add_argument('--output', type=Path, default=ROOT/'evidence/runtime/recognition-sheets.json')
    args = parser.parse_args()
    from dirmap.service import implementation_signature
    record = json.loads(RECORD.read_text()) if RECORD.exists() else {'sheets': []}
    at_hand = sheets_at_hand(args.sheets)
    if args.add:
        assert args.record and args.name and len(args.name) == 1, '--add needs --record and one --name'
        digest = hashlib.sha256(args.add.read_bytes()).hexdigest()
        at_hand.setdefault(digest, args.add)
        if all(sheet['sha256'] != digest for sheet in record['sheets']):
            record['sheets'].append({'name': args.name[0], 'sha256': digest})
    report = {'checkedAt': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'scope': __doc__,
              'implementationSignature': implementation_signature(), 'cases': []}
    for sheet in record['sheets']:
        if args.name and sheet['name'] not in args.name:
            continue
        path = at_hand.get(sheet['sha256'])
        if path is None:
            report['cases'].append({'sheet': sheet['name'], 'state': 'absent'})
            print(sheet['name'], 'is not on this machine', flush=True)
            continue
        actual = recognise(path)
        elapsed = actual.pop('elapsedSec')
        changed = [] if args.record or 'recognised' not in sheet else differences(sheet['recognised'], actual)
        if args.record:
            sheet['recognised'] = actual
        report['cases'].append({'sheet': sheet['name'], 'state': 'recorded' if args.record else 'changed' if changed else 'same',
                                'differences': changed, 'targets': len(actual['targets']), 'cards': len(actual['cards']),
                                'elapsedSec': elapsed})
        print(sheet['name'], f"{len(actual['targets'])} targets, {len(actual['symbols'])} other symbols, {len(actual['cards'])} cards;",
              'recorded' if args.record else 'CHANGED' if changed else 'same', f'({elapsed} s)', flush=True)
        for line in changed:
            print('   ', line, flush=True)
    report['peakRssMiB'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    report['absent'] = [case['sheet'] for case in report['cases'] if case['state'] == 'absent']
    report['allSheetsAtHandUnchanged'] = all(case['state'] != 'changed' for case in report['cases'])
    if args.record:
        RECORD.write_text(json.dumps(record, ensure_ascii=False, indent=1)+'\n')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(args.output, flush=True)
    assert report['allSheetsAtHandUnchanged'], 'Recognition changed on a recorded sheet; see the differences above'


if __name__ == '__main__':
    main()
