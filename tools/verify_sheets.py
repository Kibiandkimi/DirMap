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
    return recognise_image(read_map_image(path)[0])


def recognise_image(image):
    from dirmap.ocr import label_controls
    from dirmap.vision import analyze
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
            # Every ring and card with what was read on it, two alike included; not part of the record.
            'everyTarget': [[c['label'], *c['pixel']] for c in controls if c.get('role') == 'control'],
            'everyCard': [[p['label'], *p['pixelBox']] for p in photos],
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


def damaged(image):
    """The ways a sheet reaches the workbench other than as the original file."""
    import cv2
    def jpeg(picture, quality):
        return cv2.imdecode(cv2.imencode('.jpg', picture, [cv2.IMWRITE_JPEG_QUALITY, quality])[1], cv2.IMREAD_COLOR)
    yield '缩小一半', cv2.resize(image, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA), .5, 0
    yield 'JPEG 55', jpeg(image, 55), 1., 0
    margin = round(max(image.shape[:2])*.1)
    yield '四周加白边', cv2.copyMakeBorder(image, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=(255, 255, 255)), 1., margin
    scale = 1600/max(image.shape[:2])
    if scale < 1:
        yield '长边 1600、JPEG 70', jpeg(cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), 70), scale, 0


def reading(expected, actual, scale, shift):
    """Count what a damaged copy still gets right, by position rather than by label."""
    def moved(values):
        return [v*scale+shift for v in values]
    targets = {'right': 0, 'wrong': [], 'unread': [], 'lost': []}
    spare = list(actual['everyTarget'])
    for label, pixel in expected['targets'].items():
        distance, index = min(((float(np.hypot(*np.subtract(moved(pixel), ring[1:]))), index) for index, ring in enumerate(spare)),
                              default=(np.inf, None))
        if distance > 8:
            targets['lost'].append(label)
            continue
        name = spare.pop(index)[0]
        if name == label:
            targets['right'] += 1
        else:
            targets['unread' if name.startswith('待核') else 'wrong'].append(f'{label}→{name}')
    cards = {'right': 0, 'wrong': [], 'unread': [], 'lost': []}
    left = list(actual['everyCard'])
    for label, box in expected['cards'].items():
        shared, index = max(((overlap(moved(box), card[1:]), index) for index, card in enumerate(left)), default=(0, None))
        if shared < .8:
            cards['lost'].append(label)
            continue
        name = left.pop(index)[0]
        if name == label:
            cards['right'] += 1
        else:
            cards['wrong' if name else 'unread'].append(f'{label}→{name}')
    return {'targets': {**targets, 'notOnTheSheet': [ring[0] for ring in spare]},
            'cards': {**cards, 'notOnTheSheet': [card[0] for card in left]}}


def damage_report(record, at_hand, names):
    """How much of each recorded sheet survives resizing, recompression and a margin.

    Nothing is asserted: a small recompressed copy does lose numbers. The
    counts show where, and whether a change makes them better or worse.
    """
    from dirmap.images import read_map_image
    cases = []
    for sheet in record['sheets']:
        if (names and sheet['name'] not in names) or 'recognised' not in sheet or not sheet['recognised']['targets']:
            continue
        path = at_hand.get(sheet['sha256'])
        if path is None:
            print(sheet['name'], 'is not on this machine', flush=True)
            continue
        image = read_map_image(path)[0]
        for name, picture, scale, shift in damaged(image):
            actual = recognise_image(picture)
            counts = reading(sheet['recognised'], actual, scale, shift)
            cases.append({'sheet': sheet['name'], 'damage': name, 'workingSize': actual['workingSize'], **counts})
            print(sheet['name'], '|', name, '| 目标', {k: v if k == 'right' else len(v) for k, v in counts['targets'].items()},
                  '| 参考照片', {k: v if k == 'right' else len(v) for k, v in counts['cards'].items()}, flush=True)
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--damage', action='store_true', help='Instead of comparing the originals, report how each sheet reads after resizing, recompression and an added margin')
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
    if args.damage:
        report.update(scope=damage_report.__doc__, cases=damage_report(record, at_hand, args.name))
        output = args.output.with_name('recognition-sheets-damaged.json') if args.output.name == 'recognition-sheets.json' else args.output
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
        print(output, flush=True)
        return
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
        del actual['everyTarget'], actual['everyCard']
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
