"""Legend classes of every recognised local sheet, and whether they survive a worse copy of its image.

The classes come from the stored recognition and the sheet's colours. Each
sheet's image is recompressed, halved, dimmed and given a colour cast, and
classified again against the same recognition: this shows how far the
colour rules depend on one clean export. Reads the data directory only.

    python3 -B tools/verify_legend.py --output evidence/runtime/legend-classes.json
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from dirmap import legend, service, store
from dirmap.vision import read_image


def copies(image):
    recompressed = lambda quality: cv2.imdecode(cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, quality])[1], cv2.IMREAD_COLOR)
    tinted = lambda gains: np.clip(image.astype(np.float32)*np.array(gains), 0, 255).astype(np.uint8)
    half = cv2.resize(image, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
    return {'jpeg55': recompressed(55), 'jpeg35': recompressed(35),
            'halfSize': cv2.resize(half, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR),
            'dim': tinted((.94, .94, .94)), 'creamPaper': tinted((.93, .98, 1.)), 'bluishPaper': tinted((1., .97, .93))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    names = {item['code']: item['id'] for item in legend.CLASSES}
    report = {'schema': legend.SCHEMA, 'scope': '本机已识别的图幅；类别由已存识别结果与原图颜色得出。受损副本只替换图像，识别结果不变，'
              '因此检验的是图例颜色规则本身，不是整条识别流程。一致率按可通行像素计。', 'sheets': []}
    failed = []
    for asset in store.catalog():
        state = store.get_state(asset['id']) if store.valid_project(asset['id']) else None
        if not state or state.get('terrainSchema') != service.TERRAIN_SCHEMA:
            continue
        with np.load(store.artifact_path(state, 'terrain.npz')) as artifact:
            costs = artifact['costs']
            masks = {kind: artifact[kind] for kind in ('paved', 'open_ground', 'stairs', 'lower_level',
                                                       'footpath', 'undergrowth', 'earth_bank') if kind in artifact}
        radii = [c['radiusPx'] for c in state.get('controls', []) if c.get('role', 'control') == 'control' and c.get('radiusPx')]
        radius = float(np.median(radii)) if radii else None
        image = read_image(asset['path'], (state['width'], state['height']))
        original = legend.classify(costs, masks, image, radius=radius)
        walkable = original > 0
        entry = {'assetId': asset['id'], 'name': asset.get('name'), 'sha256': asset['sha256'], 'size': [state['width'], state['height']],
                 'shares': {names[code]: round(float((original == code).sum()/max(1, walkable.sum())), 4) for code in names},
                 'colours': legend.swatches(original, image), 'agreement': {}}
        for name, damaged in copies(image).items():
            agreement = float((legend.classify(costs, masks, damaged, radius=radius)[walkable] == original[walkable]).mean())
            entry['agreement'][name] = round(agreement, 4)
            if agreement < (.98 if name in ('dim', 'creamPaper', 'bluishPaper') else .93):
                failed.append(f"{asset['id']} {name} {agreement:.3f}")
        report['sheets'].append(entry)
        print(asset['id'], entry['shares'], entry['agreement'], flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    if failed:
        print('类别在受损副本上变化过大：', '；'.join(failed))
    return 1 if failed or not report['sheets'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
