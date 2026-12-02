"""Check, on real tracks, what one place's recordings may teach another.

Reads a data directory (tracks, terrain models and registered maps) without
changing it: models are refitted in a temporary copy. The report keeps only
aggregate numbers, no positions or times of anybody's recording.

    python3 -B tools/verify_transfer.py --data-dir <copy of the server data> --output evidence/runtime/cross-region-transfer.json
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    source = args.data_dir.resolve()
    if not (source/'elevation'/'tracks.json').is_file():
        raise SystemExit('数据目录中没有共享轨迹（elevation/tracks.json）')
    with tempfile.TemporaryDirectory(prefix='dirmap-transfer-') as temporary:
        data = Path(temporary)/'data'
        data.mkdir()
        shutil.copytree(source/'elevation', data/'elevation')
        for entry in source.iterdir():
            if entry.name != 'elevation':
                os.symlink(entry, data/entry.name)  # maps are only read
        os.environ['DIRMAP_DATA_DIR'] = str(data)
        os.environ['DIRMAP_CACHE_DIR'] = str(Path(temporary)/'cache')
        import numpy as np
        from dirmap import elevation, service, store, travel, travel_model
        catalogue, built = elevation.catalogue(), elevation.models()
        elevation.follow_place_names(built)
        tracks = []
        for record in elevation.contributing(catalogue['tracks']):
            with np.load(elevation.root()/'tracks'/(record['id']+'.npz'), allow_pickle=False) as arrays:
                tracks.append({**record, 'points': arrays['points'], 'times': arrays['times'] if 'times' in arrays.files else None,
                               'breaks': arrays['breaks'] if 'breaks' in arrays.files else np.array([0], np.int32)})
        started = time.perf_counter()
        refs, shared = travel.rebuild(tracks, built['regions'], [], lambda p, m: print(f'{p}% {m}', flush=True))
        elapsed = time.perf_counter()-started
        names = {region['id']: region['name'] for region in built['regions']}
        report = {'schema': travel.SCHEMA, 'transferSchema': shared['schema'],
                  'scope': '用已有轨迹检验：留出一个地区，用其余地区的记录学习坡度响应，再预测该地区的记录；'
                           '误差为同一配速阶段内对数配速的平均绝对残差。图例类别只统计两侧 8 m 内几乎全为同一类地面的移动片段。'
                           '这是对已有记录的留出检验，不是现场计时验收。',
                  'tracks': len(tracks), 'timedTracks': sum(bool(t.get('timedPointCount')) for t in tracks),
                  'regions': len(built['regions']), 'registeredSheets': shared['sheets'], 'elapsedSec': round(elapsed, 1),
                  'grade': {}, 'places': [], 'legendClasses': shared['classes'], 'learnedLegend': shared['legend']}
        for mode, grade in shared['grade'].items():
            report['grade'][mode] = {**{key: grade[key] for key in ('status', 'coefficients', 'priorCoefficients', 'gradeRange', 'tracks', 'observations', 'regions', 'validation')},
                                     'heldOut': [{**item, 'region': names[item['regionId']]} for item in grade['heldOut']]}
        for ref in refs:
            profiles = {}
            for mode, profile in ref['profiles'].items():
                profiles[mode] = {'status': profile['status'], 'tracks': profile['tracks'], 'observations': profile['observations'],
                                  'gradeLearned': profile['gradeLearned'], 'gradeTransferred': bool(profile.get('gradeTransferred')),
                                  'coefficients': [round(value, 3) for value in profile['coefficients']],
                                  'used': profile['transfer']['used'], 'reason': profile['transfer']['reason']}
            report['places'].append({'region': names[ref['regionId']], 'profiles': profiles})
        foot = report['grade']['foot']
        print(f"徒步坡度响应：{foot['status']}，{foot['validation']}")
        for item in foot['heldOut']:
            print(f"  {item['region']}：参考 {item['priorError']:.4f} → 迁移 {item['transferError']:.4f}（{item['changeFraction']:+.1%}，{item['tracks']} 条记录）")
        for place in report['places']:
            print(f"  {place['region']}：{place['profiles']['foot']['status']}（{place['profiles']['foot']['reason']}）")
        print('图例类别：', {key: (value['status'], value['tracks'], value['windows']) for key, value in shared['classes'].items()})
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
            print('已写入', args.output)
        # Borrowing must never be claimed without a check that supports it.
        for place in report['places']:
            for mode, profile in place['profiles'].items():
                if profile['gradeTransferred'] and report['grade'][mode]['status'] not in ('validated', 'validated_in_one_place'):
                    raise SystemExit(f"{place['region']} 采用了未通过检验的坡度响应")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
