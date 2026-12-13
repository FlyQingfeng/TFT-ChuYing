"""Replay both model sets without reading or writing manual corrections."""
import argparse
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

import test_frame as t


def evaluate(reference, baseline, temp):
    os.environ['TFT_BASELINE'] = '1' if baseline else '0'
    pipe = t.Pipeline(t.find_board_pilot(None), t.find_full_state(None))
    model = pipe.hero_classifier
    stats = Counter()
    try:
        data = t.HERE.parents[2]/'dataset-export'
        for file in (data/'native-recognition/heroes/test').glob('*/*'):
            with t.Image.open(file) as im:
                stats['crops'] += 1
                stats['correct'] += model.topk(im)[0]['key'] == file.parent.name
        original = {r['key'] for r in json.loads(t.HERO_LABELS.read_text('utf8'))}
        for line in (data/'s19-confirmed.jsonl').read_text('utf8').splitlines():
            r = json.loads(line)
            if r['kind'] != 'unit' or r['championId'] in original or r['status'] != 'confirmed':
                continue
            with t.Image.open(data/'units'/r['championId']/Path(r['path']).name) as im:
                stats['newClassTrain'] += 1
                stats['newClassTrainHits'] += model.topk(im)[0]['key'] == r['championId']
        if reference:
            for frame in json.loads(reference.read_text('utf8')):
                path = Path(frame['imagePath'])
                if t.board_review.digest(path) != frame['sha256']:
                    raise ValueError(f'Unexpected frame {path}')
                r = pipe.analyze(path,temp/'out.jpg',.35,5)
                cells = {**r['board'],**r['bench']}
                for k,v in frame['slots'].items():
                    if v.get('star') in (1,2,3):
                        stats['starTotal'] += 1
                        stats['starHits'] += cells[k].get('star',{}).get('value') == v['star']
                    if v.get('name'):
                        stats['heroTotal'] += 1
                        d = next((d for d in r['detections'] if d['slot']==k), None)
                        stats['heroHits'] += bool(d and d['heroes'][0]['name']==v['name'])
    finally:
        pipe.close()
    return dict(stats)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--reference',type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        for old in (True,False):
            print('baseline' if old else 'review',evaluate(args.reference,old,Path(folder)))
