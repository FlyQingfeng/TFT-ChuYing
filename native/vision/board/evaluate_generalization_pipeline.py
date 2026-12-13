"""Replay frozen slot labels through the client. Only write to a fresh results directory."""
import argparse
import csv
import hashlib
import json
import os
import time
from collections import defaultdict
from pathlib import Path
import numpy as np
import test_frame as client


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def cohort(labels, game, excluded, split='test'):
    frames = defaultdict(dict)
    def add(frame, slot, number, name, label='', crop='', reason=''):
        if slot in frames[frame]:
            raise ValueError((frame, slot))
        zone = 'board' if slot.startswith('R') else 'bench'
        frames[frame][slot] = dict(frame=frame, zone=zone, slot=slot, number=number, name=name,
                                  label=label, crop=crop, excluded=reason)
    for r in read(labels):
        path = Path(r['path'])
        if not (path.name.startswith(f'{game.parent.name}-{game.name}-') or
                (path.is_absolute() and path.resolve().is_relative_to(game.resolve()))):
            raise ValueError(r['path'])
        add(r['frame'], r['slot'], r['number'], r['name'], r['label'], r['predicted'])
    if not frames:
        raise ValueError('No reference slots')
    for r in read(excluded) if excluded else []:
        if r['分区'] == split and r['对局'] == game.name:
            add(r['帧'], r['格位'], r['编号'], r['原标签'], reason=r['原因'])
    return frames


def replay(out, game, groups, pipeline):
    manifest = {}
    for line in (game / 'manifest.jsonl').read_text('utf-8-sig').splitlines():
        if line.strip():
            meta = json.loads(line)
            frame = meta['frameId']
            if frame in manifest:
                raise ValueError(frame)
            manifest[frame] = meta
    rows, timings, other = [], [], []
    for index, frame in enumerate(sorted(groups), 1):
        meta = manifest[frame]
        start = time.perf_counter()
        result = pipeline.analyze(game / meta['image'], out / 'frames' / f'{frame}.jpg', .35, 5)
        elapsed = round((time.perf_counter() - start) * 1000, 1)
        mapped = defaultdict(list)
        for det in result['detections']:
            if det.get('slot'):
                mapped[det['slot']].append(det)
        state = result['fullState'] or {}
        phase = (state.get('phase') or {}).get('value') or meta.get('stageType')
        for d in result['detections']:
            if d.get('slot') not in groups[frame]:
                h = (d.get('heroes') or [{}])[0]
                other.append(dict(frame=frame, slot=d.get('slot'), stage=phase, box=d.get('cropBox'),
                                  source=d.get('source') or 'detector', score=h.get('score'),
                                  prediction=h.get('name'), accepted=int(bool(h) and not d.get('uncertain')),
                                  occupancyChecks=json.dumps(d.get('occupancyChecks', [])),
                             multiViewAccepted=int(bool(d.get('multiViewAccepted'))),
                                  multiView=json.dumps(d.get('multiView', []), ensure_ascii=False),
                                  detectorScore=d.get('score'), nearest=d.get('nearestSlot')))
        timings.append(dict(frame=frame, image=meta['image'], stage=phase, ms=elapsed,
                            recoveryError=result.get('recoveryError'),
                            classifyMs=result['timings']['python']['classifyMs'], error=result['fullStateError'],
                            duplicates=sum(len(ds)-1 for ds in mapped.values()),
                            unscored=len(mapped.keys()-groups[frame].keys()),
                            unassigned=sum(not d.get('slot') for d in result['detections'])))
        for slot, ref in groups[frame].items():
            cell = result[ref['zone']].get(slot, {})
            ds = mapped.get(slot, [])
            d = ds[0] if ds else {}
            heroes = d.get('heroes', [])
            keys = [h['key'] for h in heroes]
            top = heroes[0] if heroes else {}
            accepted = bool(heroes and not d.get('uncertain'))
            label = ref['label']
            rows.append(dict(**ref, stage=phase, detected=int(bool(heroes)),
                             detectorScore=d.get('score'), secondScore=heroes[1]['score'] if len(heroes)>1 else None,
                             margin=round(top['score']-heroes[1]['score'],4) if len(heroes)>1 else None,
                             status=cell.get('status'), bar=int(bool(cell.get('healthBar'))), boxes=len(ds),
                             source=d.get('source') or ('detector' if ds else ''), box=d.get('cropBox'),
                             prediction=top.get('name'), key=top.get('key'), score=top.get('score'),
                             occupancyChecks=json.dumps(d.get('occupancyChecks', [])),
                             multiViewAccepted=int(bool(d.get('multiViewAccepted'))),
                             multiView=json.dumps(d.get('multiView', []), ensure_ascii=False),
                             top5keys=' '.join(keys), hit=int(top.get('key') == label) if label else None,
                             top5=int(label in keys) if label else None, accepted=int(accepted),
                             uncertain=int(bool(heroes) and not accepted)))
        if index % 10 == 0 or index == len(groups):
            print(index, '/', len(groups), elapsed, 'ms', flush=True)
    write(out / 'slots.csv', rows)
    write(out / 'frames.csv', timings)
    if other:
        write(out / 'other.csv', other)
    return rows, timings


def summarize(rows):
    n = len(rows)
    found, hit, five, auto = [sum(r[k] or 0 for r in rows) for k in ('detected','hit','top5','accepted')]
    correct = sum(r['accepted'] and r['hit'] == 1 for r in rows)
    def ratio(a, b):
        return f'{a}/{b} ({a/b:.2%})' if b else '—'
    return dict(count=n, recall=ratio(found,n), missed=n-found, top1=ratio(hit,n), top5=ratio(five,n),
                classifiedTop1=ratio(hit,found), coverage=ratio(auto,n), precision=ratio(correct,auto),
                correctAuto=ratio(correct,n), uncertain=found-auto, wrongAuto=auto-correct)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('run', 'game', 'out'):
        p.add_argument('--'+arg, type=Path, required=True)
    p.add_argument('--labels', type=Path, help='Single-match frozen CSV (default: test.csv)')
    p.add_argument('--split', choices=('val','test','extra'), default='test')
    p.add_argument('--excluded', type=Path)
    p.add_argument('--recovery', action='store_true', help='Frozen S19 candidate only')
    p.add_argument('--multiview', action='store_true', help='Opt-in stable crop confirmation for uncertain detections')
    a = p.parse_args()
    if a.multiview and not a.recovery:
        p.error('--multiview requires --recovery')
    os.environ['TFT_S19_RECOVERY'] = '1' if a.recovery else '0'
    os.environ['TFT_S19_MULTIVIEW'] = '1' if a.multiview else '0'
    model = (a.run / 'candidate').resolve()
    hashes = {name: hashlib.sha256((model / name).read_bytes()).hexdigest()
              for name in ('heroes.onnx','heroes.labels.json')}
    labels = a.labels or a.run / f'{a.split}.csv'
    groups = cohort(labels, a.game, a.excluded, a.split)
    os.environ['TFT_REVIEW_MODEL'] = str(model)
    os.environ.pop('TFT_BASELINE', None)
    pilot, full = client.find_board_pilot(None), client.find_full_state(None)
    if not pilot or not full:
        raise RuntimeError('Both client executables are required')
    a.out.mkdir(parents=True, exist_ok=False)
    pipeline = client.Pipeline(pilot, full)
    try:
        rows, timings = replay(a.out, a.game.resolve(), groups, pipeline)
    finally:
        pipeline.close()
    valid = [r for r in rows if r['label']]
    report = dict(policySHA256=hashlib.sha256(Path(__file__).with_name('candidate_recovery.py').read_bytes()).hexdigest(),
                  pipelineSHA256=hashlib.sha256(Path(client.__file__).read_bytes()).hexdigest(),
                  recovery=a.recovery, multiview=a.multiview,
                  reviewed=sum(r['multiView'] != '[]' for r in valid),
                  promoted=sum(r['multiViewAccepted'] for r in valid),
                  recoveryErrors=sum(bool(t['recoveryError']) for t in timings),
                  unassigned=sum(t['unassigned'] for t in timings), game=a.game.name, split=a.split, labels=str(labels), hashes=hashes, pilot=str(pilot), full=str(full), frames=len(timings),
                  errors=sum(bool(t['error']) for t in timings), duplicates=sum(t['duplicates'] for t in timings),
                  unscored=sum(t['unscored'] for t in timings), all=summarize(valid), exclusions={})
    for field in ('zone', 'stage', 'source', 'name'):
        report[field] = {k:summarize([r for r in valid if r[field] == k]) for k in dict.fromkeys(r[field] for r in valid)}
    for reason in sorted(set(r['excluded'] for r in rows if r['excluded'])):
        subset = [r for r in rows if r['excluded'] == reason]
        report['exclusions'][reason] = dict(count=len(subset), detected=sum(r['detected'] for r in subset),
                                            accepted=sum(r['accepted'] for r in subset))
    for key in ('ms', 'classifyMs'):
        v = [t[key] for t in timings]
        report[key] = dict(mean=float(np.mean(v)), p50=float(np.median(v)), p95=float(np.percentile(v,95)))
    (a.out / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), 'utf8')
    print({k:v for k,v in report.items() if k not in ('name','hashes')})


if __name__ == '__main__':
    main()
