"""Appearance matching for bench anvils, before the closed-set champion model."""
from pathlib import Path

import numpy as np
from PIL import Image

KINDS = {'UNKNOWN': '锻造器', 'BASIC': '基础装备锻造器', 'COMPLETED': '成装锻造器',
         'ARTIFACT': '神器装备锻造器', 'SUPPORT': '辅助装锻造器'}


def features(image):
    pixels = np.asarray(image.convert('RGB').resize((28, 30), Image.Resampling.BILINEAR), np.float32)
    # Compare the central silhouette at 25 small offsets to tolerate box jitter.
    windows = np.stack([pixels[y:y+22, x:x+14] for y in range(2, 7) for x in range(5, 10)])
    vectors = windows.reshape(25, -1)
    vectors -= vectors.mean(axis=1, keepdims=True)
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1)


def bench_box(slot, position):
    x = position['x'] + round((int(slot.split('_')[1])-5)*3.3)
    return [x-36, 467, x+37, 546]


class ForgeMatcher:
    def __init__(self):
        with np.load(Path(__file__).parent/'model/S19/forges.npz') as data:
            self.bank = data['bank']
            self.labels = data['labels'].tolist()
        self.cache = {}
        self.refs, self.kinds = self.bank, self.labels

    def load_reviews(self, root, rows, frame):
        # Never use a frame's own correction as independent visual evidence.
        active = {}
        labels = {}
        for row in rows:
            kind = row.get('forgeType')
            if kind not in KINDS or row['frame'] == frame or row.get('split') != 'train':
                continue
            path = root / row['crop']
            try:
                key = (path, path.stat().st_mtime_ns)
                if key not in self.cache:
                    with Image.open(path) as image:
                        self.cache[key] = features(image)[12]
                active[key] = self.cache[key]
                labels[key] = kind
            except OSError:
                continue
        self.cache = active
        self.refs = np.vstack([self.bank, *active.values()])
        self.kinds = self.labels + list(labels.values())

    def match(self, crop):
        scores = (features(crop) @ self.refs.T).max(axis=0)
        best = int(scores.argmax())
        score = float(scores[best])
        if score < .80:
            return None
        # An unspecified reference can establish presence, but cannot veto a
        # matching explicitly labelled subtype from a different screenshot.
        known = max((i for i,k in enumerate(self.kinds) if k != 'UNKNOWN'), key=scores.__getitem__)
        kind = self.kinds[known]
        rival = max((v for v,k in zip(scores,self.kinds) if k not in (kind,'UNKNOWN')),default=0)
        if scores[known] < .89 or scores[known]-rival < .06 or score-scores[known] > .04:
            kind = 'UNKNOWN'
        return dict(type=kind, name=KINDS[kind], similarity=round(score,4), status='candidate')


def build_bank():
    root = Path(__file__).resolve().parents[3]
    crops = root/'dataset-export/units/TFT16_ItemForge'
    # Reviewed cuts only. The raw collection also contains tooltips and empty slots.
    files = [
        'session-20261211-230115-640-002-game-1797001437413-20261211-230400-000031-SLOT_2.png',
        'session-20261211-230115-640-002-game-1797001437413-20261211-230400-000037-SLOT_3.png',
        'session-20261211-230115-640-004-game-1797002858066-20261211-232748-000634-SLOT_5.png',
    ]
    bank = []
    for filename in files:
        with Image.open(crops/filename) as im:
            bank.append(features(im)[12])
    with Image.open(root/'public/resources/debug/tft_window_snapshots/tft_20261211_132635_536.png') as im:
        bank.append(features(im.crop((319,467,392,546)))[12])
    np.savez_compressed(Path(__file__).parent/'model/S19/forges.npz',
                        bank=bank, labels=['BASIC']*3 + ['UNKNOWN'])


if __name__ == '__main__':
    build_bank()
