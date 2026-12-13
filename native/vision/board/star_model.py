"""Separate star badge classifier. Features are computed on the native 14x15 badge."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
MODEL = HERE / 'model/S19/stars.npz'


def badge_box(bar):
    x, y = bar[:2]
    return x-15, y-7, x-1, y+8


def features(im):
    a = np.asarray(im.convert('RGB'), dtype=np.float32) / 255
    # Smooth out subpixel offsets, preserve badge colour and local contrast.
    a = (a[:-1,:-1]+a[1:,:-1]+a[:-1,1:]+a[1:,1:])*.25
    return np.concatenate((a, 2*(a-a.mean(2,keepdims=True))),axis=2).flatten()


class StarModel:
    def __init__(self, path=MODEL):
        with np.load(path) as data:
            self.bank, self.labels = data['bank'], data['labels']

    def predict(self, image, bar):
        left,top,right,bottom = badge_box(bar)
        region = image.crop((left-1,top-1,right+1,bottom+1))
        views = np.array([features(region.crop((i,j,i+14,j+15))) for i in range(3) for j in range(3)])
        dist = np.sqrt(np.mean((views[:,None,:]-self.bank)**2,axis=2)).min(axis=0)
        scores = [float(dist[self.labels==k].min()) for k in range(4)]
        best, second = np.argsort(scores)[:2]
        if not best or scores[best] > .19 or scores[second]-scores[best] < .018:
            return None
        return dict(status='candidate',source='star_badge_classifier',value=int(best),
                    score=round(1-scores[best],4))


def seed(lab):
    gallery = json.loads((lab/'candidate.json').read_text('utf8'))
    bank, labels = [], []
    def add(im,tier):
        bank.append(features(im))
        labels.append(tier)
    for ref in gallery['stars']:
        with Image.open(lab/ref['crop']) as im:
            add(im,ref['tier'])
    # Non-badge regions from the same training HUDs, never from held-out games.
    for ref in gallery['stars']:
        with Image.open(lab/'dataset/train'/f"{ref['row']}-hud.png") as im:
            for x,y in ((17,0),(29,14),(50,14)):
                add(im.crop((x,y,x+14,y+15)),0)
    return bank,labels


def train(lab, output, records=None):
    if lab:
        bank,labels = seed(lab)
    else:
        # The first 36 vectors are the immutable base set. Rebuild the manual part
        # on every run so correcting or removing a label never duplicates a row.
        with np.load(MODEL) as data:
            bank,labels = list(data['bank'][:36]),list(data['labels'][:36])
    review = HERE.parents[2]/'dataset-export/board-review'
    if records is None:
        index = review/'index.jsonl'
        records = [json.loads(line) for line in index.read_text('utf8').splitlines()] if index.exists() else []
    for r in records:
        if r.get('split') == 'train' and r.get('badge') and r.get('star') in (1,2,3):
            with Image.open(review/r['badge']) as im:
                bank.append(features(im))
                labels.append(r['star'])
    np.savez_compressed(output, bank=bank,labels=labels)
    return np.bincount(labels).tolist()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--lab',type=Path)
    parser.add_argument('--output',type=Path,default=HERE.parents[2]/'dataset-export/review-model/stars.npz')
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    print('examples (unknown / 1 / 2 / 3):', train(args.lab,args.output))
