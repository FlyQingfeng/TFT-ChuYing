"""Fit a new linear head on frozen YOLO features. No test data used for fitting or selection."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper
from PIL import Image
from test_frame import HERO_MODEL, HERO_LABELS, HERE, preprocess, Classifier
from star_model import train as train_stars, StarModel

ROOT = HERE.parents[2] / 'dataset-export'


def rows(path):
    if path.exists():
        for line in path.read_text(encoding='utf8').splitlines():
            yield json.loads(line)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=ROOT / 'review-model')
    parser.add_argument('--bundle', action='store_true', help='Also train stars and compare to active weights')
    args = parser.parse_args()
    def stage(text):
        print('STAGE '+text,flush=True)

    stage('读取标注与训练集')
    index = ROOT / 'board-review' / 'index.jsonl'
    snapshot = index.read_bytes() if index.exists() else b''
    corrections = [json.loads(line) for line in snapshot.decode('utf8').splitlines() if line.strip()]
    args.out.mkdir(parents=True, exist_ok=True)
    data = ROOT / 'native-recognition'
    samples = {s: [] for s in ('train', 'val', 'test')}
    names = {r['key']: r['name'] for r in json.loads(HERO_LABELS.read_text('utf8'))}
    for r in rows(data / 'heroes/manifest.jsonl'):
        samples[r['split']].append((data / r['path'], r['championId']))
    for r in rows(ROOT / 's19-confirmed.jsonl'):
        if r['kind'] == 'unit' and r['status'] == 'confirmed':
            path = ROOT / 'units' / r['championId'] / Path(r['path']).name
            if path.exists():
                samples['train'].append((path, r['championId']))
                names[r['championId']] = r['championName']
    if any(not subset for subset in samples.values()):
        raise ValueError('缺少训练、验证或测试集，请检查 dataset-export/native-recognition/heroes/manifest.jsonl')
    manual = set()
    for r in corrections:
        if r.get('heroId') and r.get('occupied') and r.get('split') == 'train':
            crop = ROOT / 'board-review' / r['crop']
            manual.add(crop)
            samples['train'].insert(0,(crop, r['heroId']))
            names[r['heroId']] = r['heroName']

    # Exclude exact overlap with held-out images, and repetition within training.
    seen = set()
    def unique(path):
        digest = hashlib.sha256(path.read_bytes()).digest()
        if digest in seen:
            return False
        seen.add(digest)
        return True
    for path, _ in samples['test'] + samples['val']:
        unique(path)
    samples['train'] = [(p,k) for p,k in samples['train'] if unique(p)]
    keys = list(names)
    base = onnx.load(HERO_MODEL)
    encoder = Classifier(HERO_MODEL, HERO_LABELS)
    heads = [n for n in base.graph.node if n.op_type == 'Gemm']
    if len(heads) != 1 or any(m.key == 'architecture' and m.value.startswith('dinov2') for m in base.metadata_props):
        raise ValueError('纠错训练只支持单 Gemm 分类头的 YOLO 模型')
    linear = heads[0]
    initial = {v.name:v for v in base.graph.initializer}
    w, b = (numpy_helper.to_array(initial[k]) for k in linear.input[1:])
    if w.ndim != 2 or w.shape[0] != len(encoder.labels) or b.shape != (len(encoder.labels),):
        raise ValueError('不兼容的分类头或标签数量')
    graph = onnx.ModelProto()
    graph.CopyFrom(base)
    graph.graph.output.append(onnx.helper.make_tensor_value_info(linear.input[0], onnx.TensorProto.FLOAT, [1,w.shape[1]]))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 3
    model = ort.InferenceSession(graph.SerializeToString(), opts, providers=['CPUExecutionProvider'])

    def features(split):
        xs, ys = [], []
        for path, key in samples[split]:
            with Image.open(path) as im:
                crops = [im]
                if split == 'train':
                    x, y = im.size
                    crops += [im.crop((x*.06,y*.06,x*.94,y*.94)), im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)]
                for crop in crops:
                    xs.append(model.run([linear.input[0]], {model.get_inputs()[0].name:preprocess(crop, encoder.size, legacy=encoder.legacy)})[0][0])
                    ys.append(keys.index(key) if key in keys else -1)
        return np.array(xs), np.array(ys)

    stage('提取英雄特征')
    train, labels = features('train')
    val, vy = features('val')
    stage('拟合英雄分类层')
    center = train.mean(axis=0)
    x = train - center
    target = np.eye(len(keys))[labels]
    prior = target.mean(axis=0)
    covariance = x.T @ x
    rhs = x.T @ (target - prior)
    old_w = np.pad(w, ((0,len(keys)-len(b)),(0,0)))
    old_b = np.pad(b, (0,len(keys)-len(b)))
    def hits(scores, truth):
        return int((scores.argmax(1) == truth).sum())
    novel = labels >= len(b)
    best = (-1,-1)
    # Retain the previous classifier only where it has a trained output.
    # The extra classes get the full new head, not padded zero logits.

    for alpha in (.01,.1,1):
        head = np.linalg.solve(covariance + np.eye(len(center))*alpha*covariance.trace()/len(center), rhs).T
        bias = prior - head @ center
        scale = (train @ w.T + b).std() / (train @ head.T + bias).std()
        for fraction in (.25,.5,.75,1):
            weight = (1-fraction)*old_w + fraction*head*scale
            offset = (1-fraction)*old_b + fraction*bias*scale
            weight[len(b):] = head[len(b):]*scale
            offset[len(b):] = bias[len(b):]*scale
            vscore = hits(val @ weight.T + offset, vy)
            recovered = hits(train[novel] @ weight.T + offset, labels[novel])
            score = (vscore,recovered)
            if score > best:
                best, final_w, final_b, params = score, weight, offset, (alpha,fraction)
    for k, a in zip(linear.input[1:], (final_w, final_b)):
        initial[k].CopyFrom(numpy_helper.from_array(a.astype('float32'), k))
    base.graph.output[0].type.tensor_type.shape.dim[1].dim_value = len(keys)
    metadata = {entry.key: entry.value for entry in base.metadata_props}
    metadata['names'] = str(dict(enumerate(keys)))
    onnx.helper.set_model_props(base, metadata)
    onnx.checker.check_model(base)
    onnx.save(base, args.out / 'heroes.onnx')
    labels_out = [dict(id=i,key=k,name=names[k]) for i,k in enumerate(keys)]
    (args.out / 'heroes.labels.json').write_text(json.dumps(labels_out,ensure_ascii=False,indent=2), 'utf8')
    stage('验证英雄模型')
    test, ty = features('test')
    report = dict(classes=len(keys),train=len(samples['train']), params=params, val=len(vy),
                  baselineVal=hits(val @ w.T+b,vy),candidateVal=best[0], novelTrainViews=int(novel.sum()), novelTrainHits=best[1],test=len(ty),
                  baselineTest=hits(test @ w.T+b,ty),candidateTest=hits(test @ final_w.T+final_b,ty))
    if args.bundle:
        stage('对比当前模型和新模型')
        current = Path(os.environ.get('TFT_REVIEW_MODEL') or HERO_MODEL.parent/'review')
        if os.environ.get('TFT_BASELINE') == '1' or not (current/'heroes.onnx').is_file():
            current = HERO_MODEL.parent
        def evaluate(folder):
            classifier = Classifier(folder/'heroes.onnx', folder/'heroes.labels.json')
            correct = 0
            for path,key in samples['test']:
                with Image.open(path) as im:
                    correct += classifier.topk(im,1)[0]['key'] == key
            return correct
        report['currentTest'] = evaluate(current)
        report['candidateTest'] = evaluate(args.out)
        report['manualHeroes'] = sum(path in manual for path,_ in samples['train'])
        stage('训练星级分类器并检查模型文件')
        star_path = args.out/'stars.npz'
        report['starCounts'] = train_stars(None,star_path,corrections)
        StarModel(star_path)
        report['manualStars'] = sum(report['starCounts']) - 36
        report['indexHash'] = hashlib.sha256(snapshot).hexdigest()
        if (index.read_bytes() if index.exists() else b'') != snapshot:
            raise ValueError('训练期间标注有变化，请重新训练')
    print(report)
    (args.out / 'metrics.json').write_text(json.dumps(report,indent=2),'utf8')


if __name__ == '__main__':
    main()
