"""Local, explicit per-slot annotations. Only the current frame can be edited."""
import base64
import hashlib
import io
import json
import shutil
from pathlib import Path

from PIL import Image
from star_model import badge_box
from forge_model import KINDS, bench_box

HERE = Path(__file__).resolve().parent
STORE = HERE.parents[2] / 'dataset-export/board-review'
layout = json.loads((HERE/'geometry.json').read_text('utf8'))
slots = {**layout['board'], **layout['bench']}
catalog = json.loads((HERE.parent/'full-state/catalog.json').read_text('utf8'))
heroes = {h['id']: h['name'] for h in catalog['champions']}
for labels in (HERE/'model/S19').glob('**/heroes.labels.json'):
    heroes.update({h['key']: h['name'] for h in json.loads(labels.read_text('utf8'))})
traits = {h['id']:h['traits'] for h in catalog['champions']}
items = {i['id']:i['name'] for i in catalog['items']}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_index():
    path = STORE/'index.jsonl'
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text('utf8').splitlines()]
    return {(r['frame'],r['slot']):r for r in rows}


def current(frame):
    return {k:r for (f,k),r in read_index().items() if f == frame}


def fallback_box(slot, bar):
    if bar:
        x,y = bar[:2]
        return [x-8,y+14,x+50,y+70]
    pos = slots[slot]
    x,y = pos['x'],pos['y']
    return [x-30,y-48,x+30,y+8]


def review(result, req):
    if not result or req['frame'] != result['frame']:
        raise ValueError('截图已更换，请重新识别')
    frame, slot = result['frame'], req['slot']
    if slot not in slots:
        raise ValueError('无效格子')
    path = Path(result['image'])
    if digest(path) != frame:
        raise ValueError('原图已变化，请重新识别')
    with Image.open(path) as original:
        image = original.convert('RGB')
    if image.size != (1280,720):
        image = image.resize((1280,720),Image.LANCZOS)
    cell = (result['board'].get(slot) or result['bench'].get(slot) or {})
    bar = cell.get('healthBar')
    detection = next((d for d in result['detections'] if d.get('slot') == slot),None)
    box = detection['cropBox'] if detection else fallback_box(slot,bar)
    if req['action'] == 'preview':
        x,y = slots[slot]['x'],slots[slot]['y']
        buf = io.BytesIO()
        image.crop((x-60,y-95,x+60,y+25)).save(buf,'PNG')
        return dict(preview='data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode(),
                    hasBadge=bool(bar), heroes=heroes, items=items)
    index = read_index()
    key = (frame,slot)
    if req['action'] == 'remove':
        index.pop(key,None)
    elif req['action'] == 'save':
        label = req['label']
        occupied = label['occupied']
        forge = label.get('forgeType')
        if forge is not None:
            if not occupied or slot not in layout['bench'] or forge not in KINDS:
                raise ValueError('锻造器仅可标注在备战席')
            if not detection:
                box = bench_box(slot,slots[slot])
            label = {}
        hero = label.get('heroId') if occupied else None
        star = label.get('star') if occupied else None
        gear = label.get('items') if occupied else None
        if type(occupied) is not bool or (hero is not None and hero not in heroes):
            raise ValueError('无效英雄或占位')
        if star not in (None,1,2,3) or (gear is not None and
                (not isinstance(gear,list) or len(gear)>3 or any(i not in items for i in gear))):
            raise ValueError('无效星级或装备')
        folder = STORE/frame
        folder.mkdir(parents=True,exist_ok=True)
        original = folder/('source'+path.suffix.lower())
        if not original.exists():
            shutil.copyfile(path,original)
        image.crop(box).save(folder/f'{slot}.png')
        row = dict(frame=frame, slot=slot, occupied=occupied, forgeType=forge, heroId=hero, heroName=heroes.get(hero),
                   star=star, items=gear, itemNames=[items[i] for i in gear] if gear is not None else None,
                   source='manual', split='train', image=f'{frame}/{original.name}', crop=f'{frame}/{slot}.png',
                   cropBox=box, healthBar=bar)
        if star and bar:
            row['badge'] = f'{frame}/{slot}-badge.png'
            image.crop(badge_box(bar)).save(STORE/row['badge'])
        index[key] = row
    else:
        raise ValueError('无效操作')
    STORE.mkdir(parents=True,exist_ok=True)
    tmp = STORE/'index.tmp'
    tmp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in index.values()),'utf8')
    tmp.replace(STORE/'index.jsonl')
    return dict(labels=current(frame),count=len(index),path=str(STORE))
