"""Opt-in, frozen S19 recovery policy. Never consults annotations or past frames."""
from hashlib import sha256
from collections import Counter


PAIR = {'heroes.onnx': '422abf2fc2153a368203191c6a1a9bbd2d0dcfdce9f97b3e13de9d2e93af3007',
        'heroes.labels.json': '697bcf7c53c3539fd0c098e786a7bce3f0a35bc4f5629b87e91c46518f58f7b7'}
LOW = .15
HIGH = .35
MULTIVIEW_OFFSETS = ((.10, .05), (-.08, .05), (0.0, .12))


def check_pair(directory):
    for name, expected in PAIR.items():
        if sha256((directory / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Uncalibrated recovery model: {name}')


def confident(ranked):
    return (len(ranked) >= 2 and ranked[0]['score'] >= .90 and
            ranked[0]['score'] - ranked[1]['score'] >= .40)


def accept_bar(cell, ranked):
    return bool(not cell.get('forge') and cell.get('healthBar') and cell.get('status') == 'occupied' and confident(ranked))


def view_boxes(box, width, height):
    left, top, right, bottom = box
    box_width = right - left
    box_height = bottom - top
    result = []
    for horizontal, vertical in MULTIVIEW_OFFSETS:
        view = (
            round(left + box_width * horizontal),
            round(top + box_height * (horizontal + vertical)),
            round(right - box_width * horizontal),
            round(bottom + box_height * (vertical - horizontal)),
        )
        clipped = (
            max(0, min(width - 1, view[0])),
            max(0, min(height - 1, view[1])),
            max(1, min(width, view[2])),
            max(1, min(height, view[3])),
        )
        if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
            return []
        result.append(clipped)
    return result


def accept_multiview(base, views):
    """Accept only a stable, high-margin repeat of the existing prediction."""
    if len(views) != len(MULTIVIEW_OFFSETS) or not base or not base[0].get('key'):
        return False
    keys = [view[0].get('key') for view in views if view]
    if len(keys) != len(views) or any(key != base[0].get('key') for key in keys):
        return False
    return all(
        view[0].get('score', 0) >= .45 and
        len(view) >= 2 and
        view[0].get('score', 0) - view[1].get('score', 0) >= .30
        for view in views
    )


def proposals(raw, existing, cells):
    taken = {d.get('slot') for d in existing}
    counts = Counter(d.get('slot') for d in raw)
    for d in raw:
        slot = d.get('slot')
        if not slot or slot in taken or slot not in cells or counts[slot] != 1:
            continue
        cell = cells[slot]
        if cell.get('status') != 'unknown' or cell.get('forge') or cell.get('healthBar'):
            continue
        if LOW <= d['score'] < HIGH:
            yield dict(d, source='lowScoreRecovery')


def eligible(d, cells, counts):
    slot = d.get('slot')
    cell = cells.get(slot, {})
    return bool(slot and counts.get(slot) == 1 and d.get('uncertain') and
                (d.get('source') or 'detector') == 'detector' and d.get('score', 0) >= HIGH and
                cell.get('status') == 'occupied' and not cell.get('forge') and not d.get('forge'))


# A second occupancy measurement, independent of the hero classifier. The
# detector itself is shared, so errors across zoom levels can still correlate.
ZOOMS = (.90, 1.15)


def zoom_match(proposal, detections, scale):
    same = [d for d in detections if d.get('slot') == proposal['slot']]
    if len(same) != 1 or same[0].get('forge'):
        return 0.
    l, t, r, b = proposal['xyxy']
    w, h = r - l, b - t
    x, y, u, v = same[0]['xyxy']
    if min(w, h, u-x, v-y) <= 0:
        return 0.
    dx, dy = w*(scale-1)/2, h*(scale-1)/2
    inter = max(0, min(r+dx,u)-max(l-dx,x)) * max(0, min(b+dy,v)-max(t-dy,y))
    union = w*h*scale**2 + (u-x)*(v-y) - inter
    return same[0]['score'] if inter >= .5 * union else 0.


def confirm_occupancy(proposal, scores):
    return (len(scores) == len(ZOOMS) and LOW <= proposal['score'] < HIGH and
            (max(scores) >= HIGH or min(scores) >= LOW))


def check_bar_view(d, cells, counts):
    slot = d.get('slot')
    cell = cells.get(slot, {})
    return bool(slot and counts.get(slot) == 1 and d.get('uncertain') and
                d.get('source') == 'healthBar' and cell.get('healthBar') and
                cell.get('status') == 'occupied' and not cell.get('forge') and not d.get('forge'))


def corroborated(base, views):
    """Dual occupancy evidence (detector + bar) only. Require every top-2
    odds ratio to be at least 3:1, and average support at least 1/5."""
    if len(views) != len(MULTIVIEW_OFFSETS) or not base or not base[0].get('key'):
        return False
    ranks = [base, *views]
    return (all(len(pair) >= 2 and pair[0].get('key') == base[0]['key'] and
                pair[0]['score'] > 0 and pair[0]['score'] >= 3 * pair[1]['score']
                for pair in ranks) and sum(pair[0]['score'] for pair in ranks) >= .2*len(ranks))
