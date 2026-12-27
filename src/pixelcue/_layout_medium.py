"""Port of the qualified medium raster predictor; no training/inference downloads."""
import numpy as np
from .layout_geometry import extract as extraction, extract

def contains(a, b):
    return a != b and a[0] < b[0] and (a[1] < b[1]) and (a[2] > b[2]) and (a[3] > b[3])

def area(b):
    return (b[2] - b[0]) * (b[3] - b[1])

def parent(box, boxes):
    a = [b for b in boxes if contains(b, box)]
    return min(a, key=area) if a else None

def features(b, boxes, w, h):
    x0, y0, x1, y1 = b
    ww = x1 - x0
    hh = y1 - y0
    p = parent(b, boxes)
    rel_y = (y0 - p[1]) / (p[3] - p[1]) if p else 0.0
    rel_x = (x0 - p[0]) / (p[2] - p[0]) if p else 0.0
    rel_h = hh / (p[3] - p[1]) if p else 0.0
    rel_w = ww / (p[2] - p[0]) if p else 0.0
    return [ww / w, hh / h, area(b) / (w * h), ww / hh, len([a for a in boxes if contains(a, b)]), rel_y, rel_x, rel_h, rel_w, len([a for a in boxes if parent(a, boxes) == b]), x0 / w, y0 / h]

def classify(m, x):
    j = 0
    while m['left'][j] != -1:
        j = m['left'][j] if x[m['feature'][j]] <= m['threshold'][j] else m['right'][j]
    p = m['value'][j]
    return (m['classes'][max(range(len(p)), key=lambda i: p[i])], p)

def region_predictions(m, img, boxes):
    w, h = img.size
    out = []
    for b in boxes:
        label, score = classify(m, features(b, boxes, w, h))
        out.append({'box': b, 'role': label, 'scores': score})
    return out

def scene_features(pred, boxes, merged, w, h):
    cards = [r['box'] for r in pred if r['role'] == 'card']
    heads = [r['box'] for r in pred if r['role'] == 'heading']
    bodies = [r['box'] for r in pred if r['role'] == 'body']
    complete = 0
    missing = 0
    orphans = 0
    for c in cards:
        nhead = sum((contains(c, h0) for h0 in heads))
        nbody = sum((contains(c, b) for b in bodies))
        if nhead == 1 and nbody == 1:
            complete += 1
        else:
            missing += 1
    for b in heads + bodies:
        if sum((contains(c, b) for c in cards)) != 1:
            orphans += 1
    return [len(cards), len(heads), len(bodies), complete, missing, orphans, len(merged), max([area(m['box']) / (w * h) for m in merged] or [0]), len(boxes)]

def infer(m, img):
    boxes, merged = extraction(img)
    p = region_predictions(m['region'], img, boxes)
    sf = scene_features(p, boxes, merged, *img.size)
    decision, score = classify(m['scene'], sf)
    if decision == 'abstain':
        return ({'disposition': 'abstain', 'regions': [], 'reading_order': []}, {'proposals': p, 'merged': merged, 'scene_features': sf, 'scene_scores': score})
    cards = sorted([v['box'] for v in p if v['role'] == 'card'], key=lambda b: (b[0], b[1]))
    regions = []
    order = []
    for c in cards:
        regions.append({'label': 'card', 'bbox': c, 'parent': None})
        order.append(c)
        for role in ('heading', 'body'):
            for v in p:
                if v['role'] == role and contains(c, v['box']):
                    regions.append({'label': role, 'bbox': v['box'], 'parent': c})
                    order.append(v['box'])
    return ({'disposition': 'complete', 'regions': regions, 'reading_order': order}, {'proposals': p, 'merged': merged, 'scene_features': sf, 'scene_scores': score})
