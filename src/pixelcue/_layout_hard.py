"""Port of the qualified hard raster predictor; no training/inference downloads."""
import numpy as np
from .layout_geometry import extract as extraction, extract

def segments(box):
    x0, y0, x1, y1 = box
    w = x1 - x0
    h = y1 - y0
    return {'a': (0.3, 0.16, 0.7, 0.21), 'b': (0.71, 0.25, 0.82, 0.45), 'c': (0.71, 0.55, 0.82, 0.78), 'd': (0.3, 0.81, 0.7, 0.88), 'e': (0.18, 0.55, 0.29, 0.78), 'f': (0.18, 0.25, 0.29, 0.45), 'g': (0.3, 0.48, 0.7, 0.53)}

def area(b):
    return (b[2] - b[0]) * (b[3] - b[1])

def contains(a, b):
    return a != b and a[0] < b[0] and (a[1] < b[1]) and (a[2] > b[2]) and (a[3] > b[3])

def parent(b, boxes):
    ps = [a for a in boxes if contains(a, b)]
    return min(ps, key=area) if ps else None

def region_features(b, boxes, w, h):
    x0, y0, x1, y1 = b
    ww = x1 - x0
    hh = y1 - y0
    p = parent(b, boxes)
    return [ww / w, hh / h, area(b) / (w * h), ww / hh, len([a for a in boxes if contains(a, b)]), (y0 - p[1]) / (p[3] - p[1]) if p else 0.0, (x0 - p[0]) / (p[2] - p[0]) if p else 0.0, hh / (p[3] - p[1]) if p else 0.0, ww / (p[2] - p[0]) if p else 0.0, len([a for a in boxes if parent(a, boxes) == b])]

def glyph_features(img, b):
    ar = np.asarray(img.convert('L'))
    bg = int(ar[0, 0])
    x0, y0, x1, y1 = b
    w = x1 - x0
    h = y1 - y0
    x = []
    for key, (a, b0, c, d) in segments(b).items():
        crop = ar[y0 + int((b0 + 0.01) * h):y0 + max(int((b0 + 0.01) * h) + 1, int((d - 0.01) * h)), x0 + int((a + 0.01) * w):x0 + max(int((a + 0.01) * w) + 1, int((c - 0.01) * w))]
        mask = crop < bg - 120 if bg > 128 else crop > bg + 120
        x.append(float(mask.mean()))
    return x

def classify(m, x):
    i = 0
    while m['left'][i] != -1:
        i = m['left'][i] if x[m['feature'][i]] <= m['threshold'][i] else m['right'][i]
    v = m['value'][i]
    return (m['classes'][max(range(len(v)), key=lambda j: v[j])], v)

def observations(rm, gm, img, boxes):
    p = []
    markers = []
    for b in boxes:
        label, scores = classify(rm, region_features(b, boxes, *img.size))
        p.append({'box': b, 'role': label, 'scores': scores})
        if label == 'badge':
            x = glyph_features(img, b)
            digit, gs = classify(gm, x)
            markers.append({'box': b, 'digit': digit, 'scores': gs, 'stroke_features': x})
    return (p, markers)

def scene_features(p, markers, merged, boxes):
    groups = [x['box'] for x in p if x['role'] == 'group']
    cards = [x['box'] for x in p if x['role'] == 'card']
    heads = [x['box'] for x in p if x['role'] == 'heading']
    bodies = [x['box'] for x in p if x['role'] == 'body']
    badges = [x['box'] for x in p if x['role'] == 'badge']
    bad = 0
    orphan = 0
    complete = 0
    for c in cards:
        h = [v for v in heads if contains(c, v)]
        b = [v for v in bodies if contains(c, v)]
        g = [v for v in groups if contains(v, c)]
        links = [v for v in badges if len(h) == 1 and contains(h[0], v)]
        if len(h) == len(b) == len(g) == len(links) == 1:
            complete += 1
        else:
            bad += 1
    for b in heads + bodies:
        if sum((contains(c, b) for c in cards)) != 1:
            orphan += 1
    for b in badges:
        if sum((contains(h, b) for h in heads)) != 1:
            orphan += 1
    digits = [m['digit'] for m in markers]
    return [len(groups), len(cards), len(heads), len(bodies), len(badges), complete, bad, orphan, len(merged), len(digits) - len(set(digits)), int(sorted(digits) != list(range(1, len(cards) + 1))), len(boxes)]

def infer(m, img):
    boxes, merged = extract(img)
    p, markers = observations(m['region'], m['glyph'], img, boxes)
    sf = scene_features(p, markers, merged, boxes)
    label, scores = classify(m['scene'], sf)
    raw = {'regions': p, 'markers': markers, 'merged': merged, 'scene_features': sf, 'scene_scores': scores}
    if label == 'abstain':
        return ({'disposition': 'abstain', 'regions': [], 'reading_order': []}, raw)
    groups = sorted((v['box'] for v in p if v['role'] == 'group'))
    cards = [v['box'] for v in p if v['role'] == 'card']
    heads = [v['box'] for v in p if v['role'] == 'heading']
    bodies = [v['box'] for v in p if v['role'] == 'body']
    regions = [{'label': 'group', 'bbox': g, 'parent': None} for g in groups]
    order = []
    numbered = []
    for c in cards:
        g = next((x for x in groups if contains(x, c)), None)
        h = next((x for x in heads if contains(c, x)), None)
        b = next((x for x in bodies if contains(c, x)), None)
        marker = next((x for x in markers if h and contains(h, x['box'])), None)
        if g and h and b and marker:
            numbered.append((marker['digit'], c, g, h, b, marker['box']))
    for digit, c, g, h, b, mb in sorted(numbered):
        regions.extend([{'label': 'card', 'bbox': c, 'parent': g, 'digit': digit}, {'label': 'heading', 'bbox': h, 'parent': c}, {'label': 'body', 'bbox': b, 'parent': c}, {'label': 'badge', 'bbox': mb, 'parent': h, 'digit': digit}])
        order.extend([c, h, b])
    return ({'disposition': 'complete', 'regions': regions, 'reading_order': order}, raw)
