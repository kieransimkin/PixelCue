"""Port of the qualified simple raster predictor; no training/inference downloads."""
import numpy as np
from .layout_geometry import extract as extraction, extract

ROLES = ("header_band", "left_rail", "content_panel", "right_rail", "footer_band")

def proposals(image):
    boxes, _ = extract(image)
    return sorted(boxes, key=lambda b: (b[1], b[0], b[3], b[2]))

def features(box, w, h):
    x0, y0, x1, y1 = box
    bw = x1 - x0
    bh = y1 - y0
    return [x0 / w, y0 / h, x1 / w, y1 / h, bw / w, bh / h, (x0 + x1) / (2 * w), (y0 + y1) / (2 * h), bw * bh / (w * h), bw / bh]

def predict(m, img):
    w, h = img.size
    boxes = proposals(img)
    observations = []
    votes = []
    for b in boxes:
        x = features(b, w, h)
        i = 0
        while m['left'][i] != -1:
            i = m['left'][i] if x[m['feature'][i]] <= m['threshold'][i] else m['right'][i]
        probs = m['value'][i]
        label = m['classes'][max(range(len(probs)), key=lambda j: probs[j])]
        votes.append({'box': b, 'label': label, 'scores': probs})
        if label != 'decoration':
            observations.append({'label': label, 'bbox': b})
    obs = sorted(observations, key=lambda q: (ROLES.index(q['label']), q['bbox']))
    return ({'regions': obs, 'reading_order': [q['label'] for q in obs]}, votes)
