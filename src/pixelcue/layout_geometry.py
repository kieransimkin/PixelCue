"""Four-connected raster components, using bounded row runs (NumPy only)."""
import numpy as np


def extract(image):
    array = np.asarray(image.convert("L"))
    bg = int(array[0, 0])
    mask = array < bg - 120 if bg > 128 else array > bg + 120
    # Run unions exactly match scipy.ndimage.label's 4-connectivity. A run
    # overlaps the previous row by at least one pixel, not merely diagonally.
    links, runs, previous = [], [], []

    def root(i):
        while links[i] != i:
            links[i] = links[links[i]]
            i = links[i]
        return i

    for y, row in enumerate(mask):
        edges = np.flatnonzero(np.diff(np.r_[False, row, False]))
        current = []
        j = 0
        for a, b in zip(edges[::2], edges[1::2], strict=True):
            a, b = int(a), int(b)
            i = len(links)
            if i >= 30_000:
                raise ValueError("Raster component complexity exceeds the qualified scope")
            links.append(i)
            runs.append((y, a, b))
            current.append((a, b, i))
            while j < len(previous) and previous[j][1] <= a:
                j += 1
            k = j
            while k < len(previous) and previous[k][0] < b:
                other = root(previous[k][2])
                links[root(i)] = other
                k += 1
        previous = current
    components = {}
    for i, run in enumerate(runs):
        components.setdefault(root(i), []).append(run)
    boxes, merged = [], []
    for group in components.values():
        x0, x1 = min(r[1] for r in group), max(r[2] for r in group)
        y0, y1 = group[0][0], group[-1][0] + 1
        width, height = x1-x0, y1-y0
        if width < 9 or height < 9:
            continue
        # Individual component only, exactly as the qualified border scores.
        quality = min(sum(b-a for y,a,b in group if y == y0)/width,
                      sum(b-a for y,a,b in group if y == y1-1)/width,
                      sum(a == x0 for y,a,b in group)/height,
                      sum(b == x1 for y,a,b in group)/height)
        box = [x0,y0,x1,y1]
        if quality >= .92:
            boxes.append(box)
        else:
            merged.append({"box": box, "quality": float(quality)})
    return sorted(boxes), merged
