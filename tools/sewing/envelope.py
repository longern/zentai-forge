"""Fixed-orientation sheet usage and registration displacement, in mm.

No cutting allowances are inferred here. The full trials separately check
that paper triangles and contours do not overlap. For disjoint polygons,
a shortest boundary link always has at least one endpoint at a vertex.
"""

from itertools import combinations
import numpy as np

from verify import norm, require


def boundary(t, n):
    a = t.ravel()
    b = np.roll(t, -1, axis=1).ravel()
    exposed = ~np.isin(a * n + b, b * n + a)
    x = a[exposed]
    y = b[exposed]
    require(len(x) >= 3 and np.array_equal(np.sort(x), np.sort(y)), "open perimeter")
    return np.column_stack((x, y))


def closest(x, ids, y, pairs):
    """Shortest segment from one vertex set to the other boundary."""
    a, b = pairs.T
    v = y[b] - y[a]
    squared = np.sum(v * v, axis=1)
    require(np.min(squared) > 0 and len(ids) > 0, "empty boundary")
    u = x[ids, None, :] - y[a]
    h = np.clip((u * v).sum(2) / squared, 0.0, 1.0)
    error = u - h[:, :, None] * v
    dist = np.sum(error * error, axis=2)
    i, j = np.unravel_index(np.argmin(dist), dist.shape)
    return dict(
        gapMm=float(np.sqrt(dist[i, j])),
        vertex=int(ids[i]),
        edge=pairs[j].tolist(),
        fraction=float(h[i, j]),
        fromMm=x[ids[i]].tolist(),
        toMm=(y[a[j]] + h[i, j] * v[j]).tolist(),
    )


def gaps(x, borders, labels):
    reserves = []
    for i, j in combinations(range(len(borders)), 2):

        def link(a, b):
            return dict(start=labels[a], end=labels[b], **closest(x, borders[a][:, 0], x, borders[b]))

        reserves.append(min(link(i, j), link(j, i), key=lambda a: a["gapMm"]))
    return sorted(reserves, key=lambda w: w["gapMm"])


def envelope(x, t, borders, labels, frame):
    samples = np.concatenate([edges[:, 0] for edges in borders])
    lo = x[samples].min(0)
    hi = x[samples].max(0)
    u, v = (x[t[:, 1:]] - x[t[:, :1]]).transpose(1, 0, 2)
    area = 0.5 * np.abs(u[:, 0] * v[:, 1] - v[:, 0] * u[:, 1]).sum()
    extent = hi - lo
    limits = frame - hi
    clearance = gaps(x, borders, labels)
    return dict(
        widthMm=float(extent[0]),
        lengthMm=float(extent[1]),
        boundsMm=[lo.tolist(), hi.tolist()],
        frameMm=frame.tolist(),
        withinFrame=bool(np.all(lo >= 0) and np.all(limits >= 0)),
        netAreaMm2=float(area),
        fractionOfBounds=float(area / np.prod(extent)),
        fractionOfFrame=float(area / np.prod(frame)),
        fixedLayoutMinIntervalMm=clearance[0]["gapMm"],
        pairs=clearance,
    )


def measure(p, scale, body, body_zone):
    px = np.asarray(p["referencePx"]).reshape(-1, 2)
    t = np.asarray(p["index"]).reshape(-1, 3)
    m = np.asarray(p["paperToSewn"])
    tags = np.asarray(p["panelPerFace"])
    labels = p["panels"]
    x = np.asarray(p["xy"]).reshape(-1, 2)
    raw = px * scale
    d = norm(x - raw)
    frame = scale * np.array([1200.0, 1600.0])
    borders = [boundary(t[tags == k], len(x)) for k in range(len(labels))]
    locations = {}
    paths = {}
    for seam in p["seams"]:
        for row in np.asarray(seam["pairedPaperIds"]).reshape(-1, 2):
            for node in row:
                paths.setdefault(int(node), set()).add(seam["key"])
    for k, e in enumerate(borders):
        i = e[np.argmax(d[e[:, 0]]), 0]
        counts = paths.get(int(i))
        require(counts, "unlabelled seam boundary")
        distances = closest(x, [i], raw, e)
        locations[labels[k]] = dict(
            materialId=int(i),
            movedMm=float(d[i]),
            rawPx=px[i].tolist(),
            nominalMm=raw[i].tolist(),
            adjustedMm=x[i].tolist(),
            shiftMm=(x[i] - raw[i]).tolist(),
            seams=sorted(counts),
            sewnNode=int(m[i]),
            closedXYZmm=body[m[i]].tolist(),
            nearestBodyZone=body_zone[m[i]] if body_zone else None,
            nearestRawEdge=distances,
        )
    return dict(
        registered=locations,
        reference=envelope(raw, t, borders, labels, frame),
        solved=envelope(x, t, borders, labels, frame),
        seamAllowanceIncluded=False,
        rollWidthKnown=False,
        productionReady=False,
    )
