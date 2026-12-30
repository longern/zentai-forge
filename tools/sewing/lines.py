"""Post-solve linear-feature check on an independently registered front chart.

Clips sparse annotation strokes directly to *child* triangles in reference
image space. It never estimates a pose, alters the paper or replaces a hidden
segment with a nearby visible one. The garment is assumed fully opaque.
"""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from accept import write
from photo import registration
from photo_regions import boundaries, robust_length
from verify import dot, norm, require

folder = Path(__file__).parent


def segments(curve):
    v = np.asarray(curve, dtype=float)
    require(v.ndim == 2 and v.shape[1] == 2 and np.isfinite(v).all() and len(v) > 1, "invalid stroke")
    return np.stack((v[:-1], v[1:]), 1)


def clip_stroke(pieces, chart, layers):
    """Exact barycentric intervals, including strokes on a shared edge."""
    lo, hi = chart.min(1), chart.max(1)
    inv = np.linalg.inv(chart[:, 1:] - chart[:, :1])
    total, visible, hidden = 0.0, 0.0, 0.0
    keys = []
    weights = []
    for a, b in pieces:
        size = float(norm(b - a))
        require(size > 1.0e-8, "zero-length annotation")
        total += size
        candidates = np.flatnonzero(
            ((np.maximum(a, b) >= lo - 1.0e-9) & (np.minimum(a, b) <= hi + 1.0e-9)).all(1)
        )
        if not len(candidates):
            continue
        q = (np.array([a, b])[None] - chart[candidates, :1]) @ inv[candidates]
        k = np.concatenate((1 - q.sum(2, keepdims=True), q), axis=2)
        origin = k[:, 0]
        slope = k[:, 1] - origin
        cut = np.divide(-origin, slope, where=abs(slope) > 1.0e-12, out=np.zeros_like(slope))
        left = np.maximum(0, np.where(slope > 1.0e-12, cut, -np.inf).max(1))
        right = np.minimum(1, np.where(slope < -1.0e-12, cut, np.inf).min(1))
        parallel = ((abs(slope) <= 1.0e-12) & (origin < -1.0e-9)).any(1)
        valid = (~parallel) & (right - left > 1.0e-10)
        if not np.any(valid):
            continue
        # Partition before summing, so that chart edges are counted once.
        knots = np.unique(np.r_[left[valid], right[valid]])
        for start, end in zip(knots[:-1], knots[1:]):
            if end - start < 1.0e-10:
                continue
            mid = (start + end) * 0.5
            hits = np.flatnonzero(valid & (left <= mid) & (right >= mid))
            if not len(hits):
                continue
            local = hits[np.argmax(layers[candidates[hits]])]
            idx = int(candidates[local])
            amount = (end - start) * size
            if layers[idx] <= 0:
                hidden += amount
                continue
            w = origin[local] + np.array([start, end])[:, None] * slope[local]
            require(
                w.min() > -1.0e-7
                and norm(w @ chart[idx] - (a + np.array([start, end])[:, None] * (b - a))).max()
                < 1.0e-6,
                "feature interpolation failed",
            )
            visible += amount
            keys.append(idx)
            weights.append(w)
    require(visible + hidden <= total + 1.0e-6, "double counted stroke")
    return (
        np.asarray(keys, int),
        np.asarray(weights).reshape(-1, 2, 3),
        dict(
            sourceLength=total,
            visibleFraction=visible / total,
            hiddenFraction=hidden / total,
            outsideFraction=max(0.0, (total - visible - hidden) / total),
        ),
    )


def closest_points(points, lines):
    start = lines[:, 0]
    d = lines[:, 1] - start
    length = dot(d, d)
    r = points[:, None] - start[None]
    u = np.clip((r * d).sum(2) / length, 0.0, 1.0)
    offsets = d * u[:, :, None] - r
    distance = norm(offsets)
    idx = distance.argmin(1)
    return offsets[np.arange(len(points)), idx], idx


def directed(first, second, axis, spacing=0.5):
    """Midpoint quadrature of directed distance, weighted by arclength."""
    delta = first[:, 1] - first[:, 0]
    length = norm(delta)
    count = np.ceil(length / spacing).astype(int)
    ids = np.repeat(np.arange(len(first)), count)
    local = np.arange(len(ids)) - np.repeat(count.cumsum() - count, count)
    x = first[ids, 0] + delta[ids] * ((local + 0.5) / count[ids])[:, None]
    weight = length[ids] / count[ids]
    offsets, other = closest_points(x, second)
    a = delta[ids] / length[ids, None]
    b = second[other, 1] - second[other, 0]
    angle = np.rad2deg(np.arccos(np.clip(np.abs(dot(a, b)) / norm(b), 0, 1)))
    d = norm(offsets)

    def percentile(value, u=0.5):
        order = np.argsort(value)
        return float(value[order[np.searchsorted(weight[order].cumsum(), weight.sum() * u)]])

    return dict(
        lengthPx=float(length.sum()),
        medianPx=percentile(d),
        p95Px=percentile(d, 0.95),
        meanPx=float(np.average(d, weights=weight)),
        longitudinalPx=percentile(offsets @ axis),
        transversePx=percentile(offsets @ np.array([axis[1], -axis[0]])),
        orientationMedianDeg=percentile(angle),
        within10Px=float(weight[d <= 10].sum() / weight.sum()),
    )


def compare(lines, observed, axis):
    trimmed = lines[norm(lines[:, 1] - lines[:, 0]) > 1.0e-7]
    if not len(trimmed):
        return None
    return dict(
        photoToVisible=directed(observed, trimmed, axis),
        visibleToPhoto=directed(trimmed, observed, axis),
        visibleSegments=trimmed.tolist(),
    )


def reverse_strokes(observed, triangles, match, border, radius=5.0):
    """Invert the photograph, separately from projecting the source art.

    A run on a shared edge can have both labels. Let each label win ties
    once. Report that ambiguous length separately, and remove the entire
    radius-neighbourhood of folds or panel transitions for the robust test.
    """
    ids, weights, upper = clip_stroke(observed, triangles, np.where(match, 1, -1))
    _, _, lower = clip_stroke(observed, triangles, np.where(match, -1, 1))
    require(
        abs(upper["outsideFraction"] - lower["outsideFraction"]) < 1.0e-7, "different photo extent"
    )
    good = lower["hiddenFraction"]
    robust = robust_length(weights @ triangles[ids], border, radius) / upper["sourceLength"]
    require(0 <= robust <= good + 1.0e-7, "invalid robust photo coverage")
    return dict(
        matching=good,
        shared=max(0.0, upper["visibleFraction"] - good),
        other=upper["hiddenFraction"],
        outside=upper["outsideFraction"],
        annotationLengthPx=upper["sourceLength"],
        discRadiusPx=radius,
        robust=robust,
    )


def sleeve_stations(case, d, posed, metadata):
    """Follow the same material point and the same axis endpoints at each stage.

    This is a dimensionless projection on a chord, not a physical arclength.
    Barycentric weights in parent and layer coordinates need not be the same.
    """
    p = case["paper"]
    panel = np.array(p["panels"])[np.array(p["panelPerFace"])]
    flat = np.array(p["index"]).reshape(-1, 3)
    xyz = np.array(case["closed"]["xyz"]).reshape(-1, 3)
    raw = np.array(p["referencePx"]).reshape(-1, 2)
    actual = np.array(p["xy"]).reshape(-1, 2)
    w = np.array(p["paperToSewn"])
    seams = {s["key"]: np.array(s["pairedPaperIds"]).reshape(-1, 2) for s in p["seams"]}

    def rank(endpoints, point):
        u = endpoints[1] - endpoints[0]
        require(u @ u > 1.0e-9, "degenerate sleeve axis")
        return float((point - endpoints[0]) @ u / (u @ u))

    result = []
    for m in metadata["landmarks"]:
        if not m["primary"] or m["region"] not in ("armL", "armR"):
            continue
        axis = m["region"]
        side = axis[-1]
        ray = m["ray"]
        face = ray["sourceFace"]
        source = flat[face]
        bary = np.array(ray["sourceBary"])
        require(norm(bary @ raw[source] - m["paper"][1:]) < 1.0e-6, "wrong source station")
        same = np.unique(flat[panel == panel[face]])
        ends = []
        for key, index in [("frontArm", 0), ("finger4", -1)]:
            pair = seams[key + "-" + side][index]
            on_piece = pair[np.isin(pair, same)]
            require(len(on_piece) == 1, "ambiguous sleeve axis")
            ends.append(int(on_piece[0]))
        triangle = d["T"][ray["face"]]
        coords = np.array(ray["bary"])
        require(norm(coords @ d["R"][ray["face"]] - m["paper"][1:]) < 1.0e-6, "wrong layer station")
        result.append(
            dict(
                name=m["name"],
                panel=m["paper"][0],
                reference=rank(raw[ends], bary @ raw[source]),
                paper=rank(actual[ends], bary @ actual[source]),
                sewn=rank(xyz[w[ends]], bary @ xyz[w[source]]),
                flat=rank(d["x"][w[ends]], coords @ d["x"][triangle]),
                posed=rank(posed[w[ends]], coords @ posed[triangle]),
                photo=rank(np.asarray(metadata["referenceAxes"][axis]), m["photo"]),
            )
        )
    return result


def measure(case, layout, posed, metadata, lines):
    sheet = case["paper"]
    parent = layout["parents"]
    chart = layout["R"]
    coords = np.asarray(sheet["referencePx"]).reshape(-1, 2)
    raw = coords[np.asarray(sheet["index"]).reshape(-1, 3)[parent]]
    require(norm(layout["M"] @ raw - chart).max() < 1.0e-6, "wrong source chart")
    ids = np.asarray(sheet["panelPerFace"])[parent]
    parts = np.asarray(sheet["panels"])[ids]
    require(typed_shape(posed, layout["x"].shape), "wrong photo vertices")
    front = layout["s"] > 0
    photo_tri = layout["T"][front]
    rim, _ = boundaries(photo_tri, posed, parts[front])
    rows = []
    for feature in lines["curves"]:
        name, region = feature["panel"], feature["region"]
        chart_ids = np.flatnonzero(parts == name)
        require(len(chart_ids) > 0, "unknown piece " + name)
        strokes = segments(feature["paper"])
        selected, weights, span = clip_stroke(strokes, chart[chart_ids], layout["s"][chart_ids])
        tri = layout["T"][chart_ids[selected]]
        observed = segments(feature["photo"])
        anchors = np.asarray(metadata["referenceAxes"][region])
        axis = anchors[1] - anchors[0]
        axis = axis / norm(axis)
        R, b = registration(np.asarray(metadata["originalAxes"][region]), anchors)
        segmented = weights @ (layout["x"][tri] * [1.0, -1.0]) @ R + b
        full = weights @ posed[tri]
        inverse = reverse_strokes(observed, posed[photo_tri], parts[front] == name, rim)
        rows.append(
            dict(
                key=feature["key"],
                region=region,
                name=feature["name"],
                panel=name,
                photoAttribution=inverse,
                **span,
                annotation=feature["photo"],
                axisFit=compare(segmented, observed, axis),
                outlineFit=compare(full, observed, axis),
            )
        )
    return dict(
        features=rows,
        sleeveStations=sleeve_stations(case, layout, posed, metadata),
        annotation=lines["source"],
        sampleSpacingPx=0.5,
        usedForFit=False,
        exactPhotoMatch=False,
        physicalDrape=False,
        productionReady=False,
    )


def typed_shape(a, shape):
    return a.shape == shape and np.issubdtype(a.dtype, np.floating) and np.isfinite(a).all()


def run(prefix):
    pre = str(prefix)
    case = json.loads(Path(pre + ".trial.json").read_text())
    metadata = json.loads(Path(pre + ".layer.json").read_text())
    lines = json.loads((folder / "feature-lines.json").read_text())
    posed = np.load(pre + ".posed.npy", allow_pickle=False)
    with np.load(pre + ".layer.npz", allow_pickle=False) as f:
        d = {key: f[key] for key in ("parents", "R", "M", "T", "s", "x")}
    report = measure(case, d, posed, metadata, lines)
    write(Path(pre + ".lines.json"), report)
    for row in report["features"]:
        print(
            row["key"],
            "visible",
            round(row["visibleFraction"], 3),
            "outside",
            round(row["outsideFraction"], 3),
            "median px",
            *[
                round(row[name]["photoToVisible"]["medianPx"], 2) if row[name] else None
                for name in ("axisFit", "outlineFit")
            ],
        )
    return report


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("prefix", type=Path, nargs="+")
    for path in cli.parse_args().prefix:
        run(path)
