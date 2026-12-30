"""Scale and belt bounds allowing the material intersection to slide.

Assume the registered triangular shell, <= R mm placement motion and
the standing maximum principal stretch. A path from node i to j cannot
end shorter in space than |Xi-Xj|-2R. Conversely the planar material
length times the maximum stretch bounds the deformed path length above.
A single such chain supplies a necessary minimum uniform scale.

For a section through a fixed axis take ALL triangles possibly crossing
its plane within R. When their initial projections miss the axis by > R,
a material loop cannot change winding during the straight homotopy to
its final position. Lift polar angle separately on each triangle. A
piecewise affine scalar potential on these lifts has a jump of period L
per revolution. If its material gradient has norm <= 1 in every relevant
triangle, every loop winding once has reference length >= L, including
loops crossing different seams, crossing them repeatedly or doubling back.

The resulting excess over a taut string around the body is *path length*.
Only for a convex planar loop does excess divided by 2pi equal mean
support offset. Nonconvexity or folds can absorb length. No contact model,
unique drape, pressure or original manufacturer scale is inferred here.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, vstack
from scipy.sparse.csgraph import dijkstra

from accept import write
from sections import outline, plane_series
from verify import index, near, norm, require, section_segments, xyz


def side_graph(q, w, t):
    """Directed material half-edges. Both sides must obey the stretch cap."""
    a = t.ravel()
    b = np.roll(t, -1, axis=1).ravel()
    lengths = norm(q[w.ravel()] - q[np.roll(w, -1, axis=1).ravel()])
    require(np.min(lengths) > 0.0, "zero chain edge")
    g = csr_matrix((lengths, (a, b)))
    require(
        g.shape[0] == g.shape[1] and g.nnz == len(a) and (g.sign() != g.T.sign()).nnz == 0,
        "expected closed oriented seam mesh",
    )
    return g


def find_path(q, w, y, t, travel, stretch):
    """Find a useful witness, without assuming a globally shortest path."""
    g = side_graph(q, w, t)
    metric = g.minimum(g.T)
    best = -1.0
    # Sampling affects tightness only. Recheck every edge in the certificate.
    stride = max(1, len(y) // 1500)
    sample = np.arange(0, len(y), stride)
    for start in range(0, len(sample), 64):
        ids = sample[start : start + 64]
        distances = dijkstra(metric, indices=ids, limit=450.0)
        i, j = np.nonzero(np.isfinite(distances) & (distances > 0.0))
        if len(i) == 0:
            continue
        ratios = (norm(y[ids[i]] - y[j]) - 2 * travel) / (stretch * distances[i, j])
        k = np.argmax(ratios)
        if ratios[k] > best:
            a, b = ids[i[k]], j[k]
            best = ratios[k]
    require(best > 0.0, "no positive length witness")
    _, prev = dijkstra(metric, indices=a, return_predecessors=True)
    nodes = [int(b)]
    while nodes[-1] != a:
        require(len(nodes) <= len(y) and prev[nodes[-1]] >= 0, "broken material path")
        nodes.append(int(prev[nodes[-1]]))
    return nodes


def check_path(q, w, y, t, nodes, travel, stretch):
    ids = np.asarray(nodes)
    require(
        ids.ndim == 1
        and len(ids) > 1
        and ids.dtype.kind in "iu"
        and ids.min() >= 0
        and ids.max() < len(y)
        and len(set(nodes)) == len(nodes),
        "bad chain nodes",
    )
    sides = side_graph(q, w, t)
    a, b = ids[:-1], ids[1:]
    distances = np.minimum(np.asarray(sides[a, b]), np.asarray(sides[b, a])).ravel()
    require((distances > 0).all(), "nonadjacent chain nodes")
    length = float(distances.sum())
    initial = float(norm(y[nodes[0]] - y[nodes[-1]]))
    span = initial - 2.0 * travel
    require(span > 0.0 and stretch > 0.0, "trivial material chain")
    return dict(
        nodes=nodes,
        materialMm=length,
        spanMm=initial,
        unavoidableSpanMm=span,
        minScale=span / (length * stretch),
    )


def strip(c, A, y, t, travel):
    """A superset of every possible intersection at this registration."""
    p = (y - c) @ A
    ys = p[t, 1]
    ids = np.flatnonzero((ys.min(1) <= travel + 1.0e-6) & (ys.max(1) >= -travel - 1.0e-6))
    require(len(ids) > 0, "missing registration strip")
    x = p[t[ids]][:, :, [0, 2]]
    # The signed integer lift must have the same increments on both
    # sides of each shared edge. A common open half-plane per projected
    # triangle additionally excludes the axis from the entire interior.
    a = np.arctan2(x[:, :, 1], x[:, :, 0]) / (2 * np.pi)
    jump = np.round(a[:, :1] - a).astype(int)
    span = np.ptp(a + jump, axis=1)
    e = np.roll(x, -1, axis=1) - x
    z = np.einsum("ijk,ijk->ij", e, e)
    r = -np.einsum("ijk,ijk->ij", e, x)
    ratio = np.divide(r, z, out=np.zeros_like(r), where=z > 0.0)
    delta = norm(x + np.clip(ratio, 0.0, 1.0)[:, :, None] * e)
    gap = float(delta.min()) if span.max() < 0.5 - 1.0e-9 else 0.0
    return ids, jump, gap


def solve_period(tri, material, jump, directions=12):
    """Finite direction relaxation. Certify the *full norm* after solution."""
    ids, rows = np.unique(tri, return_inverse=True)
    rows = rows.reshape(-1, 3)
    G = np.linalg.inv(material[:, 1:] - material[:, :1]) @ np.array(
        [[-1.0, 1.0, 0.0], [-1.0, 0.0, 1.0]]
    )
    theta = np.arange(directions) * np.pi / directions
    M = np.stack([np.cos(theta), np.sin(theta)], 1) @ G
    C = np.concatenate((M, np.einsum("ijk,ik->ij", M, jump)[:, :, None]), axis=2)
    v = len(ids)
    indices = np.c_[rows, np.full(len(rows), v)]
    K = csr_matrix(
        (C.ravel(), np.repeat(indices, directions, axis=0).ravel(), np.arange(0, C.size + 1, 4)),
        shape=(len(tri) * directions, v + 1),
    )
    # A box removes translational freedom in each component. It is
    # irrelevant to validity, since this is only a witness search.
    res = linprog(
        np.r_[np.zeros(v), -1.0],
        A_ub=vstack([K, -K]),
        b_ub=np.ones(2 * K.shape[0]),
        bounds=[(-2500.0, 2500.0)] * v + [(1.0, 2500.0)],
        method="highs",
    )
    require(res.success, "belt witness search failed")
    values = res.x[rows] + jump * res.x[-1]
    g = np.einsum("ijk,ik->ij", G, values)
    scale = max(1.0, norm(g).max()) * (1.0 + 1.0e-7)
    return dict(periodMm=float(res.x[-1] / scale), potentialMm=(res.x[:-1] / scale).tolist())


def check_period(tri, material, jump, certificate):
    """No LP or optimizer state is needed to check the triangle inequalities."""
    ids, rows = np.unique(tri, return_inverse=True)
    v = np.asarray(certificate["potentialMm"], float)
    L = certificate["periodMm"]
    require(
        v.shape == ids.shape and np.all(np.isfinite(v)) and np.isfinite(L) and L > 0.0,
        "invalid belt potential",
    )
    f = v[rows.reshape(-1, 3)] + jump * L
    # Gram(material) - Gram(scalar) must be PSD even between test angles.
    P = material[:, 1:] - material[:, :1]
    u = f[:, 1:] - f[:, :1]
    metric = P @ P.transpose(0, 2, 1)
    remainder = metric - u[:, :, None] * u[:, None, :]
    require(
        np.all(np.diagonal(remainder, axis1=1, axis2=2) > 0.0)
        and np.min(np.linalg.det(remainder)) > 0.0,
        "belt gradient exceeds one",
    )
    return L


def assess(trial, saved=None):
    p = trial["paper"]
    report = trial["report"]
    require(report["mode"] == "reference" and not report["customBody"], "expected original reference")
    config = report["thresholds"]
    R = config["travelMaxMm"]
    stretch = 1.0 + config["extensionMax"]
    near(
        [R, stretch, config["bandMin"], config["coreMin"]],
        [15.0, 1.5, 0.03, 0.05],
        "changed inspection limits",
    )
    q = np.asarray(p["referencePx"]).reshape(-1, 2) * report["mmPerPixel"]
    near(q, np.asarray(p["xy"]).reshape(-1, 2), "not the original flat metric")
    w, t = index(p), index(trial["closed"])
    require(np.array_equal(t, np.asarray(p["paperToSewn"])[w]), "wrong seam correspondence")
    y = xyz(trial["contact"], "placedXYZ")
    skin = xyz(trial["contact"], "bodyXYZ")
    body = index(trial["contact"], "bodyIndex")
    path = find_path(q, w, y, t, R, stretch) if saved is None else saved["chain"]["nodes"]
    chain = check_path(q, w, y, t, path, R, stretch)
    minimum = chain["minScale"]
    # A comparison with a 3 mm outer offset of the taut skin hull, not
    # the probability of contact or a bound for a nonconvex loop.
    gap = 3.0
    width = 120.0 * report["mmPerPixel"]
    tests = {}
    for name, c, A, torso in plane_series(trial, skin):
        ids, jump, r = strip(c, A, y, t, R)
        record = dict(
            name=name,
            originMm=c.tolist(),
            basis=A.tolist(),
            stripFaces=len(ids),
            minAxisDistanceMm=r,
            certified=bool(r > R + 1.0e-6),
        )
        tests[name] = record
        if not record["certified"]:
            continue
        v = (skin - c) @ A
        _, bare, _ = section_segments(v, body, v, body, 0.0, through=[0.0, 0.0])
        ref = outline(bare[:, 0][:, [0, 2]])[1]
        f = t[ids]
        data = q[w[ids]]
        certificate = (
            solve_period(f, data, jump) if saved is None else saved["tests"][name]["certificate"]
        )
        L = check_period(f, data, jump, certificate)
        low = config["coreMin"] if torso else config["bandMin"]
        worn = L * (1.0 + low)
        upper = (ref + 2.0 * np.pi * gap) / worn
        required = minimum * worn
        record.update(
            certificate=certificate,
            skinHullMm=ref,
            minimumExtension=low,
            minWornAtReferenceMm=worn,
            minWornAtAnyScaleMm=required,
            minLengthExcessMm=required - ref,
            minOffsetIfConvexMm=(required - ref) / (2.0 * np.pi),
            maxScaleWithBudget=upper,
            maxWidthWithBudgetCm=width * upper,
            incompatible=bool(upper < minimum),
        )
    valid = [s for s in tests.values() if s["certified"]]
    require(len(tests) == 25 and valid, "missing section constraints")
    key = min(valid, key=lambda r: r["maxScaleWithBudget"])["name"]
    result = dict(
        template=report["template"],
        referenceWidthCm=width,
        travelMm=R,
        stretchCap=stretch,
        chain=chain,
        minWidthCm=width * minimum,
        comparisonOffsetMm=gap,
        tests=tests,
        limiting=key,
        incompatible=[row["name"] for row in valid if row["incompatible"]],
        numberCertified=len(valid),
        arbitraryWindingPaths=True,
        registrationFixed=True,
        assumesUniformScale=True,
        productionReady=False,
    )
    if saved is not None:
        require(result == saved, "modified belt bound")
    return result


def run(prefix, replay):
    f = Path(str(prefix) + ".loop.json")
    trial = json.loads(Path(str(prefix) + ".trial.json").read_text())
    result = assess(trial, json.loads(f.read_text()) if replay else None)
    if not replay:
        write(f, result)
    row = result["tests"][result["limiting"]]
    print(
        prefix,
        result["numberCertified"],
        "minimum width",
        result["minWidthCm"],
        row["name"],
        "taut 3mm comparison",
        row["maxWidthWithBudgetCm"],
        "extra path",
        row["minLengthExcessMm"],
        "mm",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases", type=Path, nargs="+")
    p.add_argument("--audit-only", action="store_true")
    args = p.parse_args()
    for prefix in args.cases:
        run(prefix, args.audit_only)
