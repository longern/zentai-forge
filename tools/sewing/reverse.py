"""Locate observed photograph marks on the visible layer of a solved garment.

Use only a verified, one-to-one front chart after external contour fitting.
Never substitute the closest edge (or a point on the back) for a missing hit.
"""

import numpy as np
from verify import norm, require
from photo_regions import boundaries, radius


def invert(trial, layout, photo_vertices, observations):
    faces = layout["T"]
    front = np.flatnonzero(layout["s"] > 0)
    xy = photo_vertices[faces[front]]
    delta = xy[:, 1:] - xy[:, :1]
    require(np.all(np.linalg.det(delta) < 0), "inverse map expects an upright photo")
    inverse = np.linalg.inv(delta)
    lo, hi = xy.min(1), xy.max(1)
    raw = np.asarray(trial["paper"]["referencePx"]).reshape(-1, 2)
    sheet = np.asarray(trial["paper"]["xy"]).reshape(-1, 2)
    paper_ids = np.asarray(trial["paper"]["index"]).reshape(-1, 3)
    xyz = np.asarray(trial["closed"]["xyz"]).reshape(-1, 3)
    triangles = np.asarray(trial["closed"]["index"]).reshape(-1, 3)
    names = trial["paper"]["panels"]
    panels = [names[i] for i in trial["paper"]["panelPerFace"]]
    segments, exterior = boundaries(
        faces[front],
        photo_vertices,
        np.asarray(panels)[np.asarray(layout["parents"])[front]],
    )
    edges = layout["b"]
    rim = photo_vertices[edges]
    tangent = np.roll(rim, -1, 0) - rim
    size = (tangent * tangent).sum(1)

    def hit(point):
        k = np.flatnonzero(((lo - 1e-7 <= point) & (point <= hi + 1e-7)).all(1))
        ab = np.einsum("ni,nij->nj", point - xy[k, 0], inverse[k])
        weights = np.column_stack((1 - ab.sum(1), ab))
        matches = []
        for i in np.flatnonzero(weights.min(1) >= -1e-8):
            f = int(front[k[i]])
            tri = int(layout["parents"][f])
            u = weights[i]
            source = u @ layout["M"][f]
            v = paper_ids[tri]
            require(norm(u @ xy[k[i]] - point) < 1e-6, "reverse projection drift")
            matches.append(
                dict(
                    panel=panels[tri],
                    sourceFace=tri,
                    bary=source.tolist(),
                    xyzMm=(source @ xyz[triangles[tri]]).tolist(),
                    referencePx=(source @ raw[v]).tolist(),
                    paperMm=(source @ sheet[v]).tolist(),
                )
            )
        direction = point - rim
        distance = float(
            norm(
                direction
                - np.clip((direction * tangent).sum(1) / size, 0, 1)[:, None] * tangent
            ).min()
        )
        # On an edge or an exact vertex preserve all incident material addresses.
        for a in matches[1:]:
            require(
                norm(np.subtract(a["xyzMm"], matches[0]["xyzMm"])) < 1e-5,
                "layer overlap",
            )
        return matches, distance

    records = []
    offsets = np.array([[0, 0], [5, 0], [-5, 0], [0, 5], [0, -5]])
    for mark in observations["landmarks"]:
        point = np.asarray(mark["photo"])
        name = mark["paper"][0]
        results = [hit(point + delta) for delta in offsets]
        matches, gap = results[0]
        count = sum({a["panel"] for a in choices} == {name} for choices, _ in results)
        classes = sorted({a["panel"] for a in matches})
        margin, edge, bid = radius(point, segments)
        robust = bool(classes == [name] and margin > 5.0 + 1.0e-7)
        require(
            not robust or count == len(results), "photo neighbourhood contradiction"
        )
        # Forward-inverse consistency is a separate check. It verifies
        # transport on the visible side, not the accuracy of the photograph.
        if mark["visible"]:
            q, _ = hit(np.asarray(mark["expected"]))
            require(
                any(
                    a["panel"] == name
                    and norm(np.subtract(a["referencePx"], mark["paper"][1:])) < 1e-5
                    for a in q
                ),
                "visible projection changed material addresses",
            )
        records.append(
            dict(
                name=mark["name"],
                primary=mark["primary"],
                photoPx=mark["photo"],
                expectedPanel=name,
                expectedVisible=mark["visible"],
                observedPanels=classes,
                matchesPanel=classes == [name],
                sameAtAll5=(count == len(results)),
                sameAtCount=count,
                rimDistancePx=gap,
                addresses=matches,
                disc5px=robust,
                boundaryPx=edge.tolist(),
                toPanelBoundaryPx=margin,
                boundaryType="silhouette" if exterior[bid] else "seam",
            )
        )
    primary = [a for a in records if a["primary"]]
    return dict(
        marks=len(primary),
        outside=sum(not a["addresses"] for a in primary),
        samePanel=sum(a["matchesPanel"] for a in primary),
        stableAt5px=sum(a["sameAtAll5"] for a in primary),
        stableDisc5px=sum(a["disc5px"] for a in primary),
        landmarks=records,
    )
