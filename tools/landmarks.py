"""Carry measurement lines onto refined triangles and check independent GNM fingertips."""

import json

import numpy as np
from scipy.spatial import cKDTree


def sections(loops, body, parents, bary):
    # Clip each segment in the original face's barycentric plane. Adjacent
    # children share the same crossing, even if their printed positions differ.
    lookup = {tuple(sorted(t)): i for i, t in enumerate(body)}
    result = {}
    for name in ["chest", "underbust", "waist", "abdomen", "highHip", "hip"]:
        loop = loops[name]
        spans = []
        for a, b in zip(loop, loop[1:] + loop[:1]):
            face = lookup[tuple(sorted(set(a[:2] + b[:2])))]

            def coord(sample, face=face):
                i, j, t = sample
                return (body[face] == i) * (1 - t) + (body[face] == j) * t

            start, end = np.searchsorted(parents, [face, face + 1])
            length = 0
            for child in range(start, end):
                u, v = np.linalg.solve(
                    bary[child].T, np.array([coord(a), coord(b)]).T
                ).T
                low, high = 0.0, 1.0
                for r, s in zip(u, v):
                    if r < 0 and s < 0:
                        high = -1
                    elif r < 0:
                        low = max(low, r / (r - s))
                    elif s < 0:
                        high = min(high, r / (r - s))
                if high - low < 1e-9:
                    continue
                length += high - low
                spans.append(
                    [
                        child,
                        *np.r_[u + low * (v - u), u + high * (v - u)].round(9).tolist(),
                    ]
                )
            assert abs(length - 1) < 1e-6
        result[name] = spans
    return result


def project(out, body, parents, bary, bones, xyz, weld, index, uv):
    bary = bary / bary.sum(-1, keepdims=True)
    measures = json.loads((out / "measurements.json").read_text())["landmarks"]
    lines = sections(measures, body, parents, bary)
    (out / "paths.json").write_text(json.dumps(lines, separators=(",", ":")))
    # Defined from the bones before looking at 2D coordinates. A reused
    # wrong UV in both directions cannot pass the anatomical test.
    tree = cKDTree(xyz)
    tips = []
    centres = (bary.mean(1)[:, :, None] * xyz[body[parents]]).sum(1)
    for sign, side in [(-1, "L"), (1, "R")]:
        for finger, end in enumerate(bones[sign][:, -1]):
            pin = int(tree.query(end)[1])
            faces = np.where(np.linalg.norm(centres - end, axis=1) < 1.4)[0].tolist()
            copies = np.unique(uv[weld == pin], axis=0)
            print(side, finger, pin, len(faces), copies.round(2).tolist())
            assert len(faces) > 4
            tips.append({"side": side, "finger": finger, "vertex": pin, "faces": faces})
    (out / "fingertips.json").write_text(json.dumps(tips, separators=(",", ":")))
