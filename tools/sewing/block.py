"""Read the same sewing block independently of the application.

Compare needle correspondences and body bindings exactly; separately report
pre-solve placement changes on a customized mandrel.
"""

import gzip
import json
import struct
from pathlib import Path

import numpy as np


def check(ok, label):
    if not ok:
        raise ValueError(label)


def decode(path):
    buf = gzip.decompress(Path(path).read_bytes())
    sig, n = struct.unpack_from("<8sI", buf)
    check(sig == b"ZFSEW2  " and n % 4 == 0, "sewing block format")
    cursor = 12 + n
    h = json.loads(buf[12:cursor])
    v, w, t = [h[k] for k in ("paperNodes", "sewnNodes", "faces")]
    check(all(type(x) is int and 0 < x <= 65535 for x in (v, w)), "sewing vertex dimensions")
    check(type(t) is int and 0 < t == 2 * w - 4, "sewing face count")

    def take(code, count):
        nonlocal cursor
        check(count > 0, "empty field")
        x = np.frombuffer(buf, code, count, offset=cursor)
        cursor += x.nbytes
        check(np.isfinite(x).all(), "invalid template value")
        return x

    check("balancedBits" not in h or h["balancedBits"] == 64, "unknown paper precision")
    a = dict(header=h)
    for k in ("referencePx", "local", "balanced"):
        wide = k == "balanced" and "balancedBits" in h
        a[k] = take("<f8" if wide else "<f4", 2 * v).astype(float)
    for k in ("offsetXYZ", "triangleAndWeights"):
        a[k] = take("<f4", 3 * w).astype(float)
    a["index"] = take("<u2", 3 * t)
    a["paperToSewn"] = take("<u2", v)
    a["seams"] = [(r["key"], take("<u2", 2 * r["count"])) for r in h["runs"]]
    a["panelPerFace"] = take("u1", t)
    check(cursor == len(buf), "trailing block data")
    return a


def validate_export(block, trial):
    p = trial["paper"]
    c = trial["contact"]
    r = trial["report"]
    h = block["header"]
    check(r["template"] == h["id"] and p["panels"] == h["panels"], "wrong sewing block")
    for k in ("index", "panelPerFace", "paperToSewn", "referencePx"):
        check(np.array_equal(block[k], p[k]), "block mismatch in " + k)
    for k in ("triangleAndWeights", "offsetXYZ"):
        check(np.array_equal(block[k], c[k]), "block mismatch in " + k)
    check(len(p["seams"]) == len(block["seams"]), "block seam count")
    for row, (key, pairs) in zip(p["seams"], block["seams"]):
        check(
            row["key"] == key and np.array_equal(pairs, row["pairedPaperIds"]),
            "wrong block seam " + key,
        )
    code = 2166136261
    for i in c["bodyIndex"]:
        code = ((code ^ i) * 16777619) & 0xFFFFFFFF
    check(code == h["topology"], "mandrel triangle order")
    mode = r["mode"]
    if isinstance(mode, str):
        check(
            mode in ("local", "balanced", "reference") and h["mmPerPixel"] == r["mmPerPixel"],
            "template scale",
        )
    else:
        check(abs(mode - r["sheetWidthCm"]) < 1e-9, "explicit raw width")
    raw = block["referencePx"] * r["mmPerPixel"]
    graded = mode in ("local", "balanced")
    standard = block[mode] if graded else raw
    if not graded or (not r["customBody"] and not r.get("adjustment")):
        check(np.array_equal(p["xy"], standard), "paper does not match block")
    return standard.reshape(-1, 2)


def attached_position(contact, points, faces):
    a = np.asarray(contact["triangleAndWeights"]).reshape(-1, 3)
    offset = np.asarray(contact["offsetXYZ"]).reshape(-1, 3)
    check(len(offset) == len(a) and np.isfinite(offset).all(), "mandrel binding length")
    check(
        np.isfinite(a).all() and a[:, 0].min() >= 0 and a[:, 0].max() < len(faces),
        "out of range body attachment",
    )
    keys = a[:, 0].astype(int)
    check(np.array_equal(keys, a[:, 0]), "fractional face number")
    weights = np.column_stack([1 - a[:, 1:].sum(1), a[:, 1:]])
    check(weights.min() >= -1e-6, "mandrel barycentrics")
    return offset + (points[faces[keys]] * weights[:, :, None]).sum(1)


def binding_distance(contact, points, faces, placed, custom):
    attached = attached_position(contact, points, faces)
    check(len(attached) == len(placed), "wrong number of placed nodes")
    error = float(np.linalg.norm(placed - attached, axis=1).max())
    # A grade may re-establish initial clearance on a changed body. Its
    # final placed positions are included in the export and tested again.
    if not custom:
        check(
            np.array_equal(placed, attached.astype(np.float32)), "inconsistent initial body binding"
        )
    return error
