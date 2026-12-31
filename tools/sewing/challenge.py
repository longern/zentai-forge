"""Run controlled corruptions against an accepted digital trial and its maps.

Usage: python3 tools/sewing/challenge.py prefix block.zfsew [--layer layer_prefix]
Does not modify the source trials. Writes prefix.negative.json.
"""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import struct
import tempfile

import numpy as np
from block import decode
from verify import audit, build_native, require


@contextmanager
def damage(obj, key, value):
    former = obj[key]
    obj[key] = value
    try:
        yield
    finally:
        obj[key] = former


def run(prefix, block, layer=None):
    saved = Path(prefix + ".trial.json")
    source = Path(prefix + ".glb")
    case = json.loads(saved.read_text())
    p, r = case["paper"], case["report"]
    tests = []

    def refuse(name, f):
        try:
            f()
        except ValueError as exc:
            tests.append(dict(input=name, rejected=True, reason=str(exc)))
        else:
            raise RuntimeError("corruption passed: " + name)

    with tempfile.TemporaryDirectory() as tmp:
        lib = build_native(tmp)

        def verify(glb=source, template=block):
            return audit(case, lib, glb, template)

        require(verify()["digitalPass"], "expected a valid trial")
        # Re-evaluate each cross section without relying on the displayed
        # values or on the browser's choice of connected loop.
        from sections import measure

        for label, obj, field, bad_value in [
            ("wrong limb side", r["bands"][-1], "side", r["bands"][-2]["side"]),
            ("deleted limb loop", r, "bands", r["bands"][:-1]),
            ("interchanged ankle length", r["bands"][-1], "relaxed", 1.0),
            ("incorrect wrist area", r["bands"][7]["skin"][0], 2, -500.0),
            ("tilted section", r["bands"][2]["plane"]["normal"], 1, 3.0),
            ("incorrect neck gauge", r["bands"][0]["local"]["mm60"], "max", 4.0),
            ("oblique screen", r, "bandPass", not r["bandPass"]),
        ]:
            with damage(obj, field, bad_value):
                refuse(label, lambda: measure(case, brief=True))
        # For seam damage, check whether intrinsic mesh constraints also
        # detect it when there is no trusted sewing block.
        ids = p["seams"][3]["pairedPaperIds"]
        routes = r["routes"]
        stations = routes["profiles"][0]["sections"]
        for label, target, key, value in [
            ("obsolete screening record", case, "format", "ZF-SEWN-1"),
            ("incorrect placement label", routes["runs"][0], "rule", "footSide"),
            ("unreported seam", routes, "runs", routes["runs"][:-1]),
            ("incorrect placement flag", routes, "passed", False),
            ("unmeasured section", routes["profiles"][0], "sections", stations[1:]),
            ("misplaced side seam", stations[0], "insetMm", 70.0),
            ("sole height", stations[0], "riseMm", 0.0),
            ("seam", ids, 3, ids[5]),
            ("missing", p, "seams", p["seams"][:-1]),
            ("winding", p, "index", p["index"][1::-1] + p["index"][2:]),
            ("gap", r["seams"], "gapMax", 0.0),
            ("flag", r, "digitalPass", False),
            ("missing path", r, "path", None),
            ("missing interval", r["path"], "segments", []),
            ("swept count", r["path"]["segments"][0]["body"], "sweptPairs", -1),
            ("path orientation", r["path"]["segments"][0], "minReferenceAreaRatio", 0.0),
            ("waypoint", case, "motion", [1.0, 2.0, 3.0]),
            ("separated coordinates", case["open"], "partedXYZ", None),
            ("opening gradient", r["opening"], "openingGradient", -1.0),
            ("no lip movement", case["open"], "partedXYZ", case["open"]["xyz"]),
            ("reversed intervals", r["opening"]["gaps"], "reversingIntervals", 1),
            ("units", case, "units", "m"),
            ("release", case, "productionReady", True),
            ("limit", r["thresholds"], "extensionMax", 0.51),
            ("tangent", case["contact"]["tangentNormals"], 0, 3.1),
            ("contact planes", case["open"]["constraints"], "halfspaces", []),
            ("contact residual", r["closed"], "planeError", 2.0),
            ("strain", case["closed"]["principalExtensionPerFace"], 22, 5.0),
            ("load", case["closed"]["normalLoadKPaPerNode"], 500, 9.0),
            ("section", r["initialRings"][1], "target", 1.0),
            ("initial gauge", r["initialRings"][3]["local"]["mm60"], "min", -2.0),
            ("closed gauge", r["rings"][5]["local"]["mm30"], "max", 4.0),
            ("binding", case["contact"]["triangleAndWeights"], 2, -1.0),
        ]:
            with damage(target, key, value):
                refuse(label, lambda: verify(template=None))
        with damage(p["referencePx"], 0, p["referencePx"][0] + 0.25):
            refuse("reference", verify)
        blob = source.read_bytes()
        n = struct.unpack_from("<I", blob, 12)[0]
        view = json.loads(blob[20 : 20 + n])
        k = view["meshes"][0]["primitives"][0]["attributes"]["POSITION"]
        acc = view["accessors"][k]
        off = (
            28
            + n
            + view["bufferViews"][acc["bufferView"]].get("byteOffset", 0)
            + acc.get("byteOffset", 0)
        )
        bad = Path(tmp) / "damaged.glb"
        buf = bytearray(blob)
        struct.pack_into("<f", buf, off, struct.unpack_from("<f", buf, off)[0] + 0.001)
        bad.write_bytes(buf)
        refuse("GLB point", lambda: verify(bad))
        # Keep the binary geometry intact while tampering with the GLB metadata.
        view["extras"]["productionReady"] = True
        head = json.dumps(view, separators=(",", ":"), ensure_ascii=False).encode()
        head += b" " * (-len(head) % 4)
        bad.write_bytes(
            blob[:8]
            + struct.pack("<II", len(blob) - n + len(head), len(head))
            + blob[16:20]
            + head
            + blob[20 + n :]
        )
        refuse("GLB release", lambda: verify(bad))
    if layer:
        from layout import audit_layout

        with np.load(layer + ".layer.npz") as z:
            inputs = dict(z)

        def check():
            return audit_layout(case, inputs)

        check()
        for label, target, index, value in [
            ("split pixel", inputs["R"], (3, 0, 1), -900.0),
            ("split material", inputs["U"], (5, 2, 0), -1000.0),
            ("split body", inputs["M"], (0, 0, 0), -1.0),
            ("side", inputs["s"], 1, -inputs["s"][1]),
            ("fold", inputs["b"], 0, inputs["b"][1]),
            ("face", inputs["T"], (5, 0), inputs["T"][5, 1]),
        ]:
            with damage(target, index, value):
                refuse(label, check)
        check()
    Path(prefix + ".negative.json").write_text(json.dumps(tests, indent=2) + "\n")
    return tests


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("prefix")
    cli.add_argument("block")
    cli.add_argument("--layer")
    args = cli.parse_args()
    print("Rejected", len(run(args.prefix, decode(args.block), args.layer)), "damaged inputs")
