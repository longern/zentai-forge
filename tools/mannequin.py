"""Extract the complementary head from the original 175 cm Husky base GLB.

Run with the uncut standard white GLB from before the standing-pose change.
The sample was clipped horizontally at y=1516 mm. This half of the cut
is used only for preview. Weld the UV seams before computing smooth normals.
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

source = Path(sys.argv[1]).read_bytes()
start = struct.unpack_from("<I", source, 12)[0] + 28
views = json.loads(source[20:start-8])["bufferViews"]


def read(view, dtype):
    info = views[view]
    offset = start + info.get("byteOffset", 0)
    return np.frombuffer(source[offset:offset+info["byteLength"]], dtype).reshape(-1, 3)


positions = read(0, "<f4").astype(float)
indices = read(3, "<u2")
cut = 1.516
triangles = []
for vertices in positions[indices]:
    if vertices[:, 1].max() < cut:
        continue
    polygon = []
    for j, point in enumerate(vertices):
        before = vertices[j-1]
        if (before[1] < cut) != (point[1] < cut):
            ratio = (cut - before[1]) / (point[1] - before[1])
            polygon.append(before + ratio * (point - before))
        if point[1] >= cut:
            polygon.append(point)
    for j in range(1, len(polygon)-1):
        triangles.extend([polygon[0], polygon[j], polygon[j+1]])

vertices, order = np.unique(np.asarray(triangles, dtype="<f4"), axis=0, return_inverse=True)
assert len(vertices) < 65536
Path("public/examples/husky/mannequin.bin").write_bytes(
    struct.pack("<I", len(vertices)) + vertices.tobytes() + order.astype("<u2").tobytes()
)
