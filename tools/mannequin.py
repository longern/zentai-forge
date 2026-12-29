"""Rebind the S18 example to the current 175 cm template (Node, NumPy, SciPy).

Run from the project root. The original collar and spine coordinates in
husky-bind.json are edge fractions and barycentric coordinates, respectively,
in the pre-standing-pose mesh. Retain the example's printed UVs and topology.
"""
import hashlib
import json
import struct
import subprocess
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def template():
    source = """
    import {readFileSync} from 'node:fs'
    import {createTemplate} from './src/engine/mesh.ts'
    const fit = await createTemplate(new Uint8Array(readFileSync('public/garment.bin')).buffer)
    const m = await fit({})
    process.stdout.write(Buffer.concat([m.positions, m.normals, m.index].map(a =>
      Buffer.from(a.buffer, a.byteOffset, a.byteLength))))
    """
    raw = subprocess.check_output(['node', '--experimental-strip-types', '--input-type=module', '-e', source])
    points = np.frombuffer(raw, '<f4', 2*25622*3).reshape(2, -1, 3).astype(float)
    faces = np.frombuffer(raw, '<u2', offset=points.size*4).reshape(47000, 3)
    return points[0]*1000, points[1], faces


def clip(p, n, faces, neck):
    # Cut once so the mannequin and suit share exactly the same boundary.
    i, j = neck[:, :2].astype(int).T
    fraction = neck[:, 2, None]
    def mix(x):
        return x[i]*(1-fraction) + x[j]*fraction

    seams = {tuple(edge): k+len(p) for k, edge in enumerate(zip(i, j))}
    lower = p[:, 1] < 1516
    assert (lower[i] != lower[j]).all()
    body, head = [], []
    for face, mask in zip(faces, lower[faces]):
        if mask.all() or not mask.any():
            (body if mask[0] else head).append(face)
            continue
        top, bottom = [], []
        for k, v in enumerate(face):
            if mask[k] != mask[k-1]:
                v0 = seams[tuple(sorted((face[k-1], v)))]
                top.append(v0)
                bottom.append(v0)
            (bottom if mask[k] else top).append(v)
        for poly, dst in [(top, head), (bottom, body)]:
            for k in range(1, len(poly)-1):
                dst.append([poly[0], poly[k], poly[k+1]])
    return np.vstack((p, mix(p))), np.vstack((n, unit(mix(n)))), np.asarray(body), np.asarray(head)


def posterior(p, faces):
    tri = p[faces]
    a, b, c = tri[(tri[:, :, 2] < 0).all(1) & (abs(tri[:, :, 0]) < 90).all(1)
                  & (tri[:, :, 1] > 890).all(1)].transpose(1, 0, 2)
    # Orthographic projection onto the actual posterior triangles, in mm.
    def depth(x, y):
        keep = ((np.minimum(a[:, 0], np.minimum(b[:, 0], c[:, 0])) <= x)
                & (np.maximum(a[:, 0], np.maximum(b[:, 0], c[:, 0])) >= x)
                & (np.minimum(a[:, 1], np.minimum(b[:, 1], c[:, 1])) <= y)
                & (np.maximum(a[:, 1], np.maximum(b[:, 1], c[:, 1])) >= y))
        z = []
        for triangle in np.stack((a[keep], b[keep], c[keep]), axis=1):
            weights = np.linalg.solve(np.c_[triangle[:, :2], np.ones(3)].T, [x, y, 1])
            if min(weights) >= -1e-8:
                z.append(weights @ triangle[:, 2])
        return min(z)
    return depth


def zipper(rows, anchors, depth):
    teeth = [(y, *d) for y in range(963, 1512, 3) for d in [(6.6, 1.55, 1.55), (2.3, .91, 2.3)]]
    teeth.extend([(1503, 5.2, 7.5, 3.8), (1485, 3, 13, 4.7), (1473, 4, 2, 5.)])
    vertices = []
    for yc, w, h, offset in teeth:
        for x, original in [(-w, yc-h), (w, yc-h), (w, yc+h), (-w, yc+h)]:
            y = np.interp(original, rows, anchors[:, 1])
            vertices.append([x, y, depth(x, y)-offset])
    v = np.asarray(vertices).reshape(-1, 4, 3)
    normals = unit(np.cross(v[:, 2]-v[:, 0], v[:, 1]-v[:, 3]))
    return v.reshape(-1, 3), np.repeat(normals, 4, axis=0)


def tail(root, depth):
    # Original tail centreline and radii. Bend only the attachment, keeping
    # the distance between stations and the roll of the printed tip.
    ctrl = np.array([
        [0, 988, -94, 22], [0, 952, -145, 34], [0, 870, -192, 41], [0, 792, -205, 46],
        [0, 736, -211, 50], [-11.52, 693, -214, 54], [-43, 661.52, -217, 57],
        [-86, 650, -220, 60], [-129, 661.52, -222, 60], [-160.48, 693, -224, 57],
        [-172, 736, -226, 50], [-172, 789, -228, 35], [-166, 839, -230, 14], [-160, 865, -230, .45],
    ])
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ctrl[:, :3], axis=0), axis=1))]
    s = np.linspace(0, d[-1], 121)
    curve = CubicSpline(d, ctrl[:, :3], bc_type='natural')
    radius = PchipInterpolator(d, ctrl[:, 3])(s)
    v = unit(curve(s, 1))
    a = unit(np.cross(v, [0, 0, 1]))
    b = np.cross(v, a)
    slope = (depth(root[0], root[1]+10) - depth(root[0], root[1]-10))/20
    delta = np.arctan(slope) - np.arctan2(v[0, 1], -v[0, 2])

    def rotate(q, station):
        t = np.minimum(station/105, 1)
        angle = delta*(1-t*t*(3-2*t))
        c, sn = np.cos(angle), np.sin(angle)
        x, y, z = q.T
        return np.column_stack((x, c*y-sn*z, sn*y+c*z))

    offsets = rotate(np.diff(curve(s), axis=0), (s[:-1]+s[1:])/2)
    centers = root + np.vstack((np.zeros(3), np.cumsum(offsets, axis=0)))
    phi = np.arange(48)*np.pi/24
    ring = (rotate(a, s)[:, None]*np.cos(phi)[:, None] + rotate(b, s)[:, None]*np.sin(phi)[:, None])
    points = centers[:, None] + ring*radius[:, None, None]
    # Tuck the first ring 0.6 mm into the suit and fade out this correction.
    shift = [depth(x, y)+.6-z for x, y, z in points[0]]
    points[:, :, 2] += np.maximum(1-s[:, None]/35, 0)**2*shift
    normals = unit(np.cross(np.roll(points, -1, axis=1)-np.roll(points, 1, axis=1),
                            np.gradient(points, axis=0)))
    assert (normals*ring).sum(2).min() > 0
    return [np.column_stack((x, x[:, :1])).reshape(-1, 3) for x in (points, normals)]


def main():
    folder = Path('public/examples/husky')
    file = folder/'Husky.glb'
    src = file.read_bytes()
    size = struct.unpack_from('<I', src, 12)[0]
    doc = json.loads(src[20:20+size])
    raw = bytearray(src[28+size:])
    bind = json.loads(Path('tools/husky-bind.json').read_text())
    p, n, faces = template()
    xyz, normal, body, head = clip(p, n, faces, np.array(bind['neck']))

    def attribute(mesh, name):
        primitive = doc['meshes'][mesh]['primitives'][0]
        key = primitive['indices'] if name == 'indices' else primitive['attributes'][name]
        acc = doc['accessors'][key]
        view = doc['bufferViews'][acc['bufferView']]
        offset = view.get('byteOffset', 0) + acc.get('byteOffset', 0)
        dtype = {5123: '<u2', 5126: '<f4'}[acc['componentType']]
        width = {'SCALAR': 1, 'VEC3': 3}[acc['type']]
        return acc, np.frombuffer(raw, dtype, acc['count']*width, offset).reshape(-1, 3)

    def replace(mesh, coords, normals):
        for name, data in [('POSITION', coords/1000), ('NORMAL', normals)]:
            acc, target = attribute(mesh, name)
            assert target.shape == data.shape and np.isfinite(data).all()
            target[:] = data
            acc.update(min=target.min(0).tolist(), max=target.max(0).tolist())

    # Extra UV splits at the paw pads retain the same triangle corners.
    order = attribute(0, 'indices')[1]
    mapping = np.full(len(attribute(0, 'POSITION')[1]), -1)
    mapping[order] = body
    assert mapping.min() >= 0 and np.array_equal(mapping[order], body)
    replace(0, xyz[mapping], normal[mapping])
    spine = np.array(bind['spine'])
    anchors = (p[spine[:, 1:4].astype(int)]*spine[:, 4:, None]).sum(1)
    depth = posterior(p, faces)
    replace(1, *zipper(spine[:, 0], anchors, depth))
    replace(2, *tail(anchors[spine[:, 0] == 988][0], depth))

    vertices, index = np.unique((xyz[head].reshape(-1, 3)/1000).astype('<f4'), axis=0, return_inverse=True)
    assert len(vertices) < 65536
    doc['asset']['generator'] = 'Zentai Forge / S18 colour transfer / standing-v1'
    meta = json.dumps(doc, separators=(',', ':')).encode()
    meta += b' ' * (-len(meta) % 4)
    out = (struct.pack('<4sIII4s', b'glTF', 2, 28+len(meta)+len(raw), len(meta), b'JSON') + meta
           + struct.pack('<I4s', len(raw), b'BIN\0') + raw)
    file.write_bytes(out)
    (folder/'mannequin.bin').write_bytes(struct.pack('<I', len(vertices))+vertices.tobytes()+index.astype('<u2').tobytes())
    print('Edition for src/engine/husky.ts:', len(out), hashlib.sha256(out).hexdigest())


if __name__ == '__main__':
    main()
