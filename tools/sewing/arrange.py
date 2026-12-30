"""Controlled lay, separate from the unheld table experiment.

Five pairs of small material patches resist transverse misalignment of
the observed axes. They can translate, change length and rise off the
bed. The directions are read from a separate record without any interior
motif positions. The guide forces are reported, not attributed to friction.
"""

from pathlib import Path
import json

import numpy as np
import scipy.sparse as sp

from photo import hip_axes
from verify import norm, near, require


def landmarks(trial, d):
    paper = trial["paper"]
    x = d["x"]
    w = np.asarray(paper["paperToSewn"])
    seams = {s["key"]: w[np.asarray(s["pairedPaperIds"]).reshape(-1, 2)] for s in paper["seams"]}

    def at(tag, k):
        a, b = seams[tag][k]
        require(a == b, "unwelded endpoint")
        return x[a] * [1, -1]

    shoulder = [at("frontArm-" + side, 0) for side in "LR"]
    trunk = np.array([np.mean(shoulder, 0), at("seat", -1)])
    groups = np.asarray(paper["panelPerFace"])[d["parents"]]
    hips = hip_axes(trunk, x[d["T"][groups == paper["panels"].index("M")]] * [1, -1])
    output = {"torso": trunk}
    for i, side in enumerate("LR"):
        output["arm" + side] = np.array([shoulder[i], at("finger4-" + side, -1)])
        output["leg" + side] = np.array([hips[i], at("footOuter-" + side, -1)])
    return {k: v * [1, -1] for k, v in output.items()}


def observed():
    return json.loads(Path(__file__).with_name("axes.json").read_text())


class Fixture:
    def __init__(self, X, mass, axes, directions, *, radius=25.0, stiffness=3.0):
        require(set(axes) == set(directions) and stiffness > 0 and radius > 0, "invalid directions")
        self.radius = radius
        self.stiffness = stiffness
        self.names = list(axes)
        shapes = []
        vectors = []
        for name, frame in axes.items():
            for p in frame:
                s = np.maximum(0.0, 1.0 - np.sum((X - p) ** 2, axis=1) / radius**2)
                w = s * s * mass
                require((w > 0).sum() >= 3, "insufficient contact with layout fixture")
                shapes.append(w / w.sum())
            a, b = np.asarray(directions[name], float)
            v = (b - a) * [1, -1]
            require(norm(v) > 1.0e-9, "missing lay direction")
            vectors.append(v / norm(v))
        self.unit = np.asarray(vectors)
        self.perp = self.unit[:, ::-1] * [-1, 1]
        self.weights = np.reshape(shapes, (-1, 2, len(X)))
        delta = self.weights[:, 1] - self.weights[:, 0]
        normal = np.c_[self.perp, np.zeros(len(self.perp))]
        self.rows = sp.csr_matrix((normal[:, None, :] * delta[:, :, None]).reshape(len(delta), -1))
        self.tangent = stiffness * (self.rows.T @ self.rows)

    def energy(self, z):
        residual = self.rows @ z.ravel()
        return (
            0.5 * self.stiffness * float(residual @ residual),
            (self.stiffness * (self.rows.T @ residual)).reshape(z.shape),
        )

    def diagnose(self, z):
        centres = self.weights @ z
        d = centres[:, 1, :2] - centres[:, 0, :2]
        along = np.sum(d * self.unit, axis=1)
        require(along.min() > 0, "axis turned backwards")
        span = np.sum(d * self.perp, axis=1)
        lateral = self.stiffness * span
        forces = self.perp * lateral[:, None]
        # Independent reassembly from the two load patches, including torque.
        G = (self.weights[:, 1] - self.weights[:, 0]).T @ forces
        energy, g = self.energy(z)
        near(G, g[:, :2], "incorrect lay forces", 1.0e-8)
        near(g[:, 2], 0.0, "vertical guide force")
        near(g.sum(0), [0.0, 0.0, 0.0], "unbalanced rig", 1.0e-9)
        near(0.5 * lateral @ span, energy, "directional energy", 1.0e-6)
        info = {}
        for k, name in enumerate(self.names):
            info[name] = dict(
                centresMm=centres[k].tolist(),
                unit=self.unit[k].tolist(),
                transverseErrorMm=float(span[k]),
                errorDeg=float(np.degrees(np.arctan2(span[k], along[k]))),
                endpointForceN=float(abs(lateral[k]) * 0.001),
                proximalN=(forces[k] * 0.001).tolist(),
                nodes=(self.weights[k] > 0.0).sum(1).tolist(),
            )
        return dict(
            radiusMm=self.radius,
            stiffnessMilliNPerMm=self.stiffness,
            energyMilliNmm=energy,
            axes=info,
            maxForceN=float(abs(lateral).max() * 0.001),
            sumEndpointForcesN=float(abs(lateral).sum() * 0.002),
            measuredFriction=False,
            independentOfInteriorMarks=True,
        )


def fixture(trial, d, bed):
    return Fixture(d["x"], bed.mass, landmarks(trial, d), observed())
