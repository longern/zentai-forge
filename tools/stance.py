"""Bake a fixed standing pose with the GNM Body control skeleton.

World coordinates are centimetres, Y up and Z forward. Angles below are
absolute changes from the bind pose around the *world* X axis. They are
not Euler angles in GNM's bone-local coordinate frames.
"""

import numpy as np
from scipy.sparse import csr_matrix

# A small posterior pelvic rotation, distributed lumbar compensation and
# slight knee flexion. Return to the original foot, hand and head directions.
PITCH = {
    "hips": -5.5,
    "spine_1": -4.0,
    "spine_2": 3.0,
    "spine_3": 3.5,
    "neck": 0.0,
    "left_shoulder": 0.0,
    "right_shoulder": 0.0,
    "left_leg": -2.0,
    "right_leg": -2.0,
    "left_knee": 0.5,
    "right_knee": 0.5,
    "left_foot": 0.0,
    "right_foot": 0.0,
}


def transforms(names, parents, joints, angles):
    """Forward kinematics for the template and joint shape directions together."""
    if not angles.keys() <= set(names):
        raise ValueError("Missing GNM control joint")
    n = len(names)
    rotations = np.empty((n, 3, 3))
    target = np.empty_like(joints)
    for i, (name, parent) in enumerate(zip(names, parents)):
        if parent >= i:
            raise ValueError("Expected parent-first GNM hierarchy")
        if parent < 0:
            target[:, i] = joints[:, i]
        else:
            bone = joints[:, i] - joints[:, parent]
            target[:, i] = target[:, parent] + bone @ rotations[parent].T
        if name in angles:
            angle = np.radians(angles[name])
            c, s = np.cos(angle), np.sin(angle)
            rotations[i] = [[1, 0, 0], [0, c, -s], [0, s, c]]
        else:
            rotations[i] = rotations[parent] if parent >= 0 else np.eye(3)

    # Re-anchor the midpoint of the ankles, including its shape derivatives.
    ankles = [names.index(side + "_foot") for side in ("left", "right")]
    target -= (target[:, ankles] - joints[:, ankles]).mean(axis=1, keepdims=True)
    offsets = target - np.einsum("jik,bjk->bji", rotations, joints)
    return rotations, offsets


def pose_shell(data, skin, bind, rest, basis):
    """Transfer GNM weights onto the closed garment and skin it offline.

    With fixed rotations and weights, skinning is linear in both vertices
    and joint positions. The same transform therefore applies to all 352
    identity directions, including the motion of each joint pivot.
    """
    joints = np.concatenate(
        (data["template_joint_positions"][None], data["joint_identity_basis"])
    ).astype(float) * 100
    rotations, offsets = transforms(
        data["joint_names"].tolist(), data["joint_parent_indices"], joints, PITCH
    )
    weights = bind @ csr_matrix(data["skinning_weights"][:, skin].T)
    weights = weights.multiply(1 / weights.sum(axis=1)).tocsr()
    linear = (weights @ rotations.reshape(len(rotations), 9)).reshape(-1, 3, 3)

    def apply(points, translations):
        shifts = weights @ translations.transpose(1, 0, 2).reshape(len(rotations), -1)
        return np.einsum("nij,bnj->bni", linear, points) + shifts.reshape(
            len(rest), -1, 3
        ).transpose(1, 0, 2)

    posed = apply(rest[None], offsets[:1])[0]
    posed[:, 1] -= posed[:, 1].min()
    # Batch to keep memory bounded during template generation.
    modes = np.empty((len(basis), len(rest), 3))
    for i in range(0, len(basis), 16):
        block = basis[i : i + 16]
        local = bind @ block.transpose(1, 0, 2).reshape(bind.shape[1], -1)
        points = local.reshape(len(rest), -1, 3).transpose(1, 0, 2)
        modes[i : i + len(block)] = apply(points, offsets[i + 1 : i + 1 + len(block)])
    return posed, modes
