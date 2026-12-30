"""Rigid transforms on UR-style poses: [x, y, z, rx, ry, rz], metres and axis-angle radians.

Pure Python so the package needs no numpy. Quaternions are used internally
because a tool pointing straight down is a rotation of pi, where recovering an
axis from a rotation matrix is ill-conditioned.
"""

from __future__ import annotations

import math

Pose = list[float]
_Quat = tuple[float, float, float, float]  # w, x, y, z


def _quat(rotvec: list[float]) -> _Quat:
    angle = math.sqrt(sum(v * v for v in rotvec))
    if angle < 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    scale = math.sin(angle / 2) / angle
    return (math.cos(angle / 2), *(v * scale for v in rotvec))


def _rotvec(q: _Quat) -> list[float]:
    w, *xyz = q if q[0] >= 0 else tuple(-v for v in q)
    norm = math.sqrt(sum(v * v for v in xyz))
    if norm < 1e-12:
        return [0.0, 0.0, 0.0]
    angle = 2 * math.atan2(norm, w)
    return [v * angle / norm for v in xyz]


def _mul(a: _Quat, b: _Quat) -> _Quat:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def _rotate(q: _Quat, v: list[float]) -> list[float]:
    conjugate = (q[0], -q[1], -q[2], -q[3])
    return list(_mul(_mul(q, (0.0, *v)), conjugate)[1:])


def compose(a: Pose, b: Pose) -> Pose:
    """The pose of `b`, given in the frame of `a`, expressed in the frame `a` is given in."""
    qa = _quat(a[3:])
    position = [p + r for p, r in zip(a[:3], _rotate(qa, b[:3]))]
    return position + _rotvec(_mul(qa, _quat(b[3:])))


def invert(pose: Pose) -> Pose:
    w, x, y, z = _quat(pose[3:])
    inverse = (w, -x, -y, -z)
    return [-v for v in _rotate(inverse, pose[:3])] + _rotvec(inverse)
