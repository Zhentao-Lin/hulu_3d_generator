"""Parametric bottle-gourd (葫芦) surface of revolution and mesh export."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


@dataclass
class GourdParams:
    """Axisymmetric gourd along +Y; profile radius r(y) for y in [0, height]."""

    height: float = 180.0
    lower_radius: float = 55.0
    upper_radius: float = 42.0
    waist_radius: float = 22.0
    neck_radius: float = 12.0
    neck_length: float = 28.0
    lower_center: float = 0.28
    upper_center: float = 0.72
    waist_sharpness: float = 2.2
    radial_segments: int = 48
    profile_segments: int = 80

    def clamp(self) -> "GourdParams":
        h = max(40.0, float(self.height))
        neck = min(max(5.0, float(self.neck_length)), h * 0.45)
        return GourdParams(
            height=h,
            lower_radius=max(5.0, float(self.lower_radius)),
            upper_radius=max(5.0, float(self.upper_radius)),
            waist_radius=max(3.0, min(float(self.waist_radius), min(self.lower_radius, self.upper_radius) - 1)),
            neck_radius=max(2.0, min(float(self.neck_radius), min(self.lower_radius, self.upper_radius))),
            neck_length=neck,
            lower_center=float(np.clip(self.lower_center, 0.12, 0.45)),
            upper_center=float(np.clip(self.upper_center, 0.55, 0.88)),
            waist_sharpness=float(np.clip(self.waist_sharpness, 0.8, 6.0)),
            radial_segments=int(np.clip(self.radial_segments, 12, 128)),
            profile_segments=int(np.clip(self.profile_segments, 24, 200)),
        )


def _smoothstep(t: float) -> float:
    t = float(np.clip(t, 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def radius_at_y(y: float, p: GourdParams) -> float:
    """Blend lower bulb, waist, upper bulb, and neck (profile radius at height y)."""
    h = p.height
    t = y / h
    neck_start = 1.0 - p.neck_length / h
    if t >= neck_start:
        u = (t - neck_start) / max(1.0 - neck_start, 1e-6)
        r_top = p.neck_radius * 0.82
        return p.neck_radius + (r_top - p.neck_radius) * _smoothstep(u)

    y_waist = 0.5 * (p.lower_center + p.upper_center)
    spread = 0.14 + 0.06 / p.waist_sharpness

    def bell(center: float, radius: float, width: float) -> float:
        d = (t - center) / max(width, 1e-6)
        return radius * math.exp(-0.5 * (d * d) * p.waist_sharpness)

    r_lower = bell(p.lower_center, p.lower_radius, spread + 0.04)
    r_upper = bell(p.upper_center, p.upper_radius, spread)
    r_body = max(r_lower, r_upper)

    waist_gate = math.exp(-(((t - y_waist) / (spread * 0.55)) ** 2))
    r_body = r_body * (1.0 - waist_gate) + p.waist_radius * waist_gate
    r_body = min(r_body, max(r_lower, r_upper))

    if t < p.lower_center * 0.6:
        # Flat bottom plateau for printing stability
        bottom = p.lower_radius * (0.35 + 0.65 * t / max(p.lower_center * 0.6, 1e-6))
        r_body = max(r_body, bottom)

    return max(0.8, r_body)


def sample_profile(p: GourdParams) -> Tuple[np.ndarray, np.ndarray]:
    """Return (y, r) arrays along the axis."""
    p = p.clamp()
    ys = np.linspace(0.0, p.height, p.profile_segments + 1)
    rs = np.array([radius_at_y(float(y), p) for y in ys], dtype=np.float64)
    return ys, rs


def revolve_mesh(p: GourdParams) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build triangle mesh (vertices Nx3, faces Mx3 int).
    Axis is Y; profile in X-Y plane revolved around Y.
    """
    p = p.clamp()
    ys, rs = sample_profile(p)
    n_y = len(ys)
    n_theta = p.radial_segments

    vertices: List[Tuple[float, float, float]] = []
    for i, y in enumerate(ys):
        for j in range(n_theta):
            theta = 2.0 * math.pi * j / n_theta
            x = rs[i] * math.cos(theta)
            z = rs[i] * math.sin(theta)
            vertices.append((x, y, z))

    faces: List[Tuple[int, int, int]] = []
    for i in range(n_y - 1):
        for j in range(n_theta):
            jn = (j + 1) % n_theta
            i0 = i * n_theta + j
            i1 = i * n_theta + jn
            i2 = (i + 1) * n_theta + jn
            i3 = (i + 1) * n_theta + j
            faces.append((i0, i2, i1))
            faces.append((i0, i3, i2))

    # Cap bottom (y=0) — optional small disk; skip if r~0
    # Cap top at y=height
    top_i = n_y - 1
    top_center = len(vertices)
    y_top = ys[-1]
    r_top = rs[-1]
    if r_top > 0.5:
        vertices.append((0.0, y_top, 0.0))
        for j in range(n_theta):
            jn = (j + 1) % n_theta
            i0 = top_i * n_theta + j
            i1 = top_i * n_theta + jn
            faces.append((top_center, i0, i1))

    bottom_center = len(vertices)
    if rs[0] > 0.5:
        vertices.append((0.0, ys[0], 0.0))
        for j in range(n_theta):
            jn = (j + 1) % n_theta
            i0 = j
            i1 = jn
            faces.append((bottom_center, i1, i0))

    v = np.array(vertices, dtype=np.float32)
    f = np.array(faces, dtype=np.int32)
    return v, f


def compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    normals = np.zeros_like(vertices)
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    for i in range(3):
        np.add.at(normals, faces[:, i], fn)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    lengths = np.maximum(lengths, 1e-8)
    return (normals / lengths).astype(np.float32)


def export_stl(path: str, vertices: np.ndarray, faces: np.ndarray) -> None:
    """Binary STL."""
    with open(path, "wb") as f:
        header = b"Hulu 3D Gourd" + b"\0" * (80 - 13)
        f.write(header)
        f.write(struct.pack("<I", len(faces)))
        for tri in faces:
            v0, v1, v2 = vertices[tri[0]], vertices[tri[1]], vertices[tri[2]]
            n = np.cross(v1 - v0, v2 - v0)
            ln = np.linalg.norm(n)
            if ln > 1e-8:
                n = n / ln
            else:
                n = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            f.write(struct.pack("<3f", float(n[0]), float(n[1]), float(n[2])))
            for v in (v0, v1, v2):
                f.write(struct.pack("<3f", float(v[0]), float(v[1]), float(v[2])))
            f.write(struct.pack("<H", 0))


def export_obj(path: str, vertices: np.ndarray, faces: np.ndarray) -> None:
    normals = compute_vertex_normals(vertices, faces)
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Hulu gourd mesh\n")
        for v in vertices:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for n in normals:
            f.write(f"vn {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}\n")
        for tri in faces:
            # OBJ is 1-based
            a, b, c = tri[0] + 1, tri[1] + 1, tri[2] + 1
            f.write(f"f {a}//{a} {b}//{b} {c}//{c}\n")