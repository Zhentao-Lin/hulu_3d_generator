"""Parametric葫芦: ①下肚球 ∩ ②上肚球 ∩ ③颈台（轴对称）。"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, replace
from pathlib import Path
from typing import List, Tuple

import numpy as np


def layout_sphere_centers(p: "GourdParams") -> Tuple[float, float]:
    """球心：细腰约在 0.49h，上肚赤道偏高以接颈台。"""
    h = max(p.height, 1e-6)
    lo_r = p.lower_radius * p.lower_stretch
    up_r = p.upper_radius * p.upper_stretch
    waist_y = _waist_height_y(p)
    lo_y = waist_y - lo_r * 0.46
    up_y = waist_y + up_r * 0.42
    lo_y = max(lo_r * 0.42, lo_y)
    up_y = min(h - p.neck_length - up_r * 0.28, up_y)
    up_y = max(waist_y + up_r * 0.08, up_y)
    return (
        float(np.clip(lo_y / h, 0.30, 0.44)),
        float(np.clip(up_y / h, 0.52, 0.66)),
    )


@dataclass
class GourdParams:
    height: float = 200.0
    lower_radius: float = 68.0
    upper_radius: float = 42.0
    neck_radius: float = 6.5
    neck_length: float = 40.0
    neck_top_radius: float = 4.5
    lower_center: float = 0.38
    upper_center: float = 0.54
    lower_stretch: float = 1.0
    upper_stretch: float = 1.18
    auto_sphere_layout: bool = True
    radial_segments: int = 80
    profile_segments: int = 160

    @staticmethod
    def reference_photo_preset() -> "GourdParams":
        path = Path(__file__).resolve().parent / "assets" / "fitted_params.json"
        if path.is_file():
            import json

            d = json.loads(path.read_text(encoding="utf-8"))
            return GourdParams(**{k: v for k, v in d.items() if k in GourdParams.__dataclass_fields__})
        return GourdParams()

    @staticmethod
    def decorative_preset() -> "GourdParams":
        return GourdParams.reference_photo_preset()

    def clamp(self) -> "GourdParams":
        h = max(40.0, float(self.height))
        neck = min(max(8.0, float(self.neck_length)), h * 0.35)
        lo_r = max(5.0, float(self.lower_radius))
        up_r = max(5.0, float(self.upper_radius))
        n_r = max(2.0, min(float(self.neck_radius), up_r * 0.9))
        n_top = max(1.5, min(float(self.neck_top_radius), n_r * 0.98))
        lo_st = float(np.clip(self.lower_stretch, 0.9, 1.2))
        up_st = float(np.clip(self.upper_stretch, 0.95, 1.35))
        lo_c = float(np.clip(self.lower_center, 0.22, 0.48))
        up_c = float(np.clip(self.upper_center, 0.48, 0.72))
        base = GourdParams(
            height=h,
            lower_radius=lo_r,
            upper_radius=up_r,
            neck_radius=n_r,
            neck_length=neck,
            neck_top_radius=n_top,
            lower_center=lo_c,
            upper_center=up_c,
            lower_stretch=lo_st,
            upper_stretch=up_st,
            auto_sphere_layout=bool(self.auto_sphere_layout),
            radial_segments=int(np.clip(self.radial_segments, 12, 128)),
            profile_segments=int(np.clip(self.profile_segments, 24, 200)),
        )
        if base.auto_sphere_layout:
            lo_c, up_c = layout_sphere_centers(base)
            base = replace(base, lower_center=lo_c, upper_center=up_c)
        y_neck = h - neck
        r_shoulder = _body_radius(y_neck, base)
        if r_shoulder > 1.0:
            n_r = min(n_r, r_shoulder * 0.98)
            n_top = min(n_top, n_r * 0.78)
            base = replace(base, neck_radius=n_r, neck_top_radius=n_top)
        return base


def _smoothstep(t: float) -> float:
    t = float(np.clip(t, 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def _ellipsoid_lobe(y: float, y_center: float, equator_r: float, stretch: float) -> float:
    stretch = max(0.85, stretch)
    axis_h = equator_r * stretch
    dy = (y - y_center) / max(axis_h, 1e-6)
    if abs(dy) >= 1.0:
        return 0.0
    return equator_r * math.sqrt(max(0.0, 1.0 - dy * dy))


def _lower_solid_radius(y: float, p: GourdParams) -> float:
    return _ellipsoid_lobe(y, p.lower_center * p.height, p.lower_radius, p.lower_stretch)


def _upper_solid_radius(y: float, p: GourdParams) -> float:
    return _ellipsoid_lobe(y, p.upper_center * p.height, p.upper_radius, p.upper_stretch)


def _waist_height_y(p: GourdParams) -> float:
    """细腰所在高度（mm）：布局用 0.49h，与实拍腰位对齐。"""
    h = p.height
    lo_r = p.lower_radius * p.lower_stretch
    up_r = p.upper_radius * p.upper_stretch
    frac = 0.49 + 0.035 * (lo_r - up_r) / max(lo_r + up_r, 1e-6)
    return float(np.clip(frac, 0.46, 0.53)) * h


def _neck_solid_radius(y: float, p: GourdParams) -> float:
    h = p.height
    y0 = h - p.neck_length
    if y < y0:
        return float("inf")
    if y > h:
        return 0.0
    u = (y - y0) / max(p.neck_length, 1e-6)
    return p.neck_radius + (p.neck_top_radius - p.neck_radius) * _smoothstep(u)


def _body_radius(y: float, p: GourdParams) -> float:
    rl = _lower_solid_radius(y, p)
    ru = _upper_solid_radius(y, p)
    if rl <= 0.0 and ru <= 0.0:
        return 0.0
    if ru <= 0.0:
        return rl
    if rl <= 0.0:
        return ru

    r_int = min(rl, ru)
    y_w = _waist_height_y(p)
    band = max(5.0, p.height * 0.032)
    y_lo_top = p.lower_center * p.height + p.lower_radius * p.lower_stretch

    # 下球已越过北点时不再用极小的 rl 勒出断层，上肚包络接管
    if y > y_lo_top and rl < ru * 0.35:
        return ru

    if y < y_w - band:
        return rl
    if y > y_w + band:
        return r_int

    u = (y - (y_w - band)) / (2.0 * band)
    u = _smoothstep(float(np.clip(u, 0.0, 1.0)))
    return rl * (1.0 - u) + r_int * u


def radius_at_y(y: float, p: GourdParams) -> float:
    p = p.clamp()
    r = _body_radius(y, p)
    y_neck = p.height - p.neck_length
    rn = _neck_solid_radius(y, p)
    if math.isfinite(rn):
        neck_blend = max(6.0, p.height * 0.065)
        if y >= y_neck:
            r = min(r, rn) if r > 0.0 else rn
        elif y >= y_neck - neck_blend and r > 0.0:
            t = _smoothstep((y - (y_neck - neck_blend)) / neck_blend)
            r = r * (1.0 - t) + min(r, rn) * t

    bottom_band = max(2.5, p.height * 0.025)
    if y < bottom_band and r > 0.0:
        flat = _lower_solid_radius(0.0, p)
        if flat > 0.5:
            t = _smoothstep(1.0 - y / bottom_band)
            r = r * (1.0 - t) + flat * 0.98 * t

    return max(0.0, r)


def waist_metrics(p: GourdParams, samples: int = 400) -> Tuple[float, float]:
    p = p.clamp()
    h = p.height
    y0 = h * 0.36
    y1 = h * 0.62
    ys = np.linspace(y0, y1, samples)
    rs = np.array([_body_radius(float(y), p) for y in ys], dtype=np.float64)
    idx = int(np.argmin(rs))
    return float(ys[idx] / h), float(rs[idx])


def sample_profile(p: GourdParams) -> Tuple[np.ndarray, np.ndarray]:
    p = p.clamp()
    n = p.profile_segments
    t = np.linspace(0.0, 1.0, n + 1)
    y_w, _ = waist_metrics(p, samples=160)
    # 细腰附近稍密采样，避免硬 min 相交处的三角面抖动
    warp = np.exp(-((t - y_w) / 0.06) ** 2)
    warp = warp / max(warp.max(), 1e-6) * 0.12
    tc = np.linspace(0.0, 1.0, n + 1) + warp
    tc = (tc - tc.min()) / max(tc.max() - tc.min(), 1e-6)
    ys = tc * p.height
    rs = np.array([radius_at_y(float(y), p) for y in ys], dtype=np.float64)
    return ys, rs


def revolve_mesh(p: GourdParams) -> Tuple[np.ndarray, np.ndarray]:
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

    top_i = n_y - 1
    if rs[-1] > 0.5:
        top_center = len(vertices)
        vertices.append((0.0, ys[-1], 0.0))
        for j in range(n_theta):
            jn = (j + 1) % n_theta
            i0 = top_i * n_theta + j
            i1 = top_i * n_theta + jn
            faces.append((top_center, i0, i1))

    if rs[0] > 0.5:
        bottom_center = len(vertices)
        vertices.append((0.0, ys[0], 0.0))
        for j in range(n_theta):
            jn = (j + 1) % n_theta
            faces.append((bottom_center, jn, j))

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
    with open(path, "wb") as f:
        header = b"Hulu 3D Gourd" + b"\0" * (80 - 13)
        f.write(header)
        f.write(struct.pack("<I", len(faces)))
        for tri in faces:
            v0, v1, v2 = vertices[tri[0]], vertices[tri[1]], vertices[tri[2]]
            n = np.cross(v1 - v0, v2 - v0)
            ln = np.linalg.norm(n)
            n = n / ln if ln > 1e-8 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
            f.write(struct.pack("<3f", float(n[0]), float(n[1]), float(n[2])))
            for v in (v0, v1, v2):
                f.write(struct.pack("<3f", float(v[0]), float(v[1]), float(v[2])))
            f.write(struct.pack("<H", 0))


def export_obj(path: str, vertices: np.ndarray, faces: np.ndarray) -> None:
    normals = compute_vertex_normals(vertices, faces)
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Hulu gourd — sphere ∩ sphere ∩ neck\n")
        for v in vertices:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for n in normals:
            f.write(f"vn {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}\n")
        for tri in faces:
            a, b, c = tri[0] + 1, tri[1] + 1, tri[2] + 1
            f.write(f"f {a}//{a} {b}//{b} {c}//{c}\n")