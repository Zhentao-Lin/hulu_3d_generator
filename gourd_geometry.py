"""Parametric葫芦: 三段轮廓（下椭圆 + 上椭圆 + 颈）旋转成 3D。

断开时自动把上段下移，保证轮廓始终连续。
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, replace
from pathlib import Path
from typing import List, Tuple

import numpy as np


def _lobe_poles(
    center_frac: float,
    radius: float,
    stretch: float,
    height: float,
    stretch_north: float | None = None,
) -> Tuple[float, float]:
    """Return (south_y, north_y) of an elliptical lobe (optional asymmetric north)."""
    a_s = max(radius * stretch, 1e-6)
    a_n = max(radius * (stretch if stretch_north is None else stretch_north), 1e-6)
    y_c = center_frac * height
    return y_c - a_s, y_c + a_n


def layout_sphere_centers(p: "GourdParams") -> Tuple[float, float]:
    """推荐球心：细腰约在 0.40h，上肚接颈。"""
    h = max(p.height, 1e-6)
    lo_r = p.lower_radius * p.lower_stretch
    up_r = p.upper_radius * p.upper_stretch
    waist_y = 0.40 * h
    lo_y = waist_y - lo_r * 0.42
    up_y = waist_y + up_r * 0.40
    lo_y = max(lo_r * 0.40, lo_y)
    # 全部相对高度/半径，保证改总高时等比
    up_y = min(h - max(p.neck_length, 0.10 * h) - up_r * 0.20, up_y)
    return (
        float(np.clip(lo_y / h, 0.14, 0.40)),
        float(np.clip(up_y / h, 0.42, 0.70)),
    )


def _auto_connect_parts(p: "GourdParams") -> "GourdParams":
    """若上肚与下肚/颈脱节，把上段整体下移直到重叠连接。"""
    h = p.height
    # 重叠带随半径缩放（禁止固定 mm，否则改总高会破坏等比）
    overlap = min(p.lower_radius, p.upper_radius) * 0.12

    lo_c = p.lower_center
    up_c = p.upper_center
    up_north_st = getattr(p, "upper_north_stretch", p.upper_stretch * 1.35)
    lo_south, lo_north = _lobe_poles(lo_c, p.lower_radius, p.lower_stretch, h)
    up_south, up_north = _lobe_poles(up_c, p.upper_radius, p.upper_stretch, h, up_north_st)

    # 上肚南极必须伸进下肚北极以下（形成重叠带）
    if up_south > lo_north - overlap:
        need_south = lo_north - overlap
        axis_up = p.upper_radius * p.upper_stretch
        # 下移上肚：center = need_south + axis
        up_c = (need_south + axis_up) / h
        up_c = float(np.clip(up_c, lo_c + 0.12, 0.72))
        up_south, up_north = _lobe_poles(up_c, p.upper_radius, p.upper_stretch, h, up_north_st)
        # 若仍不够，继续下移直到重叠或贴住下球心上限
        guard = 0
        while up_south > lo_north - overlap and guard < 40:
            up_c -= 0.01
            if up_c <= lo_c + 0.10:
                up_c = lo_c + 0.10
                break
            up_south, up_north = _lobe_poles(up_c, p.upper_radius, p.upper_stretch, h, up_north_st)
            guard += 1

    p = replace(p, lower_center=lo_c, upper_center=float(np.clip(up_c, 0.14, 0.72)))

    # 颈根必须落在上肚北半球内（不能悬空）
    _, up_north = _lobe_poles(
        p.upper_center, p.upper_radius, p.upper_stretch, h, getattr(p, "upper_north_stretch", up_north_st)
    )
    attach = _stem_attach_y(p)
    if attach > up_north - 0.005 * h:
        attach = up_north - max(0.02 * h, p.upper_radius * 0.08)
    neck = float(np.clip(h - attach, 0.04 * h, h * 0.45))
    p = replace(p, neck_length=neck)

    # 葫芦口不超过附着处上肚；梗可以远细于口
    r_sh = _upper_solid_radius(h - neck, p)
    if r_sh > 1e-6:
        n_r = min(p.neck_radius, r_sh * 0.98)
        n_top = min(p.neck_top_radius, n_r * 0.55)
        p = replace(p, neck_radius=n_r, neck_top_radius=n_top)
    return p


@dataclass
class GourdParams:
    height: float = 200.0
    lower_radius: float = 66.0
    upper_radius: float = 42.0
    # neck_radius = 葫芦口；neck_top_radius = 梗顶；mouth_ratio = 口段占颈长比例
    neck_radius: float = 4.0
    neck_length: float = 55.0
    neck_top_radius: float = 2.2
    mouth_ratio: float = 0.42
    lower_center: float = 0.18
    upper_center: float = 0.50
    # 角度深度：>1 更瘦长，<1 更扁圆
    lower_stretch: float = 0.90
    upper_stretch: float = 0.94
    # 上肚北半球额外拉长（>1 时肩→颈更接近实拍细长弧，而非对称椭圆）
    upper_north_stretch: float = 1.35
    # 底部裁切：从底往上裁掉的高度比例（0=不裁）
    bottom_crop: float = 0.0
    auto_sphere_layout: bool = False
    # 断开时自动下移上段以保持连接
    auto_connect: bool = True
    radial_segments: int = 96
    profile_segments: int = 180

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
        # 线性尺寸下限随高度比例，避免改总高时被固定 mm 卡死而破等比
        neck = min(max(0.04 * h, float(self.neck_length)), h * 0.45)
        lo_r = max(0.025 * h, float(self.lower_radius))
        up_r = max(0.025 * h, float(self.upper_radius))
        n_r = max(0.015 * h, min(float(self.neck_radius), up_r * 0.65))
        n_top = max(0.006 * h, min(float(self.neck_top_radius), n_r * 0.65))
        mouth = float(np.clip(getattr(self, "mouth_ratio", 0.42), 0.22, 0.65))
        lo_st = float(np.clip(self.lower_stretch, 0.70, 1.40))
        up_st = float(np.clip(self.upper_stretch, 0.70, 1.40))
        up_n = float(np.clip(getattr(self, "upper_north_stretch", 1.35), 0.90, 2.40))
        lo_c = float(np.clip(self.lower_center, 0.08, 0.48))
        up_c = float(np.clip(self.upper_center, 0.30, 0.75))
        crop = float(np.clip(self.bottom_crop, 0.0, 0.25))
        base = GourdParams(
            height=h,
            lower_radius=lo_r,
            upper_radius=up_r,
            neck_radius=n_r,
            neck_length=neck,
            neck_top_radius=n_top,
            mouth_ratio=mouth,
            lower_center=lo_c,
            upper_center=up_c,
            lower_stretch=lo_st,
            upper_stretch=up_st,
            upper_north_stretch=up_n,
            bottom_crop=crop,
            auto_sphere_layout=bool(self.auto_sphere_layout),
            auto_connect=bool(self.auto_connect),
            radial_segments=int(np.clip(self.radial_segments, 12, 128)),
            profile_segments=int(np.clip(self.profile_segments, 24, 200)),
        )
        # crop=0：抬高下球心，让南极落在 y=0，避免“没裁却缺一大块底”
        if base.bottom_crop <= 1e-6:
            min_lo_c = (base.lower_radius * base.lower_stretch) / h
            if base.lower_center < min_lo_c:
                base = replace(base, lower_center=float(np.clip(min_lo_c, 0.08, 0.48)))
        if base.auto_sphere_layout:
            lo_c, up_c = layout_sphere_centers(base)
            base = replace(base, lower_center=lo_c, upper_center=up_c)
            if base.bottom_crop <= 1e-6:
                min_lo_c = (base.lower_radius * base.lower_stretch) / h
                if base.lower_center < min_lo_c:
                    base = replace(base, lower_center=float(np.clip(min_lo_c, 0.08, 0.48)))
        if base.auto_connect:
            base = _auto_connect_parts(base)
        else:
            attach = _stem_attach_y(base)
            base = replace(base, neck_length=float(np.clip(h - attach, 0.04 * h, h * 0.45)))
        return base


def _smoothstep(t: float) -> float:
    t = float(np.clip(t, 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def _smootherstep(t: float) -> float:
    t = float(np.clip(t, 0.0, 1.0))
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def _ellipsoid_lobe(
    y: float,
    y_center: float,
    equator_r: float,
    stretch_south: float,
    stretch_north: float | None = None,
) -> float:
    stretch_south = max(0.70, stretch_south)
    stretch_north = max(0.70, stretch_south if stretch_north is None else stretch_north)
    axis_h = equator_r * (stretch_north if y >= y_center else stretch_south)
    dy = (y - y_center) / max(axis_h, 1e-6)
    if abs(dy) >= 1.0:
        return 0.0
    return equator_r * math.sqrt(max(0.0, 1.0 - dy * dy))


def _lower_solid_radius(y: float, p: GourdParams) -> float:
    return _ellipsoid_lobe(y, p.lower_center * p.height, p.lower_radius, p.lower_stretch)


def _upper_solid_radius(y: float, p: GourdParams) -> float:
    return _ellipsoid_lobe(
        y,
        p.upper_center * p.height,
        p.upper_radius,
        p.upper_stretch,
        getattr(p, "upper_north_stretch", p.upper_stretch * 1.35),
    )


def _smooth_max(a: float, b: float, k: float) -> float:
    if k <= 1e-6:
        return max(a, b)
    h = float(np.clip(0.5 + 0.5 * (a - b) / k, 0.0, 1.0))
    return a * h + b * (1.0 - h) + k * h * (1.0 - h)


def _union_radius(rl: float, ru: float, p: GourdParams) -> float:
    k = min(p.lower_radius, p.upper_radius) * 0.16
    return _smooth_max(rl, ru, k)


def _waist_height_y(p: GourdParams) -> float:
    h = p.height
    y0 = min(p.lower_center, p.upper_center) * h
    y1 = max(p.lower_center, p.upper_center) * h
    if y1 - y0 < 0.005 * h:
        return 0.40 * h
    best_y = 0.5 * (y0 + y1)
    best_r = 1e9
    for i in range(64):
        y = y0 + (y1 - y0) * i / 63.0
        rl = _lower_solid_radius(y, p)
        ru = _upper_solid_radius(y, p)
        if rl <= 0.0 and ru <= 0.0:
            continue
        if ru <= 0.0:
            r = rl
        elif rl <= 0.0:
            r = ru
        else:
            r = _union_radius(rl, ru, p)
        if 0.0 < r < best_r:
            best_r = r
            best_y = y
    return float(best_y)


def _stem_attach_y(p: GourdParams) -> float:
    """上肚接到葫芦口：目标半径≈口半径，沿北半球椭圆弧圆滑过渡。"""
    y_c = p.upper_center * p.height
    north = getattr(p, "upper_north_stretch", p.upper_stretch * 1.35)
    axis = max(p.upper_radius * north, 1e-6)
    r_eq = max(p.upper_radius, 1e-6)
    # 口半径相对上肚：约 0.22–0.40，避免过早折进细梗
    target = float(np.clip(p.neck_radius, r_eq * 0.20, r_eq * 0.42))
    dy = axis * math.sqrt(max(0.0, 1.0 - (target / r_eq) ** 2))
    return float(min(y_c + dy, y_c + axis * 0.94))


def _body_radius(y: float, p: GourdParams) -> float:
    rl = _lower_solid_radius(y, p)
    ru = _upper_solid_radius(y, p)
    if rl <= 0.0 and ru <= 0.0:
        return 0.0
    if ru <= 0.0:
        return rl
    if rl <= 0.0:
        return ru
    return _union_radius(rl, ru, p)


def radius_at_y(y: float, p: GourdParams, *, already_clamped: bool = False) -> float:
    if not already_clamped:
        p = p.clamp()
    h = p.height
    y_crop = p.bottom_crop * h
    if y < y_crop - 1e-9:
        return 0.0

    r = _body_radius(y, p)
    y_neck = h - p.neck_length
    ru = _upper_solid_radius(y, p)

    # 上肚北半球：尽量沿椭圆，肩→口用较长圆滑混接
    if y >= p.upper_center * h and ru > 0.0:
        r = max(r, ru)

    mouth_r = max(p.neck_radius, 1e-6)
    stem_r = max(p.neck_top_radius, 1e-6)
    mouth_ratio = float(np.clip(getattr(p, "mouth_ratio", 0.42), 0.15, 0.70))
    north = getattr(p, "upper_north_stretch", p.upper_stretch * 1.35)
    # 混接拉长，减少上半身折肩
    blend = max(p.upper_radius * north * 0.28, 0.06 * h)
    t0 = y_neck - blend
    if y >= t0:
        body = max(r, ru) if ru > 0.0 else r
        if body <= 1e-6:
            body = max(mouth_r * 1.25, _upper_solid_radius(max(t0, p.upper_center * h), p))
        if y <= y_neck:
            t = _smootherstep((y - t0) / max(y_neck - t0, 1e-6))
            r = body * (1.0 - t) + mouth_r * t
        else:
            u = (y - y_neck) / max(h - y_neck, 1e-6)
            # 前段：葫芦口平台（略收）；后段：骤收到细梗
            if u <= mouth_ratio:
                local = u / max(mouth_ratio, 1e-6)
                # 口段保持粗，末端略收到 0.95*口半径
                r = mouth_r * (1.0 - 0.05 * _smootherstep(local))
            else:
                local = (u - mouth_ratio) / max(1.0 - mouth_ratio, 1e-6)
                r_mouth_end = mouth_r * 0.95
                # 实拍口→梗在很短高度内骤收：梗段前 ~18% 内落到梗径
                drop = _smootherstep(float(np.clip(local / 0.18, 0.0, 1.0)))
                r = r_mouth_end + (stem_r - r_mouth_end) * drop

    # 有裁切时：底面用裁切平面上的椭圆弦半径（平底圆盘），与侧影宽底一致
    if y_crop > 1e-6 and y <= y_crop + max(0.012 * h, 2.0):
        flat = _body_radius(y_crop + 1e-4 * h, p)
        if flat > 1e-6:
            band = max(0.012 * h, 2.0)
            u = _smootherstep(1.0 - (y - y_crop) / band)
            r = r * (1.0 - u) + flat * u

    return max(0.0, r)


def waist_metrics(p: GourdParams, samples: int = 400) -> Tuple[float, float]:
    p = p.clamp()
    h = p.height
    y0 = min(p.lower_center, p.upper_center) * h
    y1 = max(p.lower_center, p.upper_center) * h
    if y1 - y0 < 0.01 * h:
        y0, y1 = h * 0.28, h * 0.55
    ys = np.linspace(y0, y1, samples)
    rs = np.array([_body_radius(float(y), p) for y in ys], dtype=np.float64)
    valid = rs > 1e-6
    if not np.any(valid):
        return 0.40, 0.0
    ys, rs = ys[valid], rs[valid]
    idx = int(np.argmin(rs))
    return float(ys[idx] / h), float(rs[idx])


def sample_profile(p: GourdParams) -> Tuple[np.ndarray, np.ndarray]:
    p = p.clamp()
    n = p.profile_segments
    y0 = p.bottom_crop * p.height
    t = np.linspace(0.0, 1.0, n + 1)
    y_w, _ = waist_metrics(p, samples=160)
    y_neck = 1.0 - p.neck_length / max(p.height, 1e-6)
    warp = np.exp(-((t - y_w) / 0.06) ** 2) * 0.10
    warp += np.exp(-((t - y_neck) / 0.05) ** 2) * 0.12
    warp = warp / max(warp.max(), 1e-6) * 0.14
    tc = np.linspace(0.0, 1.0, n + 1) + warp
    tc = (tc - tc.min()) / max(tc.max() - tc.min(), 1e-6)
    ys = y0 + tc * (p.height - y0)
    rs = np.array([radius_at_y(float(y), p) for y in ys], dtype=np.float64)
    # 裁切底面：第一圈用平底半径，避免尖底
    if p.bottom_crop > 1e-4 and len(rs) > 0:
        rs[0] = max(rs[0], radius_at_y(float(y0 + 0.5), p))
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
        f.write("# Hulu gourd — lower ∪ upper + neck (auto-connect)\n")
        for v in vertices:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for n in normals:
            f.write(f"vn {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}\n")
        for tri in faces:
            a, b, c = tri[0] + 1, tri[1] + 1, tri[2] + 1
            f.write(f"f {a}//{a} {b}//{b} {c}//{c}\n")
