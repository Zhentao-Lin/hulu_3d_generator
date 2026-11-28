"""Fit GourdParams from a reference photo silhouette (side / 3/4 view)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image

from gourd_geometry import GourdParams, radius_at_y


def _foreground_mask(im_rgba: np.ndarray) -> np.ndarray:
    """Boolean mask of gourd pixels; prefers real alpha, else tan-on-white fallback."""
    alpha = im_rgba[..., 3]
    # RGB→RGBA often makes opaque alpha=255; only trust alpha if it actually cuts out.
    if float(alpha.min()) < 250 and float((alpha < 128).mean()) > 0.01:
        return alpha > 24

    rgb = im_rgba[..., :3].astype(np.float64)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    # white / near-white background cutout (豆包抠图等)
    near_white = (r > 242) & (g > 242) & (b > 242)
    chroma = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    tan = (~near_white) & (chroma > 12) & (r > 70) & ((r - b) > 12)
    if float(tan.mean()) < 0.005:
        score = 0.55 * r + 0.45 * g - 0.45 * b
        tan = (score > np.percentile(score, 58)) & ~near_white
    return tan


def silhouette_profile(
    image_path: str | Path,
    *,
    trim_top: float = 0.02,
    trim_bottom: float = 0.01,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return normalized profile (t, r) with t=0 at gourd bottom, t=1 at tip
    (aligned with model y / height). r is half-width / max.
    """
    path = Path(image_path)
    im = np.array(Image.open(path).convert("RGBA"))
    h, w = im.shape[:2]
    mask = _foreground_mask(im)

    rows = np.where(mask.any(axis=1))[0]
    if rows.size < 10:
        raise ValueError("Could not segment gourd from image")

    y0, y1 = int(rows[0]), int(rows[-1])
    span = max(1, y1 - y0)
    y0 = int(y0 + span * trim_top)
    y1 = int(y1 - span * trim_bottom)
    y0 = max(0, min(y0, h - 2))
    y1 = max(y0 + 8, min(y1, h - 1))

    half_w: list[float] = []
    ys: list[int] = []
    for y in range(y0, y1 + 1):
        cols = np.where(mask[y])[0]
        if len(cols) < 3:
            half_w.append(float("nan"))
            ys.append(y)
            continue
        cx = 0.5 * (cols[0] + cols[-1])
        half_w.append(float(max(cx - cols[0], cols[-1] - cx)))
        ys.append(y)

    rs = np.array(half_w, dtype=np.float64)
    ys_arr = np.asarray(ys, dtype=np.float64)
    ok = ~np.isnan(rs)
    if ok.sum() < 8:
        raise ValueError("Silhouette too fragmented")
    rs = np.interp(ys_arr, ys_arr[ok], rs[ok])

    # image y increases downward; model t=0 is bottom → flip
    t = (ys_arr[-1] - ys_arr) / max(float(ys_arr[-1] - ys_arr[0]), 1e-6)
    order = np.argsort(t)
    t = t[order]
    rs = rs[order]

    k = max(9, (len(rs) // 40) | 1)
    pad = np.pad(rs, k // 2, mode="edge")
    rs = np.convolve(pad, np.ones(k) / k, mode="valid")
    mx = float(rs.max())
    if mx < 1e-6:
        raise ValueError("Invalid silhouette width")
    rs = rs / mx
    # Resample to fixed length so grid-fit stays fast on hi-res cutouts.
    n_out = 220
    t_out = np.linspace(0.0, 1.0, n_out)
    r_out = np.interp(t_out, t, rs)
    return t_out.astype(np.float64), r_out.astype(np.float64)


def model_norm_profile(p: GourdParams, t: np.ndarray) -> np.ndarray:
    """Align t=0 to visible bottom (crop plane)."""
    p = p.clamp()
    h = p.height
    y0 = p.bottom_crop * h
    ys = y0 + t * (h - y0)
    pred = np.array(
        [radius_at_y(float(y), p, already_clamped=True) for y in ys],
        dtype=np.float64,
    )
    if p.bottom_crop > 1e-6 and len(pred):
        pred[0] = radius_at_y(float(y0 + 1e-4 * h), p, already_clamped=True)
    return pred / max(float(pred.max()), 1e-6)


def fit_gourd_params(
    image_path: str | Path,
    *,
    ref_height_mm: float = 200.0,
) -> Tuple[GourdParams, float]:
    """
    Grid-search fit model profile to extracted silhouette.
    Returns (params, rmse on normalized radius).
    """
    # 委托给 optimize_gourd 的完整流程（含 bottom_crop / 侧影对齐）
    from optimize_gourd import grid_search, refine_local, _landmarks, model_norm_profile as _mnp

    t, target = silhouette_profile(image_path)
    p0, _ = grid_search(t, target, ref_height_mm)
    lm = _landmarks(t, target)
    p = refine_local(p0, t, target, lm)
    pn = _mnp(p, t)
    rmse = float(np.sqrt(np.mean((pn - target) ** 2)))
    return p, rmse


def fitted_photo_preset(image_path: str | Path | None = None) -> GourdParams:
    """Preset from cached fit JSON, else reference photo fit."""
    root = Path(__file__).resolve().parent
    cached = root / "assets" / "fitted_params.json"
    if cached.is_file() and image_path is None:
        import json

        d = json.loads(cached.read_text(encoding="utf-8"))
        return GourdParams(
            **{k: v for k, v in d.items() if k in GourdParams.__dataclass_fields__}
        ).clamp()
    candidates = [Path(image_path)] if image_path else []
    candidates.extend(
        [
            root / "assets" / "抠葫芦图.png",
            root / "assets" / "reference_gourd.png",
        ]
    )
    for p in candidates:
        if p.is_file():
            try:
                params, _ = fit_gourd_params(p)
                return params
            except (ValueError, RuntimeError):
                continue
    return GourdParams.reference_photo_preset()


if __name__ == "__main__":
    import sys

    default = Path(
        r"C:\Users\17303\.cursor\projects\e-GitHub-hulu-3d-generator\assets\image-9cae52cb-e236-45e2-80e6-1141b335ed31.png"
    )
    img = sys.argv[1] if len(sys.argv) > 1 else default
    p, rmse = fit_gourd_params(img)
    print(p)
    print("RMSE (normalized radius):", round(rmse, 4))