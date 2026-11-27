"""Fit GourdParams from a reference photo silhouette (side / 3/4 view)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image

from gourd_geometry import GourdParams, radius_at_y


def silhouette_profile(
    image_path: str | Path,
    *,
    trim_top: float = 0.12,
    trim_bottom: float = 0.14,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return normalized (t in [0,1], half-width / max) from a tan gourd on contrasting背景.
    """
    path = Path(image_path)
    im = np.array(Image.open(path).convert("RGB"))
    _h, w = im.shape[:2]
    x0, x1 = int(w * 0.22), int(w * 0.78)
    roi = im[:, x0:x1]
    r, g, b = roi[..., 0].astype(float), roi[..., 1].astype(float), roi[..., 2].astype(float)
    score = 0.55 * r + 0.45 * g - 0.45 * b
    mask = score > np.percentile(score, 58)

    rows = np.where(mask.any(axis=1))[0]
    if rows.size < 10:
        raise ValueError("Could not segment gourd from image")

    y0, y1 = rows[0], rows[-1]
    span = max(1, y1 - y0)
    y0 = int(y0 + span * trim_top)
    y1 = int(y1 - span * trim_bottom)
    sub = mask[y0 : y1 + 1]

    t = np.linspace(0.0, 1.0, len(sub))
    half_w = []
    for row in sub:
        cols = np.where(row)[0]
        if len(cols) < 12:
            half_w.append(np.nan)
            continue
        cx = 0.5 * (cols[0] + cols[-1])
        half_w.append(max(cx - cols[0], cols[-1] - cx))

    rs = np.array(half_w, dtype=np.float64)
    ok = ~np.isnan(rs)
    if ok.sum() < 8:
        raise ValueError("Silhouette too fragmented")
    rs = np.interp(t, t[ok], rs[ok])
    k = 9
    pad = np.pad(rs, k // 2, mode="edge")
    rs = np.convolve(pad, np.ones(k) / k, mode="valid")
    mx = float(rs.max())
    if mx < 1e-6:
        raise ValueError("Invalid silhouette width")
    return t, rs / mx


def fit_gourd_params(
    image_path: str | Path,
    *,
    ref_height_mm: float = 200.0,
) -> Tuple[GourdParams, float]:
    """
    Grid-search fit model profile to extracted silhouette.
    Returns (params, rmse on normalized radius).
    """
    t, target = silhouette_profile(image_path)

    best: Optional[GourdParams] = None
    best_err = 1e9

    lower_r = np.linspace(52, 72, 5)
    upper_r = np.linspace(30, 46, 5)
    lo_c = np.linspace(0.26, 0.36, 4)
    up_c = np.linspace(0.54, 0.64, 4)
    neck_len = ref_height_mm * np.linspace(0.18, 0.24, 3)

    for lr in lower_r:
        for ur in upper_r:
            if ur >= lr * 0.82:
                continue
            for lc in lo_c:
                for uc in up_c:
                    if lc >= uc - 0.12:
                        continue
                    for nl in neck_len:
                        p = GourdParams(
                            height=ref_height_mm,
                            lower_radius=lr,
                            upper_radius=ur,
                            lower_center=lc,
                            upper_center=uc,
                            neck_radius=ur * 0.17,
                            neck_length=nl,
                            neck_top_radius=ur * 0.11,
                            upper_stretch=1.24,
                            auto_sphere_layout=False,
                        ).clamp()

                        y = t * p.height
                        pred = np.array([radius_at_y(float(yy), p) for yy in y], dtype=np.float64)
                        scale = max(pred.max(), 1e-6)
                        pred_n = pred / scale
                        mse = float(np.mean((pred_n - target) ** 2))
                        jump = float(np.max(np.abs(np.diff(pred_n))))
                        err = mse + 0.12 * jump * jump
                        if err < best_err:
                            best_err = err
                            best = p

    if best is None:
        raise RuntimeError("Fit failed")
    return best, best_err**0.5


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
            root / "assets" / "reference_gourd.png",
            Path(
                r"C:\Users\17303\.cursor\projects\e-GitHub-hulu-3d-generator\assets\image-9cae52cb-e236-45e2-80e6-1141b335ed31.png"
            ),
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