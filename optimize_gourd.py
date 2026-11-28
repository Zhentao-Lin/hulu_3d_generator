"""Batch-fit葫芦 params to reference photo; save overlay PNG + fitted_params.json."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from gourd_geometry import GourdParams, radius_at_y, waist_metrics
from reference_fit import silhouette_profile

ROOT = Path(__file__).resolve().parent
_CUTOUT = ROOT / "assets" / "抠葫芦图.png"
REF = _CUTOUT if _CUTOUT.is_file() else ROOT / "assets" / "reference_gourd.png"
OUT_IMG = ROOT / "assets" / "calibration_latest.png"
OUT_JSON = ROOT / "assets" / "fitted_params.json"


def model_norm_profile(p: GourdParams, t: np.ndarray) -> np.ndarray:
    """t=0 对齐可见底（裁切面），与侧影底端一致。"""
    p = p.clamp()
    h = p.height
    y0 = p.bottom_crop * h
    ys = y0 + t * (h - y0)
    pred = np.array(
        [radius_at_y(float(y), p, already_clamped=True) for y in ys],
        dtype=np.float64,
    )
    if p.bottom_crop > 1e-6:
        pred[0] = radius_at_y(float(y0 + 1e-4 * h), p, already_clamped=True)
    return pred / max(float(pred.max()), 1e-6)


def _landmarks(t: np.ndarray, r: np.ndarray) -> dict:
    k = 7
    sm = np.convolve(np.pad(r, k // 2, mode="edge"), np.ones(k) / k, mode="valid")
    bot = np.where(t <= 0.35, sm, -1.0)
    i_lo = int(np.argmax(bot))
    mid = np.where((t >= 0.35) & (t <= 0.65), sm, -1.0)
    i_up = int(np.argmax(mid))
    if i_up <= i_lo:
        i_up = min(len(t) - 1, i_lo + max(8, len(t) // 10))
    i_w = i_lo + int(np.argmin(sm[i_lo : i_up + 1]))
    thr = float(sm[i_up]) * 0.48
    neck_candidates = np.where((t >= t[i_up]) & (sm <= thr))[0]
    i_neck = int(neck_candidates[0]) if len(neck_candidates) else int(np.clip(i_up + 12, 0, len(t) - 1))
    return {
        "t_lo": float(t[i_lo]),
        "r_lo": float(r[i_lo]),
        "t_up": float(t[i_up]),
        "r_up": float(r[i_up]),
        "t_waist": float(t[i_w]),
        "r_waist": float(r[i_w]),
        "r0": float(r[0]),
        "t_neck": float(t[i_neck]),
        "r_neck": float(r[i_neck]),
    }


def score_params(p: GourdParams, t: np.ndarray, target: np.ndarray, lm: dict) -> float:
    pn = model_norm_profile(p, t)
    rmse = float(np.sqrt(np.mean((pn - target) ** 2)))
    pen = 0.35 * abs(float(pn[0]) - lm["r0"])
    for key, w in (("t_lo", 0.25), ("t_up", 0.55), ("t_waist", 0.30)):
        tj = lm[key]
        pen += w * abs(float(np.interp(tj, t, pn)) - float(np.interp(tj, t, target)))
    # 上半身弧 + 葫芦口平台 + 梗
    for tj, w in (
        (0.52, 0.40),
        (0.56, 0.45),
        (0.60, 0.55),
        (0.64, 0.50),
        (0.68, 0.60),
        (0.70, 0.55),
        (0.74, 0.70),
        (0.78, 0.45),
        (0.88, 0.20),
    ):
        pen += w * abs(float(np.interp(tj, t, pn)) - float(np.interp(tj, t, target)))
    jump = float(np.max(np.abs(np.diff(pn))))
    return rmse + pen + 0.04 * jump


def grid_search(t: np.ndarray, target: np.ndarray, ref_height: float = 200.0) -> tuple[GourdParams, float]:
    lm = _landmarks(t, target)
    print("landmarks", {k: round(v, 3) for k, v in lm.items()}, flush=True)
    h = ref_height
    best_p: GourdParams | None = None
    best_score = 1e9

    # 搜索用降采样轮廓加速；ref 宽底 → 必须 bottom_crop
    t_s = t[::2]
    target_s = target[::2]
    for crop in (0.03, 0.05, 0.07, 0.09):
        for lr in (62.0, 68.0, 74.0):
            for ur in (38.0, 44.0, 50.0):
                if ur >= lr * 0.88:
                    continue
                for lc in (0.16, 0.20, 0.24):
                    for uc in (0.46, 0.50, 0.54):
                        if lc >= uc - 0.18:
                            continue
                        for lst in (0.86, 0.94, 1.02):
                            for ust in (0.88, 0.98):
                                for unst in (1.25, 1.60, 1.95):
                                    for mouth in (0.32, 0.42, 0.52):
                                        # 口约 0.18R、梗约 0.04R；口平台在 ~0.62–0.70
                                        nl = float(np.clip(0.38 * h, 0.28 * h, 0.42 * h))
                                        p = GourdParams(
                                            height=h,
                                            lower_radius=float(lr),
                                            upper_radius=float(ur),
                                            lower_center=float(lc),
                                            upper_center=float(uc),
                                            lower_stretch=float(lst),
                                            upper_stretch=float(ust),
                                            upper_north_stretch=float(unst),
                                            bottom_crop=float(crop),
                                            neck_length=nl,
                                            neck_radius=float(lr * 0.18),
                                            neck_top_radius=float(lr * 0.040),
                                            mouth_ratio=float(mouth),
                                            auto_sphere_layout=False,
                                            auto_connect=True,
                                        ).clamp()
                                        sc = score_params(p, t_s, target_s, lm)
                                        if sc < best_score:
                                            best_score = sc
                                            best_p = p

    if best_p is None:
        raise RuntimeError("grid search failed")
    return best_p, best_score


def refine_local(
    start: GourdParams, t: np.ndarray, target: np.ndarray, lm: dict, rounds: int = 10
) -> GourdParams:
    p = start.clamp()
    fields = [
        ("lower_radius", 2.0),
        ("upper_radius", 1.8),
        ("lower_center", 0.012),
        ("upper_center", 0.012),
        ("neck_length", 2.5),
        ("lower_stretch", 0.025),
        ("upper_stretch", 0.03),
        ("upper_north_stretch", 0.08),
        ("neck_radius", 0.8),
        ("neck_top_radius", 0.25),
        ("mouth_ratio", 0.04),
        ("bottom_crop", 0.008),
    ]
    for _ in range(rounds):
        for name, step in fields:
            best = p
            best_score = score_params(p, t, target, lm)
            base = float(getattr(p, name))
            for delta in (-step, -step / 2, 0.0, step / 2, step):
                trial = GourdParams(
                    **{**asdict(p), name: base + delta, "auto_sphere_layout": False}
                ).clamp()
                sc = score_params(trial, t, target, lm)
                if sc < best_score:
                    best_score = sc
                    best = trial
            p = best
    return p


def save_overlay(p: GourdParams, t: np.ndarray, target: np.ndarray) -> None:
    p = p.clamp()
    pred_n = model_norm_profile(p, t)
    rmse = float(np.sqrt(np.mean((pred_n - target) ** 2)))
    wc, _wr = waist_metrics(p)

    fig, ax = plt.subplots(figsize=(5, 9), dpi=120)
    ax.fill_betweenx(t, -target, target, color="#c9a66b", alpha=0.45, label="ref")
    ax.plot(pred_n, t, color="#1a5fb4", lw=2.2, label="model")
    ax.plot(-pred_n, t, color="#1a5fb4", lw=2.2)
    ax.axhline(wc, color="#e01b24", ls="--", lw=0.8, alpha=0.7)
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(0, 1)
    ax.set_xlabel("normalized radius")
    ax.set_ylabel("height (0–1)")
    ax.set_title(f"RMSE {rmse:.3f}  waist@{wc:.2f}")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    OUT_IMG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_IMG)
    plt.close(fig)


def main() -> int:
    ref = Path(sys.argv[1]) if len(sys.argv) > 1 else REF
    print("Reference:", ref, flush=True)
    t, target = silhouette_profile(ref)
    print(f"silhouette samples={len(t)} peak_t={float(t[int(np.argmax(target))]):.3f}", flush=True)
    p0, s0 = grid_search(t, target)
    lm = _landmarks(t, target)
    print("grid score", round(s0, 4), p0, flush=True)
    p = refine_local(p0, t, target, lm)
    pn = model_norm_profile(p, t)
    rmse = float(np.sqrt(np.mean((pn - target) ** 2)))
    print("final RMSE", round(rmse, 4), "waist", waist_metrics(p), flush=True)
    print("r0 model/ref", round(float(pn[0]), 3), round(lm["r0"], 3), "crop", p.bottom_crop, flush=True)
    save_overlay(p, t, target)
    print("wrote", OUT_IMG, flush=True)
    payload = {k: v for k, v in asdict(p.clamp()).items() if k in GourdParams.__dataclass_fields__}
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", OUT_JSON, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
