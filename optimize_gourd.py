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
REF = ROOT / "assets" / "reference_gourd.png"
OUT_IMG = ROOT / "assets" / "calibration_latest.png"
OUT_JSON = ROOT / "assets" / "fitted_params.json"


def profile_metrics(p: GourdParams, t: np.ndarray, target: np.ndarray) -> tuple[float, float, float]:
    p = p.clamp()
    y = t * p.height
    pred = np.array([radius_at_y(float(yy), p) for yy in y], dtype=np.float64)
    scale = max(float(pred.max()), 1e-6)
    pn = pred / scale
    rmse = float(np.sqrt(np.mean((pn - target) ** 2)))
    jump = float(np.max(np.abs(np.diff(pn))))
    wc, wr = waist_metrics(p)
    return rmse, jump, float(wr / scale)


def grid_search(t: np.ndarray, target: np.ndarray, ref_height: float = 200.0) -> tuple[GourdParams, float]:
    best_p: GourdParams | None = None
    best_score = 1e9

    y = t * ref_height
    for lr in np.linspace(60, 74, 5):
        for ur in np.linspace(34, 46, 5):
            if ur >= lr * 0.85:
                continue
            for lc in np.linspace(0.30, 0.38, 4):
                for uc in np.linspace(0.54, 0.64, 4):
                    if lc >= uc - 0.10:
                        continue
                    for up_st in (1.10, 1.18, 1.26):
                        for nl in (36.0, 40.0, 44.0):
                            p = GourdParams(
                                height=ref_height,
                                lower_radius=float(lr),
                                upper_radius=float(ur),
                                lower_center=float(lc),
                                upper_center=float(uc),
                                neck_radius=float(ur * 0.26),
                                neck_length=float(nl),
                                neck_top_radius=float(ur * 0.105),
                                upper_stretch=float(up_st),
                                auto_sphere_layout=False,
                            ).clamp()
                            pred = np.array([radius_at_y(float(yy), p.clamp()) for yy in y], dtype=np.float64)
                            scale = max(float(pred.max()), 1e-6)
                            pn = pred / scale
                            rmse = float(np.sqrt(np.mean((pn - target) ** 2)))
                            jump = float(np.max(np.abs(np.diff(pn))))
                            _ = rmse  # waist via metrics below only when best
                            score = rmse + 0.22 * jump
                            if score < best_score:
                                best_score = score
                                best_p = p

    if best_p is None:
        raise RuntimeError("grid search failed")
    return best_p, best_score


def refine_local(
    start: GourdParams, t: np.ndarray, target: np.ndarray, rounds: int = 5
) -> GourdParams:
    p = start.clamp()
    fields = [
        ("lower_radius", 4.0),
        ("upper_radius", 3.0),
        ("lower_center", 0.02),
        ("upper_center", 0.02),
        ("neck_length", 4.0),
        ("upper_stretch", 0.04),
    ]
    for _ in range(rounds):
        for name, step in fields:
            best = p
            best_score = 1e9
            base = float(getattr(p, name))
            for delta in (-step, -step / 2, 0, step / 2, step):
                trial = GourdParams(**{**asdict(p), name: base + delta, "auto_sphere_layout": False}).clamp()
                rmse, jump, _ = profile_metrics(trial, t, target)
                score = rmse + 0.22 * jump
                if score < best_score:
                    best_score = score
                    best = trial
            p = best
    return p


def save_overlay(p: GourdParams, t: np.ndarray, target: np.ndarray) -> None:
    p = p.clamp()
    y = t * p.height
    pred = np.array([radius_at_y(float(yy), p) for yy in y], dtype=np.float64)
    pred_n = pred / max(pred.max(), 1e-6)

    fig, ax = plt.subplots(figsize=(5, 9), dpi=120)
    ax.fill_betweenx(t, -target, target, color="#c9a66b", alpha=0.45, label="参考侧影")
    ax.plot(pred_n, t, color="#1a5fb4", lw=2.2, label="模型半剖")
    ax.plot(-pred_n, t, color="#1a5fb4", lw=2.2)
    wc, wr = waist_metrics(p)
    ax.axhline(wc, color="#e01b24", ls="--", lw=0.8, alpha=0.7)
    ax.text(0.02, wc + 0.02, f"腰 {wr:.1f}mm @{wc:.2f}", fontsize=8, color="#e01b24")
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(0, 1)
    ax.set_xlabel("归一化半径")
    ax.set_ylabel("高度 (0–1)")
    ax.set_title("Gourd calib: ref vs model")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    OUT_IMG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_IMG)
    plt.close(fig)


def main() -> int:
    ref = Path(sys.argv[1]) if len(sys.argv) > 1 else REF
    t, target = silhouette_profile(ref)
    print("Reference:", ref)
    p0, s0 = grid_search(t, target)
    print("grid score", round(s0, 4), p0)
    p = refine_local(p0, t, target)
    rmse, jump, wn = profile_metrics(p, t, target)
    print("final RMSE", round(rmse, 4), "jump(norm)", round(jump, 4), "waist", waist_metrics(p))
    save_overlay(p, t, target)
    print("wrote", OUT_IMG)

    payload = {k: v for k, v in asdict(p.clamp()).items() if k in GourdParams.__dataclass_fields__}
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", OUT_JSON)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())