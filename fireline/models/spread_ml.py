"""Next-day fire spread model trained on the Next Day Wildfire Spread (NDWS) dataset (Huot et al., 2022).

Scale: NDWS is 1 km, daily, United States. This model is a validated predictive component at THAT scale.
It is NOT resampled onto the 100 m / 10-minute simulator grid (see docs/METHODS.md, resolution management).
Models compared (deliberately few): persistence (floor), logistic regression (simple baseline), LightGBM (primary).
"""
from __future__ import annotations
import numpy as np
from scipy import ndimage

ENV = ["elevation", "th", "vs", "tmmn", "tmmx", "sph", "pr", "pdsi", "NDVI", "population", "erc"]
FEATURES = ENV + ["prev_fire", "fire_3x3_max", "fire_5x5_mean", "fire_9x9_mean", "upwind_fire", "dist_to_fire_km"]


def _upwind(prev: np.ndarray, th: np.ndarray) -> np.ndarray:
    """Fraction of fire in the 3x3 window centred 2 km UPWIND of each pixel (wind direction 'th' = FROM, degrees)."""
    out = np.zeros_like(prev)
    m3 = ndimage.uniform_filter(prev, size=(1, 3, 3), mode="constant")
    for i in range(prev.shape[0]):
        d = np.radians(np.nanmean(th[i]))
        dx, dy = int(round(2 * np.sin(d))), int(round(-2 * np.cos(d)))  # upwind offset: col +east, row +south
        out[i] = np.roll(np.roll(m3[i], -dy, axis=0), -dx, axis=1)
    return out


def make_features(ds_arrays: dict) -> tuple[np.ndarray, list]:
    """ds_arrays: name -> (N, 64, 64). Returns (N, 64, 64, F) float32."""
    prev = np.clip(ds_arrays["PrevFireMask"], 0, 1).astype(np.float32)   # -1 (unknown) treated as no fire
    feats = [np.nan_to_num(ds_arrays[k].astype(np.float32)) for k in ENV]
    feats.append(prev)
    feats.append(ndimage.maximum_filter(prev, size=(1, 3, 3), mode="constant"))
    feats.append(ndimage.uniform_filter(prev, size=(1, 5, 5), mode="constant"))
    feats.append(ndimage.uniform_filter(prev, size=(1, 9, 9), mode="constant"))
    feats.append(_upwind(prev, ds_arrays["th"]))
    dist = np.empty_like(prev)
    for i in range(prev.shape[0]):
        dist[i] = ndimage.distance_transform_edt(prev[i] == 0) if prev[i].any() else 64.0
    feats.append(np.minimum(dist, 64.0))
    return np.stack(feats, axis=-1), FEATURES


def metrics_at(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score
    yhat = p >= thr
    tp = int((yhat & (y == 1)).sum()); fp = int((yhat & (y == 0)).sum()); fn = int((~yhat & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    return {"pr_auc_average_precision": float(average_precision_score(y, p)), "roc_auc": float(roc_auc_score(y, p)),
            "threshold": float(thr), "precision": prec, "recall": rec, "f1": f1, "iou": iou, "dice": f1,
            "predicted_to_observed_area_ratio": float(yhat.sum() / max((y == 1).sum(), 1)),
            "n_pixels": int(len(y)), "n_fire_pixels": int((y == 1).sum())}


def best_threshold(y, p):
    from sklearn.metrics import precision_recall_curve
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr * rc / np.maximum(pr + rc, 1e-12)
    i = int(np.nanargmax(f1[:-1])) if len(th) else 0
    return float(th[i]) if len(th) else 0.5
