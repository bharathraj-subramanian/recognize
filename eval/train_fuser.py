"""Train the logistic LLR fuser with modality dropout, fit isotonic calibration on a separate split,
report ECE and save a reliability diagram. Run: python -m eval.train_fuser"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

from eval.make_synthetic_cases import SLOTS, make_dataset  # noqa: E402
from idv.fusion import Fuser, feature_vector  # noqa: E402


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def fit_logistic_with_offset(X: np.ndarray, y: np.ndarray, offset: float, l2: float = 1e-2) -> np.ndarray:
    """Minimise log-loss of sigmoid(offset + X @ w) with the offset fixed, w >= 0 (a 'synthetic' LLR must
    never lower risk) and an L2 pull toward w = 1 (the ideal weight when LLRs are additive)."""
    from scipy.optimize import minimize

    def f(w):
        z = offset + X @ w
        loss = np.mean(np.logaddexp(0, z) - y * z) + 0.5 * l2 * np.sum((w - 1) ** 2)
        grad = X.T @ (1 / (1 + np.exp(-z)) - y) / len(y) + l2 * (w - 1)
        return loss, grad

    return minimize(f, np.ones(X.shape[1]), jac=True, method="L-BFGS-B", bounds=[(0, None)] * X.shape[1]).x


def xy(data):
    X = np.stack([feature_vector(c, SLOTS) for c, _, _ in data])
    return X, np.array([y for _, y, _ in data])


def main() -> None:
    train, calib, test = make_dataset(4000, 1), make_dataset(2000, 2), make_dataset(2000, 3)
    Xtr, ytr = xy(train)
    # Intercept is fixed at logit(training prior): LLR features are relative to the prior, and a
    # missing modality must contribute 0 (posterior == prior), not be absorbed by a learned bias.
    prior = float(ytr.mean())
    b0 = float(np.log(prior / (1 - prior)))
    w = fit_logistic_with_offset(Xtr, ytr, b0)
    fuser = Fuser(slots=SLOTS, weights=w.tolist(), bias=b0)

    pc = np.array([fuser.raw_prob(c) for c, _, _ in calib])
    yc = np.array([y for _, y, _ in calib])
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(pc, yc)
    fuser.cal_x, fuser.cal_y = iso.X_thresholds_.tolist(), iso.y_thresholds_.tolist()

    pt = np.array([fuser.calibrate(fuser.raw_prob(c)) for c, _, _ in test])
    yt = np.array([y for _, y, _ in test])
    e = ece(pt, yt)
    from sklearn.metrics import roc_auc_score
    fpr1 = np.quantile(pt[yt == 0], 0.99)
    tpr = float((pt[yt == 1] > fpr1).mean())
    n = len(SLOTS)
    print("weights (fires | reassures):")
    for i, sl in enumerate(SLOTS):
        print(f"  {sl:28s} {fuser.weights[i]:5.2f} | {fuser.weights[n + i]:5.2f}")
    print(f"test AUC={roc_auc_score(yt, pt):.3f}  ECE={e:.4f}  TPR@1%FPR={tpr:.3f}")
    print("NOTE: metrics are on simulated, composed cases; they check the fusion plumbing only.")

    reports = ROOT / "eval" / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    edges = np.linspace(0, 1, 11)
    idx = np.clip(np.digitize(pt, edges) - 1, 0, 9)
    xs = [pt[idx == b].mean() for b in range(10) if (idx == b).any()]
    ys = [yt[idx == b].mean() for b in range(10) if (idx == b).any()]
    plt.figure(figsize=(4, 4)); plt.plot([0, 1], [0, 1], "--", c="gray"); plt.plot(xs, ys, "o-")
    plt.xlabel("predicted risk"); plt.ylabel("observed fraud rate"); plt.title(f"Reliability (ECE={e:.3f}, simulated)")
    plt.tight_layout(); plt.savefig(reports / "reliability.png", dpi=120)
    fuser.save()
    (reports / "fuser_metrics.txt").write_text(f"AUC={roc_auc_score(yt, pt):.3f}\nECE={e:.4f}\nTPR@1%FPR={tpr:.3f}\n"
                                               "Simulated composed cases; not a real-world claim.\n")
    print("saved eval/fuser.json, eval/reports/reliability.png")


if __name__ == "__main__":
    main()
