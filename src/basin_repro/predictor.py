"""Cross-fitted semi-penalized Ridge regression peak-context predictor (§6.5).

Implements exact leave-one-trajectory-out (LOTO) cross-fitting where:
  - Target is y_i = ln(W_peak, i).
  - TF-IDF task-text features are fit strictly on each training fold and carry
    L2 regularization lambda_ridge.
  - Intercept beta_0 and length features [ln(task_text_chars), ln(P_{i,1})] are
    strictly unpenalized.
  - Provides lognormal oracle perturbation helpers for Fig. 24b sensitivity sweeps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer

from .workload import Trajectory


@dataclass(frozen=True)
class PredictorEvalResult:
    """Summary metrics and per-trajectory predictions from LOTO cross-fitting."""

    predictions_by_tid: Dict[int, float]
    true_peaks: np.ndarray
    pred_peaks: np.ndarray
    spearman_rho: float
    log_error_sd: float
    mae_log: float
    ridge_alpha: float


def _fit_semi_penalized_ridge(
    x_len_train: np.ndarray,
    x_text_train: np.ndarray,
    y_train: np.ndarray,
    ridge_alpha: float,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Solve exact semi-penalized Ridge normal equations with unpenalized length features."""
    y_mean = float(np.mean(y_train))
    y_c = y_train - y_mean

    len_mean = np.mean(x_len_train, axis=0)
    text_mean = np.mean(x_text_train, axis=0)
    xl_c = x_len_train - len_mean
    xt_c = x_text_train - text_mean

    d_len = xl_c.shape[1]
    d_text = xt_c.shape[1]
    x_full = np.hstack([xl_c, xt_c])

    gram = x_full.T @ x_full
    # Unpenalized length block (tiny 1e-10 jitter only for numerical rank safety)
    for j in range(d_len):
        gram[j, j] += 1e-10
    # L2 penalty applied strictly to TF-IDF weights
    for j in range(d_len, d_len + d_text):
        gram[j, j] += ridge_alpha

    rhs = x_full.T @ y_c
    w = np.linalg.solve(gram, rhs)
    w_len = w[:d_len]
    w_text = w[d_len:]
    return y_mean, len_mean, text_mean, w_len, w_text


def fit_loto_peak_predictor(
    corpus: Sequence[Trajectory],
    ridge_alpha: float = 2.0,
    max_features: int = 256,
) -> PredictorEvalResult:
    """Run strict leave-one-trajectory-out (LOTO) semi-penalized Ridge cross-fitting."""
    m = len(corpus)
    if m < 3:
        raise ValueError("Need at least 3 trajectories for LOTO cross-fitting.")

    texts: List[str] = [t.task_text for t in corpus]
    x_len_all = np.array(
        [[np.log(max(1, len(t.task_text))), np.log(max(1, t.first_prompt_len))] for t in corpus],
        dtype=np.float64,
    )
    true_peaks = np.array([float(t.peak_context) for t in corpus], dtype=np.float64)
    y_all = np.log(np.maximum(1.0, true_peaks))

    y_pred_log = np.empty(m, dtype=np.float64)
    preds_by_tid: Dict[int, float] = {}

    for i in range(m):
        train_idx = [j for j in range(m) if j != i]
        train_texts = [texts[j] for j in train_idx]

        vec = TfidfVectorizer(max_features=max_features, lowercase=True, token_pattern=r"(?u)\b\w+\b")
        x_text_train = vec.fit_transform(train_texts).toarray()
        x_text_val = vec.transform([texts[i]]).toarray()[0]

        y_mean, len_mean, text_mean, w_len, w_text = _fit_semi_penalized_ridge(
            x_len_train=x_len_all[train_idx],
            x_text_train=x_text_train,
            y_train=y_all[train_idx],
            ridge_alpha=ridge_alpha,
        )

        y_hat = (
            y_mean
            + float((x_len_all[i] - len_mean) @ w_len)
            + float((x_text_val - text_mean) @ w_text)
        )
        # Guard against unphysical extrapolation beyond observed range
        y_hat = float(np.clip(y_hat, np.log(2_048.0), np.log(350_000.0)))
        y_pred_log[i] = y_hat
        preds_by_tid[corpus[i].traj_id] = float(np.exp(y_hat))

    pred_peaks = np.exp(y_pred_log)
    log_err = y_pred_log - y_all
    rho_res = spearmanr(true_peaks, pred_peaks)
    rho = float(rho_res.statistic) if np.isfinite(rho_res.statistic) else 0.0

    return PredictorEvalResult(
        predictions_by_tid=preds_by_tid,
        true_peaks=true_peaks,
        pred_peaks=pred_peaks,
        spearman_rho=rho,
        log_error_sd=float(np.std(log_err, ddof=1)),
        mae_log=float(np.mean(np.abs(log_err))),
        ridge_alpha=ridge_alpha,
    )


def build_oracle_noisy_predictions(
    corpus: Sequence[Trajectory],
    sigma: float,
    seed: int = 42,
) -> Dict[int, float]:
    """Generate true or lognormally perturbed peak-context predictions (Fig. 24b)."""
    if sigma <= 0.0:
        return {t.traj_id: float(t.peak_context) for t in corpus}
    rng = np.random.default_rng(seed + int(round(sigma * 1000)))
    eps = rng.normal(0.0, sigma, size=len(corpus))
    return {
        t.traj_id: float(np.clip(t.peak_context * np.exp(e), 2_048.0, 400_000.0))
        for t, e in zip(corpus, eps)
    }
