"""Tests for LOTO Ridge zero data leakage, simulator invariants, conservation laws, and CLI smoke test."""

from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from basin_repro.config import (
    ArrivalSchedule,
    BasinConfig,
    SimConfig,
    TERMINAL_BENCH,
    make_h200_1p3d,
)
from basin_repro.policies import make_policy
from basin_repro.predictor import build_oracle_noisy_predictions, fit_loto_peak_predictor
from basin_repro.simulator import ServingSimulator, SimulationMetrics, run_simulation
from basin_repro.workload import Trajectory, generate_arrivals, generate_corpus

REPO_ROOT = Path(__file__).resolve().parent.parent


def _assert_metrics_finite(m: SimulationMetrics) -> None:
    """Assert every numeric scalar in SimulationMetrics.to_summary_dict() and trace is finite."""
    summary = m.to_summary_dict()
    for k, v in summary.items():
        if isinstance(v, (int, float)):
            assert math.isfinite(float(v)), f"Non-finite metric {k}={v}"
    for arr_name in ("call_w_over_c", "call_hit_rate", "call_time_s", "call_ttft_s", "call_ttft_time_s", "call_uncached_tok"):
        arr = getattr(m, arr_name)
        assert np.all(np.isfinite(arr)), f"Non-finite values in {arr_name}"
    for tp in m.trace:
        for fld in ("t_s", "w_over_c", "hit_rate", "window_median_ttft_s", "uncached_tok_s", "idle_reserved_decode_frac", "active_decode_kv_frac", "lent_kv_frac"):
            assert math.isfinite(float(getattr(tp, fld))), f"Non-finite trace field {fld}"


def test_loto_ridge_strict_zero_data_leakage_and_unpenalized_lengths() -> None:
    """Prove fold-local TF-IDF vocabulary/IDF/centering and zero target leakage in LOTO Ridge."""
    corpus = generate_corpus(TERMINAL_BENCH, seed=42)[:40]
    base_res = fit_loto_peak_predictor(corpus, ridge_alpha=2.0)

    target_idx = 7
    target_tid = corpus[target_idx].traj_id

    # 1. Zero target leakage: mutating trajectory i's peak_context by 5x MUST change pred[i] by 0.0!
    mutated_target = list(corpus)
    mutated_target[target_idx] = replace(
        corpus[target_idx],
        peak_context=corpus[target_idx].peak_context * 5,
    )
    res_mut_y = fit_loto_peak_predictor(mutated_target, ridge_alpha=2.0)
    assert res_mut_y.predictions_by_tid[target_tid] == base_res.predictions_by_tid[target_tid], (
        "Target leakage detected: mutating y_i changed LOTO prediction for i!"
    )

    # 2. Fold-local TF-IDF vocabulary & IDF isolation:
    # Replace an OOV-only token inside trajectory i with another distinct OOV-only token of
    # IDENTICAL character length (so ln(len(task_text)) is unchanged). Because neither token
    # appears in the training fold j != i, fold i's TF-IDF vector and prediction MUST be bit-identical!
    t_orig = corpus[target_idx]
    corpus_tok_a = list(corpus)
    corpus_tok_b = list(corpus)
    corpus_tok_a[target_idx] = replace(t_orig, task_text=t_orig.task_text + " zzzuniquealpha")
    corpus_tok_b[target_idx] = replace(t_orig, task_text=t_orig.task_text + " zzzuniquebravo")
    res_a = fit_loto_peak_predictor(corpus_tok_a, ridge_alpha=2.0)
    res_b = fit_loto_peak_predictor(corpus_tok_b, ridge_alpha=2.0)
    assert res_a.predictions_by_tid[target_tid] == res_b.predictions_by_tid[target_tid], (
        "TF-IDF vocabulary/IDF leakage detected across LOTO validation sample!"
    )

    # 3. Semi-penalized Ridge check: massive ridge_alpha shrinks text weights -> ~0 while length features stay active
    res_huge_alpha = fit_loto_peak_predictor(corpus, ridge_alpha=1e9)
    assert np.std(res_huge_alpha.pred_peaks) > 1_000.0, "Unpenalized length features should remain active at huge alpha"

    # 4. Small-corpus guard
    with pytest.raises(ValueError, match="at least 3"):
        fit_loto_peak_predictor(corpus[:2])


def test_simulator_determinism_causality_and_session_conservation() -> None:
    """Verify deterministic replay, zero decode clock rewinds, TTFT alignment, and session conservation."""
    corpus = generate_corpus(TERMINAL_BENCH, seed=42)
    dep = make_h200_1p3d(host_cache_mult=2.0, tool_scale=1.0)
    # Use a severe surge + low lambda_c & short T_s so shedding is exercised alongside completion & unfinished
    sched = ArrivalSchedule.surge(12.0, 4.0, surge_start_s=300.0, surge_end_s=900.0, duration_s=2400.0)
    scfg = SimConfig(duration_s=2400.0, eval_start_s=0.0, eval_end_s=1800.0, seed=19)
    bcfg = BasinConfig(lambda_c_per_min=10.0, T_s=120.0)

    for pol_name in ("HiCache", "Crossflow", "BASIN"):
        # Deterministic replay across identical seeds
        m1 = run_simulation(dep, pol_name, sched, scfg, corpus, basin_cfg=bcfg)
        m2 = run_simulation(dep, pol_name, sched, scfg, corpus, basin_cfg=bcfg)
        assert m1.to_summary_dict() == m2.to_summary_dict()
        assert np.array_equal(m1.call_hit_rate, m2.call_hit_rate)
        assert np.array_equal(m1.call_ttft_s, m2.call_ttft_s)
        assert np.array_equal(m1.call_ttft_time_s, m2.call_ttft_time_s)
        assert len(m1.call_ttft_s) == len(m1.call_ttft_time_s)
        _assert_metrics_finite(m1)

        # Direct internal conservation & monotonic decode clock check
        arr = generate_arrivals(corpus, sched, scfg.duration_s, seed=scfg.seed, warm_start_count=40)
        pol = make_policy(pol_name, dep, basin_cfg=bcfg)
        sim = ServingSimulator(dep, pol, scfg, arr, sched)

        orig_adv = sim._advance_decode
        rewinds = 0

        def _checked_adv(d, t_now):
            nonlocal rewinds
            if t_now < d.last_update_t - 1e-9:
                rewinds += 1
            return orig_adv(d, t_now)

        sim._advance_decode = _checked_adv  # type: ignore[method-assign]
        m_chk = sim.run()
        assert rewinds == 0, f"Decode clock rewound {rewinds} times under {pol_name}!"

        eval_sess = [
            s
            for s in sim.sessions.values()
            if (not s.is_warm_start)
            and (not s.is_short_burst)
            and (scfg.eval_start_s <= s.arrival_time_s <= scfg.eval_end_s)
        ]
        n_comp = sum(1 for s in eval_sess if s.is_completed)
        n_shed = sum(1 for s in eval_sess if s.is_shed)
        n_unfin = sum(1 for s in eval_sess if (not s.is_completed) and (not s.is_shed))
        # Mutual exclusion & exact conservation law
        assert all(not (s.is_completed and s.is_shed) for s in eval_sess)
        assert n_comp + n_shed + n_unfin == len(eval_sess) == m_chk.eval_sessions_count
        assert n_comp == m_chk.completed_eval_sessions
        assert n_shed == m_chk.shed_eval_sessions
        assert 0 <= m_chk.good_eval_sessions <= m_chk.completed_eval_sessions


def test_simulator_zero_nan_inf_on_degenerate_short_horizon() -> None:
    """Even when 0 sessions complete in a tiny 5-second horizon, all metrics remain strictly finite."""
    corpus = generate_corpus(TERMINAL_BENCH, seed=42)
    dep = make_h200_1p3d(host_cache_mult=2.0)
    sched = ArrivalSchedule.constant(10.0, 5.0)
    scfg = SimConfig(duration_s=5.0, eval_start_s=0.0, eval_end_s=5.0, seed=42, warm_start_sessions=0)
    m = run_simulation(dep, "HiCache", sched, scfg, corpus)
    assert m.completed_eval_sessions == 0
    _assert_metrics_finite(m)


def test_basin_dominates_hicache_in_goodput_and_slowdown_under_surge() -> None:
    """Under a x5 cache-first surge, BASIN beats HiCache in goodput, hit rate, and median slowdown."""
    corpus = generate_corpus(TERMINAL_BENCH, seed=42)
    pred = fit_loto_peak_predictor(corpus).predictions_by_tid
    dep = make_h200_1p3d(host_cache_mult=0.0, tool_scale=1.0)
    sched = ArrivalSchedule.surge(6.5, 5.0, surge_start_s=600.0, surge_end_s=1500.0, duration_s=4800.0)
    scfg = SimConfig(duration_s=4800.0, eval_start_s=0.0, eval_end_s=3600.0, seed=42, predicted_peaks=pred)
    bcfg = BasinConfig(lambda_c_per_min=13.0)

    m_hi = run_simulation(dep, "HiCache", sched, scfg, corpus)
    m_cont = run_simulation(dep, "Continuum", sched, scfg, corpus)
    m_basin = run_simulation(dep, "BASIN", sched, scfg, corpus, basin_cfg=bcfg)

    assert m_basin.goodput_sess_per_h > m_cont.goodput_sess_per_h > m_hi.goodput_sess_per_h
    assert m_basin.final_hit_rate > m_hi.final_hit_rate + 0.30
    assert m_basin.median_slowdown < m_hi.median_slowdown
    assert m_basin.run_label != "trapped"


def test_run_reproduction_quick_cli_smoke(tmp_path: Path) -> None:
    """End-to-end smoke check of scripts/run_reproduction.py --quick into an isolated temp dir."""
    out_results = tmp_path / "results"
    out_figures = tmp_path / "figures"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "run_reproduction.py"),
        "--quick",
        "--skip-plots",
        "--workers",
        "4",
        "--results-dir",
        str(out_results),
        "--figures-dir",
        str(out_figures),
    ]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, f"CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    summary_file = out_results / "reproduction_summary.json"
    assert summary_file.is_file()
    for csv_name in ("scorecard_c1_c12.csv", "exp2_36_deployments.csv", "exp4_main6_goodput.csv", "exp5_ablations.csv"):
        assert (out_results / csv_name).is_file()

    payload = json.loads(summary_file.read_text(encoding="utf-8"))
    assert payload["mode"] == "quick"
    assert len(payload["scorecard"]) == 12
    # In --quick single-seed mode, all 12 claims should still pass (or at least 11/12 with C1-C12 finite)
    n_pass = sum(1 for r in payload["scorecard"] if r["passed"])
    assert n_pass >= 11, f"Too few claims passed in --quick smoke test ({n_pass}/12): {payload['scorecard']}"
