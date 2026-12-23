"""Unit and regression tests for the clean-room arXiv:2611.02543 (BASIN) package."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np

from basin_repro.cache import DecodeLentManager, PrefillPrefixCache
from basin_repro.config import (
    ArrivalSchedule,
    BasinConfig,
    SWE_BENCH_PRO,
    SimConfig,
    TERMINAL_BENCH,
    make_h100_1p1d,
    make_h200_1p3d,
)
from basin_repro.fluid_model import (
    FluidParams,
    analyze_equilibria,
    build_36_deployment_grid,
    departure_rate_per_min,
    hit_rate_curve,
    queue_drain_time_min,
)
from basin_repro.policies import make_policy
from basin_repro.predictor import build_oracle_noisy_predictions, fit_loto_peak_predictor
from basin_repro.simulator import run_simulation
from basin_repro.workload import (
    corpus_summary_stats,
    generate_arrivals,
    generate_corpus,
    make_bailian_nhpp_rates,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_fluid_model_curve_and_bistability() -> None:
    xs = np.linspace(0.2, 3.5, 50)
    hs = hit_rate_curve(xs)
    assert np.all(np.diff(hs) <= 1e-12), "Hit-rate curve must be strictly monotone non-increasing"
    assert hit_rate_curve(1.0) > 0.92
    assert 0.68 <= hit_rate_curve(1.9) <= 0.80
    assert 0.25 <= hit_rate_curve(3.0) <= 0.32

    dep = make_h200_1p3d(host_cache_mult=2.0, tool_scale=1.0)
    fp = FluidParams.from_deployment(dep)
    eq = analyze_equilibria(fp, lam_per_min=9.5)
    assert eq.is_bistable
    assert eq.n_stable is not None and eq.n_unstable is not None
    assert eq.n_stable < eq.n_star < eq.n_unstable
    assert eq.d_low_per_min < 9.5 < eq.d_star_per_min
    assert abs(departure_rate_per_min(eq.n_stable, fp) - 9.5) < 1e-3
    assert abs(departure_rate_per_min(eq.n_unstable, fp) - 9.5) < 1e-3
    assert queue_drain_time_min(100.0, eq.d_star_per_min, 9.5) > 0.0
    assert len(build_36_deployment_grid()) == 36


def test_workload_determinism_and_quantiles() -> None:
    c1 = generate_corpus(TERMINAL_BENCH, seed=42)
    c2 = generate_corpus(TERMINAL_BENCH, seed=42)
    assert len(c1) == 216
    assert all(np.array_equal(a.prompts, b.prompts) for a, b in zip(c1, c2))

    st = corpus_summary_stats(c1)
    assert 29.0 <= st["mean_turns"] <= 36.0
    assert 22_000.0 <= st["median_prompt"] <= 31_000.0
    assert 0.95 <= st["mean_prefix_overlap"] <= 0.995
    assert 130.0 <= st["median_output"] <= 190.0
    assert 0.30 <= st["median_tool_gap_s"] <= 0.55

    # Verify post-surge intervention keeps pre-surge + surge arrivals bit-for-bit identical
    s_lo = ArrivalSchedule.surge(8.0, 4.0, 900.0, 1500.0, 3600.0, post_rate_per_min=1.6)
    s_hi = ArrivalSchedule.surge(8.0, 4.0, 900.0, 1500.0, 3600.0, post_rate_per_min=12.8)
    a_lo = [a for a in generate_arrivals(c1, s_lo, 3600.0, seed=7) if a.arrival_time_s < 1500.0]
    a_hi = [a for a in generate_arrivals(c1, s_hi, 3600.0, seed=7) if a.arrival_time_s < 1500.0]
    assert len(a_lo) == len(a_hi) and len(a_lo) > 0
    assert all(x.arrival_time_s == y.arrival_time_s and x.trajectory.traj_id == y.trajectory.traj_id for x, y in zip(a_lo, a_hi))

    # Bailian NHPP burstiness check (§4.1: busiest 10-min window exceeds hourly mean by 16-49%)
    bins = np.array(make_bailian_nhpp_rates(15.0, duration_min=120, profile_variant="coder", seed=777))
    assert abs(float(np.mean(bins)) - 15.0) < 1e-6
    peak_10m = max(float(np.mean(bins[i : i + 10])) for i in range(len(bins) - 9))
    excess = (peak_10m / 15.0) - 1.0
    assert 0.16 <= excess <= 0.55


def test_loto_ridge_predictor_accuracy_and_noise() -> None:
    tb = generate_corpus(TERMINAL_BENCH, seed=42)
    res_tb = fit_loto_peak_predictor(tb, ridge_alpha=2.0)
    assert 0.55 <= res_tb.spearman_rho <= 0.75
    assert 0.30 <= res_tb.log_error_sd <= 0.65

    swe = generate_corpus(SWE_BENCH_PRO, seed=42)
    res_swe = fit_loto_peak_predictor(swe, ridge_alpha=2.0)
    assert res_swe.spearman_rho >= 0.40

    oracle = build_oracle_noisy_predictions(tb, sigma=0.0)
    assert all(oracle[t.traj_id] == float(t.peak_context) for t in tb)


def test_cache_hierarchy_and_lent_reclamation_order() -> None:
    pc = PrefillPrefixCache(c_gpu_tokens=4096, c_host_tokens=8192, rec_slots=16, page_size=64)
    pc.insert_or_touch(sid=1, sys_group=0, sys_len=512, prompt_len=3584, t_now=1.0)
    pc.insert_or_touch(sid=2, sys_group=0, sys_len=512, prompt_len=3584, t_now=2.0)
    # sid=1 should be evicted from GPU (4096 cap) but remain resident in inclusive Host (8192 cap)
    g1, h1 = pc.lookup(sid=1, sys_group=0, sys_len=512, prompt_len=3584)
    assert h1 > g1 and h1 == 3584

    # Verify BASIN decode-lent reclamation removes redundant copies strictly before non-redundant LRU
    lm = DecodeLentManager(n_decode=1, d_kv_per_d=20_000, page_size=64)
    # sid=99 is NOT in prefill cache (unique, older LRU); sid=2 IS in prefill cache (redundant, newer LRU)
    ok1 = lm.try_adopt(0, sid=99, prompt_tokens=3072, sys_len=512, q_d_len=0, active_plus_queued_kv_on_d=0, phi=0.5, theta_adopt=0.2, theta_reclaim=0.1, prefill_caches=[pc])
    ok2 = lm.try_adopt(0, sid=2, prompt_tokens=3072, sys_len=512, q_d_len=0, active_plus_queued_kv_on_d=0, phi=0.5, theta_adopt=0.2, theta_reclaim=0.1, prefill_caches=[pc])
    assert ok1 and ok2
    lm.reclaim_on_instance(0, tokens_needed=2048, prefill_caches=[pc])
    # Redundant sid=2 must be reclaimed first; unique sid=99 must survive!
    assert lm.lookup(sid=2, prompt_len=3072)[1] == 0
    assert lm.lookup(sid=99, prompt_len=3072)[1] == 3072
    assert lm.reclaimed_redundant_tokens >= 3072 and lm.reclaimed_lru_tokens == 0


def test_simulator_determinism_and_basin_vs_hicache_smoke() -> None:
    corpus = generate_corpus(TERMINAL_BENCH, seed=42)
    dep = make_h200_1p3d(host_cache_mult=0.0, tool_scale=1.0)
    sched = ArrivalSchedule.surge(6.5, 4.0, 600.0, 1200.0, 3600.0)
    scfg = SimConfig(duration_s=3600.0, eval_start_s=0.0, eval_end_s=2700.0, seed=42)
    bcfg = BasinConfig(lambda_c_per_min=13.0)

    m_hi_1 = run_simulation(dep, "HiCache", sched, scfg, corpus)
    m_hi_2 = run_simulation(dep, "HiCache", sched, scfg, corpus)
    assert m_hi_1.goodput_sess_per_h == m_hi_2.goodput_sess_per_h
    assert m_hi_1.final_hit_rate == m_hi_2.final_hit_rate

    m_basin = run_simulation(dep, "BASIN", sched, scfg, corpus, basin_cfg=bcfg)
    assert m_basin.goodput_sess_per_h > m_hi_1.goodput_sess_per_h
    assert m_basin.final_hit_rate > m_hi_1.final_hit_rate

    # Ensure all named policy variants instantiate cleanly
    for name in (
        "HiCache", "CONCUR", "ThunderAgent", "Continuum", "Crossflow",
        "Composition", "BASIN", "BASIN-Arrival", "w/o lending",
        "w/o priority order", "w/o admission", "lending only",
        "BASIN, priority only", "HiCache-OracleMIN",
    ):
        pol = make_policy(name, dep, basin_cfg=bcfg)
        assert pol is not None


def test_notebook_json_and_python_syntax() -> None:
    nb_path = REPO_ROOT / "notebooks" / "reproduce_basin_2611_02543.ipynb"
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    code_cells = [c for c in data["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 6
    for idx, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        ast.parse(src, filename=f"notebook_cell_{idx}")
