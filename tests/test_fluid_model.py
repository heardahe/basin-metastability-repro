"""Mathematical invariant tests for the §5 fluid ODE model and 36-deployment classifier."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pytest

from basin_repro.config import (
    DeploymentConfig,
    H100_NVL,
    H200,
    TERMINAL_BENCH,
    make_h100_1p1d,
    make_h200_1p3d,
)
from basin_repro.fluid_model import (
    FluidParams,
    analyze_equilibria,
    build_36_deployment_grid,
    component_throughputs,
    departure_rate_per_min,
    hit_rate_curve,
    integrate_entry_control_ode,
    integrate_hysteresis_ode,
    integrate_open_ode,
    queue_drain_time_min,
)
from basin_repro.workload import corpus_summary_stats, generate_corpus

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_hit_rate_curve_monotonicity_limits_and_cliff_knee() -> None:
    """h(x) must be strictly non-increasing, bounded in [h_min, h_max], with cliff near x_k=1.9."""
    xs = np.linspace(0.0, 8.0, 801)
    hs = hit_rate_curve(xs)

    # Monotone non-increasing everywhere
    assert np.all(np.diff(hs) <= 1e-12)
    # Asymptotic bounds
    assert 0.94 <= hit_rate_curve(0.0) <= 0.965
    assert 0.92 <= hit_rate_curve(1.0) <= 0.96
    assert 0.275 <= hit_rate_curve(6.0) <= 0.285

    # Cliff knee around x_k = 1.9: steepest negative slope lies in the cliff band [1.85, 2.25]
    dh_dx = np.diff(hs) / np.diff(xs)
    x_mids = 0.5 * (xs[:-1] + xs[1:])
    steepest_x = float(x_mids[int(np.argmin(dh_dx))])
    assert 1.85 <= steepest_x <= 2.25
    # Hit rate at x_k = 1.9 sits at cliff onset (~0.74), well below plateau and well above floor
    h_knee = hit_rate_curve(1.9)
    assert 0.68 <= h_knee <= 0.80

    # Exact kappa scaling invariant: h(x; kappa) == h(x / kappa; 1.0)
    for kappa in (0.55, 0.81, 1.38):
        assert math.isclose(
            float(hit_rate_curve(1.9 * kappa, kappa=kappa)),
            float(hit_rate_curve(1.9, kappa=1.0)),
            rel_tol=1e-12,
            abs_tol=1e-12,
        )


def test_bistability_and_single_equilibrium_regimes() -> None:
    """Verify Eq. (1) equilibria across all three arrival regimes:
      1. 0 < lambda <= D_low  => unique globally stable N_s < N*, no N_u, not bistable.
      2. D_low < lambda < D*  => bistable with N_s < N* < N_u, D'(N_s) > 0, D'(N_u) < 0.
      3. lambda >= D*         => no steady-state equilibrium.
    """
    dep = make_h200_1p3d(host_cache_mult=2.0, tool_scale=1.0)
    fp = FluidParams.from_deployment(dep)
    eq_base = analyze_equilibria(fp)

    assert eq_base.d_low_per_min < eq_base.d_star_per_min

    # Regime 1: single equilibrium for lambda < D_low
    lam_low = 0.5 * eq_base.d_low_per_min
    eq_low = analyze_equilibria(fp, lam_per_min=lam_low)
    assert not eq_low.is_bistable
    assert eq_low.n_stable is not None
    assert eq_low.n_unstable is None
    assert 0.0 < eq_low.n_stable < eq_low.n_star
    assert abs(float(departure_rate_per_min(eq_low.n_stable, fp)) - lam_low) < 1e-4

    # Regime 2: bistable for D_low < lambda < D(N*)
    lam_mid = 0.5 * (eq_base.d_low_per_min + eq_base.d_star_per_min)
    eq_mid = analyze_equilibria(fp, lam_per_min=lam_mid)
    assert eq_mid.is_bistable
    assert eq_mid.n_stable is not None and eq_mid.n_unstable is not None
    assert eq_mid.n_stable < eq_mid.n_star < eq_mid.n_unstable
    assert abs(float(departure_rate_per_min(eq_mid.n_stable, fp)) - lam_mid) < 1e-4
    assert abs(float(departure_rate_per_min(eq_mid.n_unstable, fp)) - lam_mid) < 1e-4

    # Local stability via finite-difference slope of D(N)
    eps = 1e-2
    slope_s = (
        float(departure_rate_per_min(eq_mid.n_stable + eps, fp))
        - float(departure_rate_per_min(eq_mid.n_stable - eps, fp))
    ) / (2.0 * eps)
    slope_u = (
        float(departure_rate_per_min(eq_mid.n_unstable + eps, fp))
        - float(departure_rate_per_min(eq_mid.n_unstable - eps, fp))
    ) / (2.0 * eps)
    assert slope_s > 0.0, "Lower equilibrium N_s must satisfy D'(N_s) > 0 (stable)"
    assert slope_u < 0.0, "Upper tipping point N_u must satisfy D'(N_u) < 0 (unstable)"

    # Regime 3: overload lambda > D(N*) has no steady-state equilibrium
    eq_hi = analyze_equilibria(fp, lam_per_min=1.2 * eq_base.d_star_per_min)
    assert not eq_hi.is_bistable
    assert eq_hi.n_stable is None and eq_hi.n_unstable is None


def test_open_ode_eq1_attractor_and_tipping_divergence() -> None:
    """Integrating Eq. (1) from below N_u converges to N_s; from above N_u diverges."""
    dep = make_h200_1p3d(host_cache_mult=2.0, tool_scale=1.0)
    fp = FluidParams.from_deployment(dep)
    lam = 9.5
    eq = analyze_equilibria(fp, lam_per_min=lam)
    assert eq.is_bistable and eq.n_stable is not None and eq.n_unstable is not None

    # Starting safely below tipping point -> relaxes to stable equilibrium N_s
    _, n_below = integrate_open_ode(fp, lambda _t: lam, (0.0, 240.0), n0=0.90 * eq.n_unstable)
    assert abs(float(n_below[-1]) - eq.n_stable) < 0.5

    # Starting above tipping point -> trapped divergence (N grows monotonically without bound)
    _, n_above = integrate_open_ode(fp, lambda _t: lam, (0.0, 90.0), n0=1.10 * eq.n_unstable)
    assert float(n_above[-1]) > float(n_above[0]) + 100.0
    assert np.all(np.diff(n_above) >= -1e-6)


def test_eq2_memory_vulnerability_inequality() -> None:
    """Verify Eq. (2): C <= D_KV / (2 f) and directional scaling with cache, decode, and tools."""
    dep_cf = make_h200_1p3d(host_cache_mult=0.0, tool_scale=1.0)
    fp_cf = FluidParams.from_deployment(dep_cf)
    eq_cf = analyze_equilibria(fp_cf)
    assert math.isclose(eq_cf.eq2_lhs_c, dep_cf.c_prefill_total, rel_tol=1e-12)
    assert math.isclose(
        eq_cf.eq2_rhs_threshold,
        fp_cf.d_kv / (2.0 * fp_cf.service_fraction_f),
        rel_tol=1e-12,
    )
    assert eq_cf.eq2_cache_first is True

    # Expanding host cache 40x flips Eq. (2) into decode-first safe regime
    dep_df = make_h200_1p3d(host_cache_mult=40.0, tool_scale=1.0)
    eq_df = analyze_equilibria(FluidParams.from_deployment(dep_df))
    assert eq_df.eq2_cache_first is False

    # Longer tool times reduce service fraction f, strictly raising the RHS threshold D_KV / (2 f)
    fp_t1 = FluidParams.from_deployment(make_h100_1p1d(host_cache_mult=2.0, tool_scale=1.0))
    fp_t30 = FluidParams.from_deployment(make_h100_1p1d(host_cache_mult=2.0, tool_scale=30.0))
    assert fp_t30.service_fraction_f < fp_t1.service_fraction_f
    assert analyze_equilibria(fp_t30).eq2_rhs_threshold > analyze_equilibria(fp_t1).eq2_rhs_threshold

    # Adding decode instances increases D_KV and raises RHS threshold (shifts toward cache-first)
    dep_1p1d = DeploymentConfig(hardware=H200, n_prefill=1, n_decode=1, host_cache_mult=2.0)
    dep_1p4d = DeploymentConfig(hardware=H200, n_prefill=1, n_decode=4, host_cache_mult=2.0)
    assert (
        analyze_equilibria(FluidParams.from_deployment(dep_1p4d)).eq2_rhs_threshold
        > analyze_equilibria(FluidParams.from_deployment(dep_1p1d)).eq2_rhs_threshold
    )


def test_eq3_eq4_entry_control_conservation_and_queue_drain_formula() -> None:
    """Verify Eqs. (3)–(4): d(N+Q)/dt = lambda(t) - D(N) and T_drain = S / (D(N*) - lambda)."""
    dep = make_h200_1p3d(host_cache_mult=2.0, tool_scale=1.0)
    fp = FluidParams.from_deployment(dep)
    eq = analyze_equilibria(fp, lam_per_min=9.5)
    assert eq.n_stable is not None

    # Exact Eq. (4) analytical queue drain formula
    assert math.isclose(
        queue_drain_time_min(150.0, eq.d_star_per_min, 9.5),
        150.0 / (eq.d_star_per_min - 9.5),
        rel_tol=1e-12,
    )
    assert queue_drain_time_min(0.0, eq.d_star_per_min, 9.5) == 0.0
    assert math.isinf(queue_drain_time_min(50.0, eq.d_star_per_min, eq.d_star_per_min))
    assert math.isinf(queue_drain_time_min(50.0, eq.d_star_per_min, eq.d_star_per_min + 2.0))

    # Numerical integration of Eqs. (3)-(4) during a x4 surge [15, 25] min
    t_eval = np.linspace(0.0, 120.0, 1201)
    lam_fn = lambda t: 38.0 if 15.0 <= t < 25.0 else 9.5
    t_out, n_out, q_out = integrate_entry_control_ode(
        fp, lam_fn, (0.0, 120.0), n0=eq.n_stable, q0=0.0, t_eval_min=t_eval, max_step=0.1
    )

    # Entry control caps N near N* (never diverges) and drains Q back to ~0
    assert float(np.max(n_out)) <= eq.n_star * 1.05
    assert float(np.max(q_out)) > 50.0
    assert float(q_out[-1]) < 1.0

    # Conservation check: exact integral of lambda(t) - D(N(t)) matches (N+Q)(T) - (N+Q)(0)
    exact_arrivals = 10.0 * 38.0 + 110.0 * 9.5
    dep_vals = np.asarray(departure_rate_per_min(n_out, fp), dtype=np.float64)
    net_integral = exact_arrivals - float(np.trapezoid(dep_vals, t_out))
    delta_total = float((n_out[-1] + q_out[-1]) - (n_out[0] + q_out[0]))
    assert abs(net_integral - delta_total) < 1.0


def test_hysteresis_ode_exhibits_post_collapse_hit_rate_gap() -> None:
    """Coupled (N, h) ODE produces lower h on post-surge drain than healthy ramp at matched W/C."""
    dep = make_h200_1p3d(host_cache_mult=2.0, tool_scale=1.0)
    fp = FluidParams.from_deployment(dep)
    t_eval = np.linspace(0.0, 120.0, 481)
    _, n_tr, h_tr = integrate_hysteresis_ode(
        fp,
        lambda t: 36.0 if 15.0 <= t <= 25.0 else (1.5 if t > 25.0 else 8.0),
        (0.0, 120.0),
        n0=60.0,
        t_eval_min=t_eval,
    )
    w_over_c = n_tr * fp.c_bar / fp.c_cache
    up_mask = (t_eval <= 25.0) & (w_over_c >= 1.4) & (w_over_c <= 1.8)
    dn_mask = (t_eval > 25.0) & (w_over_c >= 1.4) & (w_over_c <= 1.8)
    assert np.any(up_mask) and np.any(dn_mask)
    assert float(np.mean(h_tr[up_mask])) - float(np.mean(h_tr[dn_mask])) > 0.15


def test_36_deployment_grid_structure_and_zero_false_negatives() -> None:
    """Verify 36-deployment grid structure and 100% cache-first recall (0 missed)."""
    grid = build_36_deployment_grid()
    assert len(grid) == 36
    assert len({d.display_name for d in grid}) == 36
    assert sum(1 for d in grid if d.hardware == H100_NVL and d.n_decode == 1) == 16
    assert sum(1 for d in grid if d.hardware == H200 and d.n_decode == 3) == 20

    # Check rho_model directional monotonicity: higher cache_mult raises rho_model
    st = corpus_summary_stats(generate_corpus(TERMINAL_BENCH, seed=42))
    rhos_1p3d_t1 = [
        analyze_equilibria(FluidParams.from_deployment(make_h200_1p3d(host_cache_mult=m, tool_scale=1.0), st)).rho_model
        for m in (0.0, 2.0, 4.0, 10.0, 40.0)
    ]
    assert all(rhos_1p3d_t1[i] < rhos_1p3d_t1[i + 1] for i in range(len(rhos_1p3d_t1) - 1))

    # Verify committed 36-deployment experiment table achieves 0 false negatives (100% recall)
    csv_path = REPO_ROOT / "results" / "exp2_36_deployments.csv"
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 36
        fn = sum(1 for r in rows if r["empirical_cache_first"] == "True" and r["predicted_cache_first"] == "False")
        tp = sum(1 for r in rows if r["empirical_cache_first"] == "True" and r["predicted_cache_first"] == "True")
        assert fn == 0, f"Classifier missed {fn} cache-first deployments (must be 0!)"
        assert tp >= 10
        # Cross-verify rho_model <= 1.01 matches predicted_cache_first on every row
        for r in rows:
            assert (float(r["rho_model"]) <= 1.01) == (r["predicted_cache_first"] == "True")
