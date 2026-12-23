"""Analytical fluid ODE model and 36-deployment vulnerability classifier (§5).

Implements Eqs. (1)–(4) from arXiv:2611.02543v1:
  - Dual-sigmoid empirical prefix hit-rate curve h(x) with cliff knee x_k = 1.9
  - Smooth-minimum call throughput X(N) combining closed-loop demand,
    cache-dependent prefill throughput, and decode KV/compute capacity
  - Stable equilibrium N_s, unstable tipping point N_u, peak (N*, D*), D_low
  - Equation (2) memory vulnerability inequality C <= D_KV / (2f)
  - Equations (3)–(4) entry-control population & external queue drain dynamics
  - 36-deployment cache-first vulnerability classifier (rho_model <= 1.01)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar

from .config import (
    DeploymentConfig,
    TERMINAL_BENCH,
    WorkloadProfile,
    make_h100_1p1d,
    make_h200_1p3d,
)


def _sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))


def hit_rate_curve(
    x: np.ndarray | float,
    kappa: float = 1.0,
    h_max: float = 0.96,
    h_mid: float = 0.82,
    h_min: float = 0.28,
    x_pre: float = 1.55,
    k_pre: float = 4.5,
    x_cliff: float = 2.08,
    k_cliff: float = 8.5,
) -> np.ndarray | float:
    """Calibrated smooth dual-sigmoid prefix hit-rate curve h(x / kappa) (Fig. 6b)."""
    xs = np.asarray(x, dtype=np.float64) / max(1e-6, kappa)
    val = (
        h_min
        + (h_max - h_mid) * _sigmoid(-k_pre * (xs - x_pre))
        + (h_mid - h_min) * _sigmoid(-k_cliff * (xs - x_cliff))
    )
    if np.ndim(x) == 0:
        return float(val)
    return val


@dataclass(frozen=True)
class FluidParams:
    """Physical parameters for the §5 fluid ODE model."""

    c_cache: float          # Effective prefill prefix cache capacity C (tokens)
    d_kv: float             # Aggregate decode KV capacity D_KV (tokens)
    n_decode: int           # Number of decode instances N_D
    mu_p: float             # Aggregate saturated prefill throughput (tokens/s)
    rec_slots_d: int        # Recurrent-state slots per decode instance
    itl_a0_ms: float
    itl_ab_ms: float
    itl_aR_ms_per_tok: float
    # Workload means
    k_turns: float          # Mean turns per session K
    p_mean: float           # Mean prompt length P (tokens)
    c_bar: float            # Mean active-session context c_bar (tokens)
    n_new: float            # Mean uncached suffix under full cache retention (tokens)
    o_mean: float           # Mean output tokens per call
    g_mean_s: float         # Mean inter-call tool gap g (s)
    l0_s: float             # Unloaded mean call latency L_0 (s)
    kappa: float = 1.0      # Profiled cliff scale
    smooth_p: float = 6.0   # Smooth-minimum exponent
    h_min: float = 0.28

    @property
    def b_dec(self) -> float:
        """Maximum concurrent decoding requests limited by KV memory & recurrent slots."""
        by_kv = self.d_kv / max(1.0, self.p_mean)
        by_slots = float(self.n_decode * self.rec_slots_d)
        return min(by_kv, by_slots)

    @property
    def x_decode(self) -> float:
        """Decode call-throughput ceiling X_decode (calls/s)."""
        b_tot = self.b_dec
        b_per_d = b_tot / max(1, self.n_decode)
        r_per_d = min(self.d_kv / max(1, self.n_decode), b_per_d * self.p_mean)
        itl_s = (
            self.itl_a0_ms
            + self.itl_ab_ms * b_per_d
            + self.itl_aR_ms_per_tok * r_per_d
        ) / 1000.0
        l_dec = max(1e-3, self.o_mean * itl_s)
        return b_tot / l_dec

    @property
    def service_fraction_f(self) -> float:
        """Fraction of an active session spent in model service vs tool wait."""
        # Use mid-load call service latency for Eq. (2) diagnostic
        b_mid = 0.5 * self.b_dec / max(1, self.n_decode)
        r_mid = 0.5 * self.d_kv / max(1, self.n_decode)
        itl_mid = (self.itl_a0_ms + self.itl_ab_ms * b_mid + self.itl_aR_ms_per_tok * r_mid) / 1000.0
        l_serv = self.o_mean * itl_mid + 0.15
        return l_serv / max(1e-6, l_serv + self.g_mean_s)

    @staticmethod
    def from_deployment(
        deployment: DeploymentConfig,
        corpus_stats: Optional[Dict[str, float]] = None,
        kappa: float = 1.0,
        smooth_p: float = 6.0,
    ) -> "FluidParams":
        """Build FluidParams directly from DeploymentConfig and workload summary stats."""
        hw = deployment.hardware
        if corpus_stats is None:
            # Terminal-Bench baseline means (scaled by tool_scale and output_scale)
            k_turns = 32.91
            p_mean = 36_000.0
            c_bar = 36_000.0
            n_new = 1_380.0
            o_mean = 340.0 * deployment.output_scale
            g_mean = 10.5 * deployment.tool_scale
        else:
            k_turns = float(corpus_stats["mean_turns"])
            p_mean = float(corpus_stats["mean_prompt"])
            # Resident-weighted context matches call-weighted mean prompt
            c_bar = p_mean
            n_new = float(corpus_stats["mean_new_tokens_per_call"])
            o_mean = float(corpus_stats["mean_output"])
            g_mean = float(corpus_stats["mean_tool_gap_s"])

        # Unloaded mean call latency L_0 = prefill(n_new) + xfer + batch-1 decode
        t_pre0 = hw.prefill_compute_time_s(n_new, max(0.0, p_mean - n_new))
        t_dec0 = o_mean * (hw.decode_itl_ms(1, p_mean) / 1000.0)
        l0_s = t_pre0 + hw.t_xfer_s + t_dec0

        return FluidParams(
            c_cache=deployment.c_prefill_total,
            d_kv=deployment.d_kv_total,
            n_decode=deployment.n_decode,
            mu_p=deployment.mu_p_total,
            rec_slots_d=hw.rec_slots_d,
            itl_a0_ms=hw.itl_a0_ms,
            itl_ab_ms=hw.itl_ab_ms,
            itl_aR_ms_per_tok=hw.itl_aR_ms_per_tok,
            k_turns=k_turns,
            p_mean=p_mean,
            c_bar=c_bar,
            n_new=n_new,
            o_mean=o_mean,
            g_mean_s=g_mean,
            l0_s=l0_s,
            kappa=kappa,
            smooth_p=smooth_p,
        )


def _smooth_min(a: np.ndarray | float, b: np.ndarray | float, p: float) -> np.ndarray | float:
    a_safe = np.maximum(a, 1e-12)
    b_safe = np.maximum(b, 1e-12)
    return (a_safe ** (-p) + b_safe ** (-p)) ** (-1.0 / p)


def component_throughputs(
    n_active: np.ndarray | float,
    params: FluidParams,
    h_override: Optional[np.ndarray | float] = None,
) -> Tuple[np.ndarray | float, np.ndarray | float, float, np.ndarray | float, np.ndarray | float]:
    """Evaluate (X_loop, X_prefill, X_decode, X_cache, X_total) in calls/s."""
    n_arr = np.maximum(np.asarray(n_active, dtype=np.float64), 1e-6)
    x_loop = n_arr / max(1e-6, params.g_mean_s + params.l0_s)
    if h_override is None:
        h = hit_rate_curve(n_arr * params.c_bar / max(1.0, params.c_cache), kappa=params.kappa)
    else:
        h = np.asarray(h_override, dtype=np.float64)
    u = np.maximum(params.n_new, (1.0 - h) * params.p_mean)
    x_prefill = params.mu_p / u
    x_decode = params.x_decode
    x_cache = _smooth_min(x_loop, x_prefill, params.smooth_p)
    x_total = _smooth_min(x_cache, x_decode, params.smooth_p)
    if np.ndim(n_active) == 0:
        return (
            float(x_loop),
            float(x_prefill),
            float(x_decode),
            float(x_cache),
            float(x_total),
        )
    return x_loop, x_prefill, x_decode, x_cache, x_total


def departure_rate_per_min(
    n_active: np.ndarray | float,
    params: FluidParams,
    h_override: Optional[np.ndarray | float] = None,
) -> np.ndarray | float:
    """Session departure rate D(N) = 60 * X(N) / K (sessions/min)."""
    _, _, _, _, x_tot = component_throughputs(n_active, params, h_override=h_override)
    return 60.0 * x_tot / params.k_turns


@dataclass(frozen=True)
class EquilibriaResult:
    """Analytical equilibria, vulnerability indicators, and capacity ceilings."""

    n_star: float               # Peak-throughput active population N*
    d_star_per_min: float       # Peak departure rate D(N*) (sess/min)
    d_low_per_min: float        # Post-collapse low-reuse departure floor D_low (sess/min)
    d_decode_per_min: float     # Decode-only departure ceiling (sess/min)
    rho_model: float            # max_N smin(X_loop, X_prefill) / X_decode
    flagged_cache_first: bool   # True iff rho_model <= 1.01 (§5.1)
    eq2_lhs_c: float            # Prefill cache C
    eq2_rhs_threshold: float    # D_KV / (2 f) from Eq. (2)
    eq2_cache_first: bool       # C <= D_KV / (2 f)
    is_bistable: bool           # True iff D_low < D_star and lambda in (D_low, D_star)
    n_stable: Optional[float]   # Lower stable equilibrium N_s < N*
    n_unstable: Optional[float] # Unstable tipping point N_u > N*


def analyze_equilibria(
    params: FluidParams,
    lam_per_min: Optional[float] = None,
    rho_tolerance: float = 1.01,
) -> EquilibriaResult:
    """Solve for N*, D*, D_low, rho_model, Eq. (2) criterion, and (N_s, N_u)."""
    n_cliff = 1.9 * params.kappa * params.c_cache / max(1.0, params.c_bar)
    n_upper = max(500.0, 6.0 * n_cliff, 4.0 * params.b_dec * (1.0 + params.g_mean_s / max(0.5, params.l0_s)))
    grid = np.geomspace(0.5, n_upper, 2500)
    _, _, x_dec, x_cache, x_tot = component_throughputs(grid, params)

    # Peak cache-side throughput for rho_model (§5.1)
    idx_c = int(np.argmax(x_cache))
    lo_c = grid[max(0, idx_c - 3)]
    hi_c = grid[min(len(grid) - 1, idx_c + 3)]
    opt_c = minimize_scalar(
        lambda n: -component_throughputs(n, params)[3],
        bounds=(lo_c, hi_c),
        method="bounded",
    )
    x_cache_max = float(-opt_c.fun)
    rho_model = x_cache_max / max(1e-9, x_dec)

    # Peak total departure rate D(N*)
    idx_t = int(np.argmax(x_tot))
    lo_t = grid[max(0, idx_t - 3)]
    hi_t = grid[min(len(grid) - 1, idx_t + 3)]
    opt_t = minimize_scalar(
        lambda n: -departure_rate_per_min(n, params),
        bounds=(lo_t, hi_t),
        method="bounded",
    )
    n_star = float(opt_t.x)
    d_star = float(-opt_t.fun)

    # Low-reuse departure floor as N -> infinity
    u_low = max(params.n_new, (1.0 - params.h_min) * params.p_mean)
    x_pre_low = params.mu_p / u_low
    x_low = float(_smooth_min(x_pre_low, x_dec, params.smooth_p))
    d_low = 60.0 * x_low / params.k_turns
    d_decode = 60.0 * x_dec / params.k_turns

    # Eq. (2) memory criterion
    f_serv = params.service_fraction_f
    eq2_rhs = params.d_kv / max(1e-6, 2.0 * f_serv)

    # Solve for equilibria:
    #   - 0 < lambda <= D_low  => unique globally stable equilibrium N_s < N*, no tipping point
    #   - D_low < lambda < D*  => bistable: stable N_s < N* and unstable tipping point N_u > N*
    #   - lambda >= D*         => no steady-state equilibrium (unbounded backlog)
    n_s: Optional[float] = None
    n_u: Optional[float] = None
    if lam_per_min is not None and 0.0 < lam_per_min < d_star:
        try:
            n_s = float(brentq(lambda n: departure_rate_per_min(n, params) - lam_per_min, 1e-4, n_star))
        except ValueError:
            n_s = None
        if lam_per_min > d_low:
            # Find right bracket where D(N) drops below lam_per_min
            n_right = max(n_star * 1.05, n_cliff * 1.1)
            while n_right < n_upper * 20.0 and departure_rate_per_min(n_right, params) > lam_per_min:
                n_right *= 1.5
            if departure_rate_per_min(n_right, params) < lam_per_min:
                try:
                    n_u = float(brentq(lambda n: departure_rate_per_min(n, params) - lam_per_min, n_star, n_right))
                except ValueError:
                    n_u = None
    bistable = (n_s is not None) and (n_u is not None)

    return EquilibriaResult(
        n_star=n_star,
        d_star_per_min=d_star,
        d_low_per_min=d_low,
        d_decode_per_min=d_decode,
        rho_model=rho_model,
        flagged_cache_first=bool(rho_model <= rho_tolerance),
        eq2_lhs_c=params.c_cache,
        eq2_rhs_threshold=eq2_rhs,
        eq2_cache_first=bool(params.c_cache <= eq2_rhs),
        is_bistable=bistable,
        n_stable=n_s,
        n_unstable=n_u,
    )


def queue_drain_time_min(backlog_sessions: float, d_star_per_min: float, lam_per_min: float) -> float:
    """Analytical Eq. (4) external backlog drain time T_drain = S / (D(N*) - lambda) (min)."""
    margin = d_star_per_min - lam_per_min
    if margin <= 1e-9:
        return float("inf")
    return max(0.0, backlog_sessions) / margin


def integrate_open_ode(
    params: FluidParams,
    lam_per_min_fn: Callable[[float], float],
    t_span_min: Tuple[float, float],
    n0: float,
    t_eval_min: Optional[np.ndarray] = None,
    max_step: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Integrate Eq. (1): dN/dt = lambda(t) - D(N) (time in minutes)."""
    def rhs(t_min: float, y: np.ndarray) -> np.ndarray:
        n_val = max(1e-4, float(y[0]))
        return np.array([lam_per_min_fn(t_min) - departure_rate_per_min(n_val, params)])

    sol = solve_ivp(
        rhs,
        t_span_min,
        [max(1e-4, n0)],
        t_eval=t_eval_min,
        rtol=1e-6,
        atol=1e-6,
        max_step=max_step,
    )
    return sol.t, np.maximum(0.0, sol.y[0])


def integrate_entry_control_ode(
    params: FluidParams,
    lam_per_min_fn: Callable[[float], float],
    t_span_min: Tuple[float, float],
    n0: float,
    q0: float = 0.0,
    n_cap: Optional[float] = None,
    t_eval_min: Optional[np.ndarray] = None,
    max_step: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate Eqs. (3)–(4) with working-set admission cap N <= N_cap (default N*)."""
    eq = analyze_equilibria(params)
    cap = eq.n_star if n_cap is None else n_cap

    def rhs(t_min: float, y: np.ndarray) -> np.ndarray:
        n_val = max(1e-4, float(y[0]))
        q_val = max(0.0, float(y[1]))
        lam = lam_per_min_fn(t_min)
        dep = departure_rate_per_min(n_val, params)
        # Smooth proportional admission rate capping N near n_cap while draining Q
        if n_val < cap - 1e-3:
            admit = lam + min(q_val * 6.0, max(0.0, (cap - n_val) * 6.0))
        elif q_val > 1e-6 or lam > dep:
            admit = min(lam + q_val * 6.0, dep + max(0.0, (cap - n_val) * 6.0))
        else:
            admit = lam
        dn = admit - dep
        dq = lam - admit
        if q_val <= 1e-9 and dq < 0.0:
            dq = 0.0
            dn = lam - dep
        return np.array([dn, dq])

    sol = solve_ivp(
        rhs,
        t_span_min,
        [max(1e-4, n0), max(0.0, q0)],
        t_eval=t_eval_min,
        rtol=1e-5,
        atol=1e-5,
        max_step=max_step,
    )
    return sol.t, np.maximum(0.0, sol.y[0]), np.maximum(0.0, sol.y[1])


def integrate_hysteresis_ode(
    params: FluidParams,
    lam_per_min_fn: Callable[[float], float],
    t_span_min: Tuple[float, float],
    n0: float,
    h0: Optional[float] = None,
    tau_h_min: float = 3.5,
    t_eval_min: Optional[np.ndarray] = None,
    max_step: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate coupled (N, h) ODE with relaxed cache-warmth hysteresis (§4.1, Fig. 10b)."""
    if h0 is None:
        h0 = float(hit_rate_curve(n0 * params.c_bar / max(1.0, params.c_cache), kappa=params.kappa))

    def rhs(t_min: float, y: np.ndarray) -> np.ndarray:
        n_val = max(1e-4, float(y[0]))
        h_val = float(np.clip(y[1], params.h_min, 0.98))
        # Queueing backlog under low h amplifies effective LRU turnover pressure
        u_eff = max(params.n_new, (1.0 - h_val) * params.p_mean)
        x_pre = params.mu_p / u_eff
        x_loop = n_val / max(1e-6, params.g_mean_s + params.l0_s)
        util_p = min(1.8, x_loop / max(1e-6, x_pre))
        # Prefill backlog stretches effective working set seen by LRU
        w_eff_ratio = (n_val * params.c_bar / max(1.0, params.c_cache)) * (1.0 + 0.45 * max(0.0, util_p - 0.65))
        h_eq = float(hit_rate_curve(w_eff_ratio, kappa=params.kappa))
        dep = departure_rate_per_min(n_val, params, h_override=h_val)
        dn = lam_per_min_fn(t_min) - dep
        dh = (h_eq - h_val) / max(0.25, tau_h_min)
        return np.array([dn, dh])

    sol = solve_ivp(
        rhs,
        t_span_min,
        [max(1e-4, n0), h0],
        t_eval=t_eval_min,
        rtol=1e-5,
        atol=1e-5,
        max_step=max_step,
    )
    return sol.t, np.maximum(0.0, sol.y[0]), np.clip(sol.y[1], 0.0, 1.0)


def build_36_deployment_grid() -> List[DeploymentConfig]:
    """Construct the 36-deployment vulnerability classification grid (§5.1, Fig. 8–9b).

    Includes:
      - 16 H100 1P1D cells: cache {GPU, 2x, 10x, 40x} x tools {1x, 3x, 10x, 30x}
      - 16 H200 1P3D cells: cache {GPU, 2x, 10x, 40x} x tools {1x, 3x, 10x, 30x}
      -  4 H200 1P3D cells: intermediate 4x host tier x tools {1x, 3x, 10x, 30x}
    """
    grid: List[DeploymentConfig] = []
    for cache_mult in (0.0, 2.0, 10.0, 40.0):
        for tool_scale in (1.0, 3.0, 10.0, 30.0):
            grid.append(make_h100_1p1d(host_cache_mult=cache_mult, tool_scale=tool_scale))
    for cache_mult in (0.0, 2.0, 4.0, 10.0, 40.0):
        for tool_scale in (1.0, 3.0, 10.0, 30.0):
            grid.append(make_h200_1p3d(host_cache_mult=cache_mult, tool_scale=tool_scale))
    assert len(grid) == 36
    return grid
