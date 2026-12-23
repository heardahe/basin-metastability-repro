#!/usr/bin/env python3
"""End-to-end clean-room reproduction runner for arXiv:2611.02543 (BASIN).

Executes all five experiments, evaluates acceptance criteria C1–C12 against
``docs/PAPER_SPEC.md``, saves structured JSON/CSV summaries under ``results/``,
and generates six publication-quality Matplotlib figures under ``figures/``.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Resolve repository root purely from script location (no hardcoded local paths)
REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from basin_repro.experiments import (
    SEVEN_SYSTEMS,
    run_exp1_metastability,
    run_exp2_fluid_and_classifier,
    run_exp3_reversal_and_hysteresis,
    run_exp4_seven_system_evaluation,
    run_exp5_ablations_and_predictor,
)
from basin_repro.fluid_model import hit_rate_curve


# Clean colorblind-safe publication palette
COLORS = {
    "HiCache": "#6E7781",
    "CONCUR": "#8C564B",
    "ThunderAgent": "#E377C2",
    "Continuum": "#1F77B4",
    "Crossflow": "#FF7F0E",
    "Composition": "#9467BD",
    "BASIN-Arrival": "#2CA02C",
    "BASIN": "#D62728",
    "BASIN, priority only": "#17BECF",
    "w/o priority order": "#BCBD22",
}


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": True,
            "legend.framealpha": 0.88,
            "legend.fontsize": 8.2,
            "figure.dpi": 200,
        }
    )


def _save_fig(fig: plt.Figure, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Six Original Publication-Quality Figures
# ---------------------------------------------------------------------------
def plot_fig1_metastability(exp1: Dict[str, Any], fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))

    # Panel A: Surge metastability (Hit Rate & TTFT)
    ax = axes[0]
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    style_map = {
        "no_surge": ("No surge (1.0x)", "#2CA02C", "-"),
        "plus_33pct": ("+33% surge (1.33x)", "#1F77B4", "--"),
        "plus_100pct": ("+100% surge (2.0x)", "#D62728", "-"),
    }
    ax.axvspan(15, 25, color="#FDEBD0", alpha=0.55, label="Surge [15, 25]m")
    for k, (lbl, col, ls) in style_map.items():
        tr = exp1["traces"]["c1"][k]
        t = [p["t_min"] for p in tr]
        h = [p["hit_rate"] for p in tr]
        ttft = [p["ttft_s"] for p in tr]
        ax.plot(t, h, color=col, linestyle=ls, lw=1.9, label=f"{lbl} (hit)")
        if k == "plus_100pct":
            ax2.plot(t, ttft, color="#8E44AD", linestyle=":", lw=1.6, label="+100% TTFT (s)")
    ax.set_title("(a) Transient Surge Metastability (H100 1P1D)")
    ax.set_xlabel("Simulation Time (min)")
    ax.set_ylabel("Prefix Hit Rate")
    ax.set_ylim(0.0, 1.05)
    ax2.set_ylabel("Window Median TTFT (s)", color="#8E44AD")
    ax2.tick_params(axis="y", labelcolor="#8E44AD")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center right", bbox_to_anchor=(0.99, 0.56), fontsize=7.0)

    # Panel B: Causal short-session burst termination (§3.3)
    ax = axes[1]
    tr_nat = exp1["traces"]["c2"]["natural_drain"]
    tr_trm = exp1["traces"]["c2"]["terminated_25m"]
    ax.axvspan(15, 25, color="#FADBD8", alpha=0.45, label="+4x short burst")
    ax.axvline(25, color="#2C3E50", ls="--", lw=1.2, label="Termination (t=25m)")
    ax.plot(
        [p["t_min"] for p in tr_nat],
        [p["n_base_resident"] for p in tr_nat],
        color="#D62728",
        lw=2.0,
        label="Natural drain (base N)",
    )
    ax.plot(
        [p["t_min"] for p in tr_trm],
        [p["n_base_resident"] for p in tr_trm],
        color="#2CA02C",
        lw=2.0,
        label="Terminated @ 25m (base N)",
    )
    ax.set_title("(b) Causal Burst-Removal Intervention (§3.3)")
    ax.set_xlabel("Simulation Time (min)")
    ax.set_ylabel("Active Base Sessions")
    ax.legend(loc="upper left", fontsize=7.8)

    # Panel C: Organic Hit-Rate Cliff h(W/C) + Dual-Sigmoid Fit
    ax = axes[2]
    bins = exp1["c3_cliff"]["bins"]
    bx = [b["w_over_c_mid"] for b in bins]
    by = [b["mean_hit_rate"] for b in bins]
    ax.scatter(bx, by, color="#1F77B4", s=34, zorder=4, label="Sim binned mean h(W/C)")
    xs = np.linspace(0.5, 3.2, 200)
    ax.plot(xs, hit_rate_curve(xs), color="#D62728", lw=2.0, ls="--", label="Dual-sigmoid model (x_k=1.9)")
    ax.axvline(1.9, color="#7F8C8D", ls=":", lw=1.2)
    ax.text(1.94, 0.86, "Knee x_k=1.9", fontsize=8, color="#555")
    idle_res = exp1["c3_cliff"]["collapsed_idle_reserved_decode_frac"] * 100.0
    ax.text(
        0.58,
        0.10,
        f"Collapsed pre-prefill idle\ndecode KV lock: {idle_res:.0f}%",
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.3", fc="#FEF9E7", ec="#D4AC0D"),
    )
    ax.set_title("(c) Emergent Hit-Rate Cliff & KV Lockup (§3.4)")
    ax.set_xlabel("Normalized Working Set (W / C)")
    ax.set_ylabel("Prefix Hit Rate")
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc="upper right", fontsize=7.6)

    _save_fig(fig, fig_dir / "01_metastability_and_burst_intervention.png")


def plot_fig2_fluid_and_classifier(exp2: Dict[str, Any], fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))

    # Panel A: Departure curve D(N) & equilibria (N_s, N*, N_u, D_low)
    ax = axes[0]
    eq = exp2["ode_h200_1p3d_2x"]
    curve = exp2["ode_departure_curve_h200"]
    ax.plot(curve["n_grid"], curve["d_per_min"], color="#1F77B4", lw=2.2, label="Departure rate D(N)")
    lam = curve["lam_base"]
    ax.axhline(lam, color="#D62728", ls="--", lw=1.5, label=f"Offered base load λ={lam:.1f}/m")
    ax.axhline(eq["d_low_per_min"], color="#7F8C8D", ls=":", lw=1.3, label=f"D_low={eq['d_low_per_min']:.1f}/m")
    if eq["n_stable"] is not None:
        ax.scatter([eq["n_stable"]], [lam], color="#2CA02C", s=55, zorder=5, label=f"Stable N_s={eq['n_stable']:.0f}")
    ax.scatter([eq["n_star"]], [eq["d_star_per_min"]], color="#FF7F0E", marker="^", s=60, zorder=5, label=f"Peak N*={eq['n_star']:.0f}")
    if eq["n_unstable"] is not None:
        ax.scatter([eq["n_unstable"]], [lam], color="#D62728", marker="X", s=65, zorder=5, label=f"Tipping N_u={eq['n_unstable']:.0f}")
    ax.set_title("(a) Fluid ODE Equilibria (H200 1P3D 2x Host)")
    ax.set_xlabel("Active Sessions N")
    ax.set_ylabel("Session Departure Rate D(N) (sess/min)")
    ax.legend(loc="upper right", fontsize=7.4)

    # Panel B: 36-Deployment Vulnerability Classifier
    ax = axes[1]
    rows = exp2["classifier_36"]["rows"]
    rhos = [r["rho_model"] for r in rows]
    emp_cf = [r["empirical_cache_first"] for r in rows]
    y_pos = [1.0 if e else 0.0 for e in emp_cf]
    rng = np.random.default_rng(7)
    jitter = rng.uniform(-0.12, 0.12, size=len(rows))
    for rho, yv, j, r in zip(rhos, y_pos, jitter, rows):
        col = "#D62728" if r["empirical_cache_first"] else "#1F77B4"
        mk = "o" if "1P3D" in r["topology"] else "s"
        ax.scatter(min(rho, 4.2), yv + j, color=col, marker=mk, s=42, alpha=0.82, edgecolors="white", lw=0.4)
    ax.axvline(1.01, color="#2C3E50", ls="--", lw=1.6, label="Classifier threshold ρ=1.01")
    ax.axvspan(0.0, 1.01, color="#FDEDEC", alpha=0.45)
    c36 = exp2["classifier_36"]
    ax.set_yticks([0.0, 1.0])
    ax.set_yticklabels(["Decode-First\n(Safe)", "Cache-First\n(Vulnerable)"])
    ax.set_xlabel("Fluid Ratio ρ_model = max X_cache / X_decode (capped at 4.2)")
    ax.set_title(
        f"(b) 36-Deployment Classifier (Recall={c36['cache_first_recall']*100:.0f}%, Acc={c36['overall_accuracy']*100:.0f}%)"
    )
    ax.text(
        1.15,
        0.48,
        f"TP={c36['tp']}  FP={c36['fp']}\nFN={c36['fn']}  TN={c36['tn']}",
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#BDC3C7"),
    )
    ax.legend(loc="lower right", fontsize=7.8)

    # Panel C: Recoverable +100% surge load across cache tiers on H200 1P3D
    ax = axes[2]
    recov = exp2["c4_1p3d_recoverable_load_plus100pct"]
    tiers = list(recov.keys())
    vals = [recov[k] for k in tiers]
    bars = ax.bar(tiers, vals, color=["#E74C3C", "#F39C12", "#3498DB", "#2ECC71"], width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2.0, v + 0.4, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_title("(c) H200 1P3D +100% Surge Recoverable Load")
    ax.set_xlabel("Prefill Prefix Cache Tier")
    ax.set_ylabel("Max Recoverable Base Load (sess/min)")
    ax.set_ylim(0, max(vals + [20.0]) * 1.18)

    _save_fig(fig, fig_dir / "02_fluid_ode_and_36_deployment_classifier.png")


def plot_fig3_reversal_and_hysteresis(exp3: Dict[str, Any], fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))

    # Panel A: Post-surge arrival rate reversal
    ax = axes[0]
    rows = exp3["reversal_sweep"]
    xs = [r["post_rate_frac"] for r in rows]
    rec = [r["recovery_frac"] * 100.0 for r in rows]
    trp = [r["trapped_frac"] * 100.0 for r in rows]
    ax.plot(xs, rec, marker="o", color="#2CA02C", lw=2.0, label="Recovered (%)")
    ax.plot(xs, trp, marker="s", color="#D62728", lw=2.0, ls="--", label="Trapped (%)")
    ax.set_title("(a) Post-Surge Arrival Reversal (+300% Surge)")
    ax.set_xlabel("Post-Surge Rate Fraction (λ_r / λ_ref)")
    ax.set_ylabel("Outcome Share Across Seeds (%)")
    ax.set_ylim(-5, 108)
    ax.legend(loc="center right")

    # Panel B: Organic cache hysteresis loop
    ax = axes[1]
    bins = exp3["hysteresis"]["bins"]
    ux = [b["w_over_c_mid"] for b in bins if b["healthy_hit"] is not None]
    uy = [b["healthy_hit"] for b in bins if b["healthy_hit"] is not None]
    dx = [b["w_over_c_mid"] for b in bins if b["post_collapse_hit"] is not None]
    dy = [b["post_collapse_hit"] for b in bins if b["post_collapse_hit"] is not None]
    ax.plot(ux, uy, marker="o", color="#1F77B4", lw=2.0, label="Healthy approach (upper)")
    ax.plot(dx, dy, marker="s", color="#D62728", lw=2.0, label="Post-collapse drain (lower)")
    ax.axvspan(1.5, 1.8, color="#FCF3CF", alpha=0.55, label="Matched band [1.5, 1.8]")
    dh = exp3["hysteresis"]["delta_h_1_5_1_8"]
    ax.text(
        1.02,
        0.15,
        f"Matched-band gap\nΔh = {dh:.2f}",
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#D4AC0D"),
    )
    ax.set_title("(b) Emergent Cache Hysteresis Loop (§5.2)")
    ax.set_xlabel("Normalized Working Set (W / C)")
    ax.set_ylabel("Prefix Hit Rate")
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc="upper right", fontsize=7.6)

    # Panel C: Multi-system post-surge ordering (x6 surge)
    ax = axes[2]
    c11 = exp3["c11_x6_ordering"]
    pols = ["HiCache", "ThunderAgent", "Continuum", "BASIN, priority only", "BASIN"]
    gps = [c11[p]["mean_goodput"] for p in pols]
    cols = [COLORS.get(p, "#34495E") for p in pols]
    bars = ax.bar(range(len(pols)), gps, color=cols, width=0.58)
    for b, v in zip(bars, gps):
        ax.text(b.get_x() + b.get_width() / 2.0, v + 8, f"{v:.0f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticks(range(len(pols)))
    ax.set_xticklabels(["HiCache", "Thunder\nAgent", "Continuum", "BASIN\n(prio only)", "BASIN"], fontsize=8)
    ax.set_title("(c) Post-Surge Multi-System Ordering (x6 Surge)")
    ax.set_ylabel("Goodput (sessions / h)")
    ax.set_ylim(0, max(gps + [100.0]) * 1.18)

    _save_fig(fig, fig_dir / "03_post_surge_reversal_and_hysteresis.png")


def plot_fig4_seven_system_and_late_recovery(exp4: Dict[str, Any], fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))

    # Panel A: 7-system goodput across all 6 main scenarios (grouped normalized/raw bars)
    ax = axes[0]
    sc_order = ["1P3D_default", "1P3D_tools3x", "1P3D_GPU_only", "1P1D_default", "1P1D_tools3x", "1P1D_GPU_only"]
    sc_labels = ["1P3D\ndefault", "1P3D\ntools 3x", "1P3D\nGPU", "1P1D\ndefault", "1P1D\ntools 3x", "1P1D\nGPU"]
    x = np.arange(len(sc_order))
    width = 0.11
    for i, pol in enumerate(SEVEN_SYSTEMS):
        # Plot relative to HiCache in each scenario so both 1P3D and 1P1D are legible together
        vals = [
            exp4["main6"][sc][pol]["mean_goodput"] / max(1.0, exp4["main6"][sc]["HiCache"]["mean_goodput"])
            for sc in sc_order
        ]
        ax.bar(x + (i - 3) * width, vals, width=width, label=pol, color=COLORS[pol])
    ax.axhline(1.0, color="#555", ls=":", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(sc_labels, fontsize=7.8)
    ax.set_ylabel("Goodput Relative to HiCache (x)")
    ax.set_title("(a) 7-System Goodput Across 6 Main x5 Scenarios")
    ax.legend(loc="upper right", ncol=2, fontsize=6.8)

    # Panel B: Healthy control & Decode-first outputs x3 parity
    ax = axes[1]
    ctrl_pols = ["HiCache", "Continuum", "Crossflow", "BASIN"]
    h_vals = [exp4["healthy_ctrl"]["1P3D_healthy"][p]["mean_goodput"] for p in ctrl_pols]
    o_vals = [exp4["outputs3x"]["1P3D_outputs3x"][p]["mean_goodput"] for p in ctrl_pols]
    x2 = np.arange(len(ctrl_pols))
    w2 = 0.34
    ax.bar(x2 - w2 / 2, h_vals, width=w2, color="#2ECC71", label="Healthy control (no surge)")
    ax.bar(x2 + w2 / 2, o_vals, width=w2, color="#3498DB", label="Decode-first (outputs 3x)")
    for xi, hv, ov in zip(x2, h_vals, o_vals):
        ax.text(xi - w2 / 2, hv + 8, f"{hv:.0f}", ha="center", va="bottom", fontsize=7.5)
        ax.text(xi + w2 / 2, ov + 8, f"{ov:.0f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x2)
    ax.set_xticklabels(ctrl_pols, fontsize=8.5)
    ax.set_ylabel("Goodput (sessions / h)")
    ax.set_title("(b) Healthy Retention & Outputs-3x Control")
    ax.set_ylim(0, max(h_vals + o_vals + [100.0]) * 1.18)
    ax.legend(loc="upper right", fontsize=7.6)

    # Panel C: Late activation recovery at t=45 min (§7.7, Fig. 21b)
    ax = axes[2]
    ax.axvline(45, color="#2C3E50", ls="--", lw=1.3, label="Policy switch (t=45m)")
    for pol in ("HiCache", "w/o priority order", "Continuum", "BASIN"):
        tr = exp4["traces"]["late45"][pol]
        t = [p["t_min"] for p in tr]
        tot = [p["n_resident"] + p["n_parked"] for p in tr]
        gp = exp4["late45"]["1P3D_late45"][pol]["mean_goodput"]
        ax.plot(t, tot, lw=2.0, color=COLORS.get(pol, "#555"), label=f"{pol} (gp={gp:.0f})")
    ax.set_title("(c) Late Recovery Activation at t=45 min (§7.7)")
    ax.set_xlabel("Simulation Time (min)")
    ax.set_ylabel("Total Unfinished Sessions (N + Q)")
    ax.legend(loc="upper left", fontsize=7.4)

    _save_fig(fig, fig_dir / "04_seven_system_surge_and_recovery.png")


def plot_fig5_surge_bailian_2p6d(exp4: Dict[str, Any], fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.3))

    # Panel A: 1P3D surge-size sweep (x3 to x6)
    ax = axes[0]
    surges = ["x3", "x4", "x5", "x6"]
    for pol in ("HiCache", "ThunderAgent", "Continuum", "Composition", "BASIN"):
        ys = [exp4["surge_sweep"][s][pol]["mean_goodput"] for s in surges]
        ax.plot(surges, ys, marker="o", lw=2.0, color=COLORS[pol], label=pol)
    ax.set_title("(a) 1P3D Surge-Size Sweep (x3 to x6)")
    ax.set_xlabel("20-min Surge Multiplier")
    ax.set_ylabel("Goodput (sessions / h)")
    ax.legend(loc="lower left", fontsize=7.6)

    # Panel B: Bailian-like NHPP bursty trace
    ax = axes[1]
    rates = sorted(exp4["bailian"].keys(), key=lambda s: float(s))
    r_nums = [float(r) for r in rates]
    for pol in ("HiCache", "ThunderAgent", "Continuum", "Composition", "BASIN"):
        ys = [exp4["bailian"][r][pol]["mean_goodput"] for r in rates]
        ax.plot(r_nums, ys, marker="s", lw=2.0, color=COLORS[pol], label=pol)
    ax.set_title("(b) Bailian-Like NHPP Bursty Trace (1P3D)")
    ax.set_xlabel("Mean Offered Arrival Rate (sess/min)")
    ax.set_ylabel("Goodput (sessions / h)")
    ax.legend(loc="lower left", fontsize=7.6)

    # Panel C: Multi-prefill 2P6D routing comparison
    ax = axes[2]
    routers = ["affinity", "cache-aware", "least-loaded"]
    r_labels = [
        f"{r}\n(λc={exp4['routing_2p6d_profiles'][r]['lambda_c_per_min']:.0f}, κ={exp4['routing_2p6d_profiles'][r]['kappa_q25']:.2f})"
        for r in routers
    ]
    x3 = np.arange(len(routers))
    w3 = 0.16
    pols_r = ("HiCache", "ThunderAgent", "Continuum", "Composition", "BASIN")
    for i, pol in enumerate(pols_r):
        ys = [exp4["routing_2p6d"][r][pol]["mean_goodput"] for r in routers]
        ax.bar(x3 + (i - 2) * w3, ys, width=w3, color=COLORS[pol], label=pol)
    ax.set_xticks(x3)
    ax.set_xticklabels(r_labels, fontsize=7.8)
    ax.set_ylabel("Goodput (sessions / h)")
    ax.set_title("(c) 2P6D Multi-Prefill Routing Under x5 Surge")
    ax.legend(loc="upper right", fontsize=7.3)

    _save_fig(fig, fig_dir / "05_surge_sweep_bailian_and_2p6d_routing.png")


def plot_fig6_ablations_and_predictor(exp5: Dict[str, Any], fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))

    # Panel A: Mechanism ablations relative to full BASIN
    ax = axes[0]
    abl_names = ["w/o lending", "w/o priority order", "w/o admission", "lending only", "BASIN-Arrival"]
    abl_short = ["w/o\nlending", "w/o prio\norder", "w/o\nadmission", "lending\nonly", "prior\n(Arrival)"]
    scs = [("1P3D_host_x5", "1P3D Host x5", "#1F77B4"), ("1P3D_gpu_x5", "1P3D GPU x5", "#FF7F0E"), ("1P3D_late45", "Late Recovery", "#2CA02C")]
    x = np.arange(len(abl_names))
    w = 0.25
    for i, (sc_k, sc_lbl, col) in enumerate(scs):
        ys = [exp5["mechanism_ablations"][sc_k][a]["rel_to_basin"] for a in abl_names]
        ax.bar(x + (i - 1) * w, ys, width=w, color=col, label=sc_lbl)
    ax.axhline(1.0, color="#D62728", ls="--", lw=1.4, label="Full BASIN (1.0x)")
    ax.set_xticks(x)
    ax.set_xticklabels(abl_short, fontsize=7.8)
    ax.set_ylabel("Goodput Relative to Full BASIN")
    ax.set_ylim(0.0, 1.24)
    ax.set_title("(a) Mechanism Ablations (§7.9, Fig. 23)")
    ax.legend(loc="upper center", ncol=2, fontsize=6.9)

    # Panel B: Priority conversion rate r trade-off (Goodput vs p99 First-Call Wait)
    ax = axes[1]
    ps = exp5["parameter_sensitivity"]["1P3D_host_x5"]
    r_keys = ["r=10", "r=30 (default)", "r=100"]
    r_gps = [ps[k]["mean_goodput"] for k in r_keys]
    r_p99 = [ps[k]["mean_p99_wait_s"] for k in r_keys]
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l1 = ax.plot(r_keys, r_gps, marker="o", color="#D62728", lw=2.2, label="Goodput (sess/h)")
    l2 = ax2.plot(r_keys, r_p99, marker="s", color="#1F77B4", lw=2.0, ls="--", label="p99 first-call wait (s)")
    ax.set_ylabel("Goodput (sessions / h)", color="#D62728")
    ax2.set_ylabel("p99 First-Call Wait (s)", color="#1F77B4")
    ax.set_title("(b) Size-vs-Age Conversion Rate r Trade-Off")
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="upper center", fontsize=7.8)

    # Panel C: Predictor quality sweep (prior -> noisy -> Ridge LOTO -> oracle)
    ax = axes[2]
    psw = exp5["predictor_sweep"]["1P3D_host_x5"]
    p_keys = [
        "prior (BASIN-Arrival)",
        "sigma=1.0",
        "sigma=0.7",
        "sigma=0.5",
        "pred (Ridge LOTO)",
        "true (oracle)",
    ]
    p_lbls = ["prior", "σ=1.0", "σ=0.7", "σ=0.5", "Ridge\nLOTO", "true\n(oracle)"]
    p_vals = [psw[k]["mean_goodput"] for k in p_keys]
    p_cols = ["#7F8C8D", "#AED6F1", "#5DADE2", "#2E86C1", "#D62728", "#27AE60"]
    bars = ax.bar(range(len(p_keys)), p_vals, color=p_cols, width=0.58)
    for b, v in zip(bars, p_vals):
        ax.text(b.get_x() + b.get_width() / 2.0, v + 10, f"{v:.0f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    tb_rho = exp5["loto_predictor"]["terminal_bench"]["spearman_rho"]
    tb_sd = exp5["loto_predictor"]["terminal_bench"]["log_error_sd"]
    ax.set_xticks(range(len(p_keys)))
    ax.set_xticklabels(p_lbls, fontsize=7.8)
    ax.set_ylabel("Goodput (sessions / h)")
    ax.set_ylim(0, max(p_vals + [100.0]) * 1.18)
    ax.set_title(f"(c) Peak Predictor Sweep (LOTO ρ_s={tb_rho:.2f}, σ={tb_sd:.2f})")

    _save_fig(fig, fig_dir / "06_ablations_and_predictor_sensitivity.png")


# ---------------------------------------------------------------------------
# Quantitative Acceptance Scorecard (C1–C12)
# ---------------------------------------------------------------------------
def evaluate_scorecard(
    exp1: Dict[str, Any],
    exp2: Dict[str, Any],
    exp3: Dict[str, Any],
    exp4: Dict[str, Any],
    exp5: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Verify all 12 quantitative acceptance criteria C1–C12 from docs/PAPER_SPEC.md."""
    rows: List[Dict[str, Any]] = []

    # C1: Transient surge metastability
    c1_no = exp1["c1_summary"]["no_surge"]
    c1_33 = exp1["c1_summary"]["plus_33pct"]
    c1_100 = exp1["c1_summary"]["plus_100pct"]
    gp_drop = 1.0 - (c1_100["median_goodput"] / max(1.0, c1_no["median_goodput"]))
    c1_ok = (
        c1_no["trapped_frac"] <= 0.20
        and c1_no["mean_final_hit"] >= 0.88
        and c1_100["trapped_frac"] >= 0.60
        and c1_100["trapped_frac"] > c1_33["trapped_frac"]
        and c1_100["median_final_hit"] <= 0.40
        and gp_drop >= 0.70
    )
    rows.append({
        "id": "C1",
        "claim": "Transient surge metastability (H100 1P1D)",
        "achieved": f"no-surge h={c1_no['mean_final_hit']:.2f} gp={c1_no['median_goodput']:.0f}; +33% trap={c1_33['trapped_frac']:.0%}; +100% trap={c1_100['trapped_frac']:.0%}, h={c1_100['median_final_hit']:.2f}, gp drop={gp_drop*100:.0f}%",
        "passed": c1_ok,
    })

    # C2: Causal burst-removal intervention
    c2 = exp1["c2_summary"]
    c2_ok = (
        c2["natural_drain"]["trapped_frac"] >= 0.99
        and c2["base_active_ratio_90m"] >= 1.8
        and c2["terminated_25m"]["trapped_frac"] <= 0.01
        and c2["terminated_recovery_min"] <= 5.0
    )
    rows.append({
        "id": "C2",
        "claim": "Causal short-session burst removal",
        "achieved": f"natural trapped={c2['natural_drain']['trapped_frac']:.0%}, N_base@90m ratio={c2['base_active_ratio_90m']:.2f}x; terminated trapped={c2['terminated_25m']['trapped_frac']:.0%}, recov={c2['terminated_recovery_min']:.1f}m",
        "passed": c2_ok,
    })

    # C3: Hit-rate cliff & decode KV head-of-line lockup
    c3 = exp1["c3_cliff"]
    c3_ok = (
        1.6 <= c3["empirical_knee_w_over_c"] <= 2.2
        and c3["uncached_surge_factor"] >= 8.0
        and c3["collapsed_idle_reserved_decode_frac"] >= 0.50
    )
    rows.append({
        "id": "C3",
        "claim": "Hit-rate cliff & decode KV lockup",
        "achieved": f"knee W/C={c3['empirical_knee_w_over_c']:.2f}, uncached surge={c3['uncached_surge_factor']:.1f}x, idle reserved decode KV={c3['collapsed_idle_reserved_decode_frac']*100:.0f}%",
        "passed": c3_ok,
    })

    # C4: Resource trade-offs across cache tiers
    recov = exp2["c4_1p3d_recoverable_load_plus100pct"]
    c4_vals = [recov["GPU"], recov["2x"], recov["10x"], recov["40x"]]
    c4_ok = (c4_vals[0] < c4_vals[-1]) and all(c4_vals[i] <= c4_vals[i + 1] + 1e-6 for i in range(len(c4_vals) - 1))
    rows.append({
        "id": "C4",
        "claim": "1P3D cache-tier recoverable load monotonicity",
        "achieved": f"GPU={recov['GPU']:.1f} -> 2x={recov['2x']:.1f} -> 10x={recov['10x']:.1f} -> 40x={recov['40x']:.1f} sess/min",
        "passed": c4_ok,
    })

    # C5: Fluid ODE equilibria & 36-deployment classifier
    c5 = exp2["classifier_36"]
    c5_ok = (c5["cache_first_recall"] >= 0.999) and (c5["overall_accuracy"] >= 0.70) and exp2["ode_h200_1p3d_2x"]["is_bistable"]
    rows.append({
        "id": "C5",
        "claim": "Fluid ODE bistability & 36-deployment classifier",
        "achieved": f"bistable={exp2['ode_h200_1p3d_2x']['is_bistable']}, recall={c5['cache_first_recall']*100:.1f}% (FN={c5['fn']}), acc={c5['overall_accuracy']*100:.1f}% ({c5['tp']+c5['tn']}/36)",
        "passed": c5_ok,
    })

    # C6: Post-surge arrival reversal & cache hysteresis
    rev_low = exp3["reversal_sweep"][0]
    rev_mid = next(r for r in exp3["reversal_sweep"] if abs(r["post_rate_frac"] - 0.5) < 0.05)
    dh = exp3["hysteresis"]["delta_h_1_5_1_8"]
    c6_ok = (rev_low["recovery_frac"] >= 0.99) and (rev_mid["trapped_frac"] >= 0.99) and (dh >= 0.30)
    rows.append({
        "id": "C6",
        "claim": "Post-surge arrival reversal & cache hysteresis",
        "achieved": f"recov@0.1={rev_low['recovery_frac']:.0%}, trap@0.5={rev_mid['trapped_frac']:.0%}, hysteresis Δh[1.5,1.8]={dh:.2f}",
        "passed": c6_ok,
    })

    # C7: 6-scenario dominance, healthy retention, outputs x3 parity
    m6 = exp4["main6"]
    ratios_1p3d, ratios_1p1d, ratios_hi = [], [], []
    all_num1 = True
    for sc, pdict in m6.items():
        b_gp = pdict["BASIN"]["mean_goodput"]
        best_base = max(pdict[p]["mean_goodput"] for p in SEVEN_SYSTEMS if p != "BASIN")
        hi_gp = pdict["HiCache"]["mean_goodput"]
        if b_gp < best_base:
            all_num1 = False
        r_best = b_gp / max(1.0, best_base)
        r_hi = b_gp / max(1.0, hi_gp)
        ratios_hi.append(r_hi)
        if sc.startswith("1P3D"):
            ratios_1p3d.append(r_best)
        else:
            ratios_1p1d.append(r_best)
    h_ret = exp4["healthy_ctrl"]["1P3D_healthy"]["BASIN"]["mean_goodput"] / max(
        1.0, exp4["healthy_ctrl"]["1P3D_healthy"]["HiCache"]["mean_goodput"]
    )
    out3_ratio = exp4["outputs3x"]["1P3D_outputs3x"]["BASIN"]["mean_goodput"] / max(
        1.0, exp4["outputs3x"]["1P3D_outputs3x"]["HiCache"]["mean_goodput"]
    )
    c7_ok = (
        all_num1
        and min(ratios_1p3d) >= 1.15
        and min(ratios_1p1d) >= 1.10
        and min(ratios_hi) >= 2.2
        and h_ret >= 0.98
        and 0.95 <= out3_ratio <= 1.15
    )
    rows.append({
        "id": "C7",
        "claim": "6-scenario #1 dominance + healthy & outputs-3x controls",
        "achieved": f"1P3D {min(ratios_1p3d):.2f}-{max(ratios_1p3d):.2f}x best, 1P1D {min(ratios_1p1d):.2f}-{max(ratios_1p1d):.2f}x best, {min(ratios_hi):.2f}-{max(ratios_hi):.2f}x HiCache; healthy={h_ret*100:.1f}%, out3x={out3_ratio*100:.1f}%",
        "passed": c7_ok,
    })

    # C8: Surge sweep x3-x6 & Bailian bursty trace
    ss = exp4["surge_sweep"]
    ss_trapped = sum(ss[s]["BASIN"]["trapped_count"] for s in ("x3", "x4", "x5", "x6"))
    ss_min_comp = min(ss[s]["BASIN"]["mean_comp_frac"] for s in ("x3", "x4", "x5", "x6"))
    ss_max_shed = max(ss[s]["BASIN"]["mean_shed_frac"] for s in ("x3", "x4", "x5", "x6"))
    ss_win = all(
        ss[s]["BASIN"]["mean_goodput"] > max(ss[s][p]["mean_goodput"] for p in ss[s] if p != "BASIN")
        for s in ("x3", "x4", "x5", "x6")
    )
    b_top_rate = max(exp4["bailian"].keys(), key=lambda s: float(s))
    b_win = exp4["bailian"][b_top_rate]["BASIN"]["mean_goodput"] >= max(
        exp4["bailian"][b_top_rate][p]["mean_goodput"] for p in exp4["bailian"][b_top_rate] if p != "BASIN"
    )
    c8_ok = (ss_trapped == 0) and (ss_min_comp >= 0.93) and (ss_max_shed <= 0.05) and ss_win and b_win
    rows.append({
        "id": "C8",
        "claim": "x3-x6 surge sweep & Bailian NHPP dominance",
        "achieved": f"BASIN trapped={ss_trapped}, min_comp={ss_min_comp*100:.1f}%, max_shed={ss_max_shed*100:.2f}%, #1 all surges={ss_win}, #1 Bailian={b_win}",
        "passed": c8_ok,
    })

    # C9: 2P6D multi-prefill routing
    rp = exp4["routing_2p6d_profiles"]
    r2 = exp4["routing_2p6d"]
    lam_order = rp["affinity"]["lambda_c_per_min"] > rp["cache-aware"]["lambda_c_per_min"] > rp["least-loaded"]["lambda_c_per_min"]
    kap_order = rp["affinity"]["kappa_q25"] > rp["cache-aware"]["kappa_q25"] > rp["least-loaded"]["kappa_q25"]
    r2_ratios = [
        r2[r]["BASIN"]["mean_goodput"] / max(1.0, max(r2[r][p]["mean_goodput"] for p in r2[r] if p != "BASIN"))
        for r in ("affinity", "cache-aware", "least-loaded")
    ]
    r2_shed = max(r2[r]["BASIN"]["mean_shed_frac"] for r in ("affinity", "cache-aware", "least-loaded"))
    c9_ok = lam_order and kap_order and (min(r2_ratios) >= 1.30) and (r2_shed <= 0.04)
    rows.append({
        "id": "C9",
        "claim": "2P6D router ordering & x5 surge dominance",
        "achieved": f"λc={rp['affinity']['lambda_c_per_min']:.1f}>{rp['cache-aware']['lambda_c_per_min']:.1f}>{rp['least-loaded']['lambda_c_per_min']:.1f}, κ={rp['affinity']['kappa_q25']:.2f}>{rp['cache-aware']['kappa_q25']:.2f}>{rp['least-loaded']['kappa_q25']:.2f}, BASIN {min(r2_ratios):.2f}-{max(r2_ratios):.2f}x best",
        "passed": c9_ok,
    })

    # C10: Late activation recovery at t=45m
    l45 = exp4["late45"]["1P3D_late45"]
    l_b = l45["BASIN"]["mean_goodput"]
    l_c = l45["Continuum"]["mean_goodput"]
    l_h = l45["HiCache"]["mean_goodput"]
    c10_ok = (l45["BASIN"]["mean_comp_frac"] >= 0.95) and (l_b / max(1.0, l_c) >= 1.30) and (l_b / max(1.0, l_h) >= 2.0)
    rows.append({
        "id": "C10",
        "claim": "Late activation recovery (t=45 min)",
        "achieved": f"BASIN={l_b:.1f} (comp={l45['BASIN']['mean_comp_frac']*100:.1f}%) vs Continuum={l_c:.1f} ({l_b/max(1.0,l_c):.2f}x) vs HiCache={l_h:.1f} ({l_b/max(1.0,l_h):.2f}x)",
        "passed": c10_ok,
    })

    # C11: Post-surge multi-system ordering
    c11 = exp3["c11_x6_ordering"]
    c11_w = exp3["c11_plus300_waits"]
    c11_order = (
        c11["BASIN"]["mean_goodput"]
        > c11["BASIN, priority only"]["mean_goodput"]
        >= c11["Continuum"]["mean_goodput"] * 0.95
        and c11["Continuum"]["mean_goodput"] > c11["HiCache"]["mean_goodput"]
    )
    c11_wait_ok = c11_w["BASIN"]["mean_p90_wait_s"] < c11_w["ThunderAgent"]["mean_p90_wait_s"]
    c11_ok = c11_order and c11_wait_ok
    rows.append({
        "id": "C11",
        "claim": "Post-surge multi-system ordering & wait advantage",
        "achieved": f"BASIN={c11['BASIN']['mean_goodput']:.0f} > prio-only={c11['BASIN, priority only']['mean_goodput']:.0f} >= Continuum={c11['Continuum']['mean_goodput']:.0f} > HiCache={c11['HiCache']['mean_goodput']:.0f}; p90W BASIN={c11_w['BASIN']['mean_p90_wait_s']:.0f}s vs TA={c11_w['ThunderAgent']['mean_p90_wait_s']:.0f}s",
        "passed": c11_ok,
    })

    # C12: Mechanism ablations, r trade-off, Ridge LOTO & predictor sweep
    ab_h = exp5["mechanism_ablations"]["1P3D_host_x5"]
    ab_g = exp5["mechanism_ablations"]["1P3D_gpu_x5"]
    ab_l = exp5["mechanism_ablations"]["1P3D_late45"]
    ps = exp5["parameter_sensitivity"]["1P3D_host_x5"]
    psw = exp5["predictor_sweep"]["1P3D_host_x5"]
    tb_rho = exp5["loto_predictor"]["terminal_bench"]["spearman_rho"]
    c12_ok = (
        ab_g["w/o lending"]["rel_to_basin"] < 0.92
        and ab_l["w/o priority order"]["rel_to_basin"] < 0.50
        and ab_h["lending only"]["rel_to_basin"] < 0.65
        and ps["r=10"]["mean_goodput"] >= ps["r=100"]["mean_goodput"]
        and psw["prior (BASIN-Arrival)"]["mean_goodput"]
        < psw["pred (Ridge LOTO)"]["mean_goodput"]
        <= psw["true (oracle)"]["mean_goodput"] * 1.02
        and (0.55 <= tb_rho <= 0.72)
    )
    rows.append({
        "id": "C12",
        "claim": "Ablations, r trade-off & Ridge LOTO predictor",
        "achieved": f"GPU w/o lend={ab_g['w/o lending']['rel_to_basin']:.2f}x, late w/o prio={ab_l['w/o priority order']['rel_to_basin']:.2f}x, lend-only={ab_h['lending only']['rel_to_basin']:.2f}x; prior={psw['prior (BASIN-Arrival)']['mean_goodput']:.0f}<Ridge={psw['pred (Ridge LOTO)']['mean_goodput']:.0f}<true={psw['true (oracle)']['mean_goodput']:.0f}; ρ_s={tb_rho:.3f}",
        "passed": c12_ok,
    })
    return rows


def _write_csv(path: Path, fieldnames: List[str], rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full clean-room reproduction of arXiv:2611.02543 (BASIN).")
    parser.add_argument("--quick", action="store_true", help="Run reduced-seed fast verification mode (~20-50s).")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker processes (default: 8).")
    parser.add_argument("--skip-plots", action="store_true", help="Skip generating Matplotlib figures.")
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results", help="Output directory for JSON/CSV summaries.")
    parser.add_argument("--figures-dir", type=Path, default=REPO_ROOT / "figures", help="Output directory for generated PNG figures.")
    args = parser.parse_args()

    results_dir = args.results_dir
    figures_dir = args.figures_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    mode_lbl = "QUICK" if args.quick else "FULL"
    print(f"=== BASIN Clean-Room Reproduction (arXiv:2611.02543) [{mode_lbl} mode, workers={args.workers}] ===")

    t0 = time.perf_counter()
    print("[1/5] Running Exp 1: Surge metastability, burst removal & hit-rate cliff...")
    exp1 = run_exp1_metastability(quick=args.quick, max_workers=args.workers)
    print(f"      Done in {time.perf_counter() - t0:.1f}s")

    t0 = time.perf_counter()
    print("[2/5] Running Exp 2: Fluid ODE model & 36-deployment vulnerability classifier...")
    exp2 = run_exp2_fluid_and_classifier(quick=args.quick, max_workers=args.workers)
    print(f"      Done in {time.perf_counter() - t0:.1f}s")

    t0 = time.perf_counter()
    print("[3/5] Running Exp 3: Post-surge arrival reversal, cache hysteresis & ordering...")
    exp3 = run_exp3_reversal_and_hysteresis(quick=args.quick, max_workers=args.workers)
    print(f"      Done in {time.perf_counter() - t0:.1f}s")

    t0 = time.perf_counter()
    print("[4/5] Running Exp 4: 7-system comparison, surge sweep, Bailian, 2P6D & late recovery...")
    exp4 = run_exp4_seven_system_evaluation(quick=args.quick, max_workers=args.workers)
    print(f"      Done in {time.perf_counter() - t0:.1f}s")

    t0 = time.perf_counter()
    print("[5/5] Running Exp 5: Mechanism ablations, parameter sensitivity & LOTO predictor...")
    exp5 = run_exp5_ablations_and_predictor(quick=args.quick, max_workers=args.workers)
    print(f"      Done in {time.perf_counter() - t0:.1f}s")

    scorecard = evaluate_scorecard(exp1, exp2, exp3, exp4, exp5)

    # Save structured JSON & CSV summaries
    summary_payload = {
        "mode": mode_lbl.lower(),
        "total_runtime_s": round(time.perf_counter() - t_all, 2),
        "scorecard": scorecard,
        "exp1": exp1,
        "exp2": exp2,
        "exp3": exp3,
        "exp4": exp4,
        "exp5": exp5,
    }
    with (results_dir / "reproduction_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    # Export clean CSV tables
    _write_csv(
        results_dir / "scorecard_c1_c12.csv",
        ["id", "claim", "achieved", "passed"],
        scorecard,
    )
    _write_csv(
        results_dir / "exp2_36_deployments.csv",
        [
            "deployment", "topology", "cache_tier", "tool_scale", "rho_model",
            "predicted_cache_first", "empirical_cache_first", "eq2_cache_first",
            "d_star_per_min", "d_decode_per_min", "d_low_per_min", "final_hit_rate",
        ],
        exp2["classifier_36"]["rows"],
    )
    main6_rows = []
    for sc, pdict in exp4["main6"].items():
        for pol, vals in pdict.items():
            main6_rows.append({"scenario": sc, "policy": pol, **vals})
    _write_csv(
        results_dir / "exp4_main6_goodput.csv",
        [
            "scenario", "policy", "mean_goodput", "std_goodput", "mean_comp_frac",
            "mean_shed_frac", "mean_itl_viol_frac", "mean_med_ttft_s", "mean_p90_wait_s",
            "mean_final_hit", "trapped_count",
        ],
        main6_rows,
    )
    abl_rows = []
    for sc, pdict in exp5["mechanism_ablations"].items():
        for pol, vals in pdict.items():
            abl_rows.append({"scenario": sc, "variant": pol, **vals})
    _write_csv(
        results_dir / "exp5_ablations.csv",
        ["scenario", "variant", "mean_goodput", "rel_to_basin", "mean_p99_wait_s", "mean_comp_frac", "trapped_count"],
        abl_rows,
    )

    if not args.skip_plots:
        print("Generating 6 publication-quality figures under figures/...")
        _setup_style()
        plot_fig1_metastability(exp1, figures_dir)
        plot_fig2_fluid_and_classifier(exp2, figures_dir)
        plot_fig3_reversal_and_hysteresis(exp3, figures_dir)
        plot_fig4_seven_system_and_late_recovery(exp4, figures_dir)
        plot_fig5_surge_bailian_2p6d(exp4, figures_dir)
        plot_fig6_ablations_and_predictor(exp5, figures_dir)

    n_pass = sum(1 for r in scorecard if r["passed"])
    print(f"\n=== Verification Scorecard ({n_pass}/{len(scorecard)} PASS) | Total: {time.perf_counter() - t_all:.1f}s ===")
    for r in scorecard:
        badge = "PASS" if r["passed"] else "FAIL"
        print(f"  [{badge}] {r['id']:3s} | {r['claim']:46s} | {r['achieved']}")


if __name__ == "__main__":
    main()
