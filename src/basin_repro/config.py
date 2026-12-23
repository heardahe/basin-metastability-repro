"""Configuration dataclasses for hardware, deployments, workloads, and BASIN control.

Every parameter follows the provenance conventions in ``docs/PAPER_SPEC.md``:
values reported directly in arXiv:2611.02543v1 are preserved verbatim, and
calibrated defaults are documented inline for full reproducibility.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional, Sequence, Tuple

RouterPolicy = Literal["single", "cache-aware", "affinity", "least-loaded"]
EvictionPolicy = Literal["lru", "ttl_pin", "oracle_min", "tool_gap_pin", "largest_first"]
RunLabel = Literal["healthy", "recovering", "overloaded", "trapped"]


@dataclass(frozen=True)
class HardwareProfile:
    """Single-instance GPU/host hardware specification for PD-disaggregated serving."""

    name: str
    page_size: int = 64
    # Per-prefill GPU prefix cache capacity (tokens)
    c_gpu_per_p: float = 1.09e6
    # Per-decode KV cache capacity (tokens)
    d_kv_per_d: float = 1.66e6
    # Saturated prefill compute throughput per prefill instance (tokens/s)
    mu_p: float = 31_000.0
    # Recurrent-state slot limits (hybrid linear-attention MoE: 30/40 recurrent layers)
    rec_slots_p: int = 512
    rec_slots_d: int = 256
    # Fixed PD KV transfer latency (s)
    t_xfer_s: float = 0.010
    # Inter-token latency SLO (ms)
    itl_slo_ms: float = 50.0
    # Per-call gateway/engine fixed overhead (s)
    t_ovh_s: float = 0.035
    # Mild quadratic attention scaling factor over context position
    beta_q: float = 0.18
    p_ref: float = 40_000.0
    # Host-to-GPU PCIe transfer bandwidth (tokens/s) for HiCache host hits
    b_pcie_tok_s: float = 450_000.0
    # Decode-to-prefill NVLink NIXL transfer bandwidth (tokens/s) for lent units
    b_nvlink_tok_s: float = 600_000.0
    # Linear decode step latency ITL(b, R) = a0 + ab*b + aR*R (ms/step)
    itl_a0_ms: float = 12.0
    itl_ab_ms: float = 0.25
    itl_aR_ms_per_tok: float = 2.0e-5
    # Crossflow mixed-step prefill efficiency on decode GPU
    crossflow_prefill_eff: float = 0.65

    def prefill_compute_time_s(self, uncached_tokens: float, prefix_pos: float) -> float:
        """Compute prefill execution time (s) for uncached suffix at starting position."""
        if uncached_tokens <= 0.0:
            return self.t_ovh_s
        pos_factor = 1.0 + self.beta_q * (prefix_pos + 0.5 * uncached_tokens) / self.p_ref
        return self.t_ovh_s + (uncached_tokens / self.mu_p) * pos_factor

    def host_fetch_time_s(self, host_only_tokens: float) -> float:
        """PCIe fetch latency (s) for prefix tokens served from inclusive host tier."""
        if host_only_tokens <= 0.0:
            return 0.0
        return host_only_tokens / self.b_pcie_tok_s

    def lent_fetch_time_s(self, lent_only_tokens: float) -> float:
        """Layer-pipelined NVLink fetch latency (s) for decode-lent prefix units."""
        if lent_only_tokens <= 0.0:
            return 0.0
        # Layer-pipelined overlap hides ~50% of transfer once first layers arrive
        return 0.010 + 0.5 * (lent_only_tokens / self.b_nvlink_tok_s)

    def decode_itl_ms(self, batch_size: int, running_context_tokens: float) -> float:
        """Decode inter-token latency (ms/step) on one decode instance."""
        return (
            self.itl_a0_ms
            + self.itl_ab_ms * float(batch_size)
            + self.itl_aR_ms_per_tok * float(running_context_tokens)
        )


H100_NVL = HardwareProfile(
    name="H100_NVL",
    page_size=64,
    c_gpu_per_p=1.09e6,
    d_kv_per_d=1.66e6,
    mu_p=31_000.0,
    rec_slots_p=512,
    rec_slots_d=256,
    t_xfer_s=0.010,
    itl_slo_ms=50.0,
    t_ovh_s=0.035,
    beta_q=0.18,
    p_ref=40_000.0,
    b_pcie_tok_s=450_000.0,
    b_nvlink_tok_s=600_000.0,
    itl_a0_ms=13.8,
    itl_ab_ms=0.14,
    itl_aR_ms_per_tok=1.58e-5,
)

H200 = HardwareProfile(
    name="H200",
    page_size=64,
    c_gpu_per_p=2.18e6,
    d_kv_per_d=3.32e6,
    mu_p=52_000.0,
    rec_slots_p=1024,
    rec_slots_d=512,
    t_xfer_s=0.010,
    itl_slo_ms=50.0,
    t_ovh_s=0.025,
    beta_q=0.18,
    p_ref=40_000.0,
    b_pcie_tok_s=650_000.0,
    b_nvlink_tok_s=1_200_000.0,
    itl_a0_ms=9.0,
    itl_ab_ms=0.16,
    itl_aR_ms_per_tok=1.15e-5,
)


@dataclass(frozen=True)
class DeploymentConfig:
    """Cluster topology, cache tiering, workload scaling, and routing configuration."""

    hardware: HardwareProfile
    n_prefill: int = 1
    n_decode: int = 1
    # Inclusive HiCache host tier multiple of GPU prefix capacity (0.0 => GPU-only)
    host_cache_mult: float = 2.0
    tool_scale: float = 1.0
    output_scale: float = 1.0
    router_policy: RouterPolicy = "single"
    name: str = ""

    @property
    def c_gpu_total(self) -> float:
        return self.n_prefill * self.hardware.c_gpu_per_p

    @property
    def c_host_per_p(self) -> float:
        return self.host_cache_mult * self.hardware.c_gpu_per_p

    @property
    def c_host_total(self) -> float:
        return self.n_prefill * self.c_host_per_p

    @property
    def c_prefill_per_p(self) -> float:
        return max(self.hardware.c_gpu_per_p, self.c_host_per_p)

    @property
    def c_prefill_total(self) -> float:
        return max(self.c_gpu_total, self.c_host_total)

    @property
    def d_kv_total(self) -> float:
        return self.n_decode * self.hardware.d_kv_per_d

    @property
    def mu_p_total(self) -> float:
        return self.n_prefill * self.hardware.mu_p

    @property
    def cache_tier_label(self) -> str:
        if self.host_cache_mult <= 0.0:
            return "GPU"
        if float(self.host_cache_mult).is_integer():
            return f"{int(self.host_cache_mult)}x"
        return f"{self.host_cache_mult:g}x"

    @property
    def display_name(self) -> str:
        if self.name:
            return self.name
        return (
            f"{self.hardware.name}_{self.n_prefill}P{self.n_decode}D_"
            f"{self.cache_tier_label}_tool{self.tool_scale:g}x_out{self.output_scale:g}x"
        )


def make_h100_1p1d(
    host_cache_mult: float = 2.0,
    tool_scale: float = 1.0,
    output_scale: float = 1.0,
    name: str = "",
) -> DeploymentConfig:
    return DeploymentConfig(
        hardware=H100_NVL,
        n_prefill=1,
        n_decode=1,
        host_cache_mult=host_cache_mult,
        tool_scale=tool_scale,
        output_scale=output_scale,
        router_policy="single",
        name=name,
    )


def make_h200_1p3d(
    host_cache_mult: float = 2.0,
    tool_scale: float = 1.0,
    output_scale: float = 1.0,
    name: str = "",
) -> DeploymentConfig:
    return DeploymentConfig(
        hardware=H200,
        n_prefill=1,
        n_decode=3,
        host_cache_mult=host_cache_mult,
        tool_scale=tool_scale,
        output_scale=output_scale,
        router_policy="single",
        name=name,
    )


def make_h200_2p6d(
    router_policy: RouterPolicy = "cache-aware",
    host_cache_mult: float = 2.0,
    tool_scale: float = 1.0,
    output_scale: float = 1.0,
    name: str = "",
) -> DeploymentConfig:
    return DeploymentConfig(
        hardware=H200,
        n_prefill=2,
        n_decode=6,
        host_cache_mult=host_cache_mult,
        tool_scale=tool_scale,
        output_scale=output_scale,
        router_policy=router_policy,
        name=name,
    )


@dataclass(frozen=True)
class WorkloadProfile:
    """Statistical profile for synthetic multi-turn agent trajectories."""

    name: str
    n_trajectories: int
    system_prompt_tokens: int
    n_system_groups: int
    # Turn count distribution (lognormal clipped to [k_min, k_max])
    k_median: float
    k_sigma: float
    k_min: int
    k_max: int
    # Initial task prompt beyond shared system prompt
    task_prompt_median: float
    task_prompt_sigma: float
    task_prompt_min: int
    task_prompt_max: int
    # Output tokens per turn
    output_median: float
    output_sigma: float
    output_min: int
    output_max: int
    # Tool observation tokens per turn
    tool_obs_median: float
    tool_obs_sigma: float
    session_growth_sigma: float
    tool_obs_min: int
    tool_obs_max: int
    # Two-component lognormal tool-gap mixture (s)
    gap_fast_prob: float
    gap_fast_median_s: float
    gap_fast_sigma: float
    gap_slow_median_s: float
    gap_slow_sigma: float
    gap_max_s: float
    # Synthetic task-text signal strength calibrated to §6.5 Ridge LOTO accuracy
    text_signal_strength: float = 0.72
    text_vocab_size: int = 180


TERMINAL_BENCH = WorkloadProfile(
    name="Terminal-Bench",
    n_trajectories=216,
    system_prompt_tokens=5_120,
    n_system_groups=4,
    k_median=27.2,
    k_sigma=0.61,
    k_min=5,
    k_max=110,
    task_prompt_median=6_200.0,
    task_prompt_sigma=0.62,
    task_prompt_min=512,
    task_prompt_max=32_000,
    output_median=160.0,
    output_sigma=1.18,
    output_min=16,
    output_max=4_096,
    tool_obs_median=415.0,
    tool_obs_sigma=0.78,
    session_growth_sigma=0.56,
    tool_obs_min=32,
    tool_obs_max=16_384,
    gap_fast_prob=0.81,
    gap_fast_median_s=0.33,
    gap_fast_sigma=0.92,
    gap_slow_median_s=29.0,
    gap_slow_sigma=1.18,
    gap_max_s=380.0,
    text_signal_strength=0.68,
    text_vocab_size=180,
)

SWE_BENCH_PRO = WorkloadProfile(
    name="SWE-bench-Pro",
    n_trajectories=70,
    system_prompt_tokens=8_192,
    n_system_groups=4,
    k_median=40.0,
    k_sigma=0.45,
    k_min=10,
    k_max=110,
    task_prompt_median=32_000.0,
    task_prompt_sigma=0.45,
    task_prompt_min=8_000,
    task_prompt_max=96_000,
    output_median=200.0,
    output_sigma=1.10,
    output_min=24,
    output_max=4_096,
    tool_obs_median=1_050.0,
    tool_obs_sigma=0.65,
    session_growth_sigma=0.38,
    tool_obs_min=64,
    tool_obs_max=16_000,
    gap_fast_prob=0.88,
    gap_fast_median_s=0.042,
    gap_fast_sigma=0.85,
    gap_slow_median_s=3.5,
    gap_slow_sigma=1.15,
    gap_max_s=120.0,
    text_signal_strength=0.80,
    text_vocab_size=150,
)


@dataclass(frozen=True)
class BasinConfig:
    """Exact BASIN controller parameters (§6.6, Algorithm 1) and ablation switches (§7.9)."""

    # Control loop cadence
    delta_s: float = 30.0
    delta_fast_s: float = 5.0
    # Reference hit-rate curve knee and offline-profiled cluster parameters
    x_k: float = 1.9
    kappa: float = 1.0
    lambda_c_per_min: float = 18.5
    # Safety margin & hysteresis trigger fractions
    m: float = 0.9
    alpha_L: float = 0.8
    alpha_O: float = 0.9
    alpha_R: float = 0.8
    # Decode-memory lending cap and reclamation thresholds
    phi: float = 0.5
    theta_adopt: float = 0.20
    theta_reclaim: float = 0.10
    # Persistent excess-demand shedding horizon (s)
    T_s: float = 900.0
    # Size-to-time priority conversion rate (tokens/s): p_i = a_i + W_hat_i / r
    r: float = 30.0
    # Bounded PFF budget adaptation
    b_min_mult: float = 0.5
    b_max_mult: float = 3.0
    delta_up: float = 0.08
    delta_down: float = 0.12
    eps_hi: float = 0.05
    eps_lo: float = 0.10
    # Cool-down, backlog persistence, EMA smoothing, gradual reopening
    t_cool_s: float = 60.0
    t_persist_s: float = 10.0
    tau_c_s: float = 1200.0
    rho_reopen: float = 0.15
    q_p_backlog_s: float = 2.0
    # Mechanism ablation switches
    enable_lending: bool = True
    enable_priority_order: bool = True
    enable_admission: bool = True
    enable_shedding: bool = True
    use_predicted_peak: bool = True
    post_prefill_reservation: bool = True
    cliff_only_bound: bool = False
    drop_lent_on_prefill_backlog: bool = False
    always_on: bool = False
    eviction_policy: EvictionPolicy = "lru"


@dataclass(frozen=True)
class RateSegment:
    """Constant Poisson arrival rate segment [start_s, end_s) in sessions/min."""

    start_s: float
    end_s: float
    rate_per_min: float


@dataclass(frozen=True)
class ArrivalSchedule:
    """Exogenous session arrival schedule with optional bursts and late policy switch."""

    segments: Tuple[RateSegment, ...]
    # Optional short-session burst injection (§3.3)
    burst_start_s: Optional[float] = None
    burst_end_s: Optional[float] = None
    burst_rate_per_min: float = 0.0
    terminate_burst_at_s: Optional[float] = None
    # Optional 1-minute NHPP rate bins (sessions/min) overriding segments when provided
    nhpp_bin_rates_per_min: Optional[Tuple[float, ...]] = None
    nhpp_bin_width_s: float = 60.0
    # Optional late policy activation (§7.7): run initial_policy until switch_time_s
    switch_time_s: Optional[float] = None
    initial_policy_name: Optional[str] = None
    # Optional surge trigger window end for 20-min classifier sanity check
    trigger_end_s: float = 1500.0

    @staticmethod
    def constant(rate_per_min: float, duration_s: float) -> "ArrivalSchedule":
        return ArrivalSchedule(
            segments=(RateSegment(0.0, duration_s, rate_per_min),),
            trigger_end_s=900.0,
        )

    @staticmethod
    def surge(
        base_rate_per_min: float,
        surge_factor: float,
        surge_start_s: float = 900.0,
        surge_end_s: float = 1500.0,
        duration_s: float = 7200.0,
        post_rate_per_min: Optional[float] = None,
    ) -> "ArrivalSchedule":
        post = base_rate_per_min if post_rate_per_min is None else post_rate_per_min
        return ArrivalSchedule(
            segments=(
                RateSegment(0.0, surge_start_s, base_rate_per_min),
                RateSegment(surge_start_s, surge_end_s, base_rate_per_min * surge_factor),
                RateSegment(surge_end_s, duration_s, post),
            ),
            trigger_end_s=surge_end_s,
        )


@dataclass(frozen=True)
class SimConfig:
    """Simulation horizon, evaluation window, warm start, and deterministic seed."""

    duration_s: float = 7200.0
    eval_start_s: float = 0.0
    eval_end_s: float = 5400.0
    seed: int = 42
    # If None, auto-computed via Little's law from initial rate * healthy lifetime
    warm_start_sessions: Optional[int] = None
    trace_interval_s: float = 30.0
    late_window_s: float = 1800.0
    itl_slo_ms: float = 50.0
    slowdown_slo: float = 4.0
    itl_ok_frac_slo: float = 0.95
    # Optional Crossflow per-chunk overhead (s) for §7.5 ablation
    crossflow_chunk_overhead_s: float = 0.0
    # Optional external pre-computed predictions keyed by traj_id
    predicted_peaks: Optional[dict[int, float]] = field(default=None, hash=False)
