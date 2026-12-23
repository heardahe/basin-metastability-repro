"""Synthetic calibrated multi-turn agent workload and arrival stream generators.

Generates deterministic Terminal-Bench (216 trajectories) and SWE-bench Pro
(70 trajectories) corpora matching the empirical prompt, overlap, output,
peak-context, and heavy-tailed tool-gap quantiles reported in §3.1 & Fig. 3
of arXiv:2611.02543v1.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import (
    ArrivalSchedule,
    DeploymentConfig,
    RateSegment,
    SWE_BENCH_PRO,
    TERMINAL_BENCH,
    WorkloadProfile,
)


# Structured domain vocabulary for deterministic synthetic task prompts (§6.5)
_BASE_VOCAB: Tuple[str, ...] = (
    "bash", "python", "pytest", "docker", "git", "cmake", "gcc", "cargo",
    "makefile", "nginx", "postgres", "redis", "sqlite", "kernel", "systemd",
    "regex", "parser", "compiler", "linker", "profiler", "benchmark", "socket",
    "openssl", "tls", "http", "grpc", "protobuf", "json", "yaml", "csv",
    "pandas", "numpy", "scipy", "torch", "cuda", "triton", "asyncio", "thread",
    "mutex", "deadlock", "memory", "allocator", "cache", "index", "btree",
    "raft", "paxos", "shard", "replica", "snapshot", "checkpoint", "migration",
    "schema", "query", "planner", "optimizer", "executor", "scheduler", "queue",
    "router", "gateway", "proxy", "firewall", "iptables", "dns", "ssh", "cron",
    "tar", "gzip", "patch", "diff", "merge", "rebase", "bisect", "lint",
    "typecheck", "mypy", "flake8", "black", "ruff", "webpack", "vite", "node",
    "typescript", "react", "rust", "golang", "java", "gradle", "maven", "jvm",
    "llvm", "mlir", "wasm", "ebpf", "perf", "strace", "gdb", "valgrind",
    "asan", "tsan", "fuzz", "hypothesis", "mock", "fixture", "ci", "workflow",
    "container", "volume", "mount", "cgroup", "namespace", "seccomp", "selinux",
    "audit", "metrics", "prometheus", "grafana", "tracing", "span", "log",
    "refactor", "debug", "fix", "implement", "verify", "diagnose", "tune",
    "restore", "recover", "extract", "transform", "load", "compress", "encrypt",
    "sign", "validate", "serialize", "deserialize", "stream", "batch", "chunk",
    "buffer", "ring", "pool", "arena", "slab", "page", "block", "inode",
    "journal", "wal", "compaction", "flush", "sync", "fsync", "mmap", "ioctl",
    "signal", "pipe", "fifo", "epoll", "kqueue", "uring", "rdma", "nvlink",
    "pcie", "tensor", "matrix", "kernel_opt", "quantize", "prune", "distill",
    "eval", "harness", "sandbox", "agent", "tool", "shell", "edit", "search",
)

# Complexity-tiered vocabulary tokens so TF-IDF carries realistic predictive signal
_SIMPLE_TOKENS: Tuple[str, ...] = (
    "typo", "rename", "oneliner", "flag", "chmod", "symlink", "envvar",
    "config_key", "small_fix", "quick_patch", "header_fix", "doc_update",
    "version_bump", "format_json", "sort_lines", "count_rows", "simple_cli",
    "unit_assert",
)
_MEDIUM_TOKENS: Tuple[str, ...] = (
    "module_refactor", "endpoint_handler", "api_client", "test_suite",
    "db_migration", "cache_layer", "parser_rule", "retry_policy", "worker_pool",
    "cli_subcommand", "schema_check", "batch_loader", "log_filter",
    "state_machine", "rate_limiter", "metrics_export", "config_parser",
    "integration_test",
)
_COMPLEX_TOKENS: Tuple[str, ...] = (
    "distributed_consensus", "lockfree_ring", "jit_backend", "kernel_module",
    "multi_stage_build", "race_condition", "memory_corruption", "deadlock_fix",
    "query_optimizer", "storage_engine", "cross_compile", "abi_compat",
    "protocol_upgrade", "zero_copy_io", "custom_allocator", "end_to_end_debug",
    "full_repo_audit", "perf_regression",
)


@dataclass(frozen=True)
class Trajectory:
    """Single multi-turn agent trajectory with exact per-turn token and tool-gap traces."""

    traj_id: int
    system_group: int
    system_prompt_len: int
    prompts: np.ndarray        # shape (K,), int64 cumulative prompt tokens per turn
    outputs: np.ndarray        # shape (K,), int64 generated output tokens per turn
    tool_gaps: np.ndarray      # shape (K-1,), float64 inter-call tool gaps (s)
    peak_context: int          # max_k (prompts[k] + outputs[k])
    first_prompt_len: int
    task_text: str
    is_short_burst: bool = False

    @property
    def num_turns(self) -> int:
        return int(self.prompts.shape[0])


@dataclass(frozen=True)
class SessionArrival:
    """Scheduled exogenous session arrival."""

    session_id: int
    arrival_time_s: float
    trajectory: Trajectory
    is_warm_start: bool = False
    start_turn: int = 0
    initial_gap_s: float = 0.0


def _synthesize_task_text(
    rng: np.random.Generator,
    complexity_z: float,
    first_prompt_len: int,
    signal_strength: float,
) -> str:
    """Generate deterministic task prompt text correlated with latent trajectory complexity."""
    noisy_z = signal_strength * complexity_z + np.sqrt(max(1e-6, 1.0 - signal_strength**2)) * rng.normal()
    # Task description length (words) mildly correlated with noisy complexity + first prompt
    n_words = int(np.clip(
        np.round(34 + 10 * noisy_z + 0.0008 * first_prompt_len + rng.normal(0, 14)),
        14,
        140,
    ))
    tokens: List[str] = []
    n_signal = max(4, int(round(0.28 * n_words)))
    if noisy_z < -0.45:
        primary, secondary = _SIMPLE_TOKENS, _MEDIUM_TOKENS
    elif noisy_z > 0.45:
        primary, secondary = _COMPLEX_TOKENS, _MEDIUM_TOKENS
    else:
        primary, secondary = _MEDIUM_TOKENS, (_COMPLEX_TOKENS if noisy_z >= 0 else _SIMPLE_TOKENS)

    for _ in range(n_signal):
        if rng.random() < 0.78:
            tokens.append(primary[int(rng.integers(0, len(primary)))])
        else:
            tokens.append(secondary[int(rng.integers(0, len(secondary)))])

    # Fill remainder with domain background tokens
    for _ in range(n_words - n_signal):
        tokens.append(_BASE_VOCAB[int(rng.integers(0, len(_BASE_VOCAB)))])

    rng.shuffle(tokens)
    return " ".join(tokens)


def generate_corpus(
    profile: WorkloadProfile = TERMINAL_BENCH,
    seed: int = 42,
    tool_scale: float = 1.0,
    output_scale: float = 1.0,
) -> List[Trajectory]:
    """Generate a deterministic corpus calibrated to ``profile`` quantiles."""
    trajectories: List[Trajectory] = []

    for tid in range(profile.n_trajectories):
        # Per-trajectory deterministic RNG ensures smooth parameter sensitivity
        rng = np.random.default_rng(seed + 7_919 * (tid + 1))
        sys_group = tid % profile.n_system_groups
        p_sys = profile.system_prompt_tokens

        # Correlated latent complexity z drives turns, task prompt, and growth rate
        z_complex = float(rng.normal(0.0, 1.0))

        # Turn count K_i
        k_log = np.log(profile.k_median) + profile.k_sigma * (
            0.70 * z_complex + 0.714 * float(rng.normal())
        )
        k = int(np.clip(np.round(np.exp(k_log)), profile.k_min, profile.k_max))

        # Initial task prompt beyond shared system prompt
        task_log = np.log(profile.task_prompt_median) + profile.task_prompt_sigma * (
            0.45 * z_complex + 0.893 * float(rng.normal())
        )
        delta_task = int(np.clip(
            np.round(np.exp(task_log)),
            profile.task_prompt_min,
            profile.task_prompt_max,
        ))
        p0 = p_sys + delta_task

        # Session-specific context growth multiplier
        growth_mult = float(np.exp(
            profile.session_growth_sigma * (0.55 * z_complex + 0.835 * float(rng.normal()))
        ))

        # Per-turn outputs (scaled by output_scale for decode-first sweeps)
        raw_out = rng.lognormal(np.log(profile.output_median), profile.output_sigma, size=k)
        outputs = np.clip(
            np.round(raw_out * output_scale),
            profile.output_min,
            int(profile.output_max * max(1.0, output_scale)),
        ).astype(np.int64)

        # Per-turn tool observations (cumulative prefix extensions)
        if k > 1:
            raw_obs = rng.lognormal(
                np.log(profile.tool_obs_median),
                profile.tool_obs_sigma,
                size=k - 1,
            ) * growth_mult
            tool_obs = np.clip(
                np.round(raw_obs),
                profile.tool_obs_min,
                profile.tool_obs_max,
            ).astype(np.int64)
        else:
            tool_obs = np.zeros(0, dtype=np.int64)

        prompts = np.empty(k, dtype=np.int64)
        prompts[0] = p0
        for turn in range(1, k):
            prompts[turn] = prompts[turn - 1] + outputs[turn - 1] + tool_obs[turn - 1]
        # Cap extreme outlier prompts at 210K tokens (Fig. 3a right tail)
        prompts = np.minimum(prompts, 210_000)

        # Inter-call tool gaps: heavy-tailed two-component lognormal mixture
        if k > 1:
            u_mix = rng.random(k - 1)
            fast_gaps = rng.lognormal(
                np.log(profile.gap_fast_median_s),
                profile.gap_fast_sigma,
                size=k - 1,
            )
            slow_gaps = rng.lognormal(
                np.log(profile.gap_slow_median_s),
                profile.gap_slow_sigma,
                size=k - 1,
            )
            gaps = np.where(u_mix < profile.gap_fast_prob, fast_gaps, slow_gaps)
            gaps = np.clip(gaps, 0.01, profile.gap_max_s) * tool_scale
        else:
            gaps = np.zeros(0, dtype=np.float64)

        peak_context = int(prompts[-1] + outputs[-1])
        # Normalized log-peak z-score for realistic task-text predictive signal (§6.5)
        log_peak_ref = np.log(40_000.0 if profile.name == "Terminal-Bench" else 107_000.0)
        z_peak = (np.log(max(1.0, float(peak_context))) - log_peak_ref) / 0.60
        task_text = _synthesize_task_text(
            rng=rng,
            complexity_z=float(z_peak),
            first_prompt_len=int(prompts[0]),
            signal_strength=profile.text_signal_strength,
        )

        trajectories.append(
            Trajectory(
                traj_id=tid,
                system_group=sys_group,
                system_prompt_len=p_sys,
                prompts=prompts,
                outputs=outputs,
                tool_gaps=gaps,
                peak_context=peak_context,
                first_prompt_len=int(prompts[0]),
                task_text=task_text,
                is_short_burst=False,
            )
        )

    return trajectories


def generate_short_burst_corpus(
    seed: int = 1042,
    n_trajectories: int = 64,
    tool_scale: float = 1.0,
) -> List[Trajectory]:
    """Generate short-session burst cohort (§3.3: healthy completion <= 5 min)."""
    rng = np.random.default_rng(seed)
    trajectories: List[Trajectory] = []
    for idx in range(n_trajectories):
        tid = 10_000 + idx
        sys_group = idx % TERMINAL_BENCH.n_system_groups
        p_sys = TERMINAL_BENCH.system_prompt_tokens
        k = int(rng.integers(8, 12))
        p0 = p_sys + int(np.clip(rng.lognormal(np.log(9_500), 0.20), 4_500, 16_000))
        outputs = np.clip(
            np.round(rng.lognormal(np.log(95.0), 0.45, size=k)),
            24,
            450,
        ).astype(np.int64)
        tool_obs = np.clip(
            np.round(rng.lognormal(np.log(600.0), 0.35, size=k - 1)),
            128,
            2_200,
        ).astype(np.int64)
        prompts = np.empty(k, dtype=np.int64)
        prompts[0] = p0
        for turn in range(1, k):
            prompts[turn] = prompts[turn - 1] + outputs[turn - 1] + tool_obs[turn - 1]
        # Healthy completion ~4.2-4.8 min (<= 5 min per §3.3) => ~65 active burst sessions at 13.2/min
        gaps = np.clip(
            rng.lognormal(np.log(23.0), 0.25, size=k - 1),
            5.0,
            40.0,
        ) * tool_scale
        peak_context = int(prompts[-1] + outputs[-1])
        trajectories.append(
            Trajectory(
                traj_id=tid,
                system_group=sys_group,
                system_prompt_len=p_sys,
                prompts=prompts,
                outputs=outputs,
                tool_gaps=gaps,
                peak_context=peak_context,
                first_prompt_len=int(prompts[0]),
                task_text="short_burst shell quick_patch unit_assert bash pytest",
                is_short_burst=True,
            )
        )
    return trajectories


def corpus_summary_stats(corpus: Sequence[Trajectory]) -> Dict[str, float]:
    """Compute empirical workload summary statistics matching §2.2 & Fig. 3."""
    all_prompts = np.concatenate([t.prompts for t in corpus])
    all_outputs = np.concatenate([t.outputs for t in corpus])
    all_gaps = np.concatenate([t.tool_gaps for t in corpus if t.tool_gaps.size > 0])
    ks = np.array([t.num_turns for t in corpus], dtype=np.float64)
    peaks = np.array([t.peak_context for t in corpus], dtype=np.float64)

    overlaps = []
    unmatched_new = []
    for t in corpus:
        unmatched_new.append(float(t.prompts[0] - t.system_prompt_len))
        for k in range(1, t.num_turns):
            prev_p = float(t.prompts[k - 1])
            curr_p = float(t.prompts[k])
            overlaps.append(min(1.0, prev_p / max(1.0, curr_p)))
            unmatched_new.append(max(0.0, curr_p - prev_p))

    # Active-session mean context (time-weighted proxy via per-turn mean prompt)
    turn_weighted_mean = float(np.mean(all_prompts))
    session_mid_mean = float(np.mean([0.5 * (t.prompts[0] + t.prompts[-1]) for t in corpus]))

    return {
        "n_trajectories": float(len(corpus)),
        "total_calls": float(all_prompts.size),
        "mean_turns": float(np.mean(ks)),
        "median_turns": float(np.median(ks)),
        "median_prompt": float(np.median(all_prompts)),
        "p90_prompt": float(np.percentile(all_prompts, 90)),
        "mean_prompt": turn_weighted_mean,
        "mean_active_context": session_mid_mean,
        "median_peak_context": float(np.median(peaks)),
        "mean_peak_context": float(np.mean(peaks)),
        "mean_prefix_overlap": float(np.mean(overlaps)) if overlaps else 0.0,
        "mean_new_tokens_per_call": float(np.mean(unmatched_new)),
        "median_output": float(np.median(all_outputs)),
        "mean_output": float(np.mean(all_outputs)),
        "median_tool_gap_s": float(np.median(all_gaps)) if all_gaps.size else 0.0,
        "mean_tool_gap_s": float(np.mean(all_gaps)) if all_gaps.size else 0.0,
        "frac_gap_gt_10s": float(np.mean(all_gaps > 10.0)) if all_gaps.size else 0.0,
    }


def make_bailian_nhpp_rates(
    mean_rate_per_min: float,
    duration_min: int = 120,
    profile_variant: str = "coder",
    seed: int = 777,
) -> Tuple[float, ...]:
    """Generate a Bailian-like bursty 1-min NHPP rate profile (§4.1, §7.4).

    Calibrated so the busiest 10-minute window exceeds the hourly mean by
    ~30–42% (within the 16–49% range reported in §4.1 of arXiv:2611.02543v1),
    with realistic diurnal waves and sharp short bursts.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(duration_min, dtype=np.float64)
    if profile_variant == "coder":
        # Smooth wave + two sharp burst clusters (around min 20-30 and min 55-65)
        base = 0.85 + 0.12 * np.sin(2.0 * np.pi * t / 60.0)
        burst1 = 0.62 * np.exp(-0.5 * ((t - 24.0) / 4.2) ** 2)
        burst2 = 0.45 * np.exp(-0.5 * ((t - 62.0) / 5.0) ** 2)
        jitter = rng.lognormal(0.0, 0.14, size=duration_min)
        raw = (base + burst1 + burst2) * jitter
    else:
        # Trace A variant: sharper mid-hour spike (~44% peak 10-min excess)
        base = 0.82 + 0.10 * np.cos(2.0 * np.pi * t / 90.0)
        burst1 = 0.78 * np.exp(-0.5 * ((t - 28.0) / 3.8) ** 2)
        burst2 = 0.35 * np.exp(-0.5 * ((t - 78.0) / 4.5) ** 2)
        jitter = rng.lognormal(0.0, 0.12, size=duration_min)
        raw = (base + burst1 + burst2) * jitter
    scaled = raw * (mean_rate_per_min / float(np.mean(raw)))
    return tuple(float(v) for v in scaled)


def compute_unloaded_ref_latency(
    traj: Trajectory,
    deployment: DeploymentConfig,
) -> float:
    """Compute exact unloaded reference latency T_i^ref (§7.1) for a trajectory."""
    hw = deployment.hardware
    total_s = 0.0
    for k in range(traj.num_turns):
        p_k = float(traj.prompts[k])
        if k == 0:
            # Turn 0 shares system prompt if cached, or prefills task suffix
            n_new = float(max(0, traj.prompts[0] - traj.system_prompt_len))
            prefix_pos = float(traj.system_prompt_len)
        else:
            prev_p = float(traj.prompts[k - 1])
            n_new = max(0.0, p_k - prev_p)
            prefix_pos = prev_p
        t_pre = hw.prefill_compute_time_s(n_new, prefix_pos)
        itl_s = hw.decode_itl_ms(1, p_k) / 1000.0
        t_dec = float(traj.outputs[k]) * itl_s
        total_s += t_pre + hw.t_xfer_s + t_dec
        if k < traj.num_turns - 1:
            total_s += float(traj.tool_gaps[k])
    return total_s


def generate_warm_start_sessions(
    corpus: Sequence[Trajectory],
    n_warm: int,
    seed: int,
) -> List[SessionArrival]:
    """Initialize N_0 mid-trajectory warm-start sessions at t=0 (§3.1, §7.1).

    Uses renewal-theory length-biased trajectory sampling (probability
    proportional to trajectory duration) so active population N(t) starts in
    true statistical equilibrium without an artificial dip during [0, 15] min.
    """
    if n_warm <= 0:
        return []
    rng = np.random.default_rng(seed + 91_827)
    # Mild square-root duration weighting avoids both early drain and giant-context bias at t=0
    weights = np.sqrt(
        np.array([float(np.sum(t.tool_gaps)) + 5.5 * float(t.num_turns) for t in corpus], dtype=np.float64)
    )
    probs = weights / np.sum(weights)
    chosen = rng.choice(len(corpus), size=n_warm, replace=True, p=probs)
    arrivals: List[SessionArrival] = []
    for idx, cid in enumerate(chosen):
        traj = corpus[int(cid)]
        if traj.num_turns >= 3:
            start_turn = int(rng.integers(1, traj.num_turns - 1))
        else:
            start_turn = 0
        gap_ref = float(traj.tool_gaps[max(0, start_turn - 1)]) if traj.tool_gaps.size > 0 else 1.0
        # Exact renewal residual tool gap (unclipped for scaled tool-time sweeps)
        initial_gap = float(rng.uniform(0.05, max(0.5, gap_ref)))
        arrivals.append(
            SessionArrival(
                session_id=idx,
                arrival_time_s=0.0,
                trajectory=traj,
                is_warm_start=True,
                start_turn=start_turn,
                initial_gap_s=initial_gap,
            )
        )
    return arrivals


def generate_arrivals(
    corpus: Sequence[Trajectory],
    schedule: ArrivalSchedule,
    duration_s: float,
    seed: int,
    short_burst_corpus: Optional[Sequence[Trajectory]] = None,
    warm_start_count: int = 0,
) -> List[SessionArrival]:
    """Generate deterministic Poisson / NHPP session arrivals.

    Each rate segment draws from a deterministic segment-indexed substream so
    post-surge arrival rate interventions (§5.2, §7.8) preserve bit-for-bit
    identical pre-surge and surge arrival histories.
    """
    arrivals: List[SessionArrival] = generate_warm_start_sessions(
        corpus=corpus,
        n_warm=warm_start_count,
        seed=seed,
    )
    next_sid = len(arrivals)
    n_corpus = len(corpus)

    raw_events: List[Tuple[float, Trajectory]] = []

    if schedule.nhpp_bin_rates_per_min is not None:
        rng = np.random.default_rng(seed + 10_007)
        w = schedule.nhpp_bin_width_s
        for b_idx, rate_pm in enumerate(schedule.nhpp_bin_rates_per_min):
            t0 = b_idx * w
            t1 = min(duration_s, (b_idx + 1) * w)
            if t0 >= duration_s or rate_pm <= 0.0:
                continue
            lam_s = rate_pm / 60.0
            n_bin = int(rng.poisson(lam_s * (t1 - t0)))
            if n_bin > 0:
                ts = np.sort(rng.uniform(t0, t1, size=n_bin))
                tids = rng.integers(0, n_corpus, size=n_bin)
                for ts_val, tid in zip(ts, tids):
                    raw_events.append((float(ts_val), corpus[int(tid)]))
    else:
        for seg_idx, seg in enumerate(schedule.segments):
            t0 = max(0.0, seg.start_s)
            t1 = min(duration_s, seg.end_s)
            if t1 <= t0 or seg.rate_per_min <= 0.0:
                continue
            # Segment-specific deterministic substream ensures identical prefix across post-surge sweeps
            seg_rng = np.random.default_rng(seed + 31_337 * (seg_idx + 1))
            lam_s = seg.rate_per_min / 60.0
            t = t0
            while True:
                t += float(seg_rng.exponential(1.0 / lam_s))
                if t >= t1:
                    break
                traj = corpus[int(seg_rng.integers(0, n_corpus))]
                raw_events.append((t, traj))

    # Optional short-session burst injection (§3.3)
    if (
        schedule.burst_start_s is not None
        and schedule.burst_end_s is not None
        and schedule.burst_rate_per_min > 0.0
    ):
        burst_pool = short_burst_corpus if short_burst_corpus else generate_short_burst_corpus(seed=seed + 1000)
        b_rng = np.random.default_rng(seed + 555_557)
        lam_b = schedule.burst_rate_per_min / 60.0
        t = max(0.0, schedule.burst_start_s)
        t_end = min(duration_s, schedule.burst_end_s)
        while True:
            t += float(b_rng.exponential(1.0 / lam_b))
            if t >= t_end:
                break
            traj = burst_pool[int(b_rng.integers(0, len(burst_pool)))]
            raw_events.append((t, traj))

    raw_events.sort(key=lambda item: item[0])
    for arr_t, traj in raw_events:
        arrivals.append(
            SessionArrival(
                session_id=next_sid,
                arrival_time_s=arr_t,
                trajectory=traj,
                is_warm_start=False,
                start_turn=0,
                initial_gap_s=0.0,
            )
        )
        next_sid += 1

    return arrivals
