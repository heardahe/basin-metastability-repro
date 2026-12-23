"""Fast, deterministic discrete-event PD-disaggregated agent serving simulator.

Models:
  - Partly-open multi-turn sessions with closed-loop tool gaps & cumulative prefixes
  - Per-prefill inclusive two-tier radix prefix cache (GPU + Host) + recurrent slots
  - Pre-prefill (SGLang/HiCache default) vs post-prefill (BASIN) decode KV reservation
  - Exact continuous-time piecewise-constant decode stepping with linear ITL(b, R)
    and exact per-session 50 ms ITL SLO tracking
  - BASIN decode-memory prefix lending (redundant-first then LRU reclamation)
  - Crossflow mixed-step elastic prefill borrowing on decode GPUs
  - Multi-prefill routing (single, affinity, cache-aware, least-loaded)
  - Short-session burst injection & causal termination (§3.3)
  - Late policy activation mid-collapse (§7.7)
  - Exact §7.1 metrics and §7.2 20-minute window run-state classifier
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import heapq
import math
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .cache import DecodeLentManager, PrefillPrefixCache
from .config import (
    ArrivalSchedule,
    BasinConfig,
    DeploymentConfig,
    RateSegment,
    RunLabel,
    SimConfig,
    TERMINAL_BENCH,
    WorkloadProfile,
)
from .fluid_model import hit_rate_curve
from .policies import BasePolicy, ParkedCandidate, TelemetrySnapshot, make_policy
from .workload import (
    SessionArrival,
    Trajectory,
    compute_unloaded_ref_latency,
    corpus_summary_stats,
    generate_arrivals,
    generate_corpus,
)

# Event type priority order (deterministic tie-breaking at identical timestamps)
_EV_TERMINATE_BURST = 0
_EV_POLICY_SWITCH = 1
_EV_XFER_DONE = 2
_EV_DECODE_DONE = 3
_EV_CROSSFLOW_DONE = 4
_EV_PREFILL_DONE = 5
_EV_CALL_ARRIVE = 6
_EV_SESSION_ARRIVE = 7
_EV_CONTROL_TICK = 8
_EV_TRACE_SAMPLE = 9


@dataclass
class SessionState:
    """Mutable per-session state tracked across turns and tool gaps."""

    sid: int
    traj: Trajectory
    arrival_time_s: float
    is_warm_start: bool
    is_short_burst: bool
    ref_latency_s: float
    predicted_peak: float
    priority_key: float
    start_turn: int = 0
    next_turn: int = 0
    current_context: int = 0
    admit_time_s: Optional[float] = None
    finish_time_s: Optional[float] = None
    first_call_wait_s: Optional[float] = None
    first_call_ttft_s: Optional[float] = None
    is_resident: bool = False
    is_completed: bool = False
    is_shed: bool = False
    is_terminated: bool = False
    total_decode_steps: float = 0.0
    slo_ok_steps: float = 0.0
    last_prefill_id: int = -1
    last_tool_gap_s: float = 0.0
    in_flight_calls: int = 0


@dataclass
class CallRequest:
    """Single model call within a session lifecycle."""

    session: SessionState
    turn_idx: int
    prompt_len: int
    output_len: int
    submit_time_s: float
    prefill_id: int = 0
    decode_id: int = -1
    reserved_kv: int = 0
    rem_output: float = 0.0
    generated: float = 0.0
    start_slo_ok_step: float = 0.0
    is_first_call: bool = False
    has_pre_prefill_res: bool = False
    in_xfer: bool = False
    borrowed_on_decode: bool = False


class _DecodeInstance:
    """Continuous-time decode instance using O(log b) virtual-step min-heap."""

    __slots__ = (
        "idx",
        "d_kv",
        "rec_slots",
        "running_heap",
        "active_count",
        "active_kv",
        "reserved_pre_prefill_kv",
        "reserved_pre_prefill_count",
        "transferring_kv",
        "transferring_count",
        "last_update_t",
        "cum_steps",
        "cum_slo_ok_steps",
        "heap_seq",
        "event_gen",
        "borrowing_req",
        "borrow_itl_adder_ms",
    )

    def __init__(self, idx: int, d_kv: int, rec_slots: int) -> None:
        self.idx = idx
        self.d_kv = d_kv
        self.rec_slots = rec_slots
        # Min-heap of (target_cum_step, seq, CallRequest)
        self.running_heap: List[Tuple[float, int, CallRequest]] = []
        self.active_count: int = 0
        self.active_kv: int = 0
        self.reserved_pre_prefill_kv: int = 0
        self.reserved_pre_prefill_count: int = 0
        self.transferring_kv: int = 0
        self.transferring_count: int = 0
        self.last_update_t: float = 0.0
        self.cum_steps: float = 0.0
        self.cum_slo_ok_steps: float = 0.0
        self.heap_seq: int = 0
        self.event_gen: int = 0
        self.borrowing_req: Optional[CallRequest] = None
        self.borrow_itl_adder_ms: float = 0.0

    @property
    def active_plus_reserved_kv(self) -> int:
        return self.active_kv + self.reserved_pre_prefill_kv + self.transferring_kv

    @property
    def active_plus_reserved_slots(self) -> int:
        return self.active_count + self.reserved_pre_prefill_count + self.transferring_count

    def free_kv(self, lent_on_d: int) -> int:
        return self.d_kv - self.active_kv - self.reserved_pre_prefill_kv - self.transferring_kv - lent_on_d

    def running_context_sum(self) -> float:
        return float(self.active_kv)


@dataclass
class TracePoint:
    """Periodic 30-second simulation telemetry snapshot."""

    t_s: float
    n_resident: int
    n_parked: int
    n_base_resident: int
    n_burst_resident: int
    w_over_c: float
    hit_rate: float
    window_median_ttft_s: float
    uncached_tok_s: float
    idle_reserved_decode_frac: float
    active_decode_kv_frac: float
    lent_kv_frac: float
    admit_active: bool
    lend_active: bool
    order_active: bool


@dataclass
class SimulationMetrics:
    """Comprehensive §7.1 metrics and §7.2 run-state classification."""

    policy_name: str
    deployment_name: str
    seed: int
    run_label: RunLabel
    goodput_sess_per_h: float
    completion_frac: float
    shed_frac: float
    itl_violation_frac: float
    median_ttft_s: float
    p90_ttft_s: float
    median_first_call_wait_s: float
    p90_first_call_wait_s: float
    p99_first_call_wait_s: float
    median_slowdown: float
    l_late_s: float
    mean_hit_rate: float
    pre_trigger_hit_rate: float
    final_hit_rate: float
    min_window_hit_rate: float
    peak_uncached_tok_s: float
    mean_healthy_uncached_tok_s: float
    peak_idle_reserved_decode_frac: float
    mean_late_idle_reserved_decode_frac: float
    eval_sessions_count: int
    completed_eval_sessions: int
    good_eval_sessions: int
    shed_eval_sessions: int
    # Diagnostic arrays for plotting
    trace: List[TracePoint] = field(default_factory=list)
    call_w_over_c: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    call_hit_rate: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    call_time_s: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    call_ttft_s: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    call_ttft_time_s: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    call_uncached_tok: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    window_diagnostics: Dict[str, float] = field(default_factory=dict)

    def to_summary_dict(self) -> Dict[str, object]:
        """Serialize scalar metrics (omitting large arrays) for JSON/CSV export."""
        return {
            "policy_name": self.policy_name,
            "deployment_name": self.deployment_name,
            "seed": self.seed,
            "run_label": self.run_label,
            "goodput_sess_per_h": round(self.goodput_sess_per_h, 3),
            "completion_frac": round(self.completion_frac, 4),
            "shed_frac": round(self.shed_frac, 4),
            "itl_violation_frac": round(self.itl_violation_frac, 4),
            "median_ttft_s": round(self.median_ttft_s, 4),
            "p90_ttft_s": round(self.p90_ttft_s, 4),
            "median_first_call_wait_s": round(self.median_first_call_wait_s, 3),
            "p90_first_call_wait_s": round(self.p90_first_call_wait_s, 3),
            "p99_first_call_wait_s": round(self.p99_first_call_wait_s, 3),
            "median_slowdown": round(self.median_slowdown, 4),
            "l_late_s": round(self.l_late_s, 4),
            "mean_hit_rate": round(self.mean_hit_rate, 4),
            "pre_trigger_hit_rate": round(self.pre_trigger_hit_rate, 4),
            "final_hit_rate": round(self.final_hit_rate, 4),
            "min_window_hit_rate": round(self.min_window_hit_rate, 4),
            "peak_uncached_tok_s": round(self.peak_uncached_tok_s, 1),
            "mean_healthy_uncached_tok_s": round(self.mean_healthy_uncached_tok_s, 1),
            "peak_idle_reserved_decode_frac": round(self.peak_idle_reserved_decode_frac, 4),
            "mean_late_idle_reserved_decode_frac": round(self.mean_late_idle_reserved_decode_frac, 4),
            "eval_sessions_count": self.eval_sessions_count,
            "completed_eval_sessions": self.completed_eval_sessions,
            "good_eval_sessions": self.good_eval_sessions,
            "shed_eval_sessions": self.shed_eval_sessions,
        }


class ServingSimulator:
    """Discrete-event PD-disaggregated serving simulator."""

    def __init__(
        self,
        deployment: DeploymentConfig,
        policy: BasePolicy,
        sim_cfg: SimConfig,
        arrivals: Sequence[SessionArrival],
        schedule: ArrivalSchedule,
        target_switch_policy: Optional[BasePolicy] = None,
    ) -> None:
        self.deployment = deployment
        self.hw = deployment.hardware
        self.policy = policy
        self.target_switch_policy = target_switch_policy
        self.sim_cfg = sim_cfg
        self.schedule = schedule
        self.arrivals = arrivals

        # Prefill caches & execution queues (one per prefill instance)
        self.prefill_caches: List[PrefillPrefixCache] = [
            PrefillPrefixCache(
                c_gpu_tokens=self.hw.c_gpu_per_p,
                c_host_tokens=deployment.c_host_per_p,
                rec_slots=self.hw.rec_slots_p,
                page_size=self.hw.page_size,
                eviction_policy=policy.eviction_policy,
            )
            for _ in range(deployment.n_prefill)
        ]
        self.prefill_busy: List[bool] = [False for _ in range(deployment.n_prefill)]
        self.prefill_current: List[Optional[CallRequest]] = [None for _ in range(deployment.n_prefill)]
        self.prefill_queues: List[List[Tuple[Tuple[float, float, int], int, CallRequest]]] = [
            [] for _ in range(deployment.n_prefill)
        ]
        self.prefill_queued_tokens: List[float] = [0.0 for _ in range(deployment.n_prefill)]

        # Decode instances & decode reservation queue
        self.decode_insts: List[_DecodeInstance] = [
            _DecodeInstance(d, int(self.hw.d_kv_per_d), self.hw.rec_slots_d)
            for d in range(deployment.n_decode)
        ]
        self.decode_reserve_queue: List[Tuple[Tuple[float, float, int], int, CallRequest]] = []
        self.lent_mgr = DecodeLentManager(
            n_decode=deployment.n_decode,
            d_kv_per_d=self.hw.d_kv_per_d,
            page_size=self.hw.page_size,
        )

        # Active sessions & residents (with O(1) incremental sums for fast telemetry)
        self.sessions: Dict[int, SessionState] = {}
        self.residents: Dict[int, SessionState] = {}
        self._res_cur_ctx_sum: float = 0.0
        self._res_pred_peak_sum: float = 0.0

        # Rolling telemetry windows (O(1) running sums)
        self._recent_hits: Deque[Tuple[float, float, float]] = deque()       # (t, matched, prompt)
        self._recent_hit_m_sum: float = 0.0
        self._recent_hit_p_sum: float = 0.0
        self._recent_arrivals: Deque[float] = deque()                        # arrival timestamps (20 min)
        self._lambda_bar_ema: float = 0.0
        self._last_lambda_t: float = 0.0
        self._recent_ttfts: Deque[Tuple[float, float]] = deque()             # (t, ttft_s)
        self._recent_uncached: Deque[Tuple[float, float]] = deque()          # (t, uncached_tok)
        self._recent_gaps: Deque[float] = deque(maxlen=256)
        self._med_gap_cache: float = 0.42
        self._c_bar_ema: float = 34_000.0
        self._last_c_bar_t: float = 0.0

        # Call-level recording (for Fig. 6b cliff, Fig. 10b hysteresis, §7.2 windows)
        self._rec_t: List[float] = []
        self._rec_w_over_c: List[float] = []
        self._rec_hit: List[float] = []
        self._rec_ttft: List[float] = []
        self._rec_ttft_t: List[float] = []
        self._rec_uncached: List[float] = []
        self._trace: List[TracePoint] = []

        # Event heap: (time_s, ev_type, seq_id, payload)
        self._heap: List[Tuple[float, int, int, object]] = []
        self._seq: int = 0
        self._q_seq: int = 0
        self._prev_order_active: bool = policy.order_active

    def _push_event(self, t_s: float, ev_type: int, payload: object) -> None:
        if t_s > self.sim_cfg.duration_s + 1e-6:
            return
        self._seq += 1
        heapq.heappush(self._heap, (t_s, ev_type, self._seq, payload))

    def _estimate_reserve_kv(self, req: CallRequest) -> int:
        # Reserve prompt + bounded initial decode headroom (aligned to 64 tokens)
        extra = min(req.output_len, 384)
        return ((req.prompt_len + extra + 63) // 64) * 64

    def _add_resident(self, sess: SessionState) -> None:
        if sess.sid not in self.residents:
            self.residents[sess.sid] = sess
            self._res_cur_ctx_sum += float(sess.current_context)
            self._res_pred_peak_sum += float(sess.predicted_peak)

    def _remove_resident(self, sid: int) -> None:
        sess = self.residents.pop(sid, None)
        if sess is not None:
            self._res_cur_ctx_sum = max(0.0, self._res_cur_ctx_sum - float(sess.current_context))
            self._res_pred_peak_sum = max(0.0, self._res_pred_peak_sum - float(sess.predicted_peak))

    def _update_resident_context(self, sess: SessionState, new_ctx: int) -> None:
        if sess.sid in self.residents:
            self._res_cur_ctx_sum += float(new_ctx - sess.current_context)
        sess.current_context = new_ctx

    def _current_c_bar(self, t_now: float) -> float:
        n_res = len(self.residents)
        if n_res == 0:
            return self._c_bar_ema
        inst_mean = self._res_cur_ctx_sum / n_res
        dt = max(0.0, t_now - self._last_c_bar_t)
        self._last_c_bar_t = t_now
        tau = 1200.0
        if hasattr(self.policy, "cfg"):
            tau = getattr(self.policy, "cfg").tau_c_s
        alpha = 1.0 - math.exp(-dt / max(1.0, tau)) if dt > 0.0 else 0.0
        if alpha > 0.0:
            self._c_bar_ema = (1.0 - alpha) * self._c_bar_ema + alpha * inst_mean
        return self._c_bar_ema

    def _recent_hit_rate(self, t_now: float, window_s: float = 60.0) -> float:
        cutoff = t_now - window_s
        while len(self._recent_hits) > 32 and self._recent_hits[0][0] < cutoff:
            _, m_old, p_old = self._recent_hits.popleft()
            self._recent_hit_m_sum -= m_old
            self._recent_hit_p_sum -= p_old
        if not self._recent_hits:
            return 0.94
        return max(0.0, min(1.0, self._recent_hit_m_sum / max(1.0, self._recent_hit_p_sum)))

    def _recent_lambda_per_min(self, t_now: float, window_s: float = 900.0) -> float:
        """Trailing 15-minute moving-average arrival rate for persistent excess-demand gating."""
        cutoff = t_now - window_s
        while self._recent_arrivals and self._recent_arrivals[0] < cutoff:
            self._recent_arrivals.popleft()
        denom_min = min(window_s, max(60.0, t_now)) / 60.0
        return len(self._recent_arrivals) / denom_min

    def _build_telemetry(self, t_now: float, refresh_median_gap: bool = False) -> TelemetrySnapshot:
        q_p_tok = sum(self.prefill_queued_tokens)
        q_p_wait_s = q_p_tok / max(1.0, self.deployment.mu_p_total)
        decode_used = sum(d.active_plus_reserved_kv for d in self.decode_insts)
        if refresh_median_gap and self._recent_gaps:
            self._med_gap_cache = float(np.median(self._recent_gaps))
        return TelemetrySnapshot(
            t_now=t_now,
            q_p_tokens=q_p_tok,
            q_p_wait_est_s=q_p_wait_s,
            q_d_count=len(self.decode_reserve_queue),
            hit_rate=self._recent_hit_rate(t_now),
            n_resident=len(self.residents),
            c_bar=self._current_c_bar(t_now),
            lambda_bar_per_min=self._recent_lambda_per_min(t_now),
            decode_kv_used=float(decode_used),
            decode_kv_occ=float(decode_used) / max(1.0, self.deployment.d_kv_total),
            held_lent_tokens=float(self.lent_mgr.total_lent_tokens),
            resident_current_ctx_sum=self._res_cur_ctx_sum,
            resident_pred_peak_sum=self._res_pred_peak_sum,
            median_tool_gap_s=self._med_gap_cache,
        )

    def _reheapify_engine_queues(self) -> None:
        """Re-sort prefill and decode-memory queues when priority ordering toggles."""
        for p in range(self.deployment.n_prefill):
            if self.prefill_queues[p]:
                new_q = [
                    (
                        self.policy.engine_queue_key(req.session.priority_key, req.submit_time_s, req.session.sid),
                        qseq,
                        req,
                    )
                    for _, qseq, req in self.prefill_queues[p]
                    if not req.session.is_terminated
                ]
                heapq.heapify(new_q)
                self.prefill_queues[p] = new_q
        if self.decode_reserve_queue:
            new_dq = [
                (
                    self.policy.engine_queue_key(req.session.priority_key, req.submit_time_s, req.session.sid),
                    qseq,
                    req,
                )
                for _, qseq, req in self.decode_reserve_queue
                if not req.session.is_terminated
            ]
            heapq.heapify(new_dq)
            self.decode_reserve_queue = new_dq

    def _route_prefill(self, session: SessionState, prompt_len: int) -> int:
        n_p = self.deployment.n_prefill
        if n_p == 1:
            return 0
        rp = self.deployment.router_policy
        if rp == "affinity":
            return session.sid % n_p
        if rp == "least-loaded":
            # Route every call purely by shortest live prefill queue (causes cross-P prefix duplication)
            return min(
                range(n_p),
                key=lambda p: (
                    len(self.prefill_queues[p]) + (1 if self.prefill_busy[p] else 0),
                    self.prefill_queued_tokens[p],
                    (session.sid + session.next_turn + p) % n_p,
                ),
            )
        # cache-aware (SGLang-router style): route to longest private prefix match
        # unless queue count imbalance reaches balance_abs_threshold (>= 2 calls),
        # in which case divert to the shortest queue (causing partial prefix
        # duplication across prefill workers compared to strict session affinity).
        q_counts = [
            len(self.prefill_queues[p]) + (1 if self.prefill_busy[p] else 0)
            for p in range(n_p)
        ]
        if (max(q_counts) - min(q_counts)) >= 3:
            return min(range(n_p), key=lambda p: (q_counts[p], self.prefill_queued_tokens[p], p))

        best_p = 0
        best_key: Tuple[int, int, float, int] = (1, 10**9, float("inf"), n_p)
        for p in range(n_p):
            _, host_hit = self.prefill_caches[p].lookup(
                session.sid, session.traj.system_group, session.traj.system_prompt_len, prompt_len
            )
            priv_hit = max(0, host_hit - session.traj.system_prompt_len)
            hit_bucket = -(priv_hit // 4096)
            key = (hit_bucket, q_counts[p], self.prefill_queued_tokens[p], (session.sid + p) % n_p)
            if key < best_key:
                best_key = key
                best_p = p
        return best_p

    def _advance_decode(self, d: _DecodeInstance, t_now: float) -> List[CallRequest]:
        """Advance continuous-time decode progress on instance ``d`` in O(k log b)."""
        dt = t_now - d.last_update_t
        if dt <= 1e-12 or d.active_count <= 0:
            d.last_update_t = t_now
            return []

        b = d.active_count
        r_sum = d.running_context_sum()
        itl_ms = self.hw.decode_itl_ms(b, r_sum) + d.borrow_itl_adder_ms
        steps = dt / max(1e-6, itl_ms / 1000.0)
        d.cum_steps += steps
        if itl_ms <= self.sim_cfg.itl_slo_ms:
            d.cum_slo_ok_steps += steps
        d.last_update_t = t_now

        finished: List[CallRequest] = []
        heap = d.running_heap
        cum = d.cum_steps
        slo_cum = d.cum_slo_ok_steps
        while heap and heap[0][0] <= cum + 1e-6:
            _, _, req = heapq.heappop(heap)
            if req.session.is_terminated:
                continue
            d.active_count -= 1
            d.active_kv = max(0, d.active_kv - req.reserved_kv)
            out_f = float(req.output_len)
            req.rem_output = 0.0
            req.generated = out_f
            req.session.total_decode_steps += out_f
            ok_steps = min(out_f, max(0.0, slo_cum - req.start_slo_ok_step))
            req.session.slo_ok_steps += ok_steps
            finished.append(req)
        return finished

    def _schedule_next_decode_done(self, d: _DecodeInstance, t_now: float) -> None:
        d.event_gen += 1
        heap = d.running_heap
        # Prune any terminated entries sitting at heap top
        while heap and heap[0][2].session.is_terminated:
            heapq.heappop(heap)
        if not heap or d.active_count <= 0:
            return
        b = d.active_count
        r_sum = d.running_context_sum()
        itl_s = (self.hw.decode_itl_ms(b, r_sum) + d.borrow_itl_adder_ms) / 1000.0
        min_rem = max(0.0, heap[0][0] - d.cum_steps)
        dt = max(1e-6, min_rem * itl_s)
        self._push_event(t_now + dt, _EV_DECODE_DONE, (d.idx, d.event_gen))

    def _try_acquire_decode_instance(self, need_kv: int) -> int:
        """Select a decode instance that can accommodate ``need_kv``, reclaiming lent units if needed."""
        best_d = -1
        best_free = -1
        # Pass 1: find instance with enough free KV without reclaiming lent units
        for d in self.decode_insts:
            if d.active_plus_reserved_slots >= d.rec_slots:
                continue
            free_now = d.free_kv(self.lent_mgr.used_per_d[d.idx])
            if free_now >= need_kv and free_now > best_free:
                best_free = free_now
                best_d = d.idx
        if best_d >= 0:
            return best_d

        # Pass 2: find instance with enough capacity after synchronous lent-unit reclamation
        best_reclaim_d = -1
        best_avail = -1
        for d in self.decode_insts:
            if d.active_plus_reserved_slots >= d.rec_slots:
                continue
            avail = d.d_kv - d.active_plus_reserved_kv
            if avail >= need_kv and avail > best_avail:
                best_avail = avail
                best_reclaim_d = d.idx
        if best_reclaim_d >= 0:
            d = self.decode_insts[best_reclaim_d]
            free_now = d.free_kv(self.lent_mgr.used_per_d[d.idx])
            shortfall = need_kv - free_now
            if shortfall > 0:
                self.lent_mgr.reclaim_on_instance(d.idx, shortfall, self.prefill_caches)
            if d.free_kv(self.lent_mgr.used_per_d[d.idx]) >= need_kv:
                return d.idx
        return -1

    def _proactive_reclaim_if_needed(self, d: _DecodeInstance) -> None:
        _, _, theta_reclaim = self.policy.lending_params()
        if self.lent_mgr.used_per_d[d.idx] <= 0:
            return
        target_free = int(theta_reclaim * d.d_kv)
        free_now = d.free_kv(self.lent_mgr.used_per_d[d.idx])
        if free_now < target_free:
            self.lent_mgr.reclaim_on_instance(d.idx, target_free - free_now, self.prefill_caches)

    def _begin_pd_transfer(self, d: _DecodeInstance, req: CallRequest, t_now: float) -> None:
        """Schedule causal PD KV transfer completion at t_now + t_xfer_s."""
        if req.has_pre_prefill_res:
            d.reserved_pre_prefill_kv = max(0, d.reserved_pre_prefill_kv - req.reserved_kv)
            d.reserved_pre_prefill_count = max(0, d.reserved_pre_prefill_count - 1)
            req.has_pre_prefill_res = False
        d.transferring_kv += req.reserved_kv
        d.transferring_count += 1
        req.decode_id = d.idx
        req.in_xfer = True
        self._push_event(t_now + self.hw.t_xfer_s, _EV_XFER_DONE, (d.idx, req))

    def _start_decode_request(self, d: _DecodeInstance, req: CallRequest, t_now: float) -> None:
        finished = self._advance_decode(d, t_now)
        if finished:
            self._handle_decode_completions(d, finished, t_now)

        if req.has_pre_prefill_res:
            # Convert idle pre-prefill reservation to active decode KV
            d.reserved_pre_prefill_kv = max(0, d.reserved_pre_prefill_kv - req.reserved_kv)
            d.reserved_pre_prefill_count = max(0, d.reserved_pre_prefill_count - 1)
            req.has_pre_prefill_res = False
        req.decode_id = d.idx
        req.start_slo_ok_step = d.cum_slo_ok_steps
        d.active_kv += req.reserved_kv
        d.active_count += 1
        d.heap_seq += 1
        heapq.heappush(d.running_heap, (d.cum_steps + float(req.output_len), d.heap_seq, req))
        self._proactive_reclaim_if_needed(d)
        self._schedule_next_decode_done(d, t_now)

    def _drain_decode_reserve_queue(self, t_now: float) -> None:
        while self.decode_reserve_queue:
            _, _, req = self.decode_reserve_queue[0]
            if req.session.is_terminated:
                heapq.heappop(self.decode_reserve_queue)
                continue
            d_id = self._try_acquire_decode_instance(req.reserved_kv)
            if d_id < 0:
                break
            heapq.heappop(self.decode_reserve_queue)
            d = self.decode_insts[d_id]
            if req.has_pre_prefill_res:
                # Pre-prefill reservation acquired -> now enqueue on prefill!
                d.reserved_pre_prefill_kv += req.reserved_kv
                d.reserved_pre_prefill_count += 1
                req.decode_id = d_id
                self._enqueue_prefill(req, t_now)
            else:
                # Post-prefill reservation acquired -> transfer & start decode causally!
                self._begin_pd_transfer(d, req, t_now)

    def _enqueue_prefill(self, req: CallRequest, t_now: float) -> None:
        p = self._route_prefill(req.session, req.prompt_len)
        req.prefill_id = p
        req.session.last_prefill_id = p
        self._q_seq += 1
        key = self.policy.engine_queue_key(req.session.priority_key, req.submit_time_s, req.session.sid)
        heapq.heappush(self.prefill_queues[p], (key, self._q_seq, req))
        # Estimate queued prefill tokens using current cache state
        _, host_hit = self.prefill_caches[p].lookup(
            req.session.sid, req.session.traj.system_group, req.session.traj.system_prompt_len, req.prompt_len
        )
        _, lent_hit = self.lent_mgr.lookup(req.session.sid, req.prompt_len)
        est_uncached = max(64.0, float(req.prompt_len - max(host_hit, lent_hit)))
        self.prefill_queued_tokens[p] += est_uncached
        self._try_start_prefill(p, t_now)
        if self.policy.allows_crossflow_borrow:
            self._try_crossflow_borrow(t_now)

    def _execute_prefill_accounting(
        self,
        p: int,
        req: CallRequest,
        t_now: float,
    ) -> Tuple[int, float, float]:
        """Lookup multi-tier prefix cache, update cache, and compute (uncached_tok, hit_frac, fetch_s)."""
        sess = req.session
        pc = self.prefill_caches[p]
        gpu_hit, host_hit = pc.lookup(
            sess.sid, sess.traj.system_group, sess.traj.system_prompt_len, req.prompt_len
        )
        lent_d, lent_hit = (-1, 0)
        if self.policy.allows_lending() or self.lent_mgr.total_lent_tokens > 0:
            lent_d, lent_hit = self.lent_mgr.lookup(sess.sid, req.prompt_len)

        local_hit = max(gpu_hit, host_hit)
        best_hit = max(local_hit, lent_hit)
        uncached = max(0, req.prompt_len - best_hit)

        fetch_s = 0.0
        if lent_hit > local_hit and lent_d >= 0:
            self.lent_mgr.lent_hits_count += 1
            # Fetch missing (lent_hit - local_hit) from decode via NVLink + any host portion
            fetch_s += self.hw.lent_fetch_time_s(float(lent_hit - local_hit))
            if host_hit > gpu_hit:
                fetch_s += self.hw.host_fetch_time_s(float(host_hit - gpu_hit))
        elif host_hit > gpu_hit:
            fetch_s += self.hw.host_fetch_time_s(float(host_hit - gpu_hit))

        # Populate prefill radix cache and pin in-flight until transfer
        pc.pin_inflight(sess.sid)
        pc.insert_or_touch(
            sid=sess.sid,
            sys_group=sess.traj.system_group,
            sys_len=sess.traj.system_prompt_len,
            prompt_len=req.prompt_len,
            t_now=t_now,
        )

        # Record hit-rate & uncached telemetry
        hit_frac = float(best_hit) / max(1.0, float(req.prompt_len))
        self._recent_hits.append((t_now, float(best_hit), float(req.prompt_len)))
        self._recent_hit_m_sum += float(best_hit)
        self._recent_hit_p_sum += float(req.prompt_len)
        self._recent_uncached.append((t_now, float(uncached)))
        w_over_c = self._res_cur_ctx_sum / max(1.0, self.deployment.c_prefill_total)

        self._rec_t.append(t_now)
        self._rec_w_over_c.append(w_over_c)
        self._rec_hit.append(hit_frac)
        self._rec_uncached.append(float(uncached))
        return uncached, hit_frac, fetch_s

    def _try_start_prefill(self, p: int, t_now: float) -> None:
        if self.prefill_busy[p]:
            return
        while self.prefill_queues[p]:
            _, _, req = heapq.heappop(self.prefill_queues[p])
            if req.session.is_terminated:
                continue
            self.prefill_busy[p] = True
            self.prefill_current[p] = req
            uncached, _, fetch_s = self._execute_prefill_accounting(p, req, t_now)
            self.prefill_queued_tokens[p] = max(0.0, self.prefill_queued_tokens[p] - max(64.0, float(uncached)))

            best_hit = req.prompt_len - uncached
            t_comp = self.hw.prefill_compute_time_s(float(uncached), float(best_hit))
            t_done = t_now + t_comp + fetch_s
            self._push_event(t_done, _EV_PREFILL_DONE, (p, req))
            return
        self.prefill_queued_tokens[p] = 0.0

    def _try_crossflow_borrow(self, t_now: float) -> None:
        """Crossflow (§7.1, §7.5): borrow waiting prefill work onto decode GPUs with ITL headroom."""
        if not self.policy.allows_crossflow_borrow:
            return
        for d in self.decode_insts:
            if d.borrowing_req is not None:
                continue
            # Check current ITL headroom below 50 ms SLO
            b = d.active_count
            base_itl = self.hw.decode_itl_ms(b, d.running_context_sum())
            headroom_ms = self.sim_cfg.itl_slo_ms - base_itl
            if headroom_ms < 6.0:
                continue
            # Find busiest prefill queue with waiting work
            p_cand = max(range(self.deployment.n_prefill), key=lambda p: len(self.prefill_queues[p]))
            if not self.prefill_busy[p_cand] or not self.prefill_queues[p_cand]:
                continue
            # Pop highest-priority waiting call to execute on decode GPU
            req: Optional[CallRequest] = None
            while self.prefill_queues[p_cand]:
                _, _, cand = heapq.heappop(self.prefill_queues[p_cand])
                if not cand.session.is_terminated:
                    req = cand
                    break
            if req is None:
                continue

            req.borrowed_on_decode = True
            d.borrowing_req = req
            # Advance decode before raising ITL due to mixed prefill chunks
            finished = self._advance_decode(d, t_now)
            if finished:
                self._handle_decode_completions(d, finished, t_now)

            uncached, _, fetch_s = self._execute_prefill_accounting(p_cand, req, t_now)
            self.prefill_queued_tokens[p_cand] = max(0.0, self.prefill_queued_tokens[p_cand] - max(64.0, float(uncached)))

            # Mixed-step prefill lease constrained by 50 ms ITL SLO
            headroom_frac = min(0.55, max(0.08, headroom_ms / self.sim_cfg.itl_slo_ms))
            # Mixed execution raises step ITL near the 50 ms SLO (can exceed slightly under decode pressure)
            d.borrow_itl_adder_ms = headroom_ms * 0.96 + (4.0 if b >= int(0.65 * (d.d_kv / 38_000.0)) else 0.0)
            self._schedule_next_decode_done(d, t_now)

            eff_mu = headroom_frac * self.hw.crossflow_prefill_eff * self.hw.mu_p
            best_hit = req.prompt_len - uncached
            pos_factor = 1.0 + self.hw.beta_q * (best_hit + 0.5 * uncached) / self.hw.p_ref
            n_chunks = max(1, (uncached + 2047) // 2048)
            chunk_ovh = n_chunks * self.sim_cfg.crossflow_chunk_overhead_s
            t_comp = self.hw.t_ovh_s + (uncached / max(1.0, eff_mu)) * pos_factor + chunk_ovh
            self._push_event(t_now + t_comp + fetch_s, _EV_CROSSFLOW_DONE, (d.idx, p_cand, req))

    def _finish_prefill_common(self, p: int, req: CallRequest, t_now: float) -> None:
        self.prefill_caches[p].unpin_inflight(req.session.sid)
        if req.session.is_terminated:
            if req.has_pre_prefill_res and req.decode_id >= 0:
                d = self.decode_insts[req.decode_id]
                d.reserved_pre_prefill_kv -= req.reserved_kv
                d.reserved_pre_prefill_count -= 1
                req.has_pre_prefill_res = False
                self._drain_decode_reserve_queue(t_now)
            return

        ttft_s = max(0.0, t_now - req.submit_time_s)
        if req.is_first_call:
            # First-call TTFT includes router/admission wait (§7.1, Fig. 18b)
            total_first_ttft = max(0.0, t_now - req.session.arrival_time_s)
            req.session.first_call_ttft_s = total_first_ttft
            self._recent_ttfts.append((t_now, total_first_ttft))
            self._rec_ttft.append(total_first_ttft)
            self._rec_ttft_t.append(t_now)
        else:
            self._recent_ttfts.append((t_now, ttft_s))
            self._rec_ttft.append(ttft_s)
            self._rec_ttft_t.append(t_now)

        if req.has_pre_prefill_res:
            # Decode KV already reserved -> start causal PD transfer on assigned instance
            d = self.decode_insts[req.decode_id]
            self._begin_pd_transfer(d, req, t_now)
        else:
            # Post-prefill reservation (BASIN)
            d_id = self._try_acquire_decode_instance(req.reserved_kv)
            if d_id >= 0:
                d = self.decode_insts[d_id]
                self._begin_pd_transfer(d, req, t_now)
            else:
                self._q_seq += 1
                key = self.policy.engine_queue_key(req.session.priority_key, req.submit_time_s, req.session.sid)
                heapq.heappush(self.decode_reserve_queue, (key, self._q_seq, req))

    def _handle_decode_completions(
        self,
        d: _DecodeInstance,
        finished: List[CallRequest],
        t_now: float,
    ) -> None:
        phi, theta_adopt, theta_reclaim = self.policy.lending_params()
        ttl_s = self.policy.ttl_pin_duration_s(self._med_gap_cache)

        for req in finished:
            sess = req.session
            sess.in_flight_calls = max(0, sess.in_flight_calls - 1)
            if sess.is_terminated:
                continue

            # Update session context to include generated output
            self._update_resident_context(sess, int(req.prompt_len + req.output_len))

            # Continuum TTL pinning on prefill cache
            if ttl_s > 0.0 and req.prefill_id >= 0:
                self.prefill_caches[req.prefill_id].set_ttl_pin(sess.sid, t_now + ttl_s)

            # Next turn or session completion
            next_k = req.turn_idx + 1
            if next_k < sess.traj.num_turns:
                # BASIN decode-memory prefix lending adoption (§6.2, §6.6)
                if self.policy.allows_lending() and phi > 0.0:
                    self.lent_mgr.try_adopt(
                        decode_id=d.idx,
                        sid=sess.sid,
                        prompt_tokens=req.prompt_len,
                        sys_len=sess.traj.system_prompt_len,
                        q_d_len=len(self.decode_reserve_queue),
                        active_plus_queued_kv_on_d=d.active_plus_reserved_kv,
                        phi=phi,
                        theta_adopt=theta_adopt,
                        theta_reclaim=theta_reclaim,
                        prefill_caches=self.prefill_caches,
                    )

                gap_s = float(sess.traj.tool_gaps[req.turn_idx])
                sess.last_tool_gap_s = gap_s
                self._recent_gaps.append(gap_s)
                # Optional CONCUR turn-boundary pause
                pause_s = 0.0
                if getattr(self.policy, "pause_active", False):
                    pause_s = self.policy.should_pause_returning_turn(
                        next_k, sess.traj.num_turns, self._build_telemetry(t_now)
                    )
                next_t = t_now + gap_s + pause_s
                # Provide oracle/tool-gap hints for eviction ablations (§7.5)
                if req.prefill_id >= 0:
                    self.prefill_caches[req.prefill_id].set_ablation_hint(sess.sid, next_t, gap_s)
                sess.next_turn = next_k
                self._push_event(next_t, _EV_CALL_ARRIVE, (sess, next_k))
            else:
                # Session completed!
                sess.is_completed = True
                sess.is_resident = False
                sess.finish_time_s = t_now
                self._remove_resident(sess.sid)
                # Release lent unit of completed session immediately (no further turns)
                self.lent_mgr.remove_session(sess.sid)
                if req.prefill_id >= 0:
                    self.prefill_caches[req.prefill_id].set_ablation_hint(sess.sid, float("inf"), 999.0)

        # Freed decode KV can unblock decode_reserve_queue and parked admissions
        self._drain_decode_reserve_queue(t_now)
        if self.policy.parked_count() > 0:
            admitted = self.policy.dispatch_parked(self._build_telemetry(t_now))
            self._admit_sessions(admitted, t_now)
        if self.policy.allows_crossflow_borrow:
            self._try_crossflow_borrow(t_now)

    def _submit_call(self, sess: SessionState, turn_idx: int, t_now: float) -> None:
        if sess.is_terminated or sess.is_completed:
            return
        prompt_len = int(sess.traj.prompts[turn_idx])
        output_len = int(sess.traj.outputs[turn_idx])
        self._update_resident_context(sess, prompt_len)
        sess.in_flight_calls += 1

        req = CallRequest(
            session=sess,
            turn_idx=turn_idx,
            prompt_len=prompt_len,
            output_len=output_len,
            submit_time_s=t_now,
            rem_output=float(output_len),
            is_first_call=(turn_idx == 0 and not sess.is_warm_start),
        )
        req.reserved_kv = self._estimate_reserve_kv(req)

        if self.policy.uses_post_prefill_reservation:
            req.has_pre_prefill_res = False
            self._enqueue_prefill(req, t_now)
        else:
            req.has_pre_prefill_res = True
            d_id = self._try_acquire_decode_instance(req.reserved_kv)
            if d_id >= 0:
                d = self.decode_insts[d_id]
                d.reserved_pre_prefill_kv += req.reserved_kv
                d.reserved_pre_prefill_count += 1
                req.decode_id = d_id
                self._enqueue_prefill(req, t_now)
            else:
                self._q_seq += 1
                key = self.policy.engine_queue_key(sess.priority_key, req.submit_time_s, sess.sid)
                heapq.heappush(self.decode_reserve_queue, (key, self._q_seq, req))

    def _admit_sessions(self, admitted_ids: Sequence[int], t_now: float) -> None:
        for sid in admitted_ids:
            sess = self.sessions.get(sid)
            if sess is None or sess.is_terminated or sess.is_shed or sess.is_resident:
                continue
            sess.is_resident = True
            sess.admit_time_s = t_now
            sess.first_call_wait_s = max(0.0, t_now - sess.arrival_time_s)
            self._add_resident(sess)
            self._submit_call(sess, sess.start_turn, t_now)

    def _handle_terminate_burst(self, t_now: float) -> None:
        """Causal intervention (§3.3): immediately terminate all active short-burst sessions."""
        burst_sids = [sid for sid, s in self.sessions.items() if s.is_short_burst and not s.is_completed]
        for sid in burst_sids:
            s = self.sessions[sid]
            s.is_terminated = True
            s.is_resident = False
            self._remove_resident(sid)
            self.policy._parked.pop(sid, None)
            self.lent_mgr.remove_session(sid)
            for pc in self.prefill_caches:
                pc.remove_session(sid)

        # Clean decode instances of terminated burst sessions
        for d in self.decode_insts:
            finished = self._advance_decode(d, t_now)
            if finished:
                self._handle_decode_completions(d, finished, t_now)
            # Purge terminated burst sessions from decode running_heap and reclaim KV immediately
            kept_run: List[Tuple[float, int, CallRequest]] = []
            for target, hseq, req in d.running_heap:
                if req.session.is_terminated:
                    d.active_count = max(0, d.active_count - 1)
                    d.active_kv = max(0, d.active_kv - req.reserved_kv)
                else:
                    kept_run.append((target, hseq, req))
            heapq.heapify(kept_run)
            d.running_heap = kept_run
            # Clear idle pre-prefill reservations held by terminated burst sessions in prefill queues
            reclaimed_res = 0
            reclaimed_cnt = 0
            for p in range(self.deployment.n_prefill):
                kept = []
                for item in self.prefill_queues[p]:
                    req = item[2]
                    if req.session.is_terminated:
                        if req.has_pre_prefill_res and req.decode_id == d.idx:
                            reclaimed_res += req.reserved_kv
                            reclaimed_cnt += 1
                            req.has_pre_prefill_res = False
                    else:
                        kept.append(item)
                heapq.heapify(kept)
                self.prefill_queues[p] = kept
            d.reserved_pre_prefill_kv = max(0, d.reserved_pre_prefill_kv - reclaimed_res)
            d.reserved_pre_prefill_count = max(0, d.reserved_pre_prefill_count - reclaimed_cnt)
            self._schedule_next_decode_done(d, t_now)

        # Recompute queued prefill tokens & drain decode queue
        for p in range(self.deployment.n_prefill):
            self.prefill_queued_tokens[p] = sum(float(item[2].prompt_len) * 0.25 for item in self.prefill_queues[p])
            self._try_start_prefill(p, t_now)
        self._drain_decode_reserve_queue(t_now)

    def _handle_policy_switch(self, t_now: float) -> None:
        """Late policy activation (§7.7): switch controller mid-run inside trapped state."""
        if self.target_switch_policy is None:
            return
        old_parked = list(self.policy._parked.values())
        self.policy = self.target_switch_policy
        self.target_switch_policy = None

        # Update cache eviction policy across all prefill instances
        for pc in self.prefill_caches:
            pc.set_eviction_policy(self.policy.eviction_policy)

        # If switching to post-prefill reservation (BASIN), release premature idle
        # decode KV locks held by requests still waiting in prefill queues, and
        # move pre-prefill decode waiters directly into prefill queues.
        if self.policy.uses_post_prefill_reservation:
            for p in range(self.deployment.n_prefill):
                for _, _, req in self.prefill_queues[p]:
                    if req.has_pre_prefill_res and req.decode_id >= 0:
                        d = self.decode_insts[req.decode_id]
                        d.reserved_pre_prefill_kv = max(0, d.reserved_pre_prefill_kv - req.reserved_kv)
                        d.reserved_pre_prefill_count = max(0, d.reserved_pre_prefill_count - 1)
                        req.has_pre_prefill_res = False
                        req.decode_id = -1
            # Pre-prefill decode waiters can now enter prefill directly under post-prefill reservation
            still_post_wait: List[Tuple[Tuple[float, float, int], int, CallRequest]] = []
            to_enqueue: List[CallRequest] = []
            while self.decode_reserve_queue:
                item = heapq.heappop(self.decode_reserve_queue)
                req = item[2]
                if req.session.is_terminated:
                    continue
                if req.has_pre_prefill_res:
                    req.has_pre_prefill_res = False
                    to_enqueue.append(req)
                else:
                    still_post_wait.append(item)
            heapq.heapify(still_post_wait)
            self.decode_reserve_queue = still_post_wait
            for req in to_enqueue:
                self._enqueue_prefill(req, t_now)

        # Recompute fixed priorities for all active resident sessions
        for sess in self.residents.values():
            sess.priority_key = self.policy.compute_session_priority(
                sess.arrival_time_s, sess.predicted_peak
            )

        # Migrate any parked sessions
        for cand in old_parked:
            sess = self.sessions[cand.session_id]
            sess.priority_key = self.policy.compute_session_priority(
                sess.arrival_time_s, sess.predicted_peak
            )
            self.policy.enqueue_parked(
                ParkedCandidate(
                    session_id=sess.sid,
                    arrival_time_s=sess.arrival_time_s,
                    priority_key=sess.priority_key,
                    first_prompt_len=sess.traj.first_prompt_len,
                    predicted_peak=sess.predicted_peak,
                )
            )

        # Run an immediate control tick so BASIN engages admit/lend/order immediately
        telem = self._build_telemetry(t_now)
        admitted, shed_ids, next_dt = self.policy.on_control_tick(telem)
        self._prev_order_active = self.policy.order_active
        self._reheapify_engine_queues()
        for sid in shed_ids:
            if sid in self.sessions:
                self.sessions[sid].is_shed = True
        self._admit_sessions(admitted, t_now)
        self._push_event(t_now + next_dt, _EV_CONTROL_TICK, None)

    def _record_trace(self, t_now: float) -> None:
        w_over_c = self._res_cur_ctx_sum / max(1.0, self.deployment.c_prefill_total)
        n_burst = sum(1 for s in self.residents.values() if s.is_short_burst)
        n_base = len(self.residents) - n_burst

        # Window median TTFT & uncached prefill rate over trailing 60s
        cutoff = t_now - 60.0
        while self._recent_ttfts and self._recent_ttfts[0][0] < cutoff:
            self._recent_ttfts.popleft()
        while self._recent_uncached and self._recent_uncached[0][0] < cutoff:
            self._recent_uncached.popleft()

        med_ttft = float(np.median([x[1] for x in self._recent_ttfts])) if self._recent_ttfts else 0.15
        uncached_rate = sum(x[1] for x in self._recent_uncached) / 60.0

        idle_res_kv = sum(d.reserved_pre_prefill_kv for d in self.decode_insts)
        act_kv = sum(d.active_kv for d in self.decode_insts)
        d_tot = max(1.0, self.deployment.d_kv_total)

        self._trace.append(
            TracePoint(
                t_s=t_now,
                n_resident=len(self.residents),
                n_parked=self.policy.parked_count(),
                n_base_resident=n_base,
                n_burst_resident=n_burst,
                w_over_c=w_over_c,
                hit_rate=self._recent_hit_rate(t_now, window_s=60.0),
                window_median_ttft_s=med_ttft,
                uncached_tok_s=uncached_rate,
                idle_reserved_decode_frac=float(idle_res_kv) / d_tot,
                active_decode_kv_frac=float(act_kv) / d_tot,
                lent_kv_frac=float(self.lent_mgr.total_lent_tokens) / d_tot,
                admit_active=self.policy.admit_active,
                lend_active=self.policy.lend_active,
                order_active=self.policy.order_active,
            )
        )

    def run(self) -> SimulationMetrics:
        """Execute discrete-event simulation through ``sim_cfg.duration_s``."""
        pred_map = self.sim_cfg.predicted_peaks or {}

        # Initialize warm-start sessions & schedule all exogenous session arrivals
        for arr in self.arrivals:
            traj = arr.trajectory
            ref_lat = compute_unloaded_ref_latency(traj, self.deployment)
            w_hat = float(pred_map.get(traj.traj_id, traj.peak_context))
            prio = self.policy.compute_session_priority(arr.arrival_time_s, w_hat)
            init_ctx = int(traj.prompts[max(0, arr.start_turn - 1)]) if arr.is_warm_start else int(traj.first_prompt_len)

            sess = SessionState(
                sid=arr.session_id,
                traj=traj,
                arrival_time_s=arr.arrival_time_s,
                is_warm_start=arr.is_warm_start,
                is_short_burst=traj.is_short_burst,
                ref_latency_s=ref_lat,
                predicted_peak=w_hat,
                priority_key=prio,
                start_turn=arr.start_turn,
                next_turn=arr.start_turn,
                current_context=init_ctx,
            )
            self.sessions[sess.sid] = sess

            if arr.is_warm_start:
                # Warm-start sessions are immediately resident with pre-populated cache prefix
                sess.is_resident = True
                sess.admit_time_s = 0.0
                sess.first_call_wait_s = 0.0
                self._add_resident(sess)
                p_init = sess.sid % self.deployment.n_prefill
                sess.last_prefill_id = p_init
                if arr.start_turn > 0:
                    self.prefill_caches[p_init].insert_or_touch(
                        sid=sess.sid,
                        sys_group=traj.system_group,
                        sys_len=traj.system_prompt_len,
                        prompt_len=int(traj.prompts[arr.start_turn - 1]),
                        t_now=0.0,
                    )
                self._push_event(arr.initial_gap_s, _EV_CALL_ARRIVE, (sess, arr.start_turn))
            else:
                self._push_event(arr.arrival_time_s, _EV_SESSION_ARRIVE, sess)

        if self.residents:
            self._c_bar_ema = sum(s.current_context for s in self.residents.values()) / len(self.residents)

        # Schedule periodic control ticks, trace sampling, and optional interventions
        self._push_event(5.0, _EV_CONTROL_TICK, None)
        self._push_event(self.sim_cfg.trace_interval_s, _EV_TRACE_SAMPLE, None)
        if self.schedule.terminate_burst_at_s is not None:
            self._push_event(self.schedule.terminate_burst_at_s, _EV_TERMINATE_BURST, None)
        if self.schedule.switch_time_s is not None and self.target_switch_policy is not None:
            self._push_event(self.schedule.switch_time_s, _EV_POLICY_SWITCH, None)

        # Main discrete-event loop
        while self._heap:
            t_now, ev_type, _, payload = heapq.heappop(self._heap)
            if t_now > self.sim_cfg.duration_s + 1e-6:
                break

            if ev_type == _EV_SESSION_ARRIVE:
                sess = payload  # type: ignore[assignment]
                self._recent_arrivals.append(t_now)
                # Ensure priority computed with currently active policy (important if late switch occurred)
                sess.priority_key = self.policy.compute_session_priority(sess.arrival_time_s, sess.predicted_peak)
                cand = ParkedCandidate(
                    session_id=sess.sid,
                    arrival_time_s=sess.arrival_time_s,
                    priority_key=sess.priority_key,
                    first_prompt_len=sess.traj.first_prompt_len,
                    predicted_peak=sess.predicted_peak,
                )
                admitted = self.policy.on_session_arrive(cand, self._build_telemetry(t_now))
                self._admit_sessions(admitted, t_now)

            elif ev_type == _EV_CALL_ARRIVE:
                sess, turn_idx = payload  # type: ignore[misc]
                self._submit_call(sess, turn_idx, t_now)

            elif ev_type == _EV_PREFILL_DONE:
                p, req = payload  # type: ignore[misc]
                self.prefill_busy[p] = False
                self.prefill_current[p] = None
                self._finish_prefill_common(p, req, t_now)
                self._try_start_prefill(p, t_now)
                if self.policy.allows_crossflow_borrow:
                    self._try_crossflow_borrow(t_now)

            elif ev_type == _EV_CROSSFLOW_DONE:
                d_idx, p_orig, req = payload  # type: ignore[misc]
                d = self.decode_insts[d_idx]
                finished = self._advance_decode(d, t_now)
                d.borrowing_req = None
                d.borrow_itl_adder_ms = 0.0
                if finished:
                    self._handle_decode_completions(d, finished, t_now)
                self._schedule_next_decode_done(d, t_now)
                self._finish_prefill_common(p_orig, req, t_now)
                if self.policy.allows_crossflow_borrow:
                    self._try_crossflow_borrow(t_now)

            elif ev_type == _EV_XFER_DONE:
                d_idx, req = payload  # type: ignore[misc]
                d = self.decode_insts[d_idx]
                d.transferring_kv = max(0, d.transferring_kv - req.reserved_kv)
                d.transferring_count = max(0, d.transferring_count - 1)
                req.in_xfer = False
                if req.session.is_terminated:
                    self._drain_decode_reserve_queue(t_now)
                else:
                    self._start_decode_request(d, req, t_now)

            elif ev_type == _EV_DECODE_DONE:
                d_idx, gen = payload  # type: ignore[misc]
                d = self.decode_insts[d_idx]
                if gen != d.event_gen:
                    continue
                finished = self._advance_decode(d, t_now)
                if finished:
                    self._handle_decode_completions(d, finished, t_now)
                self._schedule_next_decode_done(d, t_now)

            elif ev_type == _EV_CONTROL_TICK:
                telem = self._build_telemetry(t_now, refresh_median_gap=True)
                admitted, shed_ids, next_dt = self.policy.on_control_tick(telem)
                if self.policy.order_active != self._prev_order_active:
                    self._prev_order_active = self.policy.order_active
                    self._reheapify_engine_queues()
                for sid in shed_ids:
                    if sid in self.sessions:
                        self.sessions[sid].is_shed = True
                self._admit_sessions(admitted, t_now)
                self._push_event(t_now + next_dt, _EV_CONTROL_TICK, None)

            elif ev_type == _EV_TRACE_SAMPLE:
                self._record_trace(t_now)
                self._push_event(t_now + self.sim_cfg.trace_interval_s, _EV_TRACE_SAMPLE, None)

            elif ev_type == _EV_TERMINATE_BURST:
                self._handle_terminate_burst(t_now)

            elif ev_type == _EV_POLICY_SWITCH:
                self._handle_policy_switch(t_now)

        return self._compute_metrics()

    def _compute_metrics(self) -> SimulationMetrics:
        """Compute exact §7.1 metrics and §7.2 20-minute window run-state classification."""
        cfg = self.sim_cfg
        eval_sessions = [
            s
            for s in self.sessions.values()
            if (not s.is_warm_start)
            and (not s.is_short_burst)
            and (cfg.eval_start_s <= s.arrival_time_s <= cfg.eval_end_s)
        ]

        n_eval = len(eval_sessions)
        completed = [s for s in eval_sessions if s.is_completed]
        shed = [s for s in eval_sessions if s.is_shed]

        good_count = 0
        itl_viol_count = 0
        slowdowns: List[float] = []
        first_waits: List[float] = []

        for s in eval_sessions:
            if s.first_call_wait_s is not None:
                first_waits.append(s.first_call_wait_s)
            elif not s.is_shed:
                # Never started by simulation end
                first_waits.append(cfg.duration_s - s.arrival_time_s)

        for s in completed:
            assert s.finish_time_s is not None
            sd = (s.finish_time_s - s.arrival_time_s) / max(1e-3, s.ref_latency_s)
            slowdowns.append(sd)
            itl_ok_frac = s.slo_ok_steps / max(1e-6, s.total_decode_steps)
            if itl_ok_frac < cfg.itl_ok_frac_slo:
                itl_viol_count += 1
            if sd <= cfg.slowdown_slo and itl_ok_frac >= cfg.itl_ok_frac_slo:
                good_count += 1

        eval_hours = max(1e-6, (cfg.eval_end_s - cfg.eval_start_s) / 3600.0)
        goodput = good_count / eval_hours
        comp_frac = len(completed) / max(1, n_eval)
        shed_frac = len(shed) / max(1, n_eval)
        itl_viol_frac = itl_viol_count / max(1, len(completed))

        call_t = np.asarray(self._rec_t, dtype=np.float64)
        call_hit = np.asarray(self._rec_hit, dtype=np.float64)
        call_woc = np.asarray(self._rec_w_over_c, dtype=np.float64)
        call_unc = np.asarray(self._rec_uncached, dtype=np.float64)
        call_ttft = np.asarray(self._rec_ttft, dtype=np.float64)
        ttft_t = np.asarray(self._rec_ttft_t, dtype=np.float64)

        med_ttft = float(np.median(call_ttft)) if call_ttft.size else 0.0
        p90_ttft = float(np.percentile(call_ttft, 90)) if call_ttft.size else 0.0
        med_wait = float(np.median(first_waits)) if first_waits else 0.0
        p90_wait = float(np.percentile(first_waits, 90)) if first_waits else 0.0
        p99_wait = float(np.percentile(first_waits, 99)) if first_waits else 0.0
        if slowdowns:
            med_sd = float(np.median(slowdowns))
        elif eval_sessions:
            med_sd = float(
                np.median([(cfg.duration_s - s.arrival_time_s) / max(1e-3, s.ref_latency_s) for s in eval_sessions])
            )
        else:
            med_sd = 0.0

        # L_late (§4): max 2-minute window median TTFT in final 30 minutes
        late_start = max(0.0, cfg.duration_s - cfg.late_window_s)
        l_late = 0.0
        for b_start in np.arange(late_start, cfg.duration_s, 120.0):
            mask = (ttft_t >= b_start) & (ttft_t < b_start + 120.0)
            if np.any(mask):
                l_late = max(l_late, float(np.median(call_ttft[mask])))

        # Hit rate summaries
        mean_hit = float(np.mean(call_hit)) if call_hit.size else 1.0
        pre_mask = call_t < 900.0
        pre_hit = float(np.mean(call_hit[pre_mask])) if np.any(pre_mask) else mean_hit
        final_mask = call_t >= max(0.0, cfg.duration_s - 1200.0)
        final_hit = float(np.mean(call_hit[final_mask])) if np.any(final_mask) else mean_hit

        # Trace summaries
        if self._trace:
            min_win_hit = min(tp.hit_rate for tp in self._trace)
            peak_unc_s = max(tp.uncached_tok_s for tp in self._trace)
            healthy_traces = [
                tp.uncached_tok_s
                for tp in self._trace
                if tp.t_s < 900.0 and tp.hit_rate >= 0.93 and tp.uncached_tok_s > 0.0
            ]
            if not healthy_traces:
                healthy_traces = [tp.uncached_tok_s for tp in self._trace if tp.t_s < 900.0 and tp.uncached_tok_s > 0.0]
            mean_healthy_unc = float(np.percentile(healthy_traces, 30)) if healthy_traces else peak_unc_s
            peak_idle_res = max(tp.idle_reserved_decode_frac for tp in self._trace)
            late_idle_traces = [tp.idle_reserved_decode_frac for tp in self._trace if tp.t_s >= late_start]
            mean_late_idle_res = float(np.mean(late_idle_traces)) if late_idle_traces else 0.0
        else:
            min_win_hit = mean_hit
            peak_unc_s = 0.0
            mean_healthy_unc = 0.0
            peak_idle_res = 0.0
            mean_late_idle_res = 0.0

        # Exact §7.2 20-minute window run-state classifier (final two 20-min windows W_-2, W_-1)
        run_label, win_diag = self._classify_run_state(
            call_t=call_t,
            call_hit=call_hit,
            ttft_t=ttft_t,
            call_ttft=call_ttft,
            pre_hit=pre_hit,
        )

        return SimulationMetrics(
            policy_name=self.policy.name,
            deployment_name=self.deployment.display_name,
            seed=cfg.seed,
            run_label=run_label,
            goodput_sess_per_h=goodput,
            completion_frac=comp_frac,
            shed_frac=shed_frac,
            itl_violation_frac=itl_viol_frac,
            median_ttft_s=med_ttft,
            p90_ttft_s=p90_ttft,
            median_first_call_wait_s=med_wait,
            p90_first_call_wait_s=p90_wait,
            p99_first_call_wait_s=p99_wait,
            median_slowdown=med_sd,
            l_late_s=l_late,
            mean_hit_rate=mean_hit,
            pre_trigger_hit_rate=pre_hit,
            final_hit_rate=final_hit,
            min_window_hit_rate=min_win_hit,
            peak_uncached_tok_s=peak_unc_s,
            mean_healthy_uncached_tok_s=mean_healthy_unc,
            peak_idle_reserved_decode_frac=peak_idle_res,
            mean_late_idle_reserved_decode_frac=mean_late_idle_res,
            eval_sessions_count=n_eval,
            completed_eval_sessions=len(completed),
            good_eval_sessions=good_count,
            shed_eval_sessions=len(shed),
            trace=self._trace,
            call_w_over_c=call_woc,
            call_hit_rate=call_hit,
            call_time_s=call_t,
            call_ttft_s=call_ttft,
            call_ttft_time_s=ttft_t,
            call_uncached_tok=call_unc,
            window_diagnostics=win_diag,
        )

    def _classify_run_state(
        self,
        call_t: np.ndarray,
        call_hit: np.ndarray,
        ttft_t: np.ndarray,
        call_ttft: np.ndarray,
        pre_hit: float,
    ) -> Tuple[RunLabel, Dict[str, float]]:
        """Exact §7.2 20-minute window run-state classifier."""
        dur = self.sim_cfg.duration_s
        w_len = 1200.0
        w2_start, w2_end = max(0.0, dur - 2.0 * w_len), max(0.0, dur - w_len)
        w1_start, w1_end = w2_end, dur

        def eval_win(t0: float, t1: float) -> Tuple[bool, float, float, float, float, float]:
            t_mask = (ttft_t >= t0) & (ttft_t < t1)
            med_ttft = float(np.median(call_ttft[t_mask])) if np.any(t_mask) else 0.0

            h_mask = (call_t >= t0) & (call_t < t1)
            mean_h = float(np.mean(call_hit[h_mask])) if np.any(h_mask) else pre_hit

            win_sess = [
                s
                for s in self.sessions.values()
                if (not s.is_warm_start) and (not s.is_short_burst) and (t0 <= s.arrival_time_s < t1)
            ]
            if win_sess:
                waits = [
                    s.first_call_wait_s if s.first_call_wait_s is not None else (dur - s.arrival_time_s)
                    for s in win_sess
                ]
                med_wait = float(np.median(waits))
                never_started = sum(1 for s in win_sess if s.admit_time_s is None) / len(win_sess)
            else:
                med_wait = 0.0
                never_started = 0.0

            degraded = (med_ttft > 5.0) or (med_wait > 300.0) or (never_started >= 0.25)
            score = max(med_ttft / 5.0, med_wait / 300.0, never_started / 0.25)
            return degraded, score, mean_h, med_ttft, med_wait, never_started

        deg2, score2, h2, ttft2, wait2, ns2 = eval_win(w2_start, w2_end)
        deg1, score1, h1, ttft1, wait1, ns1 = eval_win(w1_start, w1_end)

        improved = score1 <= 0.75 * max(1e-6, score2)
        cache_collapsed = (h2 <= pre_hit - 0.10) and (h1 <= pre_hit - 0.10)

        if deg2 and deg1 and (not improved):
            label: RunLabel = "trapped" if cache_collapsed else "overloaded"
        elif deg2 and ((not deg1) or improved):
            label = "recovering"
        elif deg1:
            # Degraded only in final window
            label = "trapped" if cache_collapsed else "overloaded"
        else:
            label = "healthy"

        diag = {
            "pre_hit": pre_hit,
            "w2_hit": h2,
            "w1_hit": h1,
            "w2_med_ttft_s": ttft2,
            "w1_med_ttft_s": ttft1,
            "w2_med_wait_s": wait2,
            "w1_med_wait_s": wait1,
            "w2_never_started": ns2,
            "w1_never_started": ns1,
            "w2_score": score2,
            "w1_score": score1,
        }
        return label, diag


def estimate_warm_start_count(
    deployment: DeploymentConfig,
    corpus: Sequence[Trajectory],
    initial_rate_per_min: float,
) -> int:
    """Estimate steady-state healthy active population N_0 = lambda * T_healthy."""
    if initial_rate_per_min <= 0.0:
        return 0
    # Sample up to 40 trajectories to estimate unloaded + mild-batch lifetime
    sample = corpus[: min(40, len(corpus))]
    mean_ref_s = float(np.mean([compute_unloaded_ref_latency(t, deployment) for t in sample]))
    # Mild load adds ~25% decode batching latency
    t_healthy_s = 1.25 * mean_ref_s
    return max(1, int(round((initial_rate_per_min / 60.0) * t_healthy_s)))


def run_simulation(
    deployment: DeploymentConfig,
    policy_name: str,
    schedule: ArrivalSchedule,
    sim_cfg: SimConfig,
    corpus: Sequence[Trajectory],
    basin_cfg: Optional[BasinConfig] = None,
    short_burst_corpus: Optional[Sequence[Trajectory]] = None,
) -> SimulationMetrics:
    """High-level helper to construct policy, arrivals, and run a simulation."""
    if schedule.nhpp_bin_rates_per_min is not None and len(schedule.nhpp_bin_rates_per_min) > 0:
        init_rate = schedule.nhpp_bin_rates_per_min[0]
    elif schedule.segments:
        init_rate = schedule.segments[0].rate_per_min
    else:
        init_rate = 0.0

    n_warm = (
        sim_cfg.warm_start_sessions
        if sim_cfg.warm_start_sessions is not None
        else estimate_warm_start_count(deployment, corpus, init_rate)
    )
    arrivals = generate_arrivals(
        corpus=corpus,
        schedule=schedule,
        duration_s=sim_cfg.duration_s,
        seed=sim_cfg.seed,
        short_burst_corpus=short_burst_corpus,
        warm_start_count=n_warm,
    )

    if schedule.switch_time_s is not None and schedule.initial_policy_name is not None:
        init_pol = make_policy(schedule.initial_policy_name, deployment, basin_cfg=basin_cfg)
        target_pol = make_policy(policy_name, deployment, basin_cfg=basin_cfg)
        sim = ServingSimulator(
            deployment=deployment,
            policy=init_pol,
            sim_cfg=sim_cfg,
            arrivals=arrivals,
            schedule=schedule,
            target_switch_policy=target_pol,
        )
    else:
        pol = make_policy(policy_name, deployment, basin_cfg=basin_cfg)
        sim = ServingSimulator(
            deployment=deployment,
            policy=pol,
            sim_cfg=sim_cfg,
            arrivals=arrivals,
            schedule=schedule,
        )
    return sim.run()


def profile_deployment_offline(
    deployment: DeploymentConfig,
    corpus: Sequence[Trajectory],
    seeds: Sequence[int] = (101, 102, 103),
) -> Tuple[float, float]:
    """Offline stepped load ramp profiling (§6.5) returning (lambda_c_per_min, kappa_q25).

    Sweeps offered load across short ramp segments under HiCache to empirically
    measure maximum sustainable departure rate lambda_c and the lower-quartile
    cliff scale kappa by least-squares fit against h_ref((W/C) / kappa).
    """
    from .fluid_model import FluidParams, analyze_equilibria

    st = corpus_summary_stats(corpus)
    fp = FluidParams.from_deployment(deployment, corpus_stats=st)
    eq = analyze_equilibria(fp)
    d_est = max(2.0, eq.d_star_per_min)

    kappas: List[float] = []
    lam_cs: List[float] = []

    # 7 stepped load levels spanning 0.40x to 1.24x fluid D* for accurate lambda_c & kappa
    step_factors = (0.40, 0.54, 0.68, 0.82, 0.96, 1.10, 1.24)
    step_dur_s = 600.0  # 10 min per step => 70 min total ramp
    total_dur_s = step_dur_s * len(step_factors)

    for sd in seeds:
        segs = tuple(
            RateSegment(i * step_dur_s, (i + 1) * step_dur_s, d_est * fac)
            for i, fac in enumerate(step_factors)
        )
        sched = ArrivalSchedule(segments=segs, trigger_end_s=total_dur_s)
        scfg = SimConfig(duration_s=total_dur_s, eval_start_s=0.0, eval_end_s=total_dur_s, seed=sd)
        res = run_simulation(deployment, "HiCache", sched, scfg, corpus)

        # Measure empirical max session completion rate across 10-min bins
        # Proxy via sustainable offered rate before hit rate drops below 0.78 and TTFT exceeds 3s
        sustained = d_est * step_factors[0]
        for i, fac in enumerate(step_factors):
            t0, t1 = i * step_dur_s + 240.0, (i + 1) * step_dur_s
            mask = (res.call_time_s >= t0) & (res.call_time_s < t1)
            if np.any(mask):
                h_step = float(np.mean(res.call_hit_rate[mask]))
                t_mask = (res.call_ttft_time_s >= t0) & (res.call_ttft_time_s < t1)
                t_med = float(np.median(res.call_ttft_s[t_mask])) if np.any(t_mask) else 0.2
                if h_step >= 0.78 and t_med < 3.5:
                    sustained = d_est * fac
        lam_cs.append(sustained)

        # Fit kappa minimizing squared error between observed (W/C, h) and h_ref((W/C)/kappa)
        woc = res.call_w_over_c
        hr = res.call_hit_rate
        if woc.size >= 40:
            # Bin into 20 quantiles of W/C to avoid sample weighting bias
            bins = np.linspace(0.3, min(4.0, float(np.percentile(woc, 98))), 18)
            bx, by = [], []
            for j in range(len(bins) - 1):
                m = (woc >= bins[j]) & (woc < bins[j + 1])
                if np.sum(m) >= 5:
                    bx.append(float(np.median(woc[m])))
                    by.append(float(np.median(hr[m])))
            if len(bx) >= 4 and (max(by) - min(by)) >= 0.15:
                bx_arr = np.asarray(bx)
                by_arr = np.asarray(by)
                cand_kappas = np.linspace(0.45, 1.55, 111)
                errs = [float(np.mean((hit_rate_curve(bx_arr, kappa=k) - by_arr) ** 2)) for k in cand_kappas]
                kappas.append(float(cand_kappas[int(np.argmin(errs))]))
            else:
                kappas.append(1.0)
        else:
            kappas.append(1.0)

    # Lower quartile (25th percentile) across ramps per §6.5
    kappa_q25 = float(np.percentile(kappas, 25))
    lam_c = float(np.median(lam_cs))
    return lam_c, kappa_q25
