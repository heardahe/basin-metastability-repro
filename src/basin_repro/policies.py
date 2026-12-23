"""Scheduling, admission, lending, and shedding controllers (§6–§7).

Implements:
  - BASIN (exact Algorithm 1) and BASIN-Arrival (`prior`)
  - All 6 competing baselines: HiCache, CONCUR, ThunderAgent, Continuum,
    Crossflow, Composition
  - All mechanism, budget, and priority ablations from §7.8–§7.9
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .config import BasinConfig, DeploymentConfig, EvictionPolicy


@dataclass
class TelemetrySnapshot:
    """Gateway telemetry read on every control tick (§6.1, Algorithm 1 Line 1)."""

    t_now: float
    q_p_tokens: float           # Outstanding queued prefill tokens across prefill instances
    q_p_wait_est_s: float       # Estimated prefill queue wait (q_p_tokens / mu_p_total)
    q_d_count: int              # Requests waiting for decode KV reservation
    hit_rate: float             # Recent-window prefix hit rate h in [0, 1]
    n_resident: int             # Active resident sessions (including tool-idle)
    c_bar: float                # EMA-smoothed mean active-session context (tokens)
    lambda_bar_per_min: float   # Smoothed long-run session arrival rate (sess/min)
    decode_kv_used: float       # Active + reserved + queued decode KV (tokens)
    decode_kv_occ: float        # decode_kv_used / D_KV_total
    held_lent_tokens: float     # Current decode-lent prefix tokens held
    resident_current_ctx_sum: float   # Sum of current contexts of resident sessions
    resident_pred_peak_sum: float     # Sum of predicted peak contexts of resident sessions
    median_tool_gap_s: float    # Recent median observed tool gap (for Continuum TTL)


@dataclass
class ParkedCandidate:
    """Handle to a parked session awaiting admission."""

    session_id: int
    arrival_time_s: float
    priority_key: float
    first_prompt_len: int
    predicted_peak: float


class BasePolicy:
    """Abstract interface shared by BASIN and all competing baselines."""

    name: str = "Base"
    uses_post_prefill_reservation: bool = False
    allows_crossflow_borrow: bool = False
    eviction_policy: EvictionPolicy = "lru"

    def __init__(self, deployment: DeploymentConfig) -> None:
        self.deployment = deployment
        # Parked sessions stored by session_id for O(1) lookup + lazy heap dispatch
        self._parked: Dict[int, ParkedCandidate] = {}
        self._parked_heap: List[Tuple[float, int]] = []
        self.shed_count: int = 0
        self.admit_active: bool = False
        self.lend_active: bool = False
        self.order_active: bool = False

    def compute_session_priority(
        self,
        arrival_time_s: float,
        predicted_peak: float,
    ) -> float:
        """Compute immutable per-session priority key (lower = higher priority)."""
        return arrival_time_s

    def engine_queue_key(
        self,
        session_priority: float,
        call_enqueue_time_s: float,
        session_id: int,
    ) -> Tuple[float, float, int]:
        """Priority tuple for prefill and decode-memory engine queues."""
        if self.order_active:
            return (session_priority, call_enqueue_time_s, session_id)
        return (call_enqueue_time_s, session_priority, session_id)

    def should_pause_returning_turn(
        self,
        turn_idx: int,
        num_turns: int,
        telemetry: TelemetrySnapshot,
    ) -> float:
        """Return optional turn-boundary pause delay (s) (used by CONCUR)."""
        return 0.0

    def ttl_pin_duration_s(self, recent_median_gap_s: float) -> float:
        """Return Continuum TTL pin window (s); 0.0 when TTL pinning is disabled."""
        return 0.0

    def allows_lending(self) -> bool:
        return self.lend_active

    def lending_params(self) -> Tuple[float, float, float]:
        """Return (phi, theta_adopt, theta_reclaim)."""
        return (0.0, 0.20, 0.10)

    def parked_count(self) -> int:
        return len(self._parked)

    def enqueue_parked(self, cand: ParkedCandidate) -> None:
        self._parked[cand.session_id] = cand
        heapq.heappush(self._parked_heap, (cand.priority_key, cand.session_id))

    def _peek_best_parked(self) -> Optional[ParkedCandidate]:
        while self._parked_heap:
            prio, sid = self._parked_heap[0]
            cand = self._parked.get(sid)
            if cand is not None and cand.priority_key == prio:
                return cand
            heapq.heappop(self._parked_heap)
        return None

    def _pop_best_parked(self) -> Optional[ParkedCandidate]:
        while self._parked_heap:
            prio, sid = heapq.heappop(self._parked_heap)
            cand = self._parked.get(sid)
            if cand is not None and cand.priority_key == prio:
                del self._parked[sid]
                return cand
        return None

    def _pop_worst_parked(self) -> Optional[ParkedCandidate]:
        if not self._parked:
            return None
        worst_sid = max(self._parked.keys(), key=lambda s: (self._parked[s].priority_key, s))
        return self._parked.pop(worst_sid)

    def on_session_arrive(
        self,
        cand: ParkedCandidate,
        telemetry: TelemetrySnapshot,
    ) -> List[int]:
        """Handle a new session arrival; return list of session_ids admitted immediately."""
        self.enqueue_parked(cand)
        return self.dispatch_parked(telemetry)

    def dispatch_parked(self, telemetry: TelemetrySnapshot) -> List[int]:
        """Return session_ids to admit now under current policy constraints."""
        admitted: List[int] = []
        while True:
            cand = self._pop_best_parked()
            if cand is None:
                break
            admitted.append(cand.session_id)
        return admitted

    def on_control_tick(
        self,
        telemetry: TelemetrySnapshot,
    ) -> Tuple[List[int], List[int], float]:
        """Periodic control tick.

        Returns:
            (admitted_session_ids, shed_session_ids, next_tick_interval_s)
        """
        admitted = self.dispatch_parked(telemetry)
        return admitted, [], 30.0


# ---------------------------------------------------------------------------
# Baseline 1: HiCache (FCFS, no admission, inclusive host tier, pre-prefill)
# ---------------------------------------------------------------------------
class HiCachePolicy(BasePolicy):
    name = "HiCache"
    uses_post_prefill_reservation = False
    allows_crossflow_borrow = False
    eviction_policy: EvictionPolicy = "lru"

    def __init__(self, deployment: DeploymentConfig, eviction_policy: EvictionPolicy = "lru") -> None:
        super().__init__(deployment)
        self.eviction_policy = eviction_policy


# ---------------------------------------------------------------------------
# Baseline 2: CONCUR (decode-KV & hit-rate AIMD concurrency cap + turn pausing)
# ---------------------------------------------------------------------------
class ConcurPolicy(BasePolicy):
    name = "CONCUR"
    uses_post_prefill_reservation = False
    allows_crossflow_borrow = False
    eviction_policy: EvictionPolicy = "lru"

    def __init__(self, deployment: DeploymentConfig) -> None:
        super().__init__(deployment)
        # Initialize AIMD concurrency cap generously above typical healthy population
        est_init = max(24, int(deployment.d_kv_total / 18_000.0))
        self.n_max: int = est_init
        self.n_max_upper: int = max(est_init * 4, 256)
        self.pause_active: bool = False
        self.hit_threshold: float = 0.70  # Raised from 0.2 per §7.1

    def should_pause_returning_turn(
        self,
        turn_idx: int,
        num_turns: int,
        telemetry: TelemetrySnapshot,
    ) -> float:
        if not self.pause_active:
            return 0.0
        # Delay low-progress sessions at turn boundary while decode KV is saturated
        progress = turn_idx / max(1, num_turns)
        if progress < 0.4:
            return 8.0
        return 0.0

    def dispatch_parked(self, telemetry: TelemetrySnapshot) -> List[int]:
        admitted: List[int] = []
        n_res = telemetry.n_resident
        while self._parked:
            if n_res < self.n_max or n_res == 0:
                cand = self._pop_best_parked()
                if cand is None:
                    break
                admitted.append(cand.session_id)
                n_res += 1
            else:
                break
        return admitted

    def on_control_tick(
        self,
        telemetry: TelemetrySnapshot,
    ) -> Tuple[List[int], List[int], float]:
        occ = telemetry.decode_kv_occ
        h = telemetry.hit_rate
        if occ > 0.85 or h < self.hit_threshold:
            self.n_max = max(4, int(math.floor(0.75 * self.n_max)))
            self.pause_active = occ > 0.85
            self.admit_active = True
        else:
            self.pause_active = False
            if self._parked and occ < 0.70 and h >= 0.75:
                self.n_max = min(self.n_max_upper, self.n_max + 2)
            elif not self._parked and occ < 0.65 and h >= 0.85:
                self.n_max = min(self.n_max_upper, self.n_max + 4)
            self.admit_active = len(self._parked) > 0
        admitted = self.dispatch_parked(telemetry)
        return admitted, [], 5.0


# ---------------------------------------------------------------------------
# Baseline 3: ThunderAgent (fixed footprint bound sum c_j <= max(C_G, C_H))
# ---------------------------------------------------------------------------
class ThunderAgentPolicy(BasePolicy):
    name = "ThunderAgent"
    uses_post_prefill_reservation = False
    allows_crossflow_borrow = False
    eviction_policy: EvictionPolicy = "lru"

    def __init__(self, deployment: DeploymentConfig) -> None:
        super().__init__(deployment)
        self.footprint_bound: float = deployment.c_prefill_total

    def dispatch_parked(self, telemetry: TelemetrySnapshot) -> List[int]:
        admitted: List[int] = []
        res_ctx = telemetry.resident_current_ctx_sum
        n_res = telemetry.n_resident
        while self._parked:
            cand = self._peek_best_parked()
            if cand is None:
                break
            if n_res == 0 or (res_ctx + float(cand.first_prompt_len)) <= self.footprint_bound:
                self._pop_best_parked()
                admitted.append(cand.session_id)
                res_ctx += float(cand.first_prompt_len)
                n_res += 1
            else:
                break
        self.admit_active = len(self._parked) > 0
        return admitted

    def on_control_tick(
        self,
        telemetry: TelemetrySnapshot,
    ) -> Tuple[List[int], List[int], float]:
        admitted = self.dispatch_parked(telemetry)
        return admitted, [], 5.0


# ---------------------------------------------------------------------------
# Baseline 4: Continuum (arrival-time session priority + KV TTL pinning)
# ---------------------------------------------------------------------------
class ContinuumPolicy(BasePolicy):
    name = "Continuum"
    uses_post_prefill_reservation = False
    allows_crossflow_borrow = False
    eviction_policy: EvictionPolicy = "ttl_pin"

    def __init__(self, deployment: DeploymentConfig) -> None:
        super().__init__(deployment)
        self.order_active = True

    def ttl_pin_duration_s(self, recent_median_gap_s: float) -> float:
        return min(30.0, max(1.0, 2.0 * recent_median_gap_s))


# ---------------------------------------------------------------------------
# Baseline 5: Crossflow (FCFS + elastic prefill chunk borrowing on decode GPUs)
# ---------------------------------------------------------------------------
class CrossflowPolicy(BasePolicy):
    name = "Crossflow"
    uses_post_prefill_reservation = False
    allows_crossflow_borrow = True
    eviction_policy: EvictionPolicy = "lru"


# ---------------------------------------------------------------------------
# Baseline 6: Composition (Continuum + ThunderAgent + Crossflow)
# ---------------------------------------------------------------------------
class CompositionPolicy(BasePolicy):
    name = "Composition"
    uses_post_prefill_reservation = False
    allows_crossflow_borrow = True
    eviction_policy: EvictionPolicy = "ttl_pin"

    def __init__(self, deployment: DeploymentConfig) -> None:
        super().__init__(deployment)
        self.order_active = True
        self.footprint_bound: float = deployment.c_prefill_total

    def ttl_pin_duration_s(self, recent_median_gap_s: float) -> float:
        return min(30.0, max(1.0, 2.0 * recent_median_gap_s))

    def dispatch_parked(self, telemetry: TelemetrySnapshot) -> List[int]:
        admitted: List[int] = []
        res_ctx = telemetry.resident_current_ctx_sum
        n_res = telemetry.n_resident
        while self._parked:
            cand = self._peek_best_parked()
            if cand is None:
                break
            if n_res == 0 or (res_ctx + float(cand.first_prompt_len)) <= self.footprint_bound:
                self._pop_best_parked()
                admitted.append(cand.session_id)
                res_ctx += float(cand.first_prompt_len)
                n_res += 1
            else:
                break
        self.admit_active = len(self._parked) > 0
        return admitted

    def on_control_tick(
        self,
        telemetry: TelemetrySnapshot,
    ) -> Tuple[List[int], List[int], float]:
        admitted = self.dispatch_parked(telemetry)
        return admitted, [], 5.0


# ---------------------------------------------------------------------------
# BASIN Controller (Exact Algorithm 1 + BASIN-Arrival + All §7.8–§7.9 Ablations)
# ---------------------------------------------------------------------------
class BasinPolicy(BasePolicy):
    """Exact implementation of BASIN Algorithm 1 (§6.1–§6.6) with ablation flags."""

    def __init__(
        self,
        deployment: DeploymentConfig,
        cfg: BasinConfig,
        name: str = "BASIN",
    ) -> None:
        super().__init__(deployment)
        self.name = name
        self.cfg = cfg
        self.uses_post_prefill_reservation = cfg.post_prefill_reservation
        self.allows_crossflow_borrow = False
        self.eviction_policy = cfg.eviction_policy

        # Algorithm 1 state variables
        self.admit_active: bool = bool(cfg.always_on and cfg.enable_admission)
        self.lend_active: bool = bool(cfg.always_on and cfg.enable_lending)
        self.order_active: bool = bool(cfg.always_on and cfg.enable_priority_order)
        self.budget_b: float = float("inf")
        self.plateau: float = 0.94
        self.l_ema: float = 0.0

        self._clear_since: Dict[str, Optional[float]] = {
            "admit": None,
            "lend": None,
            "order": None,
        }
        self._backlog_since: Optional[float] = None
        self._last_tick_t: Optional[float] = None
        self._last_shed_t: float = -1e9

        if cfg.always_on and cfg.enable_admission:
            c_pref = deployment.c_prefill_total
            w_c0 = cfg.kappa * cfg.x_k * c_pref
            self.budget_b = w_c0 * cfg.m if cfg.cliff_only_bound else min(cfg.m * w_c0, c_pref)

    def compute_session_priority(
        self,
        arrival_time_s: float,
        predicted_peak: float,
    ) -> float:
        if not self.cfg.enable_priority_order:
            return arrival_time_s
        if not self.cfg.use_predicted_peak:
            # BASIN-Arrival (`prior`): arrival-time priority p_i = a_i
            return arrival_time_s
        return arrival_time_s + (predicted_peak / max(1e-6, self.cfg.r))

    def lending_params(self) -> Tuple[float, float, float]:
        if not self.cfg.enable_lending:
            return (0.0, self.cfg.theta_adopt, self.cfg.theta_reclaim)
        return (self.cfg.phi, self.cfg.theta_adopt, self.cfg.theta_reclaim)

    def _update_with_cooldown(self, key: str, want: bool, current: bool, t_now: float) -> bool:
        if want:
            self._clear_since[key] = None
            return True
        if not current:
            self._clear_since[key] = None
            return False
        cs = self._clear_since[key]
        if cs is None:
            self._clear_since[key] = t_now
            return True
        if (t_now - cs) >= self.cfg.t_cool_s:
            self._clear_since[key] = None
            return False
        return True

    def dispatch_parked(self, telemetry: TelemetrySnapshot) -> List[int]:
        """Algorithm 1 Line 16: dispatch parked sessions in priority order within budget B."""
        admitted: List[int] = []
        if not self._parked:
            return admitted
        if not self.cfg.enable_admission or not math.isfinite(self.budget_b):
            while self._parked:
                cand = self._pop_best_parked()
                if cand is None:
                    break
                admitted.append(cand.session_id)
            return admitted

        res_sum = (
            telemetry.resident_pred_peak_sum
            if self.cfg.use_predicted_peak
            else telemetry.resident_current_ctx_sum
        )
        n_res = telemetry.n_resident

        while self._parked:
            cand = self._peek_best_parked()
            if cand is None:
                break
            cand_cost = cand.predicted_peak if self.cfg.use_predicted_peak else float(cand.first_prompt_len)
            if n_res == 0 or (res_sum + cand_cost) <= self.budget_b:
                self._pop_best_parked()
                admitted.append(cand.session_id)
                res_sum += cand_cost
                n_res += 1
            else:
                break
        return admitted

    def on_control_tick(
        self,
        telemetry: TelemetrySnapshot,
    ) -> Tuple[List[int], List[int], float]:
        """Execute one complete tick of Algorithm 1 (Lines 1–18)."""
        cfg = self.cfg
        t_now = telemetry.t_now
        dt = (t_now - self._last_tick_t) if self._last_tick_t is not None else cfg.delta_fast_s
        self._last_tick_t = t_now

        # --- Line 1–2: Working-set demand signal W = N * c_bar ---
        w_live = telemetry.n_resident * telemetry.c_bar
        h = telemetry.hit_rate
        c_g = self.deployment.c_gpu_total
        c_h = self.deployment.c_host_total
        d_kv = self.deployment.d_kv_total
        c_prefill = max(c_g, c_h)

        # --- Lines 3–6: Effective capacity & decode-memory lending ---
        w_c_prefill = cfg.kappa * cfg.x_k * c_prefill
        b0_prefill = cfg.m * w_c_prefill if cfg.cliff_only_bound else min(cfg.m * w_c_prefill, c_prefill)

        spare_decode = (telemetry.q_d_count == 0) and (
            telemetry.decode_kv_used <= (1.0 - cfg.theta_adopt) * d_kv
        )
        if cfg.enable_lending:
            if cfg.always_on:
                self.lend_active = True
            else:
                want_lend = (w_live >= cfg.alpha_L * b0_prefill or self.admit_active) and spare_decode
                self.lend_active = self._update_with_cooldown("lend", want_lend, self.lend_active, t_now)
        else:
            self.lend_active = False

        # Smooth retained lent capacity L_ema
        l_raw = min(telemetry.held_lent_tokens, cfg.phi * d_kv) if self.lend_active else 0.0
        # Fast-rise, moderate-decay EMA so lending promptly raises effective capacity
        ema_alpha = min(1.0, max(0.12, dt / 25.0))
        self.l_ema = (1.0 - ema_alpha) * self.l_ema + ema_alpha * l_raw

        # Optional §7.9 budget ablation: drop lent capacity from B during prefill compute backlog
        l_for_budget = self.l_ema
        if cfg.drop_lent_on_prefill_backlog and telemetry.q_p_wait_est_s > cfg.q_p_backlog_s:
            l_for_budget = 0.0

        c_eff = max(c_prefill, c_g + l_for_budget)
        w_c = cfg.kappa * cfg.x_k * c_eff
        b0 = cfg.m * w_c if cfg.cliff_only_bound else min(cfg.m * w_c, c_eff)

        # --- Lines 7–12: Denning admission & PFF budget adaptation ---
        if cfg.enable_admission:
            if cfg.always_on:
                want_admit = True
            else:
                want_admit = (w_live >= b0) or (self.admit_active and w_live >= cfg.alpha_R * b0)

            b_min = cfg.b_min_mult * b0
            b_max = cfg.b_max_mult * b0

            if want_admit:
                self._clear_since["admit"] = None
                if not self.admit_active:
                    self.admit_active = True
                    self.budget_b = b0
                if not math.isfinite(self.budget_b):
                    self.budget_b = b0

                # PFF budget adaptation within [B_min, B_max] (scaled to tick dt / nominal Delta)
                dt_scale = min(1.0, max(0.25, dt / max(1.0, cfg.delta_s)))
                decode_headroom_ok = (telemetry.q_d_count == 0) and (telemetry.decode_kv_occ < 0.88)
                if len(self._parked) > 0 and h >= (self.plateau - cfg.eps_hi) and decode_headroom_ok:
                    self.budget_b = min(b_max, self.budget_b * (1.0 + cfg.delta_up * dt_scale * 2.0))
                elif h < (self.plateau - cfg.eps_lo) or (telemetry.decode_kv_occ > 0.94 and telemetry.q_d_count > 6):
                    res_demand = (
                        telemetry.resident_pred_peak_sum
                        if cfg.use_predicted_peak
                        else telemetry.resident_current_ctx_sum
                    )
                    step_dn = cfg.delta_down * dt_scale
                    b_target = min(
                        self.budget_b * (1.0 - step_dn),
                        max(b_min, res_demand * (1.0 - step_dn)),
                    )
                    self.budget_b = max(b_min, b_target)
                else:
                    self.budget_b = min(b_max, max(b_min, self.budget_b))
            else:
                self.admit_active = self._update_with_cooldown("admit", False, self.admit_active, t_now)
                if not self.admit_active:
                    if len(self._parked) > 0:
                        # Lines 9–10: Gradual reopening prevents thundering herd
                        cur_b = self.budget_b if math.isfinite(self.budget_b) else b0
                        self.budget_b = min(b_max * 2.0, cur_b + cfg.rho_reopen * b0)
                    else:
                        # Lines 11–12: Fully idle admission; refresh healthy hit-rate plateau
                        self.budget_b = float("inf")
                        if telemetry.n_resident > 0:
                            self.plateau = 0.90 * self.plateau + 0.10 * h
        else:
            self.admit_active = False
            self.budget_b = float("inf")

        # --- Lines 13–15: Fixed-priority ordering on both engine queues ---
        backlog_now = (telemetry.q_p_wait_est_s > cfg.q_p_backlog_s) or (telemetry.q_d_count > 0)
        if backlog_now:
            if self._backlog_since is None:
                self._backlog_since = t_now
        else:
            self._backlog_since = None
        backlog_persists = (
            self._backlog_since is not None
            and (t_now - self._backlog_since) >= cfg.t_persist_s
        )

        if cfg.enable_priority_order:
            if cfg.always_on:
                self.order_active = True
            else:
                want_order = backlog_persists or (w_live >= cfg.alpha_O * b0) or self.admit_active
                self.order_active = self._update_with_cooldown("order", want_order, self.order_active, t_now)
        else:
            self.order_active = False

        # --- Line 16: Admission dispatch ---
        admitted = self.dispatch_parked(telemetry)

        # --- Lines 17–18: Persistent excess-demand shedding (at most 1 per nominal Delta=30s) ---
        shed_ids: List[int] = []
        if (
            cfg.enable_shedding
            and telemetry.lambda_bar_per_min > cfg.lambda_c_per_min
            and len(self._parked) > 0
            and (t_now - self._last_shed_t) >= cfg.delta_s
        ):
            head = self._peek_best_parked()
            if head is not None and (t_now - head.arrival_time_s) > cfg.T_s:
                victim = self._pop_worst_parked()
                if victim is not None:
                    shed_ids.append(victim.session_id)
                    self.shed_count += 1
                    self._last_shed_t = t_now

        any_active = backlog_now or self.admit_active or self.lend_active or self.order_active or (len(self._parked) > 0)
        next_interval = cfg.delta_fast_s if any_active else cfg.delta_s
        return admitted, shed_ids, next_interval


def make_policy(
    policy_name: str,
    deployment: DeploymentConfig,
    basin_cfg: Optional[BasinConfig] = None,
) -> BasePolicy:
    """Factory creating any named baseline, BASIN variant, or ablation controller."""
    cfg = basin_cfg if basin_cfg is not None else BasinConfig()
    key = policy_name.strip()

    if key == "HiCache":
        return HiCachePolicy(deployment)
    if key == "HiCache-OracleMIN":
        return HiCachePolicy(deployment, eviction_policy="oracle_min")
    if key == "HiCache-ToolGapPin":
        return HiCachePolicy(deployment, eviction_policy="tool_gap_pin")
    if key == "HiCache-LargestFirst":
        return HiCachePolicy(deployment, eviction_policy="largest_first")
    if key == "CONCUR":
        return ConcurPolicy(deployment)
    if key == "ThunderAgent":
        return ThunderAgentPolicy(deployment)
    if key == "Continuum":
        return ContinuumPolicy(deployment)
    if key == "Crossflow":
        return CrossflowPolicy(deployment)
    if key == "Composition":
        return CompositionPolicy(deployment)
    if key == "BASIN":
        return BasinPolicy(deployment, cfg, name="BASIN")
    if key in ("BASIN-Arrival", "prior"):
        c2 = BasinConfig(**{**cfg.__dict__, "use_predicted_peak": False})
        return BasinPolicy(deployment, c2, name="BASIN-Arrival")
    if key == "w/o lending":
        c2 = BasinConfig(**{**cfg.__dict__, "enable_lending": False})
        return BasinPolicy(deployment, c2, name="w/o lending")
    if key == "w/o priority order":
        c2 = BasinConfig(**{**cfg.__dict__, "enable_priority_order": False})
        return BasinPolicy(deployment, c2, name="w/o priority order")
    if key == "w/o admission":
        c2 = BasinConfig(**{**cfg.__dict__, "enable_admission": False})
        return BasinPolicy(deployment, c2, name="w/o admission")
    if key == "lending only":
        c2 = BasinConfig(**{**cfg.__dict__, "enable_priority_order": False, "enable_admission": False, "enable_shedding": False})
        return BasinPolicy(deployment, c2, name="lending only")
    if key == "BASIN, priority only":
        c2 = BasinConfig(**{**cfg.__dict__, "enable_lending": False, "enable_admission": False, "enable_shedding": False})
        return BasinPolicy(deployment, c2, name="BASIN, priority only")
    if key == "BASIN-cliff-only":
        c2 = BasinConfig(**{**cfg.__dict__, "cliff_only_bound": True})
        return BasinPolicy(deployment, c2, name="BASIN-cliff-only")
    if key == "BASIN-drop-lent-backlog":
        c2 = BasinConfig(**{**cfg.__dict__, "drop_lent_on_prefill_backlog": True})
        return BasinPolicy(deployment, c2, name="BASIN-drop-lent-backlog")
    if key == "BASIN-always-on":
        c2 = BasinConfig(**{**cfg.__dict__, "always_on": True})
        return BasinPolicy(deployment, c2, name="BASIN-always-on")

    raise ValueError(f"Unknown policy name: {policy_name!r}")
