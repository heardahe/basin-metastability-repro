"""Unit & invariant tests for multi-tier prefix cache, decode lending, BASIN Algorithm 1, and all baselines."""

from __future__ import annotations

import math

import pytest

from basin_repro.cache import DecodeLentManager, PrefillPrefixCache
from basin_repro.config import (
    ArrivalSchedule,
    BasinConfig,
    SimConfig,
    TERMINAL_BENCH,
    make_h200_1p3d,
)
from basin_repro.policies import (
    BasinPolicy,
    CompositionPolicy,
    ConcurPolicy,
    ContinuumPolicy,
    CrossflowPolicy,
    HiCachePolicy,
    ParkedCandidate,
    TelemetrySnapshot,
    ThunderAgentPolicy,
    make_policy,
)
from basin_repro.simulator import ServingSimulator
from basin_repro.workload import generate_arrivals, generate_corpus


def _make_telemetry(
    t_now: float = 100.0,
    q_p_wait_est_s: float = 0.0,
    q_d_count: int = 0,
    hit_rate: float = 0.94,
    n_resident: int = 10,
    c_bar: float = 40_000.0,
    lambda_bar_per_min: float = 10.0,
    decode_kv_used: float = 1_000_000.0,
    decode_kv_total: float = 9_960_000.0,
    held_lent_tokens: float = 0.0,
    resident_current_ctx_sum: float = 400_000.0,
    resident_pred_peak_sum: float = 500_000.0,
) -> TelemetrySnapshot:
    return TelemetrySnapshot(
        t_now=t_now,
        q_p_tokens=q_p_wait_est_s * 52_000.0,
        q_p_wait_est_s=q_p_wait_est_s,
        q_d_count=q_d_count,
        hit_rate=hit_rate,
        n_resident=n_resident,
        c_bar=c_bar,
        lambda_bar_per_min=lambda_bar_per_min,
        decode_kv_used=decode_kv_used,
        decode_kv_occ=decode_kv_used / max(1.0, decode_kv_total),
        held_lent_tokens=held_lent_tokens,
        resident_current_ctx_sum=resident_current_ctx_sum,
        resident_pred_peak_sum=resident_pred_peak_sum,
        median_tool_gap_s=0.42,
    )


def test_prefill_cache_page_alignment_lru_inflight_pin_and_slots() -> None:
    """Verify 64-token page alignment, LRU order, in-flight pin protection, and slot cap."""
    pc = PrefillPrefixCache(c_gpu_tokens=4096, c_host_tokens=0, rec_slots=3, page_size=64)
    # Non-multiple prompt lengths must align down to 64-token pages
    pc.insert_or_touch(sid=1, sys_group=0, sys_len=512, prompt_len=1570, t_now=1.0)  # priv=1024
    pc.insert_or_touch(sid=2, sys_group=0, sys_len=512, prompt_len=1570, t_now=2.0)  # priv=1024
    pc.insert_or_touch(sid=3, sys_group=0, sys_len=512, prompt_len=1570, t_now=3.0)  # priv=1024
    assert all(v % 64 == 0 for v in pc.gpu_entries.values())
    assert pc.gpu_used_total <= pc.c_gpu
    assert len(pc.gpu_entries) == 3

    # Touch sid=1 so sid=2 becomes LRU; pin sid=2 in-flight so sid=3 must be evicted on 4th slot
    pc.insert_or_touch(sid=1, sys_group=0, sys_len=512, prompt_len=1570, t_now=4.0)
    pc.pin_inflight(2)
    pc.insert_or_touch(sid=4, sys_group=0, sys_len=512, prompt_len=1570, t_now=5.0)
    assert len(pc.gpu_entries) <= 3
    assert 2 in pc.gpu_entries, "In-flight pinned session must never be evicted"
    assert 3 not in pc.gpu_entries, "Oldest unpinned session (sid=3) should be evicted by slot limit"
    pc.unpin_inflight(2)

    # Partial leaf eviction must preserve 64-token page alignment and capacity invariant
    pc_part = PrefillPrefixCache(c_gpu_tokens=4096, c_host_tokens=0, rec_slots=16, page_size=64)
    pc_part.insert_or_touch(sid=10, sys_group=0, sys_len=512, prompt_len=2560, t_now=1.0)  # priv=2048
    pc_part.insert_or_touch(sid=11, sys_group=0, sys_len=512, prompt_len=2304, t_now=2.0)  # priv=1792
    assert pc_part.gpu_used_total <= pc_part.c_gpu
    assert all(v % 64 == 0 for v in pc_part.gpu_entries.values())
    assert pc_part.gpu_entries[10] == 1792  # 2048 - 256 partial leaf eviction

    # New shared system group shrinking cap_gpu_priv must still respect capacity invariant
    pc_part.insert_or_touch(sid=11, sys_group=1, sys_len=512, prompt_len=2304, t_now=3.0)
    assert pc_part.gpu_used_total <= pc_part.c_gpu


def test_prefill_cache_inclusive_host_tier_invariant() -> None:
    """Under LRU inclusive HiCache (C_H > C_G), host_hit >= gpu_hit and host contains GPU prefixes."""
    pc = PrefillPrefixCache(c_gpu_tokens=4096, c_host_tokens=16384, rec_slots=16, page_size=64)
    for sid in range(1, 7):
        pc.insert_or_touch(sid=sid, sys_group=0, sys_len=512, prompt_len=2560, t_now=float(sid))
        assert pc.gpu_used_total <= pc.c_gpu
        assert pc.host_used_total <= pc.c_host
        # Every GPU resident prefix must also be resident in inclusive host tier
        for g_sid, g_len in pc.gpu_entries.items():
            assert pc.host_entries.get(g_sid, 0) >= g_len
        for check_sid in range(1, sid + 1):
            g_hit, h_hit = pc.lookup(check_sid, sys_group=0, sys_len=512, prompt_len=2560)
            assert 0 <= g_hit <= h_hit <= 2560

    # Early session sid=1 should be evicted from GPU (4K) yet retained in Host (16K)
    g1, h1 = pc.lookup(1, sys_group=0, sys_len=512, prompt_len=2560)
    assert h1 == 2560 and g1 < h1


def test_prefill_cache_eviction_policy_variants() -> None:
    """Verify Continuum TTL pinning, Oracle/MIN, Tool-Gap pinning, and Largest-First victim rules."""
    # 1. TTL pinning protects non-expired sid=1 ahead of unpinned sid=2
    pc_ttl = PrefillPrefixCache(c_gpu_tokens=3072, c_host_tokens=0, rec_slots=2, page_size=64, eviction_policy="ttl_pin")
    pc_ttl.insert_or_touch(1, 0, 512, 1536, t_now=1.0)
    pc_ttl.set_ttl_pin(1, expires_at_s=20.0)
    pc_ttl.insert_or_touch(2, 0, 512, 1536, t_now=2.0)
    pc_ttl.insert_or_touch(3, 0, 512, 1536, t_now=5.0)
    assert 1 in pc_ttl.gpu_entries and 2 not in pc_ttl.gpu_entries

    # 2. Oracle/MIN evicts furthest next-return timestamp
    pc_min = PrefillPrefixCache(c_gpu_tokens=4096, c_host_tokens=0, rec_slots=2, page_size=64, eviction_policy="oracle_min")
    pc_min.insert_or_touch(1, 0, 512, 1536, t_now=1.0)
    pc_min.set_ablation_hint(1, next_return_s=10.0, last_gap_s=0.5)
    pc_min.insert_or_touch(2, 0, 512, 1536, t_now=2.0)
    pc_min.set_ablation_hint(2, next_return_s=500.0, last_gap_s=50.0)
    pc_min.insert_or_touch(3, 0, 512, 1536, t_now=3.0)
    assert 1 in pc_min.gpu_entries and 2 not in pc_min.gpu_entries

    # 3. Tool-gap pinning evicts long-gap (>2s) ahead of short-gap (<=2s)
    pc_tg = PrefillPrefixCache(c_gpu_tokens=4096, c_host_tokens=0, rec_slots=2, page_size=64, eviction_policy="tool_gap_pin")
    pc_tg.insert_or_touch(1, 0, 512, 1536, t_now=1.0)
    pc_tg.set_ablation_hint(1, next_return_s=5.0, last_gap_s=0.4)
    pc_tg.insert_or_touch(2, 0, 512, 1536, t_now=2.0)
    pc_tg.set_ablation_hint(2, next_return_s=50.0, last_gap_s=15.0)
    pc_tg.insert_or_touch(3, 0, 512, 1536, t_now=3.0)
    assert 1 in pc_tg.gpu_entries and 2 not in pc_tg.gpu_entries

    # 4. Largest-First evicts largest prefix entry
    pc_lf = PrefillPrefixCache(c_gpu_tokens=5120, c_host_tokens=0, rec_slots=2, page_size=64, eviction_policy="largest_first")
    pc_lf.insert_or_touch(1, 0, 512, 1536, t_now=1.0)  # priv=1024
    pc_lf.insert_or_touch(2, 0, 512, 3072, t_now=2.0)  # priv=2560 (largest)
    pc_lf.insert_or_touch(3, 0, 512, 1536, t_now=3.0)
    assert 1 in pc_lf.gpu_entries and 2 not in pc_lf.gpu_entries


def test_decode_lent_manager_phi_cap_gates_and_redundant_first_reclamation() -> None:
    """Verify phi headroom cap, Q_D / occupancy gates, and strict redundant-first -> LRU reclamation."""
    pc = PrefillPrefixCache(c_gpu_tokens=16_384, c_host_tokens=0, rec_slots=32, page_size=64)
    pc.insert_or_touch(sid=200, sys_group=0, sys_len=512, prompt_len=4096, t_now=1.0)  # redundant!

    lm = DecodeLentManager(n_decode=2, d_kv_per_d=20_000, page_size=64)
    phi = 0.5  # global cap = 0.5 * 40_000 = 20_000 tokens

    # Gate 1: Reject adoption when Q_D > 0
    assert not lm.try_adopt(0, 101, 4096, 512, q_d_len=1, active_plus_queued_kv_on_d=0, phi=phi, theta_adopt=0.2, theta_reclaim=0.1, prefill_caches=[pc])

    # Gate 2: Reject adoption when decode occupancy > (1 - theta_adopt)
    assert not lm.try_adopt(0, 101, 4096, 512, q_d_len=0, active_plus_queued_kv_on_d=17_000, phi=phi, theta_adopt=0.2, theta_reclaim=0.1, prefill_caches=[pc])

    # Adopt 4 units (4 * 4096 = 16,384 <= global cap 20,000): unique (101, 102, 103) + redundant (200)
    assert lm.try_adopt(0, 101, 4096, 512, 0, 0, phi, 0.2, 0.1, [pc])
    assert lm.try_adopt(0, 102, 4096, 512, 0, 0, phi, 0.2, 0.1, [pc])
    assert lm.try_adopt(0, 200, 4096, 512, 0, 0, phi, 0.2, 0.1, [pc])  # newest on d=0, redundant
    assert lm.try_adopt(1, 103, 4096, 512, 0, 0, phi, 0.2, 0.1, [pc])
    assert lm.total_lent_tokens == 16_384 <= int(phi * lm.d_kv_total)

    # 5th unit (20,480 > 20,000) triggers reclaim_global_excess, reclaiming redundant sid=200 BEFORE older LRU 101!
    assert lm.try_adopt(1, 104, 4096, 512, 0, 0, phi, 0.2, 0.1, [pc])
    assert lm.total_lent_tokens <= int(phi * lm.d_kv_total)
    assert 200 not in lm.session_loc, "Redundant unit sid=200 must be reclaimed before non-redundant LRU!"
    assert 101 in lm.session_loc and 102 in lm.session_loc, "Unique units 101 and 102 must survive redundant-first reclamation"
    assert lm.reclaimed_redundant_tokens == 4096
    assert lm.reclaimed_lru_tokens == 0

    # Touch sid=101 via lookup (refreshes LRU recency -> 102 is now LRU on d=0); reclaim must evict 102 first!
    assert lm.lookup(101, 4096)[1] == 4096
    lm.reclaim_on_instance(0, tokens_needed=2048, prefill_caches=[pc])
    assert 102 not in lm.session_loc and 101 in lm.session_loc
    assert lm.reclaimed_lru_tokens == 4096


def test_decode_running_request_priority_over_lent_pages() -> None:
    """Incoming/running decode requests must synchronously reclaim lent pages before blocking."""
    dep = make_h200_1p3d(host_cache_mult=0.0)
    corpus = generate_corpus(TERMINAL_BENCH, seed=42)
    sched = ArrivalSchedule.constant(1.0, 60.0)
    scfg = SimConfig(duration_s=60.0, eval_start_s=0.0, eval_end_s=60.0, seed=42, warm_start_sessions=0)
    arr = generate_arrivals(corpus, sched, 60.0, seed=42, warm_start_count=0)
    pol = make_policy("BASIN", dep, basin_cfg=BasinConfig(lambda_c_per_min=19.0))
    sim = ServingSimulator(dep, pol, scfg, arr, sched)

    # Fill all 3 decode instances with active KV + lent units leaving zero unallocated free KV
    for d in sim.decode_insts:
        d.active_kv = int(0.60 * d.d_kv)
        ok = sim.lent_mgr.try_adopt(
            decode_id=d.idx,
            sid=9000 + d.idx,
            prompt_tokens=int(0.29 * d.d_kv),
            sys_len=512,
            q_d_len=0,
            active_plus_queued_kv_on_d=d.active_kv,
            phi=0.5,
            theta_adopt=0.2,
            theta_reclaim=0.1,
            prefill_caches=sim.prefill_caches,
        )
        assert ok

    # Request needing 0.25 * d_kv exceeds raw free KV (0.11 * d_kv) but fits after reclaiming lent pages!
    need_kv = int(0.25 * sim.decode_insts[0].d_kv)
    before_lent = sim.lent_mgr.total_lent_tokens
    chosen_d = sim._try_acquire_decode_instance(need_kv)
    assert chosen_d >= 0, "Running decode request must reclaim lent pages instead of blocking!"
    assert sim.lent_mgr.total_lent_tokens < before_lent
    assert sim.decode_insts[chosen_d].free_kv(sim.lent_mgr.used_per_d[chosen_d]) >= need_kv


def test_basin_algorithm1_priority_and_finite_overtaking_bound() -> None:
    """Verify exact p_i = a_i + W_hat_i / r and strict finite overtaking bound."""
    dep = make_h200_1p3d(host_cache_mult=2.0)
    cfg = BasinConfig(r=30.0)
    pol = BasinPolicy(dep, cfg)

    a_i, w_i = 100.0, 120_000.0
    p_i = pol.compute_session_priority(a_i, w_i)
    assert math.isclose(p_i, a_i + w_i / 30.0, rel_tol=1e-12)

    # Small session j arriving shortly after i CAN overtake i
    w_small = 15_000.0
    max_overtake_window = (w_i - w_small) / cfg.r
    p_j_overtake = pol.compute_session_priority(a_i + 0.5 * max_overtake_window, w_small)
    assert p_j_overtake < p_i

    # Session k arriving strictly after finite overtaking bound a_i + (W_i - W_k)/r CANNOT overtake i!
    p_k_no_overtake = pol.compute_session_priority(a_i + max_overtake_window + 1e-3, w_small)
    assert p_k_no_overtake > p_i

    # BASIN-Arrival (`use_predicted_peak=False`) must use pure arrival-time priority p_i = a_i
    pol_arr = make_policy("BASIN-Arrival", dep, cfg)
    assert pol_arr.compute_session_priority(a_i, w_i) == a_i


def test_basin_algorithm1_admission_pff_reopening_and_shedding_rules() -> None:
    """Verify exact Algorithm 1 triggers, PFF budget adaptation, gradual reopening, and shedding."""
    dep = make_h200_1p3d(host_cache_mult=2.0)  # C = 4.36M, D_KV = 9.96M
    cfg = BasinConfig(lambda_c_per_min=18.0, T_s=900.0, r=30.0, delta_s=30.0, t_cool_s=60.0)
    pol = BasinPolicy(dep, cfg)
    c_pref = dep.c_prefill_total  # 4.36e6; B0_prefill = min(0.9*1.9*C, C) = C

    # 1. Idle healthy tick: controls remain off, budget stays +inf
    telem_idle = _make_telemetry(t_now=30.0, n_resident=20, c_bar=40_000.0, hit_rate=0.95)
    admitted, shed, next_dt = pol.on_control_tick(telem_idle)
    assert not pol.admit_active and not pol.lend_active and not pol.order_active
    assert math.isinf(pol.budget_b) and next_dt == cfg.delta_s
    assert admitted == [] and shed == []

    # 2. Working set crosses B0: lend, admit, and order all activate; fast cadence 5s engaged
    telem_high = _make_telemetry(
        t_now=60.0,
        n_resident=120,
        c_bar=40_000.0,  # W = 4.8M >= B0 = 4.36M
        hit_rate=0.94,
        resident_pred_peak_sum=5_500_000.0,
    )
    _, _, next_dt = pol.on_control_tick(telem_high)
    assert pol.lend_active and pol.admit_active and pol.order_active
    assert math.isfinite(pol.budget_b)
    assert next_dt == cfg.delta_fast_s

    # 3. Park 3 sessions with distinct priorities (sid=1 highest priority, sid=2 mid, sid=3 lowest priority)
    c1 = ParkedCandidate(1, arrival_time_s=100.0, priority_key=pol.compute_session_priority(100.0, 20_000.0), first_prompt_len=10_000, predicted_peak=20_000.0)
    c2 = ParkedCandidate(2, arrival_time_s=110.0, priority_key=pol.compute_session_priority(110.0, 60_000.0), first_prompt_len=10_000, predicted_peak=60_000.0)
    c3 = ParkedCandidate(3, arrival_time_s=120.0, priority_key=pol.compute_session_priority(120.0, 180_000.0), first_prompt_len=10_000, predicted_peak=180_000.0)
    for c in (c1, c2, c3):
        pol.enqueue_parked(c)
    assert pol.parked_count() == 3

    # 4. PFF adaptation: low hit rate contracts B within [B_min, B_max]
    b_before = pol.budget_b
    telem_drop = _make_telemetry(
        t_now=150.0,
        n_resident=120,
        c_bar=40_000.0,
        hit_rate=0.70,  # well below plateau - eps_lo
        lambda_bar_per_min=25.0,
        resident_pred_peak_sum=8_000_000.0,
    )
    _, shed_early, _ = pol.on_control_tick(telem_drop)
    assert pol.budget_b < b_before
    assert pol.budget_b >= cfg.b_min_mult * c_pref - 1e-3
    # Wait of head c1 is 150 - 100 = 50s <= T_s=900s => MUST NOT SHED!
    assert shed_early == []

    # 5. Shedding rule check A: head wait > T_s (1100 - 100 = 1000s > 900s), BUT lambda_bar <= lambda_c => MUST NOT SHED!
    telem_no_excess = _make_telemetry(
        t_now=1100.0,
        n_resident=120,
        c_bar=40_000.0,
        hit_rate=0.92,
        lambda_bar_per_min=17.5,  # <= lambda_c = 18.0
        resident_pred_peak_sum=15_000_000.0,
    )
    _, shed_no_excess, _ = pol.on_control_tick(telem_no_excess)
    assert shed_no_excess == [] and pol.parked_count() == 3

    # 6. Shedding rule check B: BOTH lambda_bar > lambda_c AND highest-priority head wait > T_s => sheds LOWEST-priority sid=3!
    telem_excess = _make_telemetry(
        t_now=1105.0,
        n_resident=120,
        c_bar=40_000.0,
        hit_rate=0.92,
        lambda_bar_per_min=25.0,  # > lambda_c = 18.0
        resident_pred_peak_sum=15_000_000.0,
    )
    _, shed_now, _ = pol.on_control_tick(telem_excess)
    assert shed_now == [3], f"Must shed LOWEST-priority parked session (sid=3), got {shed_now}"
    assert pol.shed_count == 1 and pol.parked_count() == 2

    # 7. Rate limit: within delta_s=30s (at t=1110s), MUST NOT shed a second session!
    telem_excess_fast = _make_telemetry(
        t_now=1110.0,
        n_resident=120,
        c_bar=40_000.0,
        hit_rate=0.92,
        lambda_bar_per_min=25.0,
        resident_pred_peak_sum=15_000_000.0,
    )
    _, shed_rate_limited, _ = pol.on_control_tick(telem_excess_fast)
    assert shed_rate_limited == []

    # 8. After delta_s=30s (at t=1140s), sheds next lowest-priority session sid=2 (preserving highest-priority head sid=1)
    telem_excess_later = _make_telemetry(
        t_now=1140.0,
        n_resident=120,
        c_bar=40_000.0,
        hit_rate=0.92,
        lambda_bar_per_min=25.0,
        resident_pred_peak_sum=15_000_000.0,
    )
    _, shed_second, _ = pol.on_control_tick(telem_excess_later)
    assert shed_second == [2]
    assert pol.parked_count() == 1


def test_all_six_baselines_and_ablation_edge_cases() -> None:
    """Verify exact contract flags, edge cases, and factory error handling across all policies."""
    dep = make_h200_1p3d(host_cache_mult=2.0)
    bcfg = BasinConfig(lambda_c_per_min=19.0)

    # 1. HiCache: FCFS, pre-prefill, no crossflow, admits everything immediately
    hi = make_policy("HiCache", dep)
    assert isinstance(hi, HiCachePolicy)
    assert not hi.uses_post_prefill_reservation and not hi.allows_crossflow_borrow and not hi.order_active

    # 2. CONCUR: AIMD contracts on hit_rate < 0.70 or decode_kv_occ > 0.85, pauses low-progress turns
    concur = make_policy("CONCUR", dep)
    assert isinstance(concur, ConcurPolicy)
    n_init = concur.n_max
    t_sat = _make_telemetry(t_now=5.0, hit_rate=0.50, decode_kv_used=9_000_000.0, decode_kv_total=9_960_000.0)
    concur.on_control_tick(t_sat)
    assert concur.n_max < n_init and concur.pause_active
    assert concur.should_pause_returning_turn(2, 30, t_sat) > 0.0
    assert concur.should_pause_returning_turn(25, 30, t_sat) == 0.0

    # 3. ThunderAgent: enforces fixed footprint bound max(C_G, C_H), still admits when n_resident==0
    ta = make_policy("ThunderAgent", dep)
    assert isinstance(ta, ThunderAgentPolicy)
    assert ta.footprint_bound == dep.c_prefill_total
    c_big = ParkedCandidate(1, 0.0, 0.0, first_prompt_len=50_000, predicted_peak=100_000.0)
    assert ta.on_session_arrive(c_big, _make_telemetry(n_resident=50, resident_current_ctx_sum=dep.c_prefill_total)) == []
    assert ta.dispatch_parked(_make_telemetry(n_resident=0, resident_current_ctx_sum=0.0)) == [1]

    # 4. Continuum: always arrival-time ordered + bounded TTL pinning
    cont = make_policy("Continuum", dep)
    assert isinstance(cont, ContinuumPolicy)
    assert cont.order_active and cont.eviction_policy == "ttl_pin"
    assert 1.0 <= cont.ttl_pin_duration_s(0.42) <= 30.0
    assert cont.ttl_pin_duration_s(500.0) == 30.0

    # 5. Crossflow: allows elastic decode prefill borrowing
    cf = make_policy("Crossflow", dep)
    assert isinstance(cf, CrossflowPolicy)
    assert cf.allows_crossflow_borrow and not cf.uses_post_prefill_reservation

    # 6. Composition: combines Continuum + ThunderAgent + Crossflow
    comp = make_policy("Composition", dep)
    assert isinstance(comp, CompositionPolicy)
    assert comp.order_active and comp.allows_crossflow_borrow and comp.eviction_policy == "ttl_pin"
    assert comp.footprint_bound == dep.c_prefill_total

    # 7. All BASIN ablations have exact expected switch configurations
    wo_lend = make_policy("w/o lending", dep, bcfg)
    assert isinstance(wo_lend, BasinPolicy) and not wo_lend.cfg.enable_lending
    assert wo_lend.lending_params()[0] == 0.0

    wo_prio = make_policy("w/o priority order", dep, bcfg)
    assert isinstance(wo_prio, BasinPolicy) and not wo_prio.cfg.enable_priority_order

    wo_adm = make_policy("w/o admission", dep, bcfg)
    assert isinstance(wo_adm, BasinPolicy) and not wo_adm.cfg.enable_admission

    lend_only = make_policy("lending only", dep, bcfg)
    assert isinstance(lend_only, BasinPolicy) and lend_only.cfg.enable_lending
    assert not lend_only.cfg.enable_priority_order and not lend_only.cfg.enable_admission and not lend_only.cfg.enable_shedding

    prio_only = make_policy("BASIN, priority only", dep, bcfg)
    assert isinstance(prio_only, BasinPolicy) and prio_only.cfg.enable_priority_order
    assert not prio_only.cfg.enable_lending and not prio_only.cfg.enable_admission and not prio_only.cfg.enable_shedding

    always_on = make_policy("BASIN-always-on", dep, bcfg)
    assert isinstance(always_on, BasinPolicy) and always_on.admit_active and always_on.lend_active and always_on.order_active

    cliff_only = make_policy("BASIN-cliff-only", dep, bcfg)
    assert isinstance(cliff_only, BasinPolicy) and cliff_only.cfg.cliff_only_bound

    drop_lent = make_policy("BASIN-drop-lent-backlog", dep, bcfg)
    assert isinstance(drop_lent, BasinPolicy) and drop_lent.cfg.drop_lent_on_prefill_backlog

    # Unknown policy must raise ValueError
    with pytest.raises(ValueError, match="Unknown policy name"):
        make_policy("NonExistentPolicy", dep)
