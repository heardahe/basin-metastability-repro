"""Multi-tier prefix radix cache and BASIN decode-memory lent-unit manager (§3.5, §6.2).

Models:
  - Per-prefill-instance GPU radix prefix cache (page-aligned 64-token blocks,
    shared system-prompt roots, hybrid recurrent-state slot ceiling, leaf-inward
    eviction, in-flight prefill pinning).
  - Inclusive write-through HiCache host memory tier (C = max(C_G, C_H)).
  - Eviction policy variants for §7.5 ablations: LRU, Continuum TTL pinning,
    Belady/MIN next-call oracle, tool-gap pinning, and largest-first.
  - BASIN decode-lent prefix unit pool across decode instances with strict
    headroom gating and redundant-first then LRU reclamation order (§6.2, §6.6).
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .config import EvictionPolicy


def _align_down(tokens: int, page_size: int) -> int:
    return (max(0, tokens) // page_size) * page_size


def _align_up(tokens: int, page_size: int) -> int:
    if tokens <= 0:
        return 0
    return ((tokens + page_size - 1) // page_size) * page_size


class PrefillPrefixCache:
    """Two-tier inclusive prefix radix cache (GPU + optional host RAM) for one prefill instance."""

    def __init__(
        self,
        c_gpu_tokens: float,
        c_host_tokens: float,
        rec_slots: int,
        page_size: int = 64,
        eviction_policy: EvictionPolicy = "lru",
    ) -> None:
        self.page_size = int(page_size)
        self.c_gpu = int(c_gpu_tokens)
        self.c_host = int(c_host_tokens)
        self.has_host_tier = self.c_host > self.c_gpu
        self.rec_slots = int(rec_slots)
        self.eviction_policy: EvictionPolicy = eviction_policy

        # Shared system-prompt root nodes (group_id -> length)
        self.shared_groups: Dict[int, int] = {}
        self.shared_tokens: int = 0

        # Private per-session branches beyond shared root: OrderedDict[sid, private_tokens]
        self.gpu_entries: "OrderedDict[int, int]" = OrderedDict()
        self.gpu_private_used: int = 0

        self.host_entries: "OrderedDict[int, int]" = OrderedDict()
        self.host_private_used: int = 0

        # In-flight prefill pins (cannot be evicted while executing prefill)
        self.pinned_inflight: Set[int] = set()

        # Auxiliary metadata for TTL pinning (Continuum) and eviction ablations
        self.ttl_until: Dict[int, float] = {}
        self.next_return_time: Dict[int, float] = {}
        self.last_tool_gap: Dict[int, float] = {}

    @property
    def effective_capacity(self) -> int:
        return max(self.c_gpu, self.c_host)

    @property
    def gpu_used_total(self) -> int:
        return self.shared_tokens + self.gpu_private_used

    @property
    def host_used_total(self) -> int:
        if not self.has_host_tier:
            return self.gpu_used_total
        return self.shared_tokens + self.host_private_used

    def set_eviction_policy(self, policy: EvictionPolicy) -> None:
        self.eviction_policy = policy

    def ensure_shared_group(self, group_id: int, sys_len: int) -> None:
        if group_id not in self.shared_groups:
            aligned = _align_down(sys_len, self.page_size)
            self.shared_groups[group_id] = aligned
            self.shared_tokens += aligned

    def lookup(self, sid: int, sys_group: int, sys_len: int, prompt_len: int) -> Tuple[int, int]:
        """Return (gpu_hit_tokens, host_hit_tokens) for a call of length ``prompt_len``."""
        sys_cached = self.shared_groups.get(sys_group, 0)
        sys_match = min(prompt_len, sys_cached)
        rem_prompt = max(0, prompt_len - sys_len)
        rem_aligned = _align_down(rem_prompt, self.page_size)

        gpu_priv = min(rem_aligned, self.gpu_entries.get(sid, 0))
        gpu_hit = min(prompt_len, sys_match + gpu_priv)

        if self.has_host_tier:
            host_priv = min(rem_aligned, self.host_entries.get(sid, 0))
            host_hit = max(gpu_hit, min(prompt_len, sys_match + host_priv))
        else:
            host_hit = gpu_hit
        return gpu_hit, host_hit

    def has_full_prefix(self, sid: int, sys_len: int, total_len: int) -> bool:
        """Check whether prefill GPU or inclusive host cache holds ``sid`` up to ``total_len``."""
        needed_priv = _align_down(max(0, total_len - sys_len), self.page_size)
        if needed_priv <= 0:
            return True
        if self.gpu_entries.get(sid, 0) >= needed_priv:
            return True
        if self.has_host_tier and self.host_entries.get(sid, 0) >= needed_priv:
            return True
        return False

    def pin_inflight(self, sid: int) -> None:
        self.pinned_inflight.add(sid)

    def unpin_inflight(self, sid: int) -> None:
        self.pinned_inflight.discard(sid)

    def set_ttl_pin(self, sid: int, expires_at_s: float) -> None:
        self.ttl_until[sid] = expires_at_s

    def set_ablation_hint(self, sid: int, next_return_s: float, last_gap_s: float) -> None:
        self.next_return_time[sid] = next_return_s
        self.last_tool_gap[sid] = last_gap_s

    def _select_victim(
        self,
        entries: "OrderedDict[int, int]",
        capacity_priv: int,
        t_now: float,
        respect_inflight: bool,
        exclude_sid: int,
    ) -> Optional[int]:
        """Choose next victim session according to the active eviction policy."""
        pol = self.eviction_policy
        if pol == "lru":
            for cand in entries:
                if cand == exclude_sid:
                    continue
                if respect_inflight and cand in self.pinned_inflight:
                    continue
                return cand
            return None

        if pol == "ttl_pin":
            # Continuum (§6): skip TTL-pinned branches unless pins exceed 85% of tier capacity
            pinned_tok = 0
            oldest_unpinned: Optional[int] = None
            oldest_pinned: Optional[int] = None
            oldest_pin_exp = float("inf")
            for cand, length in entries.items():
                if cand == exclude_sid:
                    continue
                if respect_inflight and cand in self.pinned_inflight:
                    continue
                exp = self.ttl_until.get(cand, -1.0)
                if exp > t_now:
                    pinned_tok += length
                    if exp < oldest_pin_exp:
                        oldest_pin_exp = exp
                        oldest_pinned = cand
                elif oldest_unpinned is None:
                    oldest_unpinned = cand
            if oldest_unpinned is not None and pinned_tok <= int(0.85 * capacity_priv):
                return oldest_unpinned
            return oldest_pinned if oldest_pinned is not None else oldest_unpinned

        if pol == "oracle_min":
            # Belady/MIN: evict branch with furthest next call arrival timestamp
            best_cand: Optional[int] = None
            best_t = -1.0
            for cand in entries:
                if cand == exclude_sid:
                    continue
                if respect_inflight and cand in self.pinned_inflight:
                    continue
                nxt = self.next_return_time.get(cand, float("inf"))
                if nxt > best_t:
                    best_t = nxt
                    best_cand = cand
            return best_cand

        if pol == "tool_gap_pin":
            # Protect short-gap branches (<= 2.0s) ahead of long-gap branches
            fallback: Optional[int] = None
            for cand in entries:
                if cand == exclude_sid:
                    continue
                if respect_inflight and cand in self.pinned_inflight:
                    continue
                if self.last_tool_gap.get(cand, 0.0) > 2.0:
                    return cand
                if fallback is None:
                    fallback = cand
            return fallback

        if pol == "largest_first":
            best_cand = None
            best_len = -1
            for cand, length in entries.items():
                if cand == exclude_sid:
                    continue
                if respect_inflight and cand in self.pinned_inflight:
                    continue
                if length > best_len:
                    best_len = length
                    best_cand = cand
            return best_cand

        return None

    def _evict_from_tier(
        self,
        entries: "OrderedDict[int, int]",
        used_tokens: int,
        cap_priv: int,
        need_tokens: int,
        need_slot: bool,
        max_slots: Optional[int],
        t_now: float,
        respect_inflight: bool,
        exclude_sid: int,
    ) -> int:
        """Evict tokens (leaf-inward) and/or slots from a cache tier; return updated used_tokens."""
        while True:
            over_tok = (used_tokens + need_tokens) - cap_priv
            over_slot = (max_slots is not None) and need_slot and (len(entries) >= max_slots)
            if over_tok <= 0 and not over_slot:
                break
            victim = self._select_victim(
                entries=entries,
                capacity_priv=cap_priv,
                t_now=t_now,
                respect_inflight=respect_inflight,
                exclude_sid=exclude_sid,
            )
            if victim is None:
                break
            v_len = entries[victim]
            if not over_slot and over_tok > 0 and v_len > over_tok:
                # Radix-tree partial leaf eviction from the oldest session's tail
                evict_tok = min(v_len, _align_up(over_tok, self.page_size))
                rem_len = v_len - evict_tok
                if rem_len <= 0:
                    del entries[victim]
                    used_tokens -= v_len
                else:
                    entries[victim] = rem_len
                    used_tokens -= evict_tok
            else:
                del entries[victim]
                used_tokens -= v_len
        return used_tokens

    def insert_or_touch(
        self,
        sid: int,
        sys_group: int,
        sys_len: int,
        prompt_len: int,
        t_now: float,
    ) -> None:
        """Insert/extend session prefix into GPU (and inclusive Host) cache and update recency."""
        self.ensure_shared_group(sys_group, sys_len)
        new_priv = _align_down(max(0, prompt_len - sys_len), self.page_size)
        cap_gpu_priv = max(self.page_size, self.c_gpu - self.shared_tokens)
        new_priv_gpu = min(new_priv, cap_gpu_priv)

        # --- Update GPU Tier ---
        old_gpu = self.gpu_entries.get(sid, 0)
        is_new_gpu = sid not in self.gpu_entries
        delta_gpu = max(0, new_priv_gpu - old_gpu)
        if delta_gpu > 0 or is_new_gpu or self.gpu_private_used > cap_gpu_priv:
            self.gpu_private_used = self._evict_from_tier(
                entries=self.gpu_entries,
                used_tokens=self.gpu_private_used,
                cap_priv=cap_gpu_priv,
                need_tokens=delta_gpu,
                need_slot=is_new_gpu,
                max_slots=self.rec_slots,
                t_now=t_now,
                respect_inflight=True,
                exclude_sid=sid,
            )
        if new_priv_gpu > old_gpu or is_new_gpu:
            self.gpu_entries[sid] = max(old_gpu, new_priv_gpu)
            self.gpu_private_used += self.gpu_entries[sid] - old_gpu
        self.gpu_entries.move_to_end(sid)

        # --- Update Inclusive Host Tier ---
        if self.has_host_tier:
            cap_host_priv = max(self.page_size, self.c_host - self.shared_tokens)
            new_priv_host = min(new_priv, cap_host_priv)
            old_host = self.host_entries.get(sid, 0)
            is_new_host = sid not in self.host_entries
            delta_host = max(0, new_priv_host - old_host)
            if delta_host > 0 or is_new_host or self.host_private_used > cap_host_priv:
                self.host_private_used = self._evict_from_tier(
                    entries=self.host_entries,
                    used_tokens=self.host_private_used,
                    cap_priv=cap_host_priv,
                    need_tokens=delta_host,
                    need_slot=False,
                    max_slots=None,
                    t_now=t_now,
                    respect_inflight=False,
                    exclude_sid=sid,
                )
            if new_priv_host > old_host or is_new_host:
                self.host_entries[sid] = max(old_host, new_priv_host)
                self.host_private_used += self.host_entries[sid] - old_host
            self.host_entries.move_to_end(sid)

    def remove_session(self, sid: int) -> None:
        """Explicitly purge a terminated session (e.g., burst termination in §3.3)."""
        self.pinned_inflight.discard(sid)
        if sid in self.gpu_entries:
            self.gpu_private_used -= self.gpu_entries.pop(sid)
        if sid in self.host_entries:
            self.host_private_used -= self.host_entries.pop(sid)
        self.ttl_until.pop(sid, None)


class DecodeLentManager:
    """Manages BASIN decode-lent prefix units across all decode instances (§6.2, §6.6)."""

    def __init__(self, n_decode: int, d_kv_per_d: float, page_size: int = 64) -> None:
        self.n_decode = int(n_decode)
        self.d_kv_per_d = int(d_kv_per_d)
        self.d_kv_total = self.n_decode * self.d_kv_per_d
        self.page_size = int(page_size)

        # Per decode instance: OrderedDict[sid, (lent_tokens, sys_len)]
        self.units: List["OrderedDict[int, Tuple[int, int]]"] = [OrderedDict() for _ in range(self.n_decode)]
        self.used_per_d: List[int] = [0 for _ in range(self.n_decode)]
        # Global lookup: sid -> (decode_id, lent_tokens)
        self.session_loc: Dict[int, Tuple[int, int]] = {}
        self.total_lent_tokens: int = 0
        # Counters for instrumentation
        self.reclaimed_redundant_tokens: int = 0
        self.reclaimed_lru_tokens: int = 0
        self.lent_hits_count: int = 0

    def lookup(self, sid: int, prompt_len: int) -> Tuple[int, int]:
        """Return (decode_id, matched_lent_tokens) or (-1, 0) if not lent."""
        loc = self.session_loc.get(sid)
        if loc is None:
            return -1, 0
        d_id, lent_len = loc
        matched = min(prompt_len, lent_len)
        if matched > 0 and sid in self.units[d_id]:
            self.units[d_id].move_to_end(sid)
        return d_id, matched

    def remove_session(self, sid: int) -> None:
        """Delete any lent unit belonging to ``sid``."""
        loc = self.session_loc.pop(sid, None)
        if loc is None:
            return
        d_id, lent_len = loc
        if sid in self.units[d_id]:
            del self.units[d_id][sid]
            self.used_per_d[d_id] -= lent_len
            self.total_lent_tokens -= lent_len

    def _is_redundant(
        self,
        sid: int,
        lent_len: int,
        sys_len: int,
        prefill_caches: Sequence[PrefillPrefixCache],
    ) -> bool:
        for pc in prefill_caches:
            if pc.has_full_prefix(sid, sys_len, lent_len):
                return True
        return False

    def reclaim_on_instance(
        self,
        decode_id: int,
        tokens_needed: int,
        prefill_caches: Sequence[PrefillPrefixCache],
    ) -> int:
        """Reclaim lent units on ``decode_id`` in strict order: redundant copies first, then LRU."""
        if tokens_needed <= 0 or not self.units[decode_id]:
            return 0
        reclaimed = 0
        inst_units = self.units[decode_id]

        # Pass 1: Redundant copies (full prefix still present in prefill GPU or host cache)
        redundant_sids: List[int] = []
        for sid, (lent_len, sys_len) in inst_units.items():
            if self._is_redundant(sid, lent_len, sys_len, prefill_caches):
                redundant_sids.append(sid)
                reclaimed += lent_len
                if reclaimed >= tokens_needed:
                    break
        for sid in redundant_sids:
            lent_len, _ = inst_units.pop(sid)
            self.session_loc.pop(sid, None)
            self.used_per_d[decode_id] -= lent_len
            self.total_lent_tokens -= lent_len
            self.reclaimed_redundant_tokens += lent_len

        if reclaimed >= tokens_needed:
            return reclaimed

        # Pass 2: Remaining lent units in strict LRU order
        while reclaimed < tokens_needed and inst_units:
            sid, (lent_len, _) = inst_units.popitem(last=False)
            self.session_loc.pop(sid, None)
            self.used_per_d[decode_id] -= lent_len
            self.total_lent_tokens -= lent_len
            self.reclaimed_lru_tokens += lent_len
            reclaimed += lent_len

        return reclaimed

    def reclaim_global_excess(
        self,
        target_total: int,
        prefill_caches: Sequence[PrefillPrefixCache],
    ) -> int:
        """Shrink total lent tokens across all decode instances to <= target_total."""
        excess = self.total_lent_tokens - max(0, target_total)
        if excess <= 0:
            return 0
        reclaimed = 0
        # First pass: reclaim redundant copies from instances with largest lent pool
        order = sorted(range(self.n_decode), key=lambda d: self.used_per_d[d], reverse=True)
        for d in order:
            if reclaimed >= excess:
                break
            inst_units = self.units[d]
            red_sids = []
            for sid, (lent_len, sys_len) in inst_units.items():
                if self._is_redundant(sid, lent_len, sys_len, prefill_caches):
                    red_sids.append(sid)
                    reclaimed += lent_len
                    if reclaimed >= excess:
                        break
            for sid in red_sids:
                lent_len, _ = inst_units.pop(sid)
                self.session_loc.pop(sid, None)
                self.used_per_d[d] -= lent_len
                self.total_lent_tokens -= lent_len
                self.reclaimed_redundant_tokens += lent_len

        # Second pass: LRU across instances
        while reclaimed < excess and self.total_lent_tokens > 0:
            d_max = max(range(self.n_decode), key=lambda d: self.used_per_d[d])
            if not self.units[d_max]:
                break
            sid, (lent_len, _) = self.units[d_max].popitem(last=False)
            self.session_loc.pop(sid, None)
            self.used_per_d[d_max] -= lent_len
            self.total_lent_tokens -= lent_len
            self.reclaimed_lru_tokens += lent_len
            reclaimed += lent_len
        return reclaimed

    def try_adopt(
        self,
        decode_id: int,
        sid: int,
        prompt_tokens: int,
        sys_len: int,
        q_d_len: int,
        active_plus_queued_kv_on_d: int,
        phi: float,
        theta_adopt: float,
        theta_reclaim: float,
        prefill_caches: Sequence[PrefillPrefixCache],
    ) -> bool:
        """Attempt to retain prompt KV as a decode-lent prefix unit under §6.2 / §6.6 gates."""
        if q_d_len > 0 or phi <= 0.0:
            return False
        if active_plus_queued_kv_on_d > int((1.0 - theta_adopt) * self.d_kv_per_d):
            return False

        unit_len = _align_down(prompt_tokens, self.page_size)
        if unit_len <= sys_len:
            return False

        # Replace any previous lent unit for this session
        self.remove_session(sid)

        # Cap global lent pool at phi * D_KV
        global_cap = int(phi * self.d_kv_total)
        if unit_len > global_cap:
            return False
        if self.total_lent_tokens + unit_len > global_cap:
            self.reclaim_global_excess(global_cap - unit_len, prefill_caches)
            if self.total_lent_tokens + unit_len > global_cap:
                return False

        # Maintain per-instance decode headroom (>= theta_reclaim * D_KV_per_d free)
        headroom = int(theta_reclaim * self.d_kv_per_d)
        max_lent_on_d = self.d_kv_per_d - active_plus_queued_kv_on_d - headroom
        if max_lent_on_d < unit_len:
            return False
        if self.used_per_d[decode_id] + unit_len > max_lent_on_d:
            need = (self.used_per_d[decode_id] + unit_len) - max_lent_on_d
            self.reclaim_on_instance(decode_id, need, prefill_caches)
            if self.used_per_d[decode_id] + unit_len > max_lent_on_d:
                return False

        self.units[decode_id][sid] = (unit_len, sys_len)
        self.used_per_d[decode_id] += unit_len
        self.total_lent_tokens += unit_len
        self.session_loc[sid] = (decode_id, unit_len)
        return True
