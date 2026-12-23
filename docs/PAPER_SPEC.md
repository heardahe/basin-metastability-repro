# Clean-Room Engineering Specification: Population–Cache Metastability and the BASIN Controller

> **Document Purpose:** Self-contained, clean-room technical specification derived from `arXiv:2611.02543v1` for an independent Python reproduction covering the fluid ODE model, calibrated discrete-event PD-disaggregated serving simulator, cross-fitted peak-context predictor, BASIN online controller, all competing baselines, ablations, and quantitative verification suite.
>
> **Provenance Convention:** Every numerical parameter in this document is tagged explicitly as either **`[Paper]`** (printed directly in the source paper or read from its reported figures/tables) or **`[Calibrated Default]`** (not printed numerically in the paper, chosen via principled physical/mathematical calibration against the paper's measured curves and cross-checked for mutual consistency).

---

## 1. Paper Metadata, Attribution & Clean-Room Scope

### 1.1 Source Metadata
- **Title:** *When Cache Pressure Becomes a Trap: Metastability in Agent Serving*
- **Authors:** Chengzhi Lu, Boxi Zhou, Yanying Lin, Dmitrii Ustiugov
- **Affiliations:** Nanyang Technological University (Singapore); Harvard University (Cambridge, MA, USA)
- **Identifier:** `arXiv:2611.02543v1` (`cs.DC`)
- **Date:** November 2, 2026 (`2026-11-02`)
- **Reference Engine & Model:** SGLang prefill–decode (PD) disaggregation over NIXL (page size 64 tokens), serving `Qwen3.6-35B-A3B` (FP8 hybrid linear-attention MoE: 40 total layers = 30 linear-attention/recurrent layers + 10 full-attention layers).

### 1.2 BibTeX Citation
```bibtex
@misc{lu2026basin,
  title         = {When Cache Pressure Becomes a Trap: Metastability in Agent Serving},
  author        = {Lu, Chengzhi and Zhou, Boxi and Lin, Yanying and Ustiugov, Dmitrii},
  year          = {2026},
  month         = nov,
  eprint        = {2611.02543},
  archivePrefix = {arXiv},
  primaryClass  = {cs.DC},
  note          = {v1, 2 Nov 2026}
}
```

### 1.3 Clean-Room Reproduction Scope

| Component | Reproduction Tier | Faithful Scope & Boundary |
| :--- | :--- | :--- |
| **Fluid ODE Model & 36-Deployment Classifier (§5)** | **Exact (Analytical + Numerical)** | Reproduces Eqs. (1)–(4), smooth-minimum call throughput $X(N)$, equilibria $(N_s, N_u, N^*, D_{\text{low}})$, Eq. (2) memory inequality, and the 36-deployment vulnerability classification grid. |
| **Discrete-Event PD Serving Simulator (§3–§5, §7)** | **Calibrated Clean-Room** | Models partly-open closed-loop multi-turn sessions, radix-tree page/prefix LRU cache on prefill GPU + inclusive HiCache host tier + decode-lent units, recurrent-state slot limits, pre- vs. post-prefill decode KV reservation, batch/context-dependent decode step latency, and H100/H200 hardware profiles. |
| **BASIN Controller & All Baselines/Ablations (§6–§7)** | **Exact Algorithmic** | Full Algorithm 1 (`BASIN`), `BASIN-Arrival`, `HiCache`, `CONCUR`, `ThunderAgent`, `Continuum`, `Crossflow`, `Composition`, all mechanism ablations, eviction-policy ablations, and parameter/predictor sensitivity sweeps. |
| **Peak-Context Ridge Predictor (§6.5)** | **Exact Statistical** | Cross-fitted Ridge regression on TF-IDF task features (L2-penalized) plus unpenalized log task length and log first-prompt length, evaluated on synthetic/open text tasks calibrated to reported rank correlations and log-error distributions. |
| **Live GPU Serving Micro-Benchmark** | **Optional Extension (Single-GPU Colab)** | Optional validation demonstrating prefix-cache cliff and session-feedback hysteresis on a live open-weights serving stack scaled to single-GPU cache capacity (not attempting to replicate 4×H200 NVLink SGLang C++/Triton NIXL layer-pipelined RDMA kernels). |
| **Out of Hardware Scope** | **Excluded** | Custom C++/CUDA/Triton NIXL modifications inside SGLang on 4×H200 NVLink and 2×H100 NVL nodes; proprietary Alibaba Bailian and GitHub Copilot raw production logs (modeled via statistically matched non-homogeneous arrival processes). |

---

## 2. Workload & Trajectory Specification (§3.1, §7.1, Fig. 3)

### 2.1 Partly-Open Agent Execution Semantics
Agentic serving follows a **partly-open** arrival structure:
1. **Exogenous session arrivals:** New sessions arrive according to an external process $\lambda(t)$ independent of current engine congestion.
2. **Closed-loop intra-session turns:** Session $i$ consists of $K_i \ge 1$ sequential turns. Turn $k=1$ arrives at time $a_i$. For every subsequent turn $k \in \{2, \dots, K_i\}$, the request is released only after turn $k-1$ finishes decoding **and** the recorded inter-call tool gap $g_{i,k-1}$ elapses.
3. **Cumulative prefix growth:** Each turn $k$ resends the accumulated conversation context $P_{i,k}$, which extends the previous turn's prompt plus model output $O_{i,k-1}$ with a new tool observation $\Delta_{\text{tool}, i, k-1}$:
   $$P_{i,k} = P_{i,k-1} + O_{i,k-1} + \Delta_{\text{tool}, i, k-1}, \qquad n_{\text{new}, i, k} = P_{i,k} - P_{i,k-1} \quad (k \ge 2), \qquad n_{\text{new}, i, 1} = P_{i,1}.$$
4. **Session lifetime coupling:** A session exits the active population $N(t)$ only upon completing turn $K_i$. Any queueing delay or re-prefill latency lengthens session lifetime $T_i$, expanding active population $N \approx \lambda T$ (Little's law) and aggregate working set $W$.

### 2.2 Empirical Benchmark Distributions

| Workload Metric | Terminal-Bench (`[Paper]`) | SWE-bench Pro (`[Paper]`) | Notes / Derived Quantity |
| :--- | :---: | :---: | :--- |
| Trajectories / Sessions | 216 | 70 | Replayed with wrap/resampling under Poisson arrivals |
| Total Model Calls | 7,108 | — | Terminal-Bench exact mean $K = 7108 / 216 = 32.91$ calls/session |
| Median Prompt Length | 25.6K tokens | 83K tokens | Across all calls (Fig. 3a for Terminal-Bench) |
| 90th Percentile Prompt Length | 77K tokens | — | Heavy right tail extending to ~200K tokens in Fig. 3a |
| Mean Prefix Overlap (Consecutive Calls) | 98.2% | — | ~1.8% new suffix tokens on returning turns |
| Median Peak Context per Session | 40K tokens | 107K tokens | Peak context = final prompt + final output |
| Median Output Length per Call | 160 tokens | — | Short structured tool-call generations |
| Median Inter-Call Tool Gap | 0.42 s | 48 ms (0.048 s) | Fig. 3b shows heavy tail: ~10% of gaps exceed 10 s |
| Warm-Start Active Sessions | 42 | — | Joined mid-trajectory at $t = 0$; excluded from session metrics |

### 2.3 Synthetic Calibrated Trajectory Generator (`[Calibrated Default]`)
When the exact private replay traces are unavailable, generate a fixed corpus of $M = 216$ Terminal-Bench trajectories (and $M = 70$ SWE-bench Pro trajectories) with deterministic RNG seeding so that empirical quantiles match §3.1 and Fig. 3 within $\le 5\%$:

1. **Shared System-Prompt Prefix (`[Calibrated Default]`):**
   - Every trajectory starts with a shared agent harness system prompt of length $P_{\text{sys}} = 4{,}096$ tokens (Terminal-Bench) or $8{,}192$ tokens (SWE-bench Pro) drawn from a small pool of $G_{\text{sys}} = 4$ system templates.
   - *Physical role:* Matches the observed low-reuse floor $h_{\min} \approx 0.27\text{–}0.30$ in Fig. 6b (shared prefixes plus ultra-short-gap returning calls survive LRU thrashing).
2. **Terminal-Bench Trajectory Generation (`[Calibrated Default]`):**
   - **Turn count $K_i$:** Shifted negative-binomial / lognormal rounded to integer in $[5, 110]$, mean $K = 32.91$, median $\approx 26$, SD $\approx 22$.
   - **Initial task prompt $P_{i,1}$:** $P_{\text{sys}} + \Delta_{\text{task}, i}$, with $\Delta_{\text{task}, i} \sim \text{LogNormal}(\mu = \ln 4500, \sigma = 0.65)$ clipped to $[512, 32{,}768]$ tokens (total $P_{i,1}$ median $\approx 8.6\text{K}$).
   - **Per-turn output $O_{i,k}$:** $\text{LogNormal}(\mu = \ln 160, \sigma = 1.30)$ clipped to $[16, 4{,}096]$ tokens (exact median $= 160$, mean $O_{\text{mean}} \approx 355$, matching coding-agent right-tailed code-generation turns and aligning 1D/3D decode saturation ceilings with Fig. 8a–b).
   - **Per-turn tool observation $\Delta_{\text{tool}, i, k}$:** Session-correlated growth multiplier $s_i \sim \text{LogNormal}(0, 0.55)$ times $\text{LogNormal}(\mu = \ln 450, \sigma = 0.85)$ clipped to $[32, 16{,}384]$ tokens (so $O_{i,k} + \Delta_{\text{tool}, i, k}$ gives median prompt $25.6\text{K}$ and $98.2\%$ prefix overlap).
   - **Verification against §3.1 & Fig. 3a:** Produces call-level median prompt $25.6\text{K} \pm 1.5\text{K}$, p90 prompt $77\text{K} \pm 4\text{K}$, mean prompt $P \approx 37\text{K}$, active-session mean context $\bar{c} \approx 30\text{K}\text{–}38\text{K}$, median peak context $40\text{K} \pm 2\text{K}$, consecutive-call prefix overlap $98.2\% \pm 0.5\%$, and healthy uncached work $\approx 1.38\text{K}$ tokens/call (yielding $\sim 2.5\text{K}$ tok/s at $\lambda = 3.3$ sess/min).
   - **Inter-call tool gaps $g_{i,k}$ (Fig. 3b calibration):** Log-normal mixture matching Fig. 3b CDF checkpoints ($F(0.1\text{ s}) \approx 0.10$, $F(0.42\text{ s}) = 0.50$, $F(1.0\text{ s}) \approx 0.72$, $F(10\text{ s}) \approx 0.91$, $F(100\text{ s}) \approx 0.988$, max $\le 300\text{ s}$):
     - With probability $0.82$: $\text{LogNormal}(\mu = \ln 0.30, \sigma = 0.95)$ (fast local shell/file tools).
     - With probability $0.18$: $\text{LogNormal}(\mu = \ln 14.0, \sigma = 1.20)$ (builds/tests/network commands), clipped at $300\text{ s}$.
     - Yields median $= 0.42\text{ s}$ and mean tool gap $g \approx 4.5\text{ s}$ (so $K \cdot g \approx 148\text{ s}$ default tool time; scaled by $m_g \in \{1, 3, 10, 30\}$ in tool-time sweeps).
   - **Synthetic task text for Ridge predictor (§6.5):** Each trajectory $i$ is associated with a deterministic synthetic task prompt string composed of domain-specific vocabulary tokens correlated with its latent complexity factor $(K_i, s_i)$ plus noise tokens, calibrated so leave-one-trajectory-out Ridge regression reproduces Spearman $\rho_s \approx 0.64$ and log-error $\sigma \approx 0.54$ (Terminal-Bench) or $\rho_s \approx 0.56$ and $\sigma \approx 0.34$ (SWE-bench Pro).
3. **SWE-bench Pro Trajectory Generation (`[Calibrated Default]`):**
   - $M = 70$ trajectories; $P_{i,1}$ median $\approx 32\text{K}$ (large repository context), mean turns $K \approx 45$, per-turn increment tuned to yield median prompt $83\text{K}$, median peak context $107\text{K}$, median output $200$ tokens, and median tool gap $48\text{ ms}$ (mixture mean $\approx 0.8\text{ s}$).
4. **Short-Session Burst Cohort (§3.3):**
   - Subset of short trajectories (or truncated trajectories with $K_i \in [4, 12]$) whose healthy end-to-end completion time is $\le 5\text{ min}$, injected at $4\times$ base rate during minutes $[15, 25]$ (producing $\approx 65$ active burst sessions and $\approx 110$ total active sessions at minute 25 when base load is $3.3$ sess/min).
5. **Warm-Start Initialization (§3.1, §7.1):**
   - At $t = 0$, initialize $N_0$ active sessions (42 for H100 1P1D at 3.3 sess/min; in general $N_0 \approx \text{round}(\lambda_{\text{base}} \cdot T_{\text{healthy}})$) sampled mid-trajectory at a uniformly random turn $k \in [2, K_i - 1]$, with their prior prefix pre-populated in the prefill radix cache and remaining tool gap sampled from the residual gap distribution. Warm-start sessions are admitted immediately and **excluded** from session evaluation metrics.

### 2.4 Arrival Schedules & Traffic Profiles

| Scenario Family | Arrival Process $\lambda(t)$ | Duration & Evaluation Window | Source Ref |
| :--- | :--- | :--- | :--- |
| **Motivating Real/Sim Surge** | Base $\lambda_0 = 3.3$ sess/min; surge during $[15, 25]$ min of $+33\%$ ($1.33\lambda_0$) or $+100\%$ ($2.0\lambda_0$) | $100\text{ min}$ (goodput also reported over post-surge hour $[25, 85]$ min) | §3.2, Fig. 4 |
| **Causal Removal Intervention** | Base $3.3$ sess/min; short-session burst at $+4\times$ base rate during $[15, 25]$ min; compare natural drain vs. forced termination at $t = 25$ min | $100\text{ min}$ | §3.3, Fig. 5–6a |
| **Vulnerability Grid** | Base load $\in [0.4, 1.0] \times \lambda_{\text{overload}}$; 10-min surge during $[15, 25]$ min of $+25\%, +50\%, +100\%, +200\%, +300\%$ | $120\text{ min}$ (3 seeds per cell) | §4.1, Fig. 7 |
| **Cache-Tier × Tool-Time Sweep** | $+100\%$ surge during $[15, 25]$ min across cache tiers $\{\text{GPU}, 2\times, 10\times, 40\times\}$ and tool scales $\{1\times, 3\times, 10\times, 30\times\}$ | $120\text{ min}$ ($150\text{ min}$ for long tools) | §4.2, Fig. 8 |
| **Post-Surge Arrival Intervention** | Pre-surge $[0, 15]$ min at $0.5 \lambda_{\text{ref}}$; surge $[15, 25]$ min at $+100\%$ ($2\times$) or $+300\%$ ($4\times$) (or $[15, 35]$ min at $\times 6$ in §7.8); post-surge $[25, 120]$ min set to $\lambda_r \in \{0.1, 0.2, \dots, 0.9\}\lambda_{\text{ref}}$ with identical RNG state through surge end | $120\text{ min}$ (3 seeds) | §5.2, §7.8, Fig. 10, 22 |
| **Main End-to-End Policy Comparison** | Base $0.5 \lambda_c$; $\times 5$ surge ($5 \times$ base $= 2.5\lambda_c$) during $[15, 35]$ min (20 min). Six scenarios: $\{1\text{P}3\text{D}, 1\text{P}1\text{D}\} \times \{\text{default}, \text{tools}\times 3, \text{GPU-only}\}$, plus SWE-bench Pro from $2.6$ sess/min on 1P3D | $120\text{ min}$ ($150\text{ min}$ for tools $\times 3$); evaluated arrivals in $[0, 90]$ min | §7.1–§7.3, Fig. 12–14 |
| **Surge-Size Sweep** | 20-min surge during $[15, 35]$ min of factor $\in \{\times 3, \times 4, \times 5, \times 6\}$ from base $0.55 \lambda_c$ (1P3D default) or $0.66 \lambda_c$ (1P3D tools $\times 3$) | $120\text{ min}$ / $150\text{ min}$ | §7.4, Fig. 16 |
| **Steady-Load & Sustained-Overload Sweep** | Constant Poisson arrivals $\lambda \in [10, 19.4]$ sess/min on 1P3D (tools $\times 3$); sustained overload test = 1 h above $\lambda_c$ | $120\text{ min}$ | §7.4, §7.9, Fig. 17 |
| **Bailian-Like Bursty Trace** | Non-homogeneous Poisson process (NHPP) modulated by 1-min rate bins whose busiest 10-min window exceeds the hourly mean by $16\text{–}49\%$ (`[Paper]` §4.1); scaled to mean loads $[10, 20.4]$ sess/min (default) and $[5, 9.2]$ sess/min (outputs $\times 3$) | $120\text{ min}$ (Coder trace & Trace A profiles) | §4.1, §7.4, Fig. 18 |
| **Late Activation Recovery** | HiCache runs uncontrolled through $[0, 45]$ min (with $\times 5$ surge in $[15, 35]$ min); evaluated policy switched on at $t = 45$ min | $180\text{ min}$ (5 seeds) | §7.7, Fig. 21b |
| **Ablation Trigger Suite** | 1P3D host-tier: $\times 5$ (20m), $\times 8$ (20m), $\times 6$ (40m), `late` ($t=45$m); 1P3D GPU-only: $\times 5$, $\times 8$, `late`; 1P1D: $\times 4$ (20m); plus 1 h sustained overload on 1P3D | $120\text{–}180\text{ min}$ (5 seeds) | §7.9, Fig. 23–24 |

---

## 3. Hardware, Engine & Cache Calibration Spec (§3.1, §4.2, §6.6, §7.1, §7.10)

### 3.1 Deployment Topologies & Hardware Capacities

Per §3.1, §4.2, §7.1, and §7.10, single-decode (`1P1D`) sweeps map to the **H100 NVL** hardware profile, while multi-decode (`1P3D`, `2P6D`) sweeps map to the **H200** hardware profile (with an explicit H100 `1P3D` profile also used in §4.2 and Fig. 9a).

| Parameter | Symbol | H100 NVL Profile | H200 Profile | Tag & Basis |
| :--- | :---: | :---: | :---: | :--- |
| Page (Block) Size | $b_{\text{page}}$ | 64 tokens | 64 tokens | `[Paper]` §7.1 |
| Prefill GPU Prefix Cache Capacity (per P) | $C_G^{(1)}$ | $1.09 \times 10^6$ tokens | $2.18 \times 10^6$ tokens | `[Paper]` §3.1 (H100 exact); §4.2 ("roughly twice" on H200) |
| Decode KV Memory Capacity (per D) | $D_{\text{KV}}^{(1)}$ | $1.66 \times 10^6$ tokens | $3.32 \times 10^6$ tokens | `[Paper]` §3.1 (H100 exact); §4.2 ("roughly twice" on H200) |
| Default HiCache Inclusive Host Tier (per P) | $C_H^{(1)}$ | $2\,C_G^{(1)} = 2.18\text{M}$ tok | $2\,C_G^{(1)} = 4.36\text{M}$ tok | `[Paper]` §7.1 ("twice the GPU prefix capacity"; swept $0, 1\times, 2\times, 4\times, 8\times, 10\times, 40\times$) |
| Saturated Prefill Throughput (per P) | $\mu_p$ | $31{,}000$ tok/s | $52{,}000$ tok/s | `[Paper]` §3.4 (H100 exact $31\text{K}$); §4.2 ("$1.6\text{–}1.75\times$" $\to 1.68\times$) |
| Recurrent-State Slot Limit (per P / per D) | $S_{\text{rec}, P}, S_{\text{rec}, D}$ | $512 / 256$ slots | $1{,}024 / 512$ slots | `[Calibrated Default]` (§2, §7.1 hybrid linear-attention constraint; 30/40 layers are recurrent) |
| PD KV Transfer Charge (Fixed Default) | $t_{\text{xfer}}$ | $10\text{ ms}$ | $10\text{ ms}$ | `[Paper]` §7.10 (prompt-proportional sensitivity changes BASIN goodput $\le 1.4\%$) |
| Decode Inter-Token Latency (ITL) SLO | $\text{ITL}_{\text{SLO}}$ | $50\text{ ms}$ | $50\text{ ms}$ | `[Paper]` §7.1 |
| Per-Call Gateway/Engine Fixed Overhead | $t_{\text{ovh}}$ | $35\text{ ms}$ | $25\text{ ms}$ | `[Calibrated Default]` (keeps unloaded TTFT $\approx 0.15\text{–}0.20\text{ s}$ matching §3.2) |

**Aggregate Deployment Capacities** for $N_P$ prefill and $N_D$ decode instances:
$$C_G = N_P C_G^{(1)}, \qquad C_H = N_P C_H^{(1)}, \qquad D_{\text{KV}} = N_D D_{\text{KV}}^{(1)}.$$

### 3.2 Prefill Compute & Token-Position Cost Model
Per §7.1, prefill execution time depends on uncached suffix length $u$ and prefix starting position $s = P - u$ (quadratic attention component on the 10 full-attention layers plus linear component on FFN/MoE and 30 linear-attention layers):
$$t_{\text{prefill}}(u, s) = t_{\text{ovh}} + \frac{u}{\mu_p} \left(1 + \beta_q \frac{s + u/2}{P_{\text{ref}}}\right)$$
- **`[Calibrated Default]`:** $\beta_q = 0.18$, $P_{\text{ref}} = 40{,}000$ tokens (captures mild attention-cost growth at long context while keeping effective throughput near $\mu_p \approx 31\text{K}$ tok/s on H100 and $52\text{K}$ tok/s on H200 for typical Terminal-Bench prompts, and matching SWE-bench Pro's longer 83K–107K prompt scaling).
- **HiCache Host-Tier Fetch Cost (`[Calibrated Default]`):** Reading $h_{\text{host}}$ tokens from CPU host memory into prefill GPU HBM adds PCIe transfer latency $h_{\text{host}} / B_{\text{PCIe}}$ with $B_{\text{PCIe}} = 450{,}000$ tok/s (H100) / $650{,}000$ tok/s (H200) (i.e., ~35–50 GB/s effective over PCIe Gen5 at ~32–40 KB/tok, yielding ~50–60 ms for a 25K prompt).
- **Decode-Lent Unit Fetch Cost (`[Paper]` §6.6 + `[Calibrated Default]`):** Over NVLink NIXL with layer-pipelined overlap, a 25K-token unit transfers in "tens of milliseconds" (`[Paper]` §6.6). Modeled as $t_{\text{lend\_fetch}}(m_{\text{lent}}) = 10\text{ ms} + m_{\text{lent}} / B_{\text{NVLink}}$ with $B_{\text{NVLink}} = 1.2 \times 10^6$ tok/s (H200 NVLink) / $6.0 \times 10^5$ tok/s (H100), partially overlapped with prefill execution (effective exposed overhead $\approx 25\text{–}35\text{ ms}$ for 25K tokens).

### 3.3 Decode Step Latency Model (`[Calibrated Default]` fitted to §4.2, §7.1, §7.10)
Per §7.10, decode step latency (ITL) on a single decode instance is a linear function of active batch size $b$ and aggregate running context tokens $R = \sum_{j=1}^b c_j$ (the paper's empirical H200 fit achieves $\text{RMSE} = 0.57\text{ ms}$):
$$\text{ITL}(b, R) = a_0 + a_b\, b + a_R\, R \quad (\text{ms/step}).$$
Calibrated jointly with the Terminal-Bench output length distribution (median $= 160$ tokens, mean $O_{\text{mean}} \approx 355$ tokens) so that decode saturation matches Fig. 8a (`3.25` sess/min recoverable on H100 `1P1D`) and Fig. 8b / §7.4 (`18.5–19.5` sess/min critical rate on H200 `1P3D`):

- **H100 NVL (per D) `[Calibrated Default]`:** $a_0 = 12.0\text{ ms}$, $a_b = 0.25\text{ ms/req}$, $a_R = 2.00 \times 10^{-5}\text{ ms/tok}$.
  - Unloaded ($b = 1, R = 25.6\text{K}$): $\text{ITL} = 12.8\text{ ms}$ ($\approx 78\text{ tok/s}$, batch-1 mean call decode $= 4.5\text{ s}$).
  - Near KV saturation ($b = 38, R = 1.45\text{M}$): $\text{ITL} = 50.5\text{ ms}$ (crosses the $50\text{ ms}$ ITL SLO right at memory fill), yielding 1D decode saturation throughput $\approx 3.8\text{ sess/min}$ and $+100\%$-surge recoverable load $\approx 3.25\text{ sess/min}$ (matching Fig. 8a).
- **H200 (per D) `[Calibrated Default]`:** $a_0 = 9.0\text{ ms}$, $a_b = 0.16\text{ ms/req}$, $a_R = 1.00 \times 10^{-5}\text{ ms/tok}$ (reflecting H200's 4.8 TB/s HBM3e bandwidth and $2\times$ KV memory).
  - Unloaded ($b = 1, R = 25.6\text{K}$): $\text{ITL} = 9.4\text{ ms}$ ($\approx 106\text{ tok/s}$, batch-1 mean call decode $= 3.3\text{ s}$).
  - Near KV saturation ($b = 76, R = 2.90\text{M}$): $\text{ITL} = 50.2\text{ ms}$, yielding 3D decode saturation throughput $\approx 20.5\text{ sess/min}$ and profiled critical rate $\approx 18.5\text{–}19.5\text{ sess/min}$ (matching Fig. 8b, §5.2, and §7.4).

### 3.4 KV Reservation & Retraction Mechanics
1. **Pre-Prefill Reservation (Default SGLang / `HiCache`, §3.4):**
   - A returning or new call must first acquire a KV reservation of size $P_{i,k} + O_{\text{reserve}}$ on a decode instance **before** entering prefill execution.
   - While the request queues and runs on prefill, those reserved decode KV pages remain idle and unusable by other requests. Under cache collapse, idle prefill-waiting reservations consume up to two-thirds of decode KV memory (`[Paper]` §3.4, Fig. 6d), causing decode-memory starvation ($Q_D > 0$, waits $\approx 25\text{ s}$) even when active decode concurrency drops by half.
2. **Post-Prefill Reservation (BASIN Extension, §6.2, §6.6):**
   - A call runs prefill first (retaining its prompt KV on prefill until transfer), then enters the decode-memory queue $Q_D$ to reserve decode KV immediately before PD transfer.
   - Prevents prefill-queued requests from locking decode headroom, keeping idle decode memory available both for running decode requests and for BASIN's lent prefix units.
3. **Decode Retraction:**
   - As active decoding requests generate tokens, their KV grows by 1 token/step. If free decode KV hits zero, the engine first synchronously reclaims any lent prefix units (BASIN), and only if no lent units remain does it retract (preempt) the lowest-priority running decode request, returning it to the prefill queue.

### 3.5 Multi-Tier Prefix Cache & Eviction Architecture
- **Granularity:** Page-aligned chunks of $b_{\text{page}} = 64$ tokens organized as a prefix radix tree (per prefill instance). Each active prefix also occupies 1 recurrent-state slot (bounded by $S_{\text{rec}, P}$ on prefill GPU; hybrid model requirement §2, §7.1).
- **Tier Hierarchy (Write-Through Inclusive HiCache):**
  1. **Prefill GPU Radix Cache ($C_G^{(1)}$):** Fastest hit (zero transfer penalty). Managed by LRU eviction (or ablation policy: Oracle/MIN, Tool-Gap Pinning, Largest-First).
  2. **Prefill Host Memory Tier ($C_H^{(1)}$):** Inclusive of GPU tier ($C = \max(C_G, C_H)$). Evicted GPU pages remain accessible in host RAM until evicted from host LRU; fetching back incurs host-to-GPU transfer time.
  3. **Decode-Lent Prefix Units ($L \le \phi D_{\text{KV}}$):** Managed across decode instances when BASIN lending is enabled (§6.2). Prefill tracks a per-session index `(decode_instance_id, unit_token_len)`. On a call arrival, prefill takes the longest prefix match among GPU, host, and decode-lent unit; only the unmatched tail is prefilled.

---

## 4. Fluid ODE Model & Vulnerability Classifier (§5.1–§5.3, Eqs. 1–4, Figs. 6b, 9, 10)

### 4.1 Analytical Hit-Rate Curve $h(x)$ (Fig. 6b)
Let $x = W / C = N \bar{c} / C$ be the normalized working-set pressure. To match the empirical 2-minute window medians in Fig. 6b ($h \approx 0.95$ for $x \le 1.0$, gentle decline to $0.80$ near $x = 1.75$, cliff knee at $x_k \approx 1.9$, sharp transition through $x \in [1.9, 2.4]$, floor $h_{\min} \approx 0.28$ for $x \ge 2.5$), use the calibrated smooth, strictly monotone **weighted dual-sigmoid** **`[Calibrated Default]`**:
$$h(x) = h_{\min} + (h_{\max} - h_{\text{mid}})\,\sigma\!\big(-k_{\text{pre}}(x - x_{\text{pre}})\big) + (h_{\text{mid}} - h_{\min})\,\sigma\!\big(-k_{\text{cliff}}(x - x_{\text{cliff}})\big)$$
where $\sigma(z) = (1 + e^{-z})^{-1}$ and:
- $h_{\max} = 0.96$, $h_{\text{mid}} = 0.82$, $h_{\min} = 0.28$
- $x_{\text{pre}} = 1.55$, $k_{\text{pre}} = 4.5$ (reproduces $h(1.0) \approx 0.95$, $h(1.5) \approx 0.89$, $h(1.75) \approx 0.81$)
- $x_{\text{cliff}} = 2.08$, $k_{\text{cliff}} = 8.5$ (reproduces knee onset $x_k \approx 1.90$ with $h(1.90) \approx 0.75$, steep drop $h(2.10) \approx 0.53$, $h(2.35) \approx 0.33$, floor $h(2.7) \approx 0.28$).
- For deployments with profiled cliff scale $\kappa \neq 1$ (e.g., multi-prefill routing in §6.5, §7.6), evaluate $h(x / \kappa)$ so the effective cliff lies at $W_c = \kappa x_k C_{\text{eff}}$.

**Cache Hysteresis Extension (`[Paper]` §5.2, Fig. 10b):**
In the discrete-event simulator, hysteresis emerges organically from LRU write amplification during queue backlogs: at $W/C \in [1.6, 1.7]$, healthy runs retain $h \in [0.81, 0.93]$ while post-collapse runs remain stuck at $h \in [0.26, 0.37]$. When visualizing hysteresis analytically in the ODE model, replace static $h(x)$ with a first-order relaxed cache-warmth state $h(t)$:
$$\tau_h \frac{dh}{dt} = h_{\text{eq}}\!\big(W/C,\; \text{queue\_delay}\big) - h(t),$$
where $\tau_h \approx 120\text{–}300\text{ s}$ captures the time required to recompute and repopulate evicted prefixes, or evaluate the effective working-set inflation $W_{\text{eff}} = N \bar{c} \cdot (1 + \eta\, \text{TTFT}/g)$ caused by prefixes aging in LRU during prefill queueing!

### 4.2 Governing Fluid Equations (Eqs. 1–4)

#### Equation (1): Open-Entry Population Balance (`[Paper]` §5.1)
$$\frac{dN}{dt} = \lambda(t) - \frac{X(N)}{K}, \qquad D(N) = \frac{X(N)}{K}$$
with the three component call-throughput bounds:
1. **Closed-loop demand bound:**
   $$X_{\text{loop}}(N) = \frac{N}{g + L_0}$$
   where $g$ is mean inter-call tool gap and $L_0$ is unloaded mean call latency.
2. **Cache-dependent prefill bound:**
   $$X_{\text{prefill}}(N) = \frac{\mu_p}{u(N)}, \qquad u(N) = \max\!\Big(n_{\text{new}},\; \big(1 - h(N \bar{c} / C)\big) P\Big)$$
   where $\mu_p$ is saturated prefill throughput, $P$ is mean prompt length, $n_{\text{new}}$ is mean uncached suffix per call under full retention, and $\bar{c}$ is mean active-session context length.
3. **Decode capacity bound:**
   $$X_{\text{decode}} = \frac{B_{\text{dec}}}{L_{\text{dec}}(B_{\text{dec}})}, \qquad B_{\text{dec}} = \min\!\left(\frac{D_{\text{KV}}}{P_{\text{dec}}},\; N_D S_{\text{rec}, D}\right)$$
   where $L_{\text{dec}}(B_{\text{dec}}) = O_{\text{mean}} \cdot \text{ITL}\!\big(B_{\text{dec}}/N_D,\; B_{\text{dec}} P_{\text{dec}} / N_D\big)$ (in seconds).
4. **Smooth minimum combination (`[Calibrated Default]` for smooth-min operator in §5.1):**
   $$X(N) = \left( X_{\text{loop}}(N)^{-p} + X_{\text{prefill}}(N)^{-p} + X_{\text{decode}}^{-p} \right)^{-1/p}, \qquad p = 6.$$

#### Equilibria, Tipping Point, and Bistable Region (`[Paper]` §5.1, Fig. 9a)
- **Peak population & departure rate:** $N^* = \arg\max_{N > 0} D(N)$, $D^* = D(N^*)$.
- **Low-reuse departure floor:** $D_{\text{low}} = \lim_{N \to \infty} D(N) = K^{-1}\big(X_{\text{prefill}}(\infty)^{-p} + X_{\text{decode}}^{-p}\big)^{-1/p}$.
- **Metastable vulnerability band:** Whenever $D_{\text{low}} < D^*$, every constant base arrival rate $\lambda \in (D_{\text{low}}, D^*)$ produces two equilibria solving $D(N) = \lambda$:
  - **Stable healthy equilibrium $N_s < N^*$** ($D'(N_s) > 0$).
  - **Unstable tipping point $N_u > N^*$** ($D'(N_u) < 0$).
- If a transient surge pushes $N(t) > N_u$, then after $\lambda(t)$ returns to $\lambda$, $dN/dt = \lambda - D(N) > 0$ permanently and population diverges (trapped state). Recovery requires temporarily reducing arrivals below $D_{\text{low}}$ (or shedding/terminating active sessions to push $N < N_u$ and restore cache warmth).

#### Equation (2): Memory-Based Vulnerability Criterion (`[Paper]` §5.1)
Comparing the cache-cliff population $N_c \approx 1.9\, C / \bar{c}$ against decode-memory saturation population $N_d \approx D_{\text{KV}} / (f \bar{c})$, where $f \in (0, 1]$ is the fraction of active sessions currently in service (prefill + decode, not running tools):
$$C \lesssim \frac{D_{\text{KV}}}{2 f}.$$
Notice that $\bar{c}$ and per-token KV byte size cancel out. Increasing decode instances ($D_{\text{KV}} \uparrow$) or tool times ($f \downarrow$) pushes the deployment into the cache-first regime; expanding host cache ($C \uparrow$) moves it toward the decode-first regime.

#### Equations (3) & (4): Entry Control & External Backlog Dynamics (`[Paper]` §5.3)
Let $Q(t)$ denote sessions parked prior to their first call (zero cached context) and $I(t)$ be the admission rate into active population $N(t)$:
$$\frac{dN}{dt} = I(t) - D(N), \qquad \frac{dQ}{dt} = \lambda(t) - I(t). \tag{3}$$
Summing gives total unfinished-session conservation: $\frac{d(N + Q)}{dt} = \lambda(t) - D(N)$. Under sustained overload $\lambda > D(N^*)$, total backlog grows at least at rate $\lambda - D(N^*)$ regardless of ordering or admission, proving the necessity of shedding or capacity expansion.

When resident-first priority or working-set admission pins $N(t) \approx N^*$:
$$\frac{dQ}{dt} \simeq \lambda(t) - D(N^*), \tag{4}$$
so a surge-induced backlog of $S$ sessions at constant post-surge load $\lambda < D(N^*)$ drains in time $T_{\text{drain}} \approx S / (D(N^*) - \lambda)$, diverging as $\lambda \to D(N^*)^-$.

### 4.3 36-Deployment Vulnerability Classifier (§5.1, Fig. 9b)
To incorporate both compute service rates and memory capacities, compute the dimensionless cache-to-decode throughput ratio:
$$\rho_{\text{model}} = \frac{\max_{N > 0} \Big( X_{\text{loop}}(N)^{-p} + X_{\text{prefill}}(N)^{-p} \Big)^{-1/p}}{X_{\text{decode}}}.$$
- **Classification Rule (`[Paper]` §5.1):** Flag deployment as **cache-first vulnerable** if $\rho_{\text{model}} \le 1.01$ (1% crossover tolerance). Otherwise classify as **decode-first safe**.
- **36-Deployment Grid Specification:**
  - The paper evaluates 36 simulated deployments spanning P:D ratios (`1P1D`, `1P3D`), cache tiers (`GPU`, `2×`, `10×`, `40×`), and tool-time multipliers (`1×`, `3×`, `10×`, `30×`), yielding 17 cache-first and 19 decode-first deployments.
  - Fig. 8 explicitly tabulates 32 cells: 16 `1P1D` (H100) cells (3 cache-first: `GPU×10`, `GPU×30`, `2××30`; 13 decode-first) + 16 `1P3D` (H200) cells (9 cache-first: `GPU×{1,3,10,30}`, `2××{1,3,10,30}`, `10××30`; 7 decode-first).
  - **`[Calibrated Default]` for the 4 additional cells completing the 36-deployment grid** (not individually tabulated in Fig. 8, plotted as additional points in Fig. 9b): augment Fig. 8's 32 cells with the intermediate `4×` host tier on H200 `1P3D` across all four tool-time multipliers `{1×, 3×, 10×, 30×}` (or equivalently `H100 1P3D` at `{GPU, 2×}` × `{1×, 3×}`), yielding 36 deployments with ~16–18 cache-first cases verified directly against simulator overload hit rate ($h_{\text{overload}} < 0.75$).
- **Target Performance (`[Paper]` §5.1, Fig. 9b):** **100% recall on cache-first deployments** (0 missed!), overall accuracy $\approx 75\text{–}85\%$ (paper: 17/17 cache-first flagged, 8/19 decode-first over-cautiously flagged, 28/36 = 78% overall).

---

## 5. Exact BASIN Controller Specification (§6.1–§6.6, Table 1, Algorithm 1)

### 5.1 Architecture & Telemetry Signals
A session gateway sits ahead of the PD router and tracks per-session state across turns and tool gaps (Fig. 11). Every telemetry poll interval ($5\text{ s}$), the gateway observes:
- $Q_P$: outstanding prefill work (queued prefill tokens / prefill queue wait).
- $Q_D$: number of post-prefill requests waiting for decode KV reservation.
- $h$: observed prefix hit rate over the recent telemetry window.
- $N$: count of active admitted (resident) sessions, including tool-idle sessions.
- $\bar{c}$: EMA-smoothed mean context length across active sessions.
- $\bar{\lambda}$: long-run smoothed session arrival rate.
- $W \leftarrow N \bar{c}$: live working-set demand signal (newly admitted sessions immediately contribute $\bar{c}$).

### 5.2 Complete Parameter Table

| Symbol | Meaning | Default Value | Tag | Sensitivity Sweep (§7.9, Fig. 24a) |
| :--- | :--- | :---: | :---: | :--- |
| $\Delta$ | Nominal control loop interval | $30\text{ s}$ | `[Paper]` §6.6 | $15\text{ s} / 60\text{ s}$ |
| $\Delta_{\text{fast}}$ | Fast control interval (while backlog or any control active) | $5\text{ s}$ | `[Paper]` §6.6 | — |
| $x_k$ | Reference hit-rate curve knee ($W/C$) | $1.9$ | `[Paper]` §6.1, §6.5 | — |
| $\kappa$ | Offline-profiled lower-quartile cliff scale | $1.0$ (1P); $0.81 / 1.38 / 0.55$ (2P6D routers) | `[Paper]` §6.5, §7.6 | $0.5\times\text{–}2.0\times$ |
| $\lambda_c$ | Offline-profiled peak departure rate (critical rate) | Profiled per deployment | `[Paper]` §6.1, §6.5 | — |
| $m$ | Cliff safety margin | $0.9$ | `[Paper]` §6.6 | $0.7 / 1.0$ |
| $\alpha_L$ | Lending activation threshold (fraction of prefill-only $B_0^0$) | $0.8$ | `[Paper]` §6.6 | $0.5\text{–}0.7 / 0.95\text{–}1.0$ |
| $\alpha_O$ | Priority ordering activation threshold (fraction of $B_0$) | $0.9$ | `[Paper]` §6.6 | $0.5\text{–}0.7 / 0.95\text{–}1.0$ |
| $\alpha_R$ | Admission release hysteresis threshold (fraction of $B_0$) | $0.8$ | `[Paper]` §6.6 | $0.5\text{–}0.7 / 0.95\text{–}1.0$ |
| $\phi$ | Maximum fraction of aggregate decode KV lent as prefix units | $0.5$ | `[Paper]` §6.6 | $0.3 / 0.7$ |
| $T_s$ | Head-of-parked-queue wait horizon for shedding | $15\text{ min}$ ($900\text{ s}$) | `[Paper]` §6.6 | $7.5 / 30\text{ min}$ |
| $r$ | Size-to-time priority conversion rate | $30\text{ tokens/s}$ | `[Paper]` §6.6 | $10 / 100\text{ tokens/s}$ |
| $[B_{\min}, B_{\max}]$ | Bounded PFF budget adaptation range | $[0.5\,B_0,\; 2.0\,B_0]$ | `[Calibrated Default]` | Wide variant $[0.25, 4.0]B_0$ (§7.9) |
| $(\delta_{\text{up}}, \delta_{\text{down}})$ | PFF multiplicative budget step up / down per interval | $(+0.08,\; -0.12)$ | `[Calibrated Default]` | Doubled steps tested (§7.9) |
| $(\epsilon_{\text{hi}}, \epsilon_{\text{lo}})$ | Hit-rate deadband below `plateau` to grow / shrink $B$ | $(0.03,\; 0.08)$ | `[Calibrated Default]` | — |
| $T_{\text{cool}}$ | Cool-down duration before releasing an active control | $60\text{ s}$ | `[Calibrated Default]` | Impl. sensitivity (§7.9) |
| $T_{\text{persist}}$ | Backlog persistence window (`QP` or `QD` trigger) | $10\text{ s}$ (2 polls) | `[Calibrated Default]` | Impl. sensitivity (§7.9) |
| $\tau_c$ | EMA smoothing time constant for $\bar{c}$ (and $\bar{\lambda}$) | $20\text{ min}$ ($1200\text{ s}$) | `[Calibrated Default]` | Slow variant $90\text{ min}$ (§7.9) |
| $\rho_{\text{reopen}}$ | Gradual budget growth per interval during queue reopening | $+0.15\,B_0$ | `[Calibrated Default]` | Impl. sensitivity (§7.9) |
| $\theta_{\text{adopt}}$ | Spare decode KV fraction required to adopt new lent units | $0.20$ (with $Q_D = 0$) | `[Calibrated Default]` | Impl. sensitivity (§7.9) |
| $\theta_{\text{reclaim}}$ | Low spare decode KV fraction triggering proactive reclamation | $0.10$ | `[Calibrated Default]` | Impl. sensitivity (§7.9) |

### 5.3 Exact State Machine & Control Loop Pseudocode (Algorithm 1)

```text
STATE VARIABLES:
  admit: bool = False          # Denning working-set admission active
  lend:  bool = False          # Decode-memory prefix lending active
  order: bool = False          # Fixed-priority ordering active on both queues
  B:     float = +inf          # Current admission working-set reservation budget
  plateau: float = 0.95        # Smoothed healthy baseline prefix hit rate
  L_ema: float = 0.0           # Smoothed retained lent-unit capacity (tokens)
  clear_since: dict[str, float | None] = {admit: None, lend: None, order: None}
  backlog_since: float | None = None

ON NEW SESSION i ARRIVAL AT TIME a_i:
  W_hat[i] <- predict_peak_context(session_i.task_text, session_i.first_prompt_len)
  # (In BASIN-Arrival prototype: p[i] <- a_i, reservation uses current context)
  p[i] <- a_i + W_hat[i] / r                    # FIXED for entire session lifetime
  enqueue session i into parked_queue (min-heap ordered by p[i])
  dispatch_parked_admissions()                  # Line 16 (immediate check)

EVERY CONTROL TICK (period = Delta_fast=5s if backlog or admit or lend or order else Delta=30s):
  # --- Line 1: Telemetry & Working-Set Signal ---
  read (Q_P, Q_D, h, N, c_bar, lambda_bar)
  W <- N * c_bar

  # --- Lines 3–6: Effective Capacity & Decode-Memory Lending ---
  C <- max(C_G, C_H)                            # Inclusive prefill cache tiers
  B0_prefill <- min(m * kappa * x_k * C, C)     # B_0^0 (prefill tiers only)

  spare_decode <- (Q_D == 0) and (active_plus_queued_decode_KV <= (1 - theta_adopt) * D_KV)
  want_lend <- (W >= alpha_L * B0_prefill or admit) and spare_decode
  lend <- update_with_cooldown("lend", want_lend, t_now, T_cool)

  L_raw <- min(current_held_lent_tokens(), phi * D_KV)
  L_ema <- smooth(L_ema, L_raw)                 # Smoothed retained lent capacity
  C_eff <- max(C, C_G + L_ema)                  # Overlap-aware aggregate capacity
  W_c   <- kappa * x_k * C_eff
  B0    <- min(m * W_c, C_eff)                  # Reference budget

  # --- Lines 7–12: Denning Admission & PFF Budget Adaptation ---
  want_admit <- (W >= B0) or (admit and W >= alpha_R * B0)
  if want_admit:
      clear_since["admit"] <- None
      if not admit:
          admit <- True
          B <- B0                               # Initialize adapted budget at reference
      # Page-Fault-Frequency (PFF) budget adaptation within [B_min, B_max]
      B_min <- 0.5 * B0
      B_max <- 2.0 * B0
      if len(parked_queue) > 0 and h >= plateau - eps_hi:
          # Healthy reuse while sessions wait: grow B cautiously
          B <- min(B_max, B * (1.0 + delta_up))
      elif h < plateau - eps_lo:
          # Reuse deteriorating: contract B toward measured resident demand
          res_demand <- sum(W_hat[j] for j in resident_sessions)
          B_target <- min(B * (1.0 - delta_down), max(B_min, res_demand * (1.0 - delta_down)))
          B <- max(B_min, B_target)
      else:
          B <- clamp(B, B_min, B_max)
      # Note (§6.4): keep lent capacity L_ema reflected in B0 during healthy-hit-rate prefill backlog
  else:
      # Condition cleared; enforce cool-down before releasing admission
      admit <- update_with_cooldown("admit", False, t_now, T_cool)
      if not admit:
          if len(parked_queue) > 0:
              # Line 9–10: Gradual reopening prevents thundering herd
              B <- min(B_max_reopen, (B if isfinite(B) else B0) + rho_reopen * B0)
          else:
              # Line 11–12: Fully idle admission; refresh healthy hit-rate plateau
              B <- +inf
              plateau <- 0.9 * plateau + 0.1 * h

  # --- Lines 13–15: Fixed-Priority Queue Ordering ---
  backlog_now <- (Q_P > Q_P_threshold) or (Q_D > 0)
  if backlog_now:
      if backlog_since is None: backlog_since <- t_now
  else:
      backlog_since <- None
  backlog_persists <- (backlog_since is not None) and ((t_now - backlog_since) >= T_persist)

  want_order <- backlog_persists or (W >= alpha_O * B0) or admit
  order <- update_with_cooldown("order", want_order, t_now, T_cool)
  set_engine_queue_policy(prefill_queue, decode_mem_queue, key=(p[i] if order else FCFS))

  # --- Line 16: Admission Dispatch ---
  dispatch_parked_admissions()

  # --- Lines 17–18: Persistent Excess-Demand Shedding ---
  if lambda_bar > lambda_c and len(parked_queue) > 0:
      head_session <- min_by_p(parked_queue)          # HIGHEST-priority parked session
      if (t_now - head_session.arrival_time) > T_s:
          victim <- max_by_p(parked_queue)            # LOWEST-priority parked session
          shed(victim)                                # At most ONE session per interval

PROCEDURE dispatch_parked_admissions():
  while len(parked_queue) > 0:
      cand <- min_by_p(parked_queue)
      res_sum <- sum(W_hat[j] for j in resident_sessions)
      if (not isfinite(B)) or (res_sum + W_hat[cand] <= B) or (len(resident_sessions) == 0):
          pop(parked_queue, cand)
          admit_to_residents(cand)
          submit_first_call(cand)
      else:
          break
```

### 5.4 Decode-Memory Unit Lending & Reclamation Rules (§6.2, §6.6)
1. **Unit Creation (Adoption):** When a call finishes decoding on decode instance $d$ and `lend == True`, decode retains the transferred prompt KV pages (plus prompt-end recurrent state snapshot for hybrid models) as a **lent unit** iff:
   - $Q_D = 0$ on instance $d$, AND
   - Active + queued decode KV $\le (1 - \theta_{\text{adopt}}) D_{\text{KV}}^{(1)}$, AND
   - Total lent KV across decode instances remains $\le \phi D_{\text{KV}}$ (evicting older lent units per reclamation order if adopting a new unit would exceed $\phi D_{\text{KV}}$).
2. **Reclamation Priority Order (Strict):**
   - **Trigger:** Proactive reclamation runs when free decode KV drops below $\theta_{\text{reclaim}} D_{\text{KV}}^{(1)}$; synchronous on-demand reclamation runs immediately whenever an active or incoming decode request needs KV pages.
   - **Order:**
     1. First reclaim **redundant copies** (units whose full prefix is still cached in prefill's GPU or host radix cache).
     2. Next reclaim remaining lent units in **LRU order**.
     3. Only after **all** lent units on instance $d$ are reclaimed may decode retract a running decode request.
3. **Turn Reuse:** On returning turn $k$ of session $i$, prefill checks local GPU + host radix match length $m_{\text{local}}$ against the latest lent unit length $m_{\text{lent}}$ in its per-session index. If $m_{\text{lent}} > m_{\text{local}}$, prefill fetches the missing $(m_{\text{lent}} - m_{\text{local}})$ prefix pages from decode instance $d$ over NVLink and prefills only $P_{i,k} - m_{\text{lent}}$ suffix tokens.

### 5.5 Offline Profiling & Cross-Fitted Ridge Peak-Context Predictor (§6.5)

#### Stepped Load Ramp Profiling
1. Sweep offered arrival rate in discrete steps, waiting at each step for active population $N$ to settle; record $(W/C, h)$ pairs and max sustainable departure rate $\lambda_c$.
2. Fit cliff scale $\kappa$ by minimizing squared error between observed $(W/C, h)$ and shifted reference curve $h_{\text{ref}}\!\big((W/C)/\kappa\big)$ (knee at $x_k = 1.9$).
3. Repeat across multiple seeds and set $\kappa$ to the **lower quartile (25th percentile)** across ramps (conservative against variance). For multi-prefill clusters (`2P6D`), profile each routing algorithm separately (`cache-aware`: $\kappa=0.81, \lambda_c=39$; `affinity`: $\kappa=1.38, \lambda_c=41$; `least-loaded`: $\kappa=0.55, \lambda_c=29$).

#### Cross-Fitted Ridge Regression for $\hat{W}_i$
- **Target:** $y_i = \ln(W_{\text{peak}, i})$ where $W_{\text{peak}, i} = \max_{k \le K_i} (P_{i,k} + O_{i,k})$.
- **Design Matrix at First Call:**
  - $X_{\text{text}} \in \mathbb{R}^{n \times V}$: TF-IDF matrix of the initial task text (computed strictly on each training fold, column-centered on training fold).
  - $X_{\text{len}} = [\ln(\text{task\_text\_chars}_i),\; \ln(P_{i,1})] \in \mathbb{R}^{n \times 2}$ (column-centered on training fold).
- **Semi-Penalized Ridge Objective:**
  $$\min_{\beta_0,\, w_{\text{len}},\, w_{\text{text}}} \; \sum_{i \in \text{train}} \Big(y_i - \beta_0 - X_{\text{len}, i}^\top w_{\text{len}} - X_{\text{text}, i}^\top w_{\text{text}}\Big)^2 + \lambda_{\text{ridge}} \|w_{\text{text}}\|_2^2.$$
  Crucially, $\beta_0$ and the two log-length weights $w_{\text{len}}$ are **unpenalized**; only the high-dimensional TF-IDF weights $w_{\text{text}}$ carry L2 regularization!
- **Cross-Fitting Protocol:** Leave-one-trajectory-out (LOTO) cross-fitting: every trajectory $i$ is predicted by a model (and TF-IDF vocabulary, IDF weights, centering means) fit exclusively on the remaining $M - 1$ trajectories. Prediction is $\hat{W}_i = \exp(\hat{y}_i)$.
- **Target Calibration Accuracy (`[Paper]` §6.5, §7.9):**
  - Terminal-Bench: Spearman rank correlation $\rho_s \approx 0.64$, log-error SD $\sigma \approx 0.54$.
  - SWE-bench Pro: Spearman rank correlation $\rho_s \approx 0.56$, log-error SD $\sigma \approx 0.34$.
- **Noise Perturbation Sensitivity (Fig. 24b):** Evaluate oracle peaks multiplied by independent lognormal noise $\hat{W}_i = W_{\text{peak}, i} \cdot \exp(\epsilon_i)$ with $\epsilon_i \sim \mathcal{N}(0, \sigma^2)$ for $\sigma \in \{0.0\text{ (true)}, 0.5, 0.7, 1.0\}$.

---

## 6. Exact Baselines & Ablations Specification (§7.1, §7.5, §7.9)

| System / Variant | Queue Ordering (Prefill & Decode) | Admission Control | Cache / Resource Extension | KV Retention / Reservation | Shedding |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`HiCache`** | FCFS | None | GPU + HiCache host tier ($C_H$) | Standard LRU; pre-prefill decode KV reservation | None |
| **`CONCUR`** | FCFS + turn-boundary pausing | Concurrency window regulated by **decode KV occupancy** (reserved + transferring + running) & prefix hit-rate threshold $= 0.7$ (`[Paper]` §7.1, raised from 0.2) | GPU + HiCache host tier | Standard LRU | None |
| **`ThunderAgent`** | FCFS (parked first calls held at router) | Fixed footprint bound $\sum_{j \in \text{res}} c_j \le \max(C_G, C_H)$ (`[Paper]` §7.1) | GPU + HiCache host tier | Standard LRU | None |
| **`Continuum`** | Arrival-time session priority ($p_i = a_i$) on both prefill & decode queues | None (implicit resident-first entry throttling via Eq. 3) | GPU + HiCache host tier | KV cache TTL pinning across tool gaps | None |
| **`Crossflow`** | FCFS | None | Elastic prefill execution on decode GPUs sharing mixed-step token budget; lease adapted to $50\text{ ms}$ ITL SLO (`[Paper]` §7.1); optional $20\text{ ms}$/chunk charge (§7.5) | Standard LRU (no extra cache capacity) | None |
| **`Composition`** | Arrival-time priority (`Continuum`) | Footprint bound $\max(C_G, C_H)$ (`ThunderAgent`) | Elastic decode prefill (`Crossflow`) | TTL pinning (`Continuum`) | None |
| **`BASIN-Arrival` (`prior`)** | Arrival-time priority ($p_i = a_i$) when `order` | Current-context reservation against adaptive budget $B$ | Decode-memory lending ($\phi = 0.5$) | Post-prefill reservation; redundant-first then LRU reclamation | Yes ($T_s = 15\text{ min}$) |
| **`BASIN` (Full)** | Fixed size-aware priority ($p_i = a_i + \hat{W}_i / r$) when `order` | Predicted peak-context reservation $\sum \hat{W}_j \le B$ with PFF adaptation & gradual reopening | Decode-memory lending ($\phi = 0.5$) | Post-prefill reservation; redundant-first then LRU reclamation | Yes ($T_s = 15\text{ min}$, shed max-$p_i$) |

### Baseline Implementation Details (`[Calibrated Default]` for Engine-Level Mechanics)
- **`CONCUR` Window Controller:** Maintains an additive-increase / multiplicative-decrease (AIMD) concurrency cap $N_{\max}$. Every $5\text{ s}$: if decode KV occupancy $> 0.85$ OR prefix hit rate $h < 0.70$, contract $N_{\max} \leftarrow \max(1, \lfloor 0.75 N_{\max} \rfloor)$ and enable turn-boundary pausing (delay releasing next turns of lowest-progress sessions while occupancy $> 0.85$); otherwise if sessions are waiting and occupancy $< 0.70$ and $h \ge 0.75$, increment $N_{\max} \leftarrow N_{\max} + 2$.
- **`Continuum` TTL Pinning:** Each session's latest prompt KV pages are marked non-evictable in the radix cache for a TTL window equal to $2\times$ recent median tool gap (capped at $30\text{ s}$) after each call completes; if pinned pages exceed $85\%$ of cache capacity, oldest-TTL pins are released first.
- **`Crossflow` Elastic Prefill Borrowing:** Whenever prefill queue has waiting work and a decode instance has ITL headroom below $50\text{ ms}$, the decode instance borrows a prefill chunk of size $u_{\text{chunk}} = \lfloor (\text{ITL}_{\text{SLO}} - \text{ITL}_{\text{curr}}) \cdot \mu_{p,\text{dec}} \rfloor$ tokens per mixed decode step (with $\mu_{p,\text{dec}} \approx 0.7 \mu_p$ effective mixed-step rate, plus optional fixed per-chunk overhead $t_{\text{chunk}} \in \{0\text{ ms}, 20\text{ ms}\}$ per §7.5), shrinking the lease immediately if step ITL exceeds $50\text{ ms}$.

### Required Ablation Matrix (§7.5, §7.8, §7.9)
1. **Mechanism ablations (Fig. 23):** `w/o lending`, `w/o priority order` (keeps predicted admission + lending, FCFS engine queues), `w/o admission`, `lending only`, `prior` (`BASIN-Arrival`), plus `BASIN, priority only` (Fig. 22).
2. **Budget-formulation ablations (§7.9):** cliff-only bound ($B_0 = m \kappa x_k C_{\text{eff}}$ without capacity cap), drop lent capacity from $B$ during prefill compute backlog, always-on controls (no dynamic trigger/release).
3. **Eviction-policy ablations (§7.5):** `LRU`, `Next-Call-Oracle` (Belady/MIN knowing exact next return timestamp), `Tool-Gap Pinning`, `Largest-First`.
4. **Multi-prefill router ablations (`2P6D`, §7.6, Fig. 20):** `cache-aware` (longest prefix match), `affinity` (session-ID consistent hash), `least-loaded` (shortest prefill queue).

---

## 7. Evaluation Metrics, Run-State Classifier & Quantitative Reproduction Checklist (§4, §7.1–§7.9)

### 7.1 Formal Metric Definitions (`[Paper]` §4, §7.1)
1. **Evaluated Cohort:** All sessions arriving within the evaluation window $t \in [0, T_{\text{eval}}]$ (default $T_{\text{eval}} = 90\text{ min}$ for 120-min / 150-min runs; post-surge window $[25, 85]\text{ min}$ in §3.2). Warm-start sessions are excluded.
2. **Unloaded Reference Latency $T_i^{\text{ref}}$:**
   $$T_i^{\text{ref}} = \sum_{k=1}^{K_i} \Big(t_{\text{ovh}} + t_{\text{prefill}}(n_{\text{new}, i, k}, P_{i,k} - n_{\text{new}, i, k}) + t_{\text{xfer}} + O_{i,k}\cdot \text{ITL}(1, P_{i,k})\Big) + \sum_{k=1}^{K_i - 1} g_{i,k}.$$
3. **Session Slowdown:** $S_i = (t_{\text{finish}, i} - a_i) / T_i^{\text{ref}}$ (explicitly includes first-call admission/router wait).
4. **Goodput (sessions/h):**
   $$\text{Goodput} = \frac{1}{T_{\text{eval}} / 3600} \sum_{i \in \mathcal{E}} \mathbb{I}\!\Big[\text{completed}_i \;\land\; S_i \le 4.0 \;\land\; \text{frac\_steps\_within\_50ms}_i \ge 0.95\Big].$$
   Rejected, shed, and unfinished sessions count as failed ($0$ contribution to goodput and completion fraction).
5. **Latency & Shedding Summaries:** Median and p90 TTFT (note: in Fig. 18b, first-call TTFT of a parked session includes router wait), median / p90 / p99 first-call wait, median slowdown of completed sessions, completion fraction, shedding fraction, and ITL-violating session share (fraction of completed sessions with $> 5\%$ of decode steps exceeding $50\text{ ms}$).
6. **Late-Window Latency Metric ($L_{\text{late}}$, §4):** Maximum window-median TTFT across 2-min (or 5-min) bins in the final $30\text{ min}$ of the run; $L_{\text{late}} > 10\text{ s}$ flags persistent high latency.

### 7.2 20-Minute Window & Run-State Classifier (`[Paper]` §7.1)
Partition the run into contiguous 20-minute windows; evaluate the **final two windows** $W_{-2}$ and $W_{-1}$ (ensuring $W_{-2}$ and $W_{-1}$ end $\ge 35\text{ min}$ after the surge trigger completes).

- **Window Degradation Predicate $\text{Degraded}(w)$:** True iff ANY of:
  1. $\text{median\_TTFT}(w) > 5.0\text{ s}$, OR
  2. $\text{median\_first\_call\_wait}(w) > 300\text{ s}$ ($5\text{ min}$), OR
  3. $\text{frac\_never\_started}(w) \ge 0.25$ (among sessions arriving in $w$).
- **Improvement Predicate $\text{Improved}(W_{-2}, W_{-1})$:** Let $D_{\text{score}}(w)$ track the active degradation severity (e.g., $\max(\text{median\_TTFT}/5, \text{median\_wait}/300, \text{frac\_never\_started}/0.25)$ or each triggered criterion). Improvement is $< 25\%$ iff $D_{\text{score}}(W_{-1}) > 0.75\, D_{\text{score}}(W_{-2})$.
- **Cache-Collapse Predicate:** Let $h_{\text{pre}}$ be mean prefix hit rate during the pre-trigger window $[0, 15]\text{ min}$. Cache is collapsed iff BOTH $h(W_{-2}) \le h_{\text{pre}} - 0.10$ AND $h(W_{-1}) \le h_{\text{pre}} - 0.10$ (paper confirms invariance across drop thresholds $0.10\text{–}0.20$).
- **Run Label Assignment:**
  - **`trapped` (T):** $\text{Degraded}(W_{-2}) \land \text{Degraded}(W_{-1}) \land \neg\text{Improved}(W_{-2}, W_{-1}) \land \text{CacheCollapsed}$.
  - **`overloaded` (O):** $\text{Degraded}(W_{-2}) \land \text{Degraded}(W_{-1}) \land \neg\text{Improved}(W_{-2}, W_{-1}) \land \neg\text{CacheCollapsed}$.
  - **`recovering` (R):** $\text{Degraded}(W_{-2}) \land \big(\neg\text{Degraded}(W_{-1}) \lor \text{Improved}(W_{-2}, W_{-1})\big)$.
  - **`healthy` (H):** Otherwise (neither final window persistently degraded).

### 7.3 Quantitative Reproduction Acceptance Checklist

QA must verify every numbered benchmark below against the paper's claims using deterministic multi-seed runs (minimum 3 seeds for sweeps, 5 seeds for ablations/sensitivity):

| ID | Paper Claim / Experiment | Paper Target Value | Clean-Room Acceptance Criterion |
| :---: | :--- | :--- | :--- |
| **C1** | **Transient Surge Metastability (§3.2, Fig. 4)** | H100 1P1D at 3.3 sess/min: no-surge TTFT ~0.2 s, hit rate 0.95; $+33\%$ recovers in ~20 min; $+100\%$ collapses hit rate $0.95 \to 0.27$, TTFT $\to \sim 60$ s, post-surge goodput drops $\sim 88\%$ (138 $\to$ 17 sess/h) | No-surge healthy ($h \ge 0.90$, TTFT $\le 0.5$ s); $+33\%$ recovers within $25$ min; $+100\%$ labeled `trapped`, $h \le 0.40$, post-surge goodput reduction $\ge 70\%$ |
| **C2** | **Causal Burst-Removal Intervention (§3.3, Fig. 5–6a)** | $+4\times$ short-session burst in $[15, 25]$ min: natural drain traps engine (base sessions reach $2.4\times$ no-burst by min 90); terminating burst sessions at $t=25$ min restores healthy service within ~2 min | Unterminated run labeled `trapped` with base active sessions $\ge 1.8\times$ no-burst by min 90; terminated run recovers to healthy TTFT ($< 1$ s) and $h > 0.85$ within $5$ min |
| **C3** | **Hit-Rate Cliff & Decode-KV Head-of-Line Locking (§3.4, Fig. 6b–d)** | Hit rate drops from 0.95 $\to$ 0.80 $\to$ ~0.30 near $W/C \approx 1.9$; uncached prefill surges $2.5\text{K} \to 28\text{–}35\text{K}$ tok/s; pre-prefill reservations hold $\sim 2/3$ of decode KV | Binned hit-rate knee lies in $W/C \in [1.7, 2.1]$ with floor $\in [0.22, 0.38]$; uncached prefill rises $\ge 8\times$; idle reserved decode KV $\ge 50\%$ of decode capacity during collapse |
| **C4** | **Vulnerability Map & Resource Trade-Offs (§4.1–§4.2, Figs. 7–8)** | $+300\%$ surge traps 1P3D HiCache at $\sim 0.5 \lambda_{\text{overload}}$; expanding 1P3D cache GPU $\to 40\times$ raises $+100\%$ recoverable load ($9 \to 19.5$ sess/min); longer tool time & more D shift bottleneck to cache | Trapping occurs at $\le 0.55 \lambda_{\text{overload}}$ for $+300\%$ surge; monotone recoverable-load increase with cache tier on 1P3D until decode cap; cache-first region expands with tool multiplier $\{1\times, 3\times, 10\times, 30\times\}$ and 1P3D > 1P1D |
| **C5** | **Fluid ODE Equilibria & 36-Deployment Classifier (§5.1, Fig. 9)** | Departure curve peaks at $N^*$, falls to $D_{\text{low}}$, intersects $\lambda$ at $N_s < N_u$; flags **17/17 (100%)** cache-first deployments (0 missed), ~78% overall accuracy | Bistable region $D_{\text{low}} < D(N^*)$ verified for cache-first deployments; **100% cache-first recall (0 missed)** on 36-deployment grid at $1\%$ crossover tolerance, overall accuracy $\ge 70\%$ |
| **C6** | **Post-Surge Arrival Reversal & Cache Hysteresis (§5.2, Fig. 10)** | Fixed post-surge state after $+300\%$ recovers at $0.1\text{–}0.2\lambda_{\text{ref}}$ and stays trapped at $0.5\lambda_{\text{ref}}$; post-collapse hit rate $0.26\text{–}0.37$ vs. healthy $0.81\text{–}0.93$ at $W/C \in [1.6, 1.7]$ | Same seed/state through min 25 transitions from 100% recovery at low $\lambda_r$ to 100% trapped at $\ge 0.5\lambda_{\text{ref}}$; measurable hysteresis gap $\Delta h \ge 0.30$ at matched $W/C \in [1.5, 1.8]$ |
| **C7** | **End-to-End 6-Scenario Dominance & Healthy Non-Regression (§7.3, Fig. 14–15)** | BASIN #1 in all 6 scenarios: $1.20\text{–}2.05\times$ strongest baseline ($1.33\text{–}2.05\times$ on 1P3D, $1.20\text{–}1.48\times$ on 1P1D), $3.13\text{–}4.17\times$ HiCache; retains $\ge 99.6\%$ in healthy controls; parity on decode-first outputs $\times 3$ | BASIN achieves highest goodput in all 6 scenarios ($\ge 1.15\times$ strongest baseline on 1P3D, $\ge 1.10\times$ on 1P1D, $\ge 2.5\times$ HiCache); healthy control retention $\ge 98\%$; outputs $\times 3$ within $\pm 5\%$ of HiCache/Continuum while Crossflow TTFT spikes |
| **C8** | **Surge Sweep ($\times 3\text{–}\times 6$), Steady Load & Bailian Bursts (§7.4, Figs. 16–18)** | On $\times 3\text{–}\times 6$: BASIN avoids trapping, $\ge 95\%$ completion, $\le 2.2\%$ shedding, $1.21\text{–}1.63\times$ strongest baseline; steady-load & Bailian high-load goodput strongly dominates all baselines | 0 trapped runs for BASIN across $\times 3\text{–}\times 6$; completion $\ge 93\%$, shedding $\le 5\%$; BASIN highest goodput across $\times 3\text{–}\times 6$, high steady load, and Bailian NHPP bursty trace |
| **C9** | **Multi-Prefill Routing (`2P6D`, §7.6, Fig. 20)** | Critical rates: `affinity` ($\sim 41$, $\kappa=1.38$) $>$ `cache-aware` ($\sim 39$, $\kappa=0.81$) $>$ `least-loaded` ($\sim 29$, $\kappa=0.55$); BASIN beats strongest baseline by $1.53\text{–}2.18\times$ under $\times 5$ surge | Preserves exact ordering of $\lambda_c$ and $\kappa$ across the 3 routers; BASIN achieves $\ge 1.3\times$ strongest baseline across all 3 routers under $\times 5$ surge with $\le 3\%$ shedding |
| **C10** | **Late Activation Recovery (§7.7, Fig. 21b)** | Switching BASIN on at $t=45$ min in trapped HiCache drains total sessions $\le 60$ within 103–128 min, completes $\sim 99.9\%$, goodput $301.1$ vs Continuum $167.8$ / HiCache $108.9$ | Late-activated BASIN drains trapped backlog, achieves $\ge 95\%$ completion, and exceeds Continuum by $\ge 1.4\times$ and HiCache by $\ge 2.0\times$ |
| **C11** | **Post-Surge Multi-System Ordering (§7.8, Fig. 22)** | BASIN beats Continuum ($1.29\text{–}2.77\times$ after $\times 6$) and ThunderAgent ($1.09\text{–}3.08\times$); `BASIN, priority only` sits between Continuum and full BASIN; BASIN p90 wait $< 17$ s after $+300\%$ | Preserves ordering `BASIN` $>$ `BASIN, priority only` $\ge$ `Continuum` $>$ `HiCache` after $\times 6$ surge, with BASIN p90 first-call wait dramatically below ThunderAgent and Continuum |
| **C12** | **Mechanism Ablations, Parameter & Predictor Sensitivity (§7.9, Figs. 23–24)** | Removing priority order collapses GPU-only ($0.31\text{–}0.34\times$) & recovery ($0.36\times$); removing lending hurts GPU-only ($0.50\text{–}0.89\times$); removing admission hurts host-tier ($0.62\text{–}0.82\times$); lending only $= 0.32\text{–}0.56\times$; $r=10$ raises goodput but worsens p99 wait, $r=100$ lowers goodput; true peaks raise goodput $1.27\text{–}1.35\times$, `prior` $= 0.76\text{–}0.84\times$ | Every ablation degrades goodput in the exact scenario regime predicted by the paper; `lending only` $< 0.65\times$; $r$ trade-off curve is monotone; predictor ordering satisfies `prior` $<$ `pred (Ridge)` $<$ `true (oracle)` with Ridge LOTO $\rho_s \in [0.55, 0.72]$ |
