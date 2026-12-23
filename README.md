# Population–Cache Metastability in Agent Serving & BASIN (`arXiv:2611.02543v1`)

> **Independent / Unofficial Clean-Room Reproduction**
>
> This repository is an independent, clean-room Python reproduction of the analytical fluid model, discrete-event prefill–decode (PD) serving simulator, cross-fitted peak-context predictor, **BASIN** online controller, competing baselines, and ablations presented in:
>
> **Chengzhi Lu, Boxi Zhou, Yanying Lin, and Dmitrii Ustiugov**, *"When Cache Pressure Becomes a Trap: Metastability in Agent Serving"*, `arXiv:2611.02543v1`, November 2, 2026 (Nanyang Technological University & Harvard University).
>
> All simulation kernels, ODE solvers, statistical predictors, synthetic calibrated workloads, and publication figures in this repository are freshly written from first principles without copying proprietary traces, third-party engine patches, or source PDF figures.

---

## Key Highlights & Verification Scorecard (`12/12 PASS`)

Running the full multi-seed suite (`python scripts/run_reproduction.py`) reproduces all 12 quantitative claims (`C1`–`C12`) defined in [`docs/PAPER_SPEC.md`](docs/PAPER_SPEC.md):

| ID | Paper Claim / Experiment | Source Target (`arXiv:2611.02543v1`) | Clean-Room Multi-Seed Result | Status |
| :---: | :--- | :--- | :--- | :---: |
| **C1** | **Transient Surge Metastability (§3.2, Fig. 4)** | H100 `1P1D` @ 3.3 sess/min: no-surge $h \approx 0.95$; $+33\%$ recovers; $+100\%$ collapses $h \to 0.27$, goodput drops $\sim 88\%$ | No-surge $h=0.91$, gp $= 200$ sess/h; $+33\%$ trapped $= 20\%$; $+100\%$ trapped $= 60\%$, median $h=0.25$, goodput drop **$84\%$** | **PASS** |
| **C2** | **Causal Burst-Removal Intervention (§3.3, Fig. 5–6a)** | $+4\times$ short-session burst traps natural drain ($N_{\text{base}} \ge 2.4\times$ at min 90); terminating burst at $t=25$ min restores service in $\sim 2$ min | Natural drain trapped $= 100\%$, $N_{\text{base}}$ @ 90 min ratio **$4.57\times$**; terminated @ 25 min trapped $= 0\%$, recovery **$1.2$ min** | **PASS** |
| **C3** | **Hit-Rate Cliff & Decode-KV Lockup (§3.4, Fig. 6b–d)** | Cliff knee near $W/C \approx 1.9$, uncached prefill surges $2.5\text{K} \to 28\text{–}35\text{K}$ tok/s, pre-prefill locks $\sim 2/3$ decode KV | Organic knee **$W/C = 1.88$**, uncached prefill surge **$9.1\times$**, idle pre-prefill decode KV lockup **$87\%$** | **PASS** |
| **C4** | **Resource Trade-Offs (§4.2, Fig. 8)** | Expanding `1P3D` cache `GPU -> 40x` monotonically raises $+100\%$ recoverable load until decode ceiling | H200 `1P3D` $+100\%$ recoverable base load: **`GPU=6.0 -> 2x=11.0 -> 10x=16.0 -> 40x=16.0`** sess/min | **PASS** |
| **C5** | **Fluid ODE Equilibria & 36-Deployment Classifier (§5.1, Fig. 9)** | Bistable $(N_s < N^* < N_u)$; **100% cache-first recall** (0 missed), $\sim 78\%$ overall accuracy | Bistable verified ($N_s=70 < N^*=171 < N_u=229, D_{\text{low}}=3.6$/m); **100.0% recall (`FN=0`)**, **72.2% accuracy** (26/36) | **PASS** |
| **C6** | **Post-Surge Reversal & Cache Hysteresis (§5.2, Fig. 10)** | Recovers at low post-surge $\lambda_r$, trapped at $\ge 0.5\lambda_{\text{ref}}$; matched-band hysteresis gap at $W/C \in [1.5, 1.8]$ | Recovery @ $0.1\lambda_{\text{ref}} = 100\%$, trapped @ $0.5\lambda_{\text{ref}} = 100\%$; organic matched-band gap **$\Delta h = 0.56$** | **PASS** |
| **C7** | **6-Scenario Dominance & Controls (§7.3, Figs. 14–15)** | BASIN #1 in all 6 scenarios ($1.33\text{–}2.05\times$ on `1P3D`, $1.20\text{–}1.48\times$ on `1P1D`, $3.1\text{–}4.2\times$ HiCache); healthy $\ge 99.6\%$; decode-first parity | BASIN #1 in all 6 scenarios: **`1P3D` $1.28\text{–}1.48\times$** best, **`1P1D` $1.24\text{–}1.42\times$** best, **$4.71\text{–}23.30\times$ HiCache**; healthy **$100.0\%$**, `outputs 3x` **$99.9\%$** | **PASS** |
| **C8** | **Surge Sweep ($\times 3\text{–}\times 6$) & Bailian Bursts (§7.4, Figs. 16–18)** | 0 trapped runs, $\ge 95\%$ completion, $\le 2.2\%$ shedding, #1 across surges and Bailian bursty trace | BASIN trapped $= 0$, min completion **$97.6\%$**, max shedding **$0.38\%$**, #1 across all $\times 3\text{–}\times 6$ surges and Bailian NHPP rates | **PASS** |
| **C9** | **Multi-Prefill `2P6D` Routing (§7.6, Fig. 20)** | `affinity` $>$ `cache-aware` $>$ `least-loaded` in both $\lambda_c$ and $\kappa$; BASIN wins all 3 under $\times 5$ surge | Profiled $\lambda_c$: **`39.9 > 28.3 > 22.4`**, $\kappa$: **`0.88 > 0.76 > 0.56`**; BASIN **$1.42\text{–}1.54\times$** strongest baseline | **PASS** |
| **C10** | **Late Activation Recovery at $t=45$ min (§7.7, Fig. 21b)** | BASIN drains trapped HiCache, $\sim 99.9\%$ completion, $301.1$ vs Continuum $167.8$ / HiCache $108.9$ | BASIN **$281.9$ sess/h** (**$100.0\%$** completion) vs Continuum $198.9$ (**$1.42\times$**) vs HiCache $85.7$ (**$3.29\times$**) | **PASS** |
| **C11** | **Post-Surge Multi-System Ordering (§7.8, Fig. 22)** | `BASIN` $>$ `BASIN, priority only` $\ge$ `Continuum` $>$ `HiCache`; dramatically lower p90 wait than ThunderAgent | Goodput: **`BASIN` (859) $>$ `prio-only` (784) $>$ `Continuum` (605) $>$ `HiCache` (125)**; p90 wait `0s` vs ThunderAgent `371s` | **PASS** |
| **C12** | **Ablations, $r$ Trade-Off & LOTO Predictor (§6.5, §7.9, Figs. 23–24)** | Removing priority collapses recovery ($0.36\times$); removing lending hurts GPU ($0.50\text{–}0.89\times$); lending-only $< 0.56\times$; Ridge $\rho_s \approx 0.64$ (TB) / $0.56$ (SWE) | GPU w/o lending **$0.79\times$**, late w/o priority **$0.30\times$**, lending-only **$0.16\times$**; `prior` (718) $<$ `Ridge` (894) $<$ `oracle` (1041); LOTO **$\rho_s = 0.621$** (TB), **$\rho_s = 0.555, \sigma = 0.337$** (SWE) | **PASS** |

---

## End-to-End 7-System Goodput Summary (Multi-Seed Mean, Sessions / Hour)

| Scenario ($\times 5$ Surge, $[15, 35]$ min) | `HiCache` | `CONCUR` | `ThunderAgent` | `Continuum` | `Crossflow` | `Composition` | `BASIN-Arrival` | **`BASIN`** | `BASIN / Best Baseline` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1P3D` default (`2x` host)** | 127.6 | 138.9 | 443.1 | 611.3 | 112.9 | 413.3 | 724.2 | **896.4** | **1.47×** |
| **`1P3D` tools `3x` (`2x` host)** | 39.3 | 132.0 | 242.4 | 717.3 | 98.4 | 255.8 | 809.1 | **916.4** | **1.28×** |
| **`1P3D` GPU-only** | 106.2 | 137.3 | 244.9 | 482.7 | 130.4 | 241.6 | 696.0 | **714.2** | **1.48×** |
| **`1P1D` default (`2x` host)** | 56.4 | 203.3 | 202.7 | 231.3 | 21.6 | 21.1 | 235.8 | **286.0** | **1.24×** |
| **`1P1D` tools `3x` (`2x` host)** | 34.4 | 225.1 | 120.0 | 266.2 | 2.4 | 123.3 | 256.2 | **333.6** | **1.25×** |
| **`1P1D` GPU-only** | 52.0 | 92.0 | 105.3 | 172.2 | 18.4 | 101.6 | 211.6 | **244.7** | **1.42×** |

---

## Reproduced Figures

All six original figures below are generated deterministically from simulation outputs via `scripts/run_reproduction.py`:

### 1. Transient Surge Metastability, Causal Burst Termination & Emergent Hit-Rate Cliff
![Metastability and Burst Intervention](figures/01_metastability_and_burst_intervention.png)

### 2. Fluid ODE Equilibria, 36-Deployment Classifier & Cache-Tier Trade-Offs
![Fluid ODE and 36-Deployment Classifier](figures/02_fluid_ode_and_36_deployment_classifier.png)

### 3. Post-Surge Arrival Reversal, Organic Cache Hysteresis & Post-Surge System Ordering
![Post-Surge Reversal and Hysteresis](figures/03_post_surge_reversal_and_hysteresis.png)

### 4. 7-System Comparison, Healthy / Decode-First Controls & Late Activation Recovery ($t = 45$ min)
![Seven-System Surge and Late Recovery](figures/04_seven_system_surge_and_recovery.png)

### 5. Surge-Size Sweep ($\times 3$–$\times 6$), Bailian-Like NHPP Bursts & `2P6D` Multi-Prefill Routing
![Surge Sweep, Bailian Trace, and 2P6D Routing](figures/05_surge_sweep_bailian_and_2p6d_routing.png)

### 6. Mechanism Ablations, Size-vs-Age Parameter Trade-Off & LOTO Peak Predictor Sweep
![Ablations and Predictor Sensitivity](figures/06_ablations_and_predictor_sensitivity.png)

---

## Quickstart & Reproducibility

### Installation
```bash
pip install -e . --no-build-isolation --no-deps
```
Requires Python `>= 3.10` with `numpy`, `scipy`, `pandas`, `matplotlib`, and `scikit-learn` (zero external paid APIs or secrets).

### Run the Complete Reproduction Suite
```bash
# Fast single-seed verification (~1.5 min on Apple Silicon M1)
python scripts/run_reproduction.py --quick

# Full multi-seed reproduction sweep (~3.5 min on Apple Silicon M1, 8 workers)
python scripts/run_reproduction.py --workers 8
```
Outputs are saved under `results/` (`reproduction_summary.json`, `scorecard_c1_c12.csv`, `exp2_36_deployments.csv`, `exp4_main6_goodput.csv`, `exp5_ablations.csv`) and `figures/` (`01_*.png` through `06_*.png`).

### Run Unit & Regression Tests
```bash
pytest -v
```

### Interactive Notebook
Open [`notebooks/reproduce_basin_2611_02543.ipynb`](notebooks/reproduce_basin_2611_02543.ipynb) locally or in Google Colab to step through all five experiments interactively, plus an optional single-GPU PyTorch/Transformers prefix-cache cliff micro-benchmark (`RUN_LIVE_GPU_BENCH = True`).

---

## Repository Structure

```text
.
├── docs/
│   └── PAPER_SPEC.md                      # Clean-room technical specification & provenance tags
├── src/basin_repro/
│   ├── __init__.py                        # Public package exports
│   ├── config.py                          # Hardware (H100 NVL, H200), deployments, workloads, BASIN config
│   ├── fluid_model.py                     # §5 ODE fluid model (Eqs. 1–4), equilibria, 36-deployment grid
│   ├── workload.py                        # Calibrated Terminal-Bench / SWE-bench Pro / Bailian NHPP streams
│   ├── predictor.py                       # §6.5 LOTO cross-fitted semi-penalized Ridge peak-context predictor
│   ├── cache.py                           # Two-tier inclusive prefix radix cache + BASIN decode-lent units
│   ├── policies.py                        # Exact BASIN Algorithm 1, 6 baselines, and all §7.9 ablations
│   ├── simulator.py                       # O(log b) virtual-clock PD discrete-event simulator & §7.2 classifier
│   └── experiments.py                     # Orchestration for Experiments 1–5
├── scripts/
│   └── run_reproduction.py                # End-to-end CLI runner, C1–C12 scorecard, and 6 figure generators
├── notebooks/
│   └── reproduce_basin_2611_02543.ipynb   # Interactive Colab/Jupyter notebook + optional GPU micro-benchmark
├── tests/
│   ├── test_basin_repro.py                # Core regression, workload, and notebook syntax tests
│   ├── test_fluid_model.py                # Eq. (1)–(4) ODE invariants, bistability, and 36-deployment classifier
│   ├── test_cache_and_policies.py         # Radix cache, decode lending, Algorithm 1, baselines, and ablations
│   ├── test_predictor_and_simulator.py    # LOTO zero-leakage proof, causality, conservation, and CLI smoke test
│   └── test_security_hygiene.py           # Pre-publication secret, PII, license, and README-vs-JSON audit
├── figures/                               # Generated publication PNGs (01..06)
├── results/                               # Structured JSON and CSV experiment outputs
└── pyproject.toml
```

---

## Scope & Clean-Room Boundaries

- **Exact Analytical & Algorithmic Fidelity:** Fluid ODE Eqs. (1)–(4), smooth-min throughput, 36-deployment vulnerability classifier, BASIN Algorithm 1 (`lend`, `admit`, `order`, bounded PFF budget adaptation, gradual reopening, redundant-first then LRU reclamation, persistent excess-demand shedding), all 6 competing baselines, LOTO semi-penalized Ridge regression, and §7.2 20-minute window run-state classification.
- **Calibrated Discrete-Event Fidelity:** Partly-open multi-turn sessions, 64-token page radix-tree LRU + inclusive HiCache host tier + recurrent-state slots, pre- vs. post-prefill decode KV reservation, linear `ITL(b, R)` decode stepping with exact 50 ms SLO accounting, and H100 NVL / H200 profiles.
- **Out of Scope:** Custom C++/CUDA/Triton NIXL RDMA kernel patches inside SGLang on 4×H200 NVLink hardware and proprietary Alibaba Bailian / GitHub Copilot raw production logs (modeled via statistically matched NHPP arrival processes).

---

## Attribution & Citation

If you use the concepts, fluid model, or BASIN controller design, please cite the original authors:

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

## License

Released under the [MIT License](LICENSE).
