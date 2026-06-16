# GNSS-FL — Architecture & Research Software Engineering Review

**Status:** Phase A deliverable (research & architecture, pre-implementation). No code yet.
**Author:** Joshua Ogunlade Oluwaseun (Joe) · RCSSTEAP, Beihang University
**Purpose:** Decide the architecture, repository structure, and workflows for the GNSS
federated-learning project *before* writing code, grounded in current best practice across
the federated-learning, ML, and research-software-engineering communities — not assumptions.

> This document is the single reference for *how the project is engineered*. Domain method
> (the experiment itself) lives in [CLAUDE.md](../CLAUDE.md). Per-decision rationale is recorded
> as ADRs in [decisions/](decisions/). Where a choice is contested, the **Decision** callout
> states what we picked, the alternative we rejected, and why.

---

## 0. Executive summary

The project will be a **pip-installable Python package (`gnss_fl`) with a `src/` layout,
Hydra-driven configuration, the Flower (`flwr`) framework as the federation engine, and a
file-first reproducibility model** (every figure/table regenerable from versioned result CSVs and
a logged config + git SHA + seed). Training runs on Kaggle T4; the Mac and Kaggle both consume the
*same installed package*, so notebooks are thin runners — never copy-pasted logic.

The guiding tension throughout is **research productivity and reproducibility vs. premature
generality**. We adopt the field-standard FL framework (Flower's `Strategy`/`ClientApp`/simulation
abstractions) for publication credibility and a free strategy zoo, alongside the *patterns* that
leading ML templates use (config groups, seeded determinism, generated artifacts), while **rejecting
heavyweight machinery** (Flower's *deployment* runtime, PyTorch Lightning, a hosted MLOps stack) that
a 3-client tabular prototype does not need. The design is extensible to more datasets, models,
aggregation strategies, and personalization methods **without restructuring** — those are exactly the
axes Flower + our config tree make pluggable from day one. *(Engine decision updated 2026-06-16 —
see [ADR-0002](decisions/0002-adopt-flower.md), which supersedes ADR-0001.)*

---

## 1. Landscape review (what the field actually does)

### 1.1 Federated-learning frameworks

| Framework | Strengths | Weaknesses for *this* project |
|---|---|---|
| **Flower (flwr)** | #1 in comparative surveys (~84.75% overall); framework-agnostic; **simulation runtime** for single-machine research; built-in `FedAvg`, `FedProx`, `FedAdam`, `FedMedian`; clean Server/Strategy/Client split; scales to millions of clients; strong publication credibility | Real dependency + API churn across versions; deployment runtime (SuperLink/SuperNode) is overkill; some Kaggle/packaging friction; learning curve for a 3-client run |
| **FedML** | Framework-agnostic, mobile + cross-silo, large algorithm zoo | Heavier, more infra-oriented; more than needed |
| **NVFlare / OpenFL** | Production/enterprise, secure aggregation; OpenFL scored best on raw scalability in a 2025 study | Enterprise focus; ceremony unjustified for a prototype |
| **FederatedScope / FedLab** | Research-oriented, good algorithm coverage | Smaller community; less long-term safety than Flower |
| **LEAF / FedScale** | Benchmark *datasets* and non-IID partitioning references | Benchmarks, not engines — useful as evaluation references |
| **Roll-your-own FedAvg** | Zero deps, full control, trivially debuggable, exact fit for E=1 / 50 rounds / 3 clients on Kaggle | You own correctness; risk of reinventing; no free strategy zoo |

> **Decision (FL engine) — updated 2026-06-16, [ADR-0002](decisions/0002-adopt-flower.md).**
> Use the **Flower framework (`flwr`) and its simulation runtime** from the start. We use Flower's
> standard abstractions directly: subclass `flwr`'s built-in `FedAvg` strategy (adding only our
> file-first CSV logging), implement each city as a `NumPyClient`, and run everything via
> `run_simulation`. Rationale: the author prioritised **publication credibility** (a standard,
> citable FedAvg over homegrown code), the **built-in strategy zoo** (FedProx/FedAdam/personalization
> for the full-paper ablations come for free), and **long-term extensibility/maintenance**.
> **Accepted costs:** `flwr[simulation]` pulls Ray (some weight/friction at 3 clients) and is only
> *preview*-supported on Python 3.13 — develop on **3.11–3.12** (Kaggle is 3.11).
> **Superseded:** ADR-0001's custom-now engine (the prototype-velocity gain no longer outweighs the
> credibility/extensibility benefits given the stated goals). Our `federated/` modules become thin
> adapters over Flower; the module layout is unchanged.

### 1.2 Project structure & configuration

The dominant, durable pattern (Cookiecutter Data Science, `lightning-hydra-template`) is:
**`src/` package + `configs/` mirroring the package + thin `scripts/` entry points + separate
`data/`, `outputs/`, `notebooks/`**, with **Hydra/OmegaConf** composing hierarchical config groups,
command-line overrides, `--multirun` sweeps, and dynamic component instantiation.

- **Adopt:** `src/` layout, Hydra config groups (`dataset/`, `model/`, `strategy/`, `experiment/`),
  experiment configs that compose the groups, structured configs for type-checking, multirun for
  the seed × configuration grid.
- **Modify:** keep config tree shallow — we have far fewer knobs than a vision project.
- **Avoid:** **PyTorch Lightning.** Its `Trainer` abstraction fights a federated loop (the loop *is*
  the contribution) and adds indirection for two tiny tabular models. We take Lightning-Hydra's
  *config discipline* without its training engine.

### 1.3 Experiment tracking, dataset versioning, reproducibility

- **Tracking:** W&B (best research UX, free academic tier), MLflow (OSS, self-host), DVC (versioning,
  not tracking). Industry reality: serious stacks run ≥2 of these. **For a solo MSc on Kaggle**, the
  robust core is **file-first logging** — canonical per-run `metrics.csv` + `config.yaml` +
  `run_meta.json` (git SHA, seeds, library versions, dataset hash) written to a per-run output dir.
  W&B is an **optional live dashboard layer**, never the source of truth (Kaggle sessions are
  ephemeral and semi-offline; files survive, dashboards may not).
- **Dataset versioning:** full DVC is heavier than needed at three small files. **Start with a
  `data/manifest.yaml`** recording each file's SHA-256, row count, and source; a test fails loudly if
  a hash changes. Promote to **DVC** when datasets grow (the full paper adds GREAT + campus).
- **Reproducibility:** seed Python/NumPy/Torch + deterministic ops; fixed-seed stratified splits;
  pin the environment (`pyproject.toml` + lockfile); log config+SHA+seed with every run; report
  **mean ± std over seeds**; never tune against the test metric. Mirrors the NeurIPS reproducibility
  checklist and 2025 RSE-for-ML findings.

### 1.4 Visualization & publication

Best practice converges on a **single source of truth for style** (one `.mplstyle` + one plotting
module), figures saved at final print size ≥ 300 DPI (vector PDF for line art), colourblind-safe
palette, and **every figure/table generated from code reading the canonical result CSVs** — no
manual spreadsheet steps. Top venues (NeurIPS-style checklists, journal artifact tracks) increasingly
expect a one-command path from released code to the paper's numbers.

---

## 2. Target repository structure

```
gnss-fl/
├── pyproject.toml              # package metadata + pinned deps; installable on Mac & Kaggle
├── uv.lock / requirements.lock # exact environment pin
├── README.md                   # what/why + one-command reproduce instructions
├── CLAUDE.md                   # domain method (the experiment), phased plan
├── LICENSE                     # MIT/Apache-2.0 (open-source release)
├── .pre-commit-config.yaml     # ruff + black + basic hooks
├── .github/workflows/ci.yml    # lint + fast CPU tests on push/PR
│
├── configs/                    # Hydra — single source of truth for all knobs
│   ├── config.yaml             # top-level defaults (composes the groups below)
│   ├── dataset/                # hong_kong.yaml, tokyo.yaml, xu.yaml, campus_holdout.yaml
│   ├── model/                  # fcnn.yaml, ft_transformer.yaml
│   ├── strategy/               # fedavg.yaml  (later: fedprox.yaml, fedadam.yaml)
│   ├── experiment/             # fcnn_fedavg.yaml, ftt_fedavg.yaml, *_crosscity.yaml
│   └── viz/                    # figure style + palette config
│
├── src/gnss_fl/
│   ├── data/                   # loading, schema/feature alignment, stratified splits, scaling
│   │   ├── schema.py           #   the 9-feature contract + label polarity (pinned by tests)
│   │   ├── loaders.py
│   │   ├── partition.py        #   client splits + global test set (leakage-safe)
│   │   └── stats.py            #   NLOS ratio, KS heterogeneity matrix
│   ├── models/                 # fcnn.py, ft_transformer.py, registry.py (factory)
│   ├── federated/              # thin adapters over Flower (flwr)
│   │   ├── client.py           #   flwr NumPyClient per city (fit / evaluate)
│   │   ├── strategy.py         #   subclass of flwr FedAvg, adds CSV metric logging
│   │   ├── server.py           #   builds ServerApp/ClientApp, calls run_simulation
│   │   └── baselines.py        #   centralized cross-city baseline
│   ├── eval/                   # metrics.py (acc, macro-F1, per-client), stats.py (CI, tests)
│   ├── viz/                    # plotting.py + style.mplstyle (SINGLE source of truth)
│   ├── reporting/              # tables.py (CSV → LaTeX/Markdown), figures.py
│   ├── utils/                  # seeding.py, io.py, logging.py, run_meta.py
│   └── run.py                  # library entry: run(cfg) — called by CLI and by Kaggle notebook
│
├── scripts/                    # thin Hydra-decorated CLI wrappers (no logic here)
│   ├── audit_data.py           # Phase 1
│   ├── build_clients.py        # Phase 2
│   ├── train.py                # Phases 4–5  (python scripts/train.py experiment=ftt_fedavg seed=42)
│   ├── analyze.py              # Phase 6
│   └── make_paper_assets.py    # regenerate every figure + table from results/
│
├── notebooks/                  # exploration only — NEVER pipeline logic
│   └── kaggle_runner.ipynb     # installs gnss_fl, calls run(cfg), saves outputs
│
├── data/
│   ├── manifest.yaml           # sha256 + row counts + provenance (versioning SSOT)
│   └── processed/              # gitignored; pulled from Kaggle dataset
│
├── outputs/                    # gitignored; per-run dirs (Hydra): metrics.csv, config, meta, ckpts
├── results/                    # committed canonical aggregates the paper cites (small CSVs)
├── reports/                    # per-phase reports + next_step pointer (already in place)
├── paper/                      # LaTeX; \includegraphics + \input pull from results/ & figures/
└── tests/                      # pytest: data invariants, aggregation, shapes, metrics, no-leakage
```

**Key architectural point for *this* setup:** `gnss_fl` is **pip-installable**, so the Kaggle
notebook does `pip install gnss_fl @ <github>` (or installs from the uploaded dataset), then runs
`gnss_fl.run(cfg)`. Logic is version-controlled and tested **once**; the notebook is a 10-line
runner. This eliminates the single biggest reproducibility hazard of the Mac↔Kaggle workflow:
divergent copy-pasted code.

---

## 3. Design principles applied

| Principle | How it shows up here |
|---|---|
| **Separation of concerns** | `data` / `models` / `federated` / `eval` / `viz`a / x`reporting` are independent; the federated loop knows nothing about GNSS specifics |
| **DRY / single source of truth** | One feature-schema contract; one plot style; one config tree; one `run()` shared by CLI and Kaggle |
| **Single responsibility** | A `Strategy` only aggregates; a `Client` only trains/evaluates locally; the `server` only orchestrates rounds |
| **Open/closed & extensibility** | New model/strategy/dataset = a new file + a new config, registered via a factory — no edits to the loop. Personalization = a new `Strategy` subclass |
| **Clean architecture** | Domain core (data/models/eval) has no dependency on the orchestration engine or any tracker; trackers/loggers are injected at the edge |
| **Reproducibility-by-construction** | Determinism, hashing, run metadata, generated artifacts are structural, not optional add-ons |
| **Minimal complexity** | Flower's *simulation* runtime (not its deployment runtime); file logging over a hosted stack; manifest over DVC — add weight only when scale justifies it |

---

## 4. Workflows

### 4.1 Research workflow (per phase)
Follows the existing phased plan in [CLAUDE.md](../CLAUDE.md): one phase at a time → verify against
Exit Criteria → write `reports/phaseNN_*.md` → update `next_step.md`. Architecture decisions that
arise mid-build are captured as new ADRs in `docs/decisions/`.

### 4.2 Experiment workflow
1. Define/choose an `experiment/*.yaml` (composes dataset + model + strategy).
2. `python scripts/train.py --multirun experiment=fcnn_fedavg,ftt_fedavg seed=42,7,123` — Hydra
   fans out the 4 configs × 3 seeds = 12 runs; each writes its own `outputs/<run>/`.
3. On Kaggle: `kaggle_runner.ipynb` installs the package and executes the same configs; outputs
   saved to the Kaggle output dir and downloaded to the Mac.
4. `scripts/analyze.py` aggregates `outputs/**/metrics.csv` → canonical `results/*.csv`.
5. `scripts/make_paper_assets.py` turns `results/` into every figure (PDF) and table (LaTeX).

### 4.3 Publication workflow
`results/` (committed CSVs) → `make_paper_assets.py` → `paper/figures/*.pdf` + `paper/tables/*.tex`
→ LaTeX `\input`/`\includegraphics`. **One command reproduces every number in the paper.** Ship a
NeurIPS-style reproducibility checklist, a model card per architecture, a tagged release + archived
DOI (Zenodo), and a Papers-with-Code entry on release.

---

## 5. Evaluation & statistics (problem-appropriate)

- **Metrics:** accuracy **and macro-F1** (F1 is primary under NLOS class imbalance); per-client
  *and* global; cross-city accuracy drop; held-out campus generalization. Full paper adds
  **positioning RMSE (metres)** so the ML metric connects to the navigation outcome.
- **Protocol:** fixed stratified 80/20; per-client normalization (no leakage); 3 seeds (prototype),
  ≥5 (paper); report **mean ± std** and **95% CI**.
- **Significance:** paired test across seeds/clients — **Wilcoxon signed-rank** (does not assume
  normality at small n) with paired t-test as a secondary; report **effect size**, not just p-values;
  correct for multiple comparisons when sweeping. (Mirrors non-IID FL benchmarking practice, e.g.
  Li et al.'s "Non-IID Data Silos" study reporting mean ± std with paired tests.)
- **Studies:** ablations (architecture, E=1 vs >1, LR, heterogeneity level via KS); robustness
  (seed variance, client dropout, class-imbalance sensitivity); the SHAP/attention interpretability
  comparison as mechanistic evidence.

---

## 6. Testing & CI/CD

- **Invariant tests (fail loudly on data swaps):** 9-feature schema present & identically named;
  **label polarity** (0/1 ↔ LOS/NLOS) pinned; row counts vs `manifest.yaml`; no train/test overlap;
  normalization fit on train only.
- **Logic tests:** FedAvg weighted-average correctness on a toy case; model output shape (4×9→4×2);
  metric values on known inputs; determinism (same seed → same result).
- **CI (GitHub Actions):** ruff + black + the **fast CPU test suite** on every push/PR; no GPU
  needed (tests use tiny synthetic tensors). Keeps the published repo trustworthy.

---

## 7. Risk assessment

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| **Data leakage** (global scaling, train/test overlap) inflates results | Med | High | Per-client normalization by construction; isolation unit tests; Phase-2 exit gate |
| **Over-engineering** stalls the prototype | Med | Med | Use Flower's lightweight simulation only; file logging + manifest over hosted MLOps/DVC; add weight only when scale demands |
| **Flower/Ray dependency weight or API churn** | Med | Med | Pin `flwr` version in the lockfile; isolate Flower behind our `federated/` adapters so an API change touches one layer; develop on Python 3.11–3.12 |
| **Mac↔Kaggle code drift** | High | High | One installable package; notebook is a thin runner; no logic in cells |
| **Kaggle session limits / timeouts** | Med | Med | Short runs by design; checkpoint every 10 rounds; resumable |
| **Training divergence** (FT-Transformer, heterogeneity) | Med | Med | Gradient clip @1.0; LR fallback 1e-3→1e-4; never report diverged runs |
| **High seed variance** (small data) | Med | Med | ≥3 seeds, report std + CI; escalate to 5; check clients ≥500 samples |
| **Null/negative result perceived as failure** | Med | Low | Pre-committed to honest reporting; first GNSS-FL test of the hypothesis is itself the contribution |
| **Scope creep** (full-paper features leaking into prototype) | High | Med | Phase gates; full-paper additions explicitly deferred to Phase 7+ |

---

## 8. Implementation roadmap

This research/architecture step is **Phase A**; it precedes the experiment phases in CLAUDE.md
(which renumber to **B0–B7** conceptually, no content change). Recommended build order:

1. **Phase A (this doc) → finalize.** Approve the structure and the FL-engine decision (ADR-0001).
2. **Scaffold (½ day):** `pyproject.toml`, `src/` skeleton, `configs/` groups, `tests/` harness,
   pre-commit, CI, `data/manifest.yaml`. No experiment logic yet — just the spine + a green CI.
3. **Phase B0 — Setup:** Kaggle API, dataset upload, package installs in a notebook.
4. **Phase B1 — Data:** `data/` module + audit script + invariant tests (this is also where the
   schema/leakage tests earn their keep). KS + NLOS tables as first artifacts.
5. **Phase B2 — Clients:** partitioning + global test set + isolation tests.
6. **Phase B3 — Models:** FCNN + FT-Transformer + shape sanity tests.
7. **Phase B4 — Engine:** Flower `ServerApp`/`ClientApp` + `FedAvg` strategy subclass (CSV logging)
   + `run_simulation`; centralised cross-city baseline (plain PyTorch); aggregation/reset tests.
8. **Phase B5 — Run:** 4 configs × 3 seeds on Kaggle via the runner notebook.
9. **Phase B6 — Analysis:** canonical `results/` + `viz` figures + `reporting` tables.
10. **Phase B7 — Decision + (if go) full-paper extensions:** revisit Flower adoption, add FedProx,
    GREAT client, 100 rounds, CWT/forgetting, positioning RMSE, UMAP.

**Recommended starting point:** approve this document, then do the **Scaffold** step so every later
phase lands in a tested, reproducible, CI-guarded skeleton.

---

## 9. Decisions (resolved 2026-06-15)

1. **FL engine:** ✅ Adopt the **Flower (`flwr`) framework + simulation runtime from the start**
   ([ADR-0002](decisions/0002-adopt-flower.md), supersedes ADR-0001). Develop on Python 3.11–3.12.
2. **Experiment tracker:** ✅ **File-first only** — canonical per-run CSV/JSON is the source of truth.
3. **Kaggle package install:** ✅ **From public GitHub** (`pip install gnss_fl @ git+https://…`).
4. **License:** ✅ **MIT**.

---

### Sources
- [Flower: A Friendly Federated AI Framework (GitHub)](https://github.com/flwrlabs/flower) · [Flower Architecture docs](https://flower.ai/docs/framework/explanation-flower-architecture.html)
- [Comparative analysis of open-source FL frameworks (Springer, IJMLC)](https://link.springer.com/article/10.1007/s13042-024-02234-z) · [Scalability & performance evaluation of FL frameworks (Springer)](https://link.springer.com/article/10.1007/s13042-024-02453-4) · [Evaluating FL Simulators (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11360435/)
- [Federated Learning on Non-IID Data Silos: An Experimental Study (arXiv)](https://arxiv.org/pdf/2102.02079) · [A Thorough Assessment of Non-IID Data Impact in FL (arXiv)](https://arxiv.org/html/2503.17070v2) · [Non-IID in FL: Systematic Review (arXiv)](https://arxiv.org/html/2411.12377v1) · [FedEval (arXiv)](https://arxiv.org/pdf/2011.09655)
- [ashleve/lightning-hydra-template (DeepWiki)](https://deepwiki.com/ashleve/lightning-hydra-template) · [yet-another-lightning-hydra-template (GitHub)](https://github.com/gorodnitskiy/yet-another-lightning-hydra-template) · [Hydra for DL experiments (Imperial ReCoDe)](https://imperialcollegelondon.github.io/ReCoDE-DeepLearning-Best-Practices/learning/Learning_about_hydra/)
- [MLflow vs W&B vs DVC (TechPlained)](https://www.techplained.com/mlflow-vs-wandb-vs-dvc) · [Model Versioning: DVC vs MLflow vs W&B (ML Journey)](https://mljourney.com/model-versioning-strategies-dvc-vs-mlflow-vs-weights-biases/)
- [More Rigorous Software Engineering Would Improve Reproducibility in ML Research (arXiv)](https://arxiv.org/pdf/2502.00902) · [Reproducibility in ML-based research: overview, barriers, drivers (Wiley, AI Magazine)](https://onlinelibrary.wiley.com/doi/10.1002/aaai.70002) · [Open Source Repository Guide (Ready Tensor)](https://app.readytensor.ai/publications/best-practices-for-ai-project-code-repositories-0llldKKtn8Xb)
- [NeurIPS 2025 Call for Papers / checklist](https://neurips.cc/Conferences/2025/CallForPapers)
- [Publication-quality plots with Matplotlib (Schuch)](https://www.fschuch.com/en/blog/2025/07/05/publication-quality-plots-in-python-with-matplotlib/) · [publication-plot-settings (GitHub)](https://github.com/md-arif-shaikh/publication-plot-settings) · [matplotlib scientific style discussion (#19028)](https://github.com/matplotlib/matplotlib/issues/19028)
