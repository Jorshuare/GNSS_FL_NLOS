# ADR-0002 — Adopt Flower (flwr) as the federated-learning engine from the start

- **Status:** Accepted (author chose "Flower from the start", 2026-06-16)
- **Date:** 2026-06-16
- **Context:** Revisits [ADR-0001](0001-fl-engine.md) after the author re-weighted priorities toward
  publication-grade, extensible, open-source-ready code.
- **Supersedes:** ADR-0001 (custom-now, Flower-later).

## Decision
Use the **Flower framework (`flwr`)** and its **simulation runtime** as the federation engine for
the prototype, not a hand-written FedAvg loop. We use Flower's standard abstractions directly:

- **`ServerApp` + `Strategy`** — start from `flwr`'s built-in `FedAvg`; subclass only to add
  per-round metric logging to our file-first CSV. FedProx / FedAdam / personalization later are
  config swaps to other built-in strategies.
- **`ClientApp` / `NumPyClient`** — each city is a client implementing `fit` / `evaluate`.
- **`run_simulation`** — single-machine, multi-client simulation suited to Kaggle.

Our existing module layout is unchanged: `gnss_fl/federated/{strategy,client,server}.py` become
**thin wrappers/adapters over Flower** rather than from-scratch implementations. Configs already
carry `_target_` for the strategy, so the wiring stays declarative.

## Why (vs. ADR-0001's custom engine)
- **Publication credibility** — reviewers trust a standard, citable FedAvg over homegrown code; no
  "is your aggregation correct?" doubt. Matches the stated goal of thesis/journal/open-source grade.
- **Free strategy zoo** — FedProx, FedAdam, FedMedian, etc. are built in, directly enabling the
  full-paper ablations without re-implementation.
- **Extensibility** — Flower is the field-standard surface for new aggregation/personalization work.
- **Longevity** — largest FL community; safer long-term maintenance.

## Consequences / costs (accepted)
- **+** Standard, extensible, citable engine; full-paper strategies are config swaps.
- **−** Heavier dependency: `flwr[simulation]` pulls **Ray**; some Kaggle/packaging friction and a
  learning curve at 3 clients. Accepted as a one-time cost.
- **−** Python support: `flwr` is official on 3.12, **preview on 3.13**; develop on **3.11–3.12**
  (Kaggle is 3.11). May tighten `requires-python` after install verification.

## Implementation tasks (Phase B0, then B4)
1. Add `flwr[simulation]` to `pyproject.toml`; **verify install** on Python 3.11/3.12; adjust
   `requires-python` if Ray/3.13 proves troublesome. Regenerate `requirements.lock`.
2. Rework `federated/strategy.py` → subclass `flwr.server.strategy.FedAvg` adding CSV metric logging.
3. Rework `federated/client.py` → `flwr` `NumPyClient` over each `ClientData`.
4. Rework `federated/server.py` → build the `ServerApp`/`ClientApp` and call `run_simulation`.
5. Keep `federated/baselines.py` (centralised cross-city) as plain PyTorch — no Flower needed there.
6. Update unit tests: assert our `FedAvg` subclass aggregates correctly and resets clients per round.

## Revisit when
Never expected to revert; if Flower's API churn or Ray overhead becomes a real blocker at this
scale, reconsider a minimal in-process Flower runtime (no Ray) before dropping Flower entirely.
