# ADR-0001 — Federated-learning engine: custom-now, Flower-later

- **Status:** ⛔ Superseded by [ADR-0002](0002-adopt-flower.md) (2026-06-16)
- **Date:** 2026-06-15
- **Context:** Phase A architecture review

> **Superseded.** The author chose to adopt Flower from the start (see ADR-0002), prioritising
> publication credibility and the built-in strategy zoo over the prototype-velocity advantage of a
> custom engine. This ADR is kept for history; the decision below no longer applies.

## Context
We need a federated averaging engine for a prototype with **3 clients of tabular data**, local
epochs **E = 1**, **50 communication rounds**, run on a single Kaggle T4 GPU. The repo must also
remain suitable for a full paper that later adds FedProx, more clients, and personalization.

## Options considered
1. **Flower (flwr) simulation runtime now** — strategy zoo (FedAvg/FedProx/FedAdam), credible,
   scalable. But adds a churning dependency, packaging/Kaggle friction, and runtime indirection
   that is unjustified at 3 clients; debugging a single round inside a notebook is harder.
2. **FedML / FederatedScope** — heavier still; infra-oriented; community/longevity risk.
3. **Custom minimal FedAvg** — ~150 lines, zero heavy deps, fully deterministic, debuggable in a
   Kaggle cell, exact fit for E=1/50-round/3-client. We own correctness (mitigated by unit tests).

## Decision
**Follow the field-standard Flower design.** Build a **minimal, Flower-compatible FedAvg engine**
whose `Strategy` and `Client` interfaces match Flower's exactly (`configure_fit → fit →
aggregate_fit → evaluate`). Aggregation is a sample-count weighted mean; clients reset to a fresh
global copy each round. The engine is the standard abstraction implemented at prototype scale — not
a bespoke design — so it is both best-practice-aligned and swap-compatible with `flwr` itself.

## Consequences
- **+** Maximum prototype velocity, reproducibility, and debuggability; no version churn.
- **+** Correctness pinned by unit tests (weighted-average on a toy case; global-reset check).
- **−** No free strategy zoo yet; FedProx etc. must be added (a new `Strategy` subclass — cheap).
- **Migration:** because interfaces mirror Flower, adopting `flwr` for the full paper is a localized
  adapter change, not a rewrite. **Re-evaluate at the Phase-B7 go/no-go.**

## Revisit when
Client count grows beyond ~10, secure aggregation/real deployment is needed, or the paper requires
several published strategies for comparison.
