# KeyRAG

KeyRAG is a native Rust and C retrieval engine built for AI workloads. The long-term goal is for KeyRAG to be the reference way to do retrieval for AI, and for KeyRAG-Bench to be the reference way to measure it. KeyRAG-Bench is a reproducible benchmark suite for evaluating retrieval accuracy, performance, cost, and safety.

## Status

- **Phase:** Phase 2 (quality layer) in progress. The Phase 1 text hybrid core is merged on `main`.
- **Current work package:** WP-C, Brief 205-B (MaxSim reranker qualification). The corrected experiment is complete in draft PR [#62](https://github.com/KitiLab/KeyRAG/pull/62), which remains open, draft, and unmerged.
- **Brief 205-B result:** MiniLM-L6-v2 token-vector MaxSim is **NOT QUALIFIED**: 0/144 configurations improved `nDCG@10` and 0/144 improved `Recall@10` versus the Phase 1 hybrid baseline. MaxSim remains experimental/opt-in and disabled by default in `Engine::query`. See [docs/BRIEF-205B-QUALIFICATION.md](docs/BRIEF-205B-QUALIFICATION.md).
- **Review state:** automated re-review returned APPROVE; that is explicitly **not** a human sign-off. Owner/human review and the merge decision remain pending.
- **Hardware evidence:** macOS numbers in the qualification record are development references only. Official `KR-HW-1` Linux measurements remain **NOT MEASURED / BLOCKED**.
- **Multimodal roadmap:** PDF, audio, image, and video support are planned for Phase 4 through ingest adapters over a modality-blind core. The current engine work is text retrieval.

## Repository guide

- [PLAN.md](PLAN.md) — master plan, vision, phases, and decision records.
- [SPEC.md](SPEC.md) — product specification and requirement IDs.
- [docs/PHASE2-STATUS.md](docs/PHASE2-STATUS.md) — current Phase 2 work-package status.
- [docs/ENGINE.md](docs/ENGINE.md) — engine notes and qualification command.
- [docs/BRIEF-205B-QUALIFICATION.md](docs/BRIEF-205B-QUALIFICATION.md) — corrected Brief 205-B evidence and negative verdict.
- [docs/decisions/0011-multivector-provenance.md](docs/decisions/0011-multivector-provenance.md) — multi-vector provenance ADR; still **Proposed**.

Main crates include `kr-engine`, `kr-models`, `kr-index`, `kr-format`, `kr-kernels`, `kr-ingest`, `kr-capi`, `kr-cli`, and the `keyrag` binary crate.

## Principles

- Measure first: no performance or quality claim without a reproducible benchmark and its exact command.
- Publish negative results when the evidence is negative.
- Keep experimental features opt-in and disabled by default until they pass qualification gates.

## License

Code: Apache-2.0 (see LICENSE). Documentation, specifications, and published benchmark results: CC BY 4.0. Third-party datasets keep their own licenses.
