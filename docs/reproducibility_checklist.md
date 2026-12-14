# ASGP Scientific Reproducibility Checklist

This checklist verifies compliance with empirical machine learning standards, ensuring every dataset, graph embedding, classifier benchmark, and contextual bandit simulation can be deterministically reproduced from scratch.

---

## 1. Environment & Dependency Specifications

- [x] **Python Runtime:** Python 3.11 / 3.12 (verified on 3.12.10)
- [x] **Node.js Runtime:** Node.js v18+ (verified on v24.12.0)
- [x] **Hardware Portability:** 100% CPU-compatible execution across classical ML, gradient-boosted trees, contextual bandits, and PyTorch graph encoders (no CUDA GPU required).
- [x] **Dependency Specification:** `requirements.txt` pins minimum verified versions across `scikit-learn>=1.5.0`, `xgboost>=2.0.0`, `lightgbm>=4.0.0`, `torch>=2.2.0`, `networkx>=3.3`, `scipy>=1.14.0`, `pandas>=2.2.0`, `numpy>=2.0.0`, `fastapi>=0.115.0`, and `sqlalchemy>=2.0.0`.

---

## 2. Deterministic Pipeline Execution

All stochastic procedures use isolated local generators (`numpy.random.default_rng(seed)` and `torch.Generator().manual_seed(seed)`) rather than global unseeded state, and SVD spectral embeddings enforce positive max-magnitude column canonicalization.

| Pipeline Component | CLI Command | Default Seed(s) | Verified Deterministic Output |
|---|---|---|---|
| 1. Taxonomy Ingestion / Fallback | `python scripts/import_data.py` | `42` | `data/processed/*.csv` + `data_quality_report.json` |
| 2. Synthetic Cohort Generation | `python scripts/generate_synthetic_data.py` | `42` | 40 occs, 220 skills (26 generic), 759 edges, 220 modules, 600 emps (11,385 records) |
| 3. Knowledge Graph & SVD Vectors | `python scripts/build_knowledge_graph.py` | Deterministic | 260 nodes, 1,942 directed edges, 8 clusters, 8-D spectral node vectors (`reports/graph_metrics.json`) |
| 4. Baseline Criticality Classifiers | `python scripts/train_classifier.py` | `42` (Phase 6); `[42, 101, 202, 303, 404]` (Phase 7) | Phase 6 RF F1 `0.8800` (Det. rule `0.8980`); Phase 7 `GroupKFold` RF F1 `0.8941` (`[0.8901, 0.8982]`) |
| 5. Policy & Contextual Bandit Benchmark | `python scripts/evaluate_policies.py --cohort-size 100` | `42` (`env_rng` / `policy_rng` split) | Random `8.29` steps (`136.9h`), Static `6.93` (`118.8h`), Adaptive `6.87` (`117.6h`), **LinUCB `6.62` (`105.4h`, $p=9.7\times 10^{-4}$)**, **Thompson `6.68` (`106.1h`)** + `models/contextual_bandit_*.joblib` |
| 6. Policy Ablations & Sensitivity Plots | `python scripts/run_ablations.py --sample-size 60` | `42` | 7 policy variants + 3 300-DPI PNG figures in `experiments/plots/` and `reports/figures/` |
| 7. Graph Embeddings & Dense Classifiers | `python scripts/run_embedding_experiments.py` | `42`, `[42, 101, 202]` | Node2Vec/TransE/GraphSAGE (`0.8210` link AUC) in `models/embeddings/*`; 5-model `GroupKFold` & `LeaveOneGroupOut` (`embedding_experiment_results.json`) |
| 8. Methodological Audit Verification | `python scripts/audit_analysis.py` | `42` | Verifies Phase 6 circularity, matched-seed parity of heuristic Policy C, and ablation metrics |
| 9. SQLite Seeding & Schema Migration | `python -m backend.app.database.init_db` | N/A | Seeds `data/asgp.db` and idempotently migrates `recommendation_logs` telemetry columns |
| 10. Full Automated Test Suite | `pytest backend/tests/ -v` | Isolated fixtures | **25 passed** across 7 test modules |

---

## 3. Methodological Transparency & Scientific Safeguards

- [x] **Circularity Disclosure (Phase 6 & Phase 7):** Phase 6's top-1/3 relevance threshold is 100% circular with `relevance_weight` (87.02% RF importance). Phase 7 eliminates cross-employee leakage via `GroupKFold` and uses a two-attribute role-vulnerability rubric (`rel_impact >= 0.055 and cluster_coverage < 0.50`), transparently disclosed in [audit_report.md](audit_report.md).
- [x] **Zero Label Leakage in Graph Embeddings:** Node2Vec, TransE, and GraphSAGE train exclusively on occupation–skill and skill–skill graph structure (`GraphData.from_kg`), never touching employee assessment states or supervised labels.
- [x] **Disjoint Bandit Warm-Start & Common Random Numbers:** `PolicyEvaluator.evaluate_cohort` warm-starts bandits strictly on employees excluded from the evaluation cohort (`employees_df.drop(sample_emps.index)`) and separates environment assessment RNG streams from policy action-sampling RNG streams.
- [x] **Content-Addressable & Weight-Hash Versioning:** Bandit policies embed an 8-char SHA-256 digest of `theta` (`cb-linucb-v1.0.0+rev2269.3d641800`), and embedding stores embed SHA-256 hashes of graph topology and hyperparameters (`emb-graphsage-d16-s42-ge44eb81f47-p6ea2b3-v1.0.0`).
- [x] **Fairness & Governance:** Zero demographic, protected, or proxy attributes exist anywhere in the 4-feature baseline, 16-feature bandit context, or 64-feature embedding-fused schema.
