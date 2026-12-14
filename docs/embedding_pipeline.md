# Graph Embedding Feature Pipeline

Implements latent skill/occupation representations and fuses them into the gap-prediction features.

## Modules
| File | Role |
|---|---|
| `backend/app/services/graph_embeddings.py` | `GraphData` snapshot, Node2Vec, TransE, GraphSAGE (pure PyTorch/NumPy), versioned `EmbeddingStore`, held-out link-prediction evaluation |
| `backend/app/services/embedding_features.py` | `EmbeddingFeatureBuilder`: employee aggregation, target/gap embeddings, transferability features |
| `backend/app/services/embedding_classifier.py` | Logistic Regression / Random Forest / XGBoost / LightGBM / MLP benchmark, GroupKFold and leave-cluster-out |
| `scripts/run_embedding_experiments.py` | Reproduces every number below |

## Embedding generation
Run `python scripts/run_embedding_experiments.py`. Embeddings are learned from graph structure only (no employee data or labels).
- **Node2Vec**: biased walks (p=1, q=0.5), skip-gram with negative sampling.
- **TransE**: relations `requires`, `cluster_affinity`; margin ranking loss. `transe_score()` scores triples.
- **GraphSAGE**: 2-layer mean aggregator, link-prediction loss, node attributes as input, so unseen skills can be embedded inductively (`graphsage_embed_unseen`).

**Source data.** The pipeline consumes `OccupationSkillKnowledgeGraph`, so it works on ESCO CSVs imported with `scripts/import_data.py`. No real ESCO files are present in this repo (`data_quality_report.json` reports the synthetic fallback), so all results below are on the synthetic baseline graph (260 nodes, 971 undirected edges). Re-run on real ESCO before drawing conclusions about it.

## Storage and versioning
`models/embeddings/<version>/{embeddings.npz, manifest.json}` with
`version = emb-<method>-d<dim>-s<seed>-g<graph hash>-p<param hash>-v<pipeline version>`.
The manifest records method, dim, seed, params, graph hash, node clusters/types and neighbours. `EmbeddingStore.load()` restores it exactly; the same graph + seed reproduces the same version string.

## Missing / unseen competencies
`EmbeddingStore.get` falls back: exact → mean of known graph neighbours → cluster centroid → global mean → zeros. The share of fallback-resolved skills is exposed as `unseen_skill_fraction`.

## Feature fusion
`E_employee` = mastery- and relevance-weighted mean of skill embeddings (mastered 1.0x, in-progress 0.4x), L2-normalised. `E_gap = E_target - E_employee`.
Feature sets: `base4` (existing) → `structured_ext` (+complexity, prerequisite fulfilment, required coverage) → `+transfer` (max/top-3/weighted cosine to mastered skills, hops, mastered neighbours, gap alignment) → `fused` (+ dense `skill_emb`, `gap_emb`, `emp_emb`, diagnostics).

## Results (synthetic graph, 6,137 gap rows, GroupKFold by employee, 5 folds x 3 seeds)
Embedding quality (held-out occupation→skill link AUC): Node2Vec 0.781, TransE 0.785, **GraphSAGE 0.821**. GraphSAGE selected as primary.

| Target | Feature set | LR | RF | XGBoost | LightGBM | MLP |
|---|---|---|---|---|---|---|
| Phase 7 outcome (F1) | base4 | 0.784 | 0.897 | 0.915 | 0.923 | 0.877 |
| | fused | 0.828 | 0.915 | 0.975 | **0.980** | 0.886 |
| Transfer difficulty (F1) | base4 | 0.640 | 0.675 | 0.689 | 0.687 | 0.610 |
| | structured_ext | 0.780 | 0.830 | 0.832 | 0.835 | 0.814 |
| | +transfer | 0.824 | 0.863 | 0.864 | 0.863 | 0.843 |
| | fused | 0.833 | 0.850 | **0.868** | 0.866 | 0.843 |

Precision, recall, ROC-AUC and CIs are in `experiments/results/embedding_experiment_results.json`.
Leave-one-occupation-cluster-out mean F1 (LightGBM): Phase 7 base4 0.869 → fused 0.888; transfer target base4 0.603 → fused 0.839. MLP degrades on unseen clusters with fused features (Phase 7: 0.883 → 0.625).

## Caveats (read before relying on these numbers)
1. **Transfer-difficulty is a synthetic label** built from complexity × (1 − latent proximity), with proximity from occupation co-requirement overlap + cluster, plus noise. It is not real learner data. Part of the base4 → structured_ext jump is just the `skill_complexity` feature the label uses.
2. **Dense embeddings add little beyond the transferability scalars** on the transfer target (LightGBM 0.863 → 0.866). Most of the gain there comes from the explicit transfer features.
3. **Phase 7 gain (0.942 → 0.980 LightGBM vs structured_ext) is likely partly an occupation-identity shortcut**: embeddings identify the occupation, which determines the total weight in that label's relative-impact term. Leave-cluster-out gain is much smaller (0.884 → 0.888).
4. Embeddings are trained on the full graph (unsupervised, no labels), so leave-cluster-out is transductive with respect to graph structure.
5. Fold-level Wilcoxon p-values (≈6e-5) are indicative only; folds share data across seeds.
6. **Identical-gap discrimination is modest**: for two employees with the same binary gap but same-cluster vs distant-cluster background, GraphSAGE `transfer_weighted_sim` differs (0.635 vs 0.499) and `emp_required_cosine` (0.894 vs 0.866), but `transfer_max_sim` is identical (0.994) on the target skill.
