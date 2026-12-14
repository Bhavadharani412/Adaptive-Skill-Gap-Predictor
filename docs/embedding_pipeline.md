# Graph Embedding & Feature Fusion Pipeline (Issue #3)

This document explains how ASGP learns latent vector representations for skills and occupations, fuses them into employee-level competency-gap features, and benchmarks gradient-boosted trees and neural networks (`XGBoost`, `LightGBM`, `MLP`) against classical baselines (`Logistic Regression`, `Random Forest`).

---

## 1. Intuition: Why Binary Skill Gaps Are Not Enough

**In Simple English:**
The baseline gap formula $G_e = S_r \setminus P_e$ treats every skill as an isolated checkbox. Suppose two new Frontend Engineers both lack **Next.js**:
- **Employee A** already knows React, TypeScript, and State Management.
- **Employee B** is transitioning from Python scripting and Linux administration.

A binary set difference reports the exact same missing skill (`Next.js`) for both employees. By projecting the Occupation–Skill Knowledge Graph into a continuous 16-dimensional vector space, adjacent competencies land near one another—allowing ASGP to quantify **how close each missing skill is to what the employee already knows**.

```mermaid
flowchart LR
    KG["OccupationSkillKnowledgeGraph<br/>(260 Nodes, 971 Undirected Pairs)"] --> GD["GraphData Snapshot<br/>(Edges, Typed Triples, Node Attributes)"]
    GD --> N2V["Node2Vec<br/>(Biased Walks + Skip-Gram)"]
    GD --> TE["TransE<br/>(h + r ≈ t Margin Loss)"]
    GD --> GS["GraphSAGE (Primary)<br/>(2-Layer Mean Aggregator, Inductive)"]
    N2V & TE & GS --> Store["Versioned EmbeddingStore<br/>models/embeddings/&lt;version&gt;/<br/>+ 4-Tier Unseen-Skill Fallback"]
    Store --> Fusion["EmbeddingFeatureBuilder<br/>E_employee, E_target, E_gap<br/>+ 6 Transferability Features (64 Cols)"]
    Fusion --> Eval["embedding_classifier.py<br/>LR | RF | XGBoost | LightGBM | MLP<br/>GroupKFold & LeaveOneClusterOut"]
```

---

## 2. Core Modules

| File | Primary Classes / Functions | Role |
|---|---|---|
| `backend/app/services/graph_embeddings.py` | `GraphData`, `EmbeddingStore`, `train_node2vec()`, `train_transe()`, `transe_score()`, `train_graphsage()`, `graphsage_embed_unseen()`, `evaluate_link_prediction()` | Unsupervised PyTorch/NumPy embedding learners, content-addressed storage, unseen-node fallback, and held-out link evaluation. |
| `backend/app/services/embedding_features.py` | `EmbeddingFeatureBuilder` (`employee_embedding()`, `target_embedding()`, `required_embedding()`, `hops()`, `build_employee_features()`, `build_dataset()`, `column_groups()`) | Employee skill aggregation, competency-gap vectors, direct skill–skill hop distance, and progressive feature fusion (`base4` → `fused`). |
| `backend/app/services/embedding_classifier.py` | `make_model()`, `label_phase7()`, `TransferProximityOracle`, `label_transfer_difficulty()`, `groupkfold_benchmark()`, `leave_cluster_out_benchmark()`, `paired_fold_test()` | 5-classifier benchmark across employee-grouped `GroupKFold` and cross-domain `LeaveOneGroupOut`. |
| `scripts/run_embedding_experiments.py` | `main()`, `identical_gap_demo()` | End-to-end CLI experiment runner producing `experiments/results/embedding_experiment_results.json` and `models/embeddings/*`. |
| `backend/tests/test_graph_embeddings.py` | 7 Pytest tests | Verifies L2 norms, seed determinism, store round-trip, 4-tier unseen fallback, inductive GraphSAGE, and identical-binary-gap discrimination. |

---

## 3. Embedding Generation & Unsupervised Training

Run `python scripts/run_embedding_experiments.py`. All three methods are implemented in pure **PyTorch + NumPy** (avoiding brittle C++ `gensim` or `torch_geometric` binary wheels) and train **strictly on graph topology and node attributes—never on employee profiles or target labels**, preventing target leakage inside cross-validation:

1. **Node2Vec (`train_node2vec`):** Generates second-order biased random walks (`walk_length=30`, `num_walks=20`, return parameter $p=1.0$, outward parameter $q=0.5$) weighted by edge weights, then optimizes skip-gram log-sigmoid loss with `5` negative samples (`window=5`, `epochs=5`).
2. **TransE (`train_transe`):** Extracts canonical directed triples $(h, r, t)$ across relation types (`requires`, `cluster_affinity`, `prerequisite_of`, `related_to`) and minimizes margin ranking loss $\max(0,\; 1.0 + \|\mathbf{e}_h + \mathbf{r} - \mathbf{e}_t\|_2 - \|\mathbf{e}_{h'} + \mathbf{r} - \mathbf{e}_{t'}\|_2)$ with unit-norm entity constraints (`epochs=200`). `transe_score()` evaluates triple plausibility.
3. **GraphSAGE (`train_graphsage`):** Feeds node attribute vectors (`node_type` flags, primary/secondary cluster one-hots, `is_generic`, `complexity`) through a 2-layer mean-neighborhood aggregator ($\mathbf{h}^{(l)}_v = \text{ReLU}(\mathbf{W}^{(l)}[\mathbf{h}^{(l-1)}_v \,\|\, \overline{\mathbf{h}}^{(l-1)}_{\mathcal{N}(v)}])$) trained with unsupervised link-prediction loss (`hidden=32`, `epochs=300`). Because weights operate on attributes + neighbor averages, `graphsage_embed_unseen(state, features, neighbor_ids)` embeds brand-new skills **inductively** without retraining.

**Source Data Note:** The pipeline consumes `OccupationSkillKnowledgeGraph`, so it works directly on official ESCO CSVs imported via `scripts/import_data.py`. Because no raw ESCO files are committed in `data/raw/esco/` (`data_quality_report.json` records the synthetic fallback), all numbers below are evaluated on the repository's synthetic baseline graph (`260` nodes, `971` undirected edges). Re-run on official ESCO CSVs before drawing taxonomy-specific conclusions.

---

## 4. Storage, Versioning & Missing / Unseen Competency Handling

### 4.1 Deterministic Versioned Artifacts
Each trained store is saved under `models/embeddings/<version>/{embeddings.npz, manifest.json}` with content-addressed version ID:
```text
emb-<method>-d<dim>-s<seed>-g<graph_sha256_10>-p<params_sha256_6>-v1.0.0
```
For example: `emb-graphsage-d16-s42-ge44eb81f47-p6ea2b3-v1.0.0`. `EmbeddingStore.load(path)` restores vectors, relation embeddings, cluster mappings, and neighbor lists with identical version hashes.

### 4.2 Four-Tier Fallback for Missing or Unseen Skills
When an employee profile references a skill absent from `EmbeddingStore.vectors` (or has an empty skill history), `EmbeddingStore.get()` resolves it cleanly via:
1. **`exact`** — Direct lookup in `store.vectors`.
2. **`neighbor_mean`** — Mean of known connected neighbors in the knowledge graph.
3. **`cluster_centroid`** — Mean vector of known skills in the same `cluster_id`.
4. **`global_mean`** (or **`zeros`** if the store itself is empty).

The fraction of an employee's active competencies resolved via fallback is recorded as `unseen_skill_fraction` in the feature vector.

---

## 5. Feature Fusion & Direct Skill-Graph Hop Engineering

For each `(employee, missing_skill)` pair, `EmbeddingFeatureBuilder` constructs:
- **Employee Embedding:** $\mathbf{E}_{\text{employee}} = \text{Normalize}\!\left(\sum_{s} w_s \mathbf{E}_s\right)$ over `mastered` (`1.0x`) and `in_progress` (`0.4x`) skills weighted by `assessment_score` and occupation relevance.
- **Target & Required Embeddings:** $\mathbf{E}_{\text{target}}$ (occupation node vector) and $\mathbf{E}_{\text{required}}$ (relevance-weighted centroid of $S_r$).
- **Competency-Gap Embedding:** $\mathbf{E}_{\text{gap}} = \mathbf{E}_{\text{target}} - \mathbf{E}_{\text{employee}}$.
- **Why Hop Distance Uses Skill–Skill Edges Only:** In `_build_hop_matrix()`, shortest paths are computed exclusively over direct skill–skill relationships (`prerequisite_of`, `related_to`, `cluster_affinity`). Including occupation-mediated co-requirement edges would connect every required skill of an occupation in 1 hop (`mean = 1.0, std = 0.0`); restricting to direct skill edges preserves meaningful structural distance (`mean = 3.58, std = 2.09`, capped at `max_hops = 6`).

Progressive feature sets (`d = 16`, full column list in [data_dictionary.md](data_dictionary.md)):
`base4` (4 cols) → `structured_ext` (7 cols) → `structured_ext+transfer` (13 cols) → `fused` (64 cols).

---

## 6. Empirical Results (`6,137` Gap Rows, `600` Employees)

### 6.1 Unsupervised Embedding Quality (15% Held-Out `occupation -> skill` Links, `113` Edges)
| Embedding Method | Held-Out Link-Prediction ROC-AUC | Skill Nearest-Neighbor Cluster Purity | Downstream LightGBM `phase7` F1 | Downstream LightGBM `transfer` F1 |
|---|---|---|---|---|
| **Node2Vec** | `0.7805` | **`0.9955`** | **`0.9886`** | `0.8611` |
| **TransE** | `0.7848` | `0.9773` | `0.9811` | `0.8531` |
| **GraphSAGE** *(Selected Primary)* | **`0.8210`** | `0.9091` | `0.9802` | **`0.8662`** |

### 6.2 Model $\times$ Feature-Set Grid (`GroupKFold` by `employee_id`, 5 Folds $\times$ 3 Seeds)
Values show **Mean $F_1$ / ROC-AUC** (full Precision, Recall, and 95% CIs are stored in `experiments/results/embedding_experiment_results.json`):

| Target | Feature Set | Logistic Reg | Random Forest | XGBoost | LightGBM | MLP |
|---|---|---|---|---|---|---|
| **Phase 7 Outcome** | `base4` (4) | 0.7836 / 0.9532 | 0.8969 / 0.9903 | 0.9147 / 0.9938 | 0.9235 / 0.9949 | 0.8769 / 0.9809 |
| | `structured_ext` (7) | 0.7840 / 0.9536 | 0.8962 / 0.9895 | 0.9315 / 0.9950 | 0.9418 / 0.9962 | 0.9132 / 0.9908 |
| | `+transfer` (13) | 0.8151 / 0.9680 | 0.8988 / 0.9873 | 0.9324 / 0.9950 | 0.9388 / 0.9957 | 0.9166 / 0.9911 |
| | `fused` (64) | 0.8277 / 0.9691 | 0.9149 / 0.9897 | 0.9751 / 0.9989 | **0.9802 / 0.9993** | 0.8865 / 0.9848 |
| **Transfer Difficulty** | `base4` (4) | 0.6404 / 0.8022 | 0.6752 / 0.8401 | 0.6889 / 0.8553 | 0.6866 / 0.8544 | 0.6103 / 0.8100 |
| | `structured_ext` (7) | 0.7798 / 0.9389 | 0.8297 / 0.9583 | 0.8316 / 0.9615 | 0.8353 / 0.9610 | 0.8140 / 0.9518 |
| | `+transfer` (13) | 0.8235 / 0.9613 | 0.8628 / 0.9658 | 0.8639 / 0.9716 | 0.8633 / 0.9711 | 0.8425 / 0.9648 |
| | `fused` (64) | 0.8327 / 0.9626 | 0.8496 / 0.9614 | **0.8675 / 0.9710** | 0.8662 / 0.9708 | 0.8430 / 0.9636 |

*(Top `fused` Precision / Recall: On `phase7_outcome`, LightGBM achieves Precision `0.9717` and Recall `0.9891`; on `transfer_difficulty`, XGBoost achieves Precision `0.8417` and Recall `0.8954`, and LightGBM achieves Precision `0.8492` and Recall `0.8842`.)*

### 6.3 Cross-Domain Generalization (`LeaveOneGroupOut` Across 8 Occupation Clusters, Mean $F_1$)
| Target | Feature Set | Logistic Reg | Random Forest | XGBoost | LightGBM | MLP |
|---|---|---|---|---|---|---|
| **Phase 7 Outcome** | `base4` | 0.7839 | 0.8620 | 0.8676 | 0.8691 | 0.8828 |
| | `structured_ext` | 0.7810 | 0.8714 | 0.8808 | 0.8839 | **0.9095** |
| | `fused` | 0.7696 | 0.8574 | 0.8861 | **0.8883** | 0.6246 |
| **Transfer Difficulty** | `base4` | 0.6395 | 0.6365 | 0.6070 | 0.6027 | 0.6002 |
| | `structured_ext` | 0.7760 | 0.8107 | 0.8127 | 0.8083 | 0.8067 |
| | `fused` | 0.8053 | 0.8228 | **0.8461** | 0.8390 | 0.7527 |

---

## 7. Scientific Caveats (Read Before Interpreting Gains)

1. **`transfer_difficulty` Is a Synthetic Oracle Label:** Built via `TransferProximityOracle` from $\text{complexity}(s) \times (1 - 0.85 \cdot \text{proximity}) + \text{noise}$ (where proximity uses occupation co-requirement Jaccard overlap + cluster membership, *not* the learned embeddings). It is not real human LMS completion data, and a substantial portion of the `base4` → `structured_ext` jump comes from exposing `skill_complexity`.
2. **Explicit Transferability Scalars Do Most of the Work:** On `transfer_difficulty`, appending raw 48-D embedding coordinates (`+transfer` → `fused`) moves LightGBM only modestly (`0.8633` → `0.8662`). Low-dimensional cosine/hop similarity features derived from the embeddings carry most of the generalizable signal.
3. **Phase 7 Dense Gain Includes an Occupation-Identity Shortcut:** On `phase7_outcome`, LightGBM jumps from `0.9418` (`structured_ext`) to `0.9802` (`fused`) under `GroupKFold`, whereas `LeaveOneGroupOut` improves more modestly (`0.8839` → `0.8883`) because trees can identify exact occupations from dense coordinates when the occupation was seen in training.
4. **Transductive Graph Topology in `LeaveOneGroupOut`:** Unsupervised embeddings are pre-trained on the unlabelled taxonomy graph as a whole before holding out occupation clusters during supervised classifier evaluation.
5. **Correlated Multi-Seed Fold Tests:** Paired Wilcoxon p-values across 15 folds (`p = 6.1e-5`) share underlying observations across the 3 random seeds and should be interpreted as indicative rather than independent trials.
6. **Modest Single-Max Similarity Separation on Shared Intra-Role Profiles:** When two `OCC-016` employees share 6 mastered intra-role skills plus 4 adjacent vs. 4 distant non-role skills, `transfer_weighted_sim` (`0.6349` vs. `0.4993`), `emp_required_cosine` (`0.8942` vs. `0.8658`), and mean hop gap (`+0.4167`) clearly separate them, whereas `transfer_max_sim` (`0.9938`) saturates on their shared intra-role neighbor.
