# ASGP Complete Development Journey: From Binary Set-Difference Baseline to Contextual Bandits & Graph Embeddings

This document tells the complete, chronological engineering story of the **Adaptive Skill Gap Predictor (ASGP)**—from its initial research-paper reproduction (`fa5a923`), through a rigorous methodological audit ([audit_report.md](audit_report.md)), to online reinforcement learning via **Contextual Bandits** (GitHub Issue #2 / PR #5, `476023a`) and dense **Knowledge Graph Embeddings & Feature Fusion** (GitHub Issue #3 / PR #6, `615537e`).

Every metric, design choice, bug discovery, and validation result below comes directly from the codebase, Git history, and JSON experiment outputs in `experiments/results/`.

---

## Visual Timeline of the System's Evolution

```mermaid
flowchart LR
    M0["1. Baseline Build (fa5a923 - 5b63278)<br/>40 Occs, 220 Skills, 600 Emps<br/>Binary Gaps G_e = S_r \ P_e<br/>4 Features + RF/LR + Policies A/B/C<br/>FastAPI + SQLite + React SPA"]
    M1["2. Scientific Audit (audit_analysis.py)<br/>Exposed Phase 6 label circularity<br/>Exposed seeds 43/44/45 bug<br/>Matched seeds proved Policy C = B (6.83 steps)"]
    M2["3. Issue #2: Contextual Bandits (PR #5)<br/>SVD Graph Embeddings + 16-D Context<br/>Policy D: LinUCB & Thompson Sampling<br/>R(a) = DeltaReadiness / (Hours + eps)<br/>6.62 steps (-13.4 hrs vs Policy B)"]
    M3["4. Issue #3: Graph Embeddings (PR #6)<br/>Node2Vec, TransE, GraphSAGE (AUC 0.821)<br/>E_emp, E_target, E_gap + Transferability<br/>XGBoost, LightGBM, MLP Benchmark<br/>25 Automated Pytest Tests"]

    M0 --> M1 --> M2 --> M3
```

---

## 1. What Business Problem Does the Project Solve?

### In Simple English
When a company hires a new software engineer, data scientist, or security analyst, the new hire rarely knows 100% of the exact tools and concepts required for that role on day one. Traditional corporate Learning Management Systems (LMS) hand every new hire in the same job title the exact same static checklist of courses—wasting dozens of hours teaching things the employee can pick up quickly while throwing them into advanced topics before they have the right foundation.

**ASGP solves post-recruitment onboarding inefficiency:** it figures out *which skills an employee is missing*, *how critical or hard each missing skill will be for that specific person*, and *which training module they should take next* so they reach operational role readiness (80% weighted competency mastery) in the fewest steps and fewest training hours, while keeping a human manager in control.

### Technical Problem Formulation
Let $\mathcal{O}$ be the set of organizational occupations and $\mathcal{S}$ be the skill taxonomy. Each occupation $r \in \mathcal{O}$ requires a weighted skill subset $S_r \subseteq \mathcal{S}$ with relevance weights $w_{r,s} \in (0, 1]$. Given an employee $e$ with observed skill states (`mastered`, `in_progress`, `not_mastered`, `not_assessed`), ASGP must:
1. Measure current role readiness:
   $$\text{Readiness}(e) = \frac{\sum_{s \in P_e \cap S_r} w_{r,s}}{\sum_{s \in S_r} w_{r,s}}$$
2. Identify and prioritize unresolved skill gaps $G_e = S_r \setminus P_e$.
3. Sequentially recommend training modules $a \in G_e$ to reach $\text{Readiness}(e) \ge 0.80$ with minimal steps and learning hours, while logging auditable explanations and allowing managerial overrides.

---

## 2. Why Did We Build This System?

We built ASGP with two goals that rarely live in the same repository:
1. **Scientific Honesty & Reproducibility:** Published academic benchmarks on skill-gap prediction often hide subtle experimental flaws—such as circular target labels or unseeded simulations—without releasing working code. We wanted to reproduce a reference occupation–skill knowledge graph paper end-to-end, audit its assumptions honestly, and fix real weaknesses with machine learning methods that earn their complexity.
2. **Production-Style Decision Support:** Instead of leaving the work inside isolated Jupyter notebooks, we engineered a modular full-stack platform (Python/FastAPI backend, SQLAlchemy/SQLite persistence, deterministic CLI pipelines, Pytest suite, and a 7-page React + TypeScript interface) with human-in-the-loop governance (`POST /api/recommendations/{employee_id}/override`).

---

## 3. How Did the Original Skill-Gap Prediction System Work?

In the initial commit (`fa5a923`) and ablation PR (`5b63278`), the system operated as a classical knowledge-graph + tabular ML + heuristic scoring pipeline:

1. **Taxonomy & Cohort Generation:** Ingested ESCO CSVs (or a deterministic synthetic fallback) and generated the paper's benchmark environment (40 occupations, 220 skills across 8 clusters, 600 employees, 220 training modules).
2. **Heterogeneous Knowledge Graph:** Loaded occupations, skills, bipartite requirement edges (`requires` / `supports`), intra-cluster co-occurrence links (`cluster_affinity`), and prerequisites (`prerequisite_of`) into a `networkx.DiGraph`.
3. **Binary Set-Difference Gap Detection:** Computed $G_e = S_r \setminus P_e$ for each employee and extracted 4 hand-crafted features per missing skill.
4. **Critical-Gap Classification:** Trained Logistic Regression and Random Forest classifiers (`ml_classifier.py`) to flag whether each missing skill gap was "critical."
5. **Heuristic Recommendation Policies:** Ranked eligible training modules using three policies:
   - **Policy A (`random`):** Uniform random choice among remaining gaps.
   - **Policy B (`static`):** Greedy descending order of fixed occupational relevance weight $w_{r,s}$.
   - **Policy C (`adaptive`):** Weighted linear rule combining relevance, cluster coverage, and prerequisite satisfaction:
     $$\text{Score}(s) = 1.0 \cdot w_{r,s} + 0.35 \cdot \text{ClusterCoverage}(e, c_s) + 0.25 \cdot \text{PrereqScore}(e, s)$$

---

## 4. What Technologies and Architecture Were Used?

The system uses a five-layer modular architecture (see [architecture.md](architecture.md) for component cards):

- **Data & Persistence Layer:** CSV artifacts (`data/processed/`, `data/synthetic/`) and **SQLite** (`data/asgp.db`) managed through **SQLAlchemy 2.0** ORM (`backend/app/database/models.py`, `init_db.py`).
- **Graph & Representation Layer:** **NetworkX 3.3+**, **NumPy**, **SciPy** (sparse shortest paths, SVD), and **PyTorch 2.2+** (unsupervised Node2Vec, TransE, and GraphSAGE encoders).
- **ML & Bandit Optimization Layer:** **scikit-learn** (`RandomForestClassifier`, `LogisticRegression`, `MLPClassifier`, `GroupKFold`, `LeaveOneGroupOut`), **XGBoost**, **LightGBM**, custom Sherman-Morrison **LinUCB / Linear Thompson Sampling** (`contextual_bandit.py`), and **Joblib** artifact serialization.
- **Backend API Layer:** **FastAPI** + **Pydantic V2** + **Uvicorn** across 8 modular routers (`/api/health`, `/api/occupations`, `/api/employees`, `/api/gaps`, `/api/recommendations`, `/api/simulator`, `/api/experiments`, `/api/admin`).
- **Frontend & Visualization Layer:** **React 18**, **TypeScript**, **Vite 5**, custom glassmorphism CSS (`frontend/src/`), plus **Matplotlib / Seaborn** headless plots (`experiments/plots/`, `reports/figures/`).

---

## 5. How Was the Data Processed?

### Step A: ESCO Ingestion & Validation (`backend/app/services/data_importer.py`)
`ESCOImporter` scans `data/raw/esco/` for official European Commission ESCO CSVs (`occupations.csv`, `skills.csv`, `occupationSkillRelations.csv`, `skillSkillRelations.csv`), resolves varying column names case-insensitively (`conceptUri`, `preferredLabel`, `relationType`), deduplicates URIs, filters dangling foreign-key edges, maps `essential` vs. `optional` weights, and writes a validation audit to `data/processed/data_quality_report.json`. Because raw ESCO CSVs are not bundled in the repository, it automatically triggers a transparent 10-occupation / 60-skill synthetic fallback when `data/raw/esco/` is empty.

### Step B: Deterministic Synthetic Benchmark (`backend/app/services/synthetic_generator.py`)
To reproduce the academic benchmark deterministically (`seed=42` via `np.random.default_rng(42)`), `SyntheticBaselineGenerator` generates `data/synthetic/`:
- **220 Skills (`skills.csv`):** 26 cross-cutting generic skills (`11.8%`, complexity $\in [0.30, 0.70]$) and 194 domain skills partitioned across **8 functional clusters** (Software Architecture, Cloud/DevOps, ML/AI, Web/Mobile, Cybersecurity, Data Engineering, Distributed Systems, Agile Leadership; complexity $\in [0.50, 0.95]$).
- **40 Occupations (`occupations.csv`):** 5 roles per primary cluster, each paired with a secondary adjacent cluster.
- **759 Bipartite Requirement Edges (`occupation_skill_edges.csv`):** Each occupation requires 16–22 skills (9–12 primary cluster skills with $w_{r,s} \in [0.65, 0.98]$, 4–6 secondary cluster skills with $w_{r,s} \in [0.50, 0.85]$, and 3–4 generic skills with $w_{r,s} \in [0.40, 0.75]$).
- **220 Training Modules (`training_modules.csv`):** 1-to-1 mapping to target skills with `duration_hours` $\in [8, 24]$ derived from complexity plus stochastic variance, difficulty tier (`beginner` / `intermediate` / `advanced`), and `0.75` pass threshold.
- **600 Employees & 11,385 Skill Records (`employees.csv`, `employee_skills.csv`):** Post-recruitment hires whose initial mastery probability scales with occupational relevance ($P(\text{mastered}) = \text{clip}(0.20 + 0.40 w_{r,s} + \mathcal{N}(0, 0.08), 0.15, 0.85)$), with **10% unassessed noise** (`1,080` `not_assessed`, `5,248` `mastered`, `3,524` `not_mastered`, `1,533` `in_progress`), yielding **46.1% mean initial role readiness**.

---

## 6. How Were Predictions and Skill Gaps Originally Generated?

In `SkillGapAnalyzer` (`backend/app/services/gap_analyzer.py`):
1. **Unassessed Safety Policy:** Under the default HR-safe `UnassessedPolicy.PESSIMISTIC`, `not_mastered`, `in_progress`, and `not_assessed` required skills are all treated as unresolved gaps (`6,137` total gap instances across the 600 employees: $11,385 - 5,248 = 6,137$).
2. **4-Feature Extraction:** For every $(e, s \in G_e)$ pair, `compute_employee_gaps` extracted:
   - `relevance_weight` ($w_{r,s}$)
   - `is_generic` ($g_s \in \{0, 1\}$)
   - `possessed_skills_count` ($|P_e|$)
   - `cluster_coverage` (fraction of required skills in $s$'s cluster already mastered by $e$)
3. **Two Classification Phases (`backend/app/services/ml_classifier.py`):**
   - **Phase 6 (Paper Reproduction, 70/30 split):** Labeled a gap critical if $w_{r,s}$ was in the top third ($\ge 66.7\text{th}$ percentile) of that occupation's weights. Random Forest scored $F_1 = 0.8800$ (ROC-AUC `0.9854`).
   - **Phase 7 (Grouped CV + Multi-Attribute Rubric):** Switched to 5-fold employee-grouped `GroupKFold` across 5 seeds (25 runs) so an employee's skills never split across train and test, labeling a gap critical when relative readiness impact $w_{r,s} / \sum_{k \in S_r} w_{r,k} \ge 0.055$ **and** `cluster_coverage` $< 0.50$. Random Forest achieved $F_1 = 0.8941$ (95% CI `[0.8901, 0.8982]`, ROC-AUC `0.9893`) vs. the 1D threshold baseline's $F_1 = 0.6118$.

---

## 7. What Limitations Existed in the Original Implementation?

Running `scripts/audit_analysis.py` (documented in [audit_report.md](audit_report.md)) exposed four major limitations that drove the rest of our engineering work:

1. **Phase 6 Target Circularity (100% Rule Memorization):** In Phase 6, the ground-truth label was an exact threshold on `relevance_weight`, which was also Feature #1. `relevance_weight` accounted for **87.02%** of Random Forest split importance, and a zero-parameter `DeterministicThresholdClassifier` achieved **$F_1 = 0.8980$**, beating the Random Forest ($0.8800$).
2. **Phase 7 Rule-Based Feature Leakage:** While Phase 7 eliminated cross-employee data leakage via `GroupKFold` and broke 1D circularity, its simulated label was still a deterministic conjunction of two input columns (`relevance_weight` and `cluster_coverage`), meaning tree splits could isolate axis-aligned rectangles rather than modeling empirical learning friction.
3. **The Policy Simulation Seed Bug — and Policy C's Tie with Policy B:**
   - An early version of `PolicyEvaluator.evaluate_cohort` passed constant seeds (`43` for Random, `44` for Static, `45` for Adaptive) for *every* employee in the loop. Seed `44` happened to draw unluckier assessment rolls than seed `45`, creating an illusion that Policy C (`6.19` steps) beat Policy B (`7.67` steps).
   - Once corrected to **matched per-employee seeds** (`emp_seed = 42000 + idx`, giving every policy identical stochastic conditions per employee), **Policy C (Adaptive Graph) achieved `6.83 ± 2.50` steps and `122.2` hours—literally identical to Policy B (Static Relevance) at `6.83 ± 2.50` steps and `122.2` hours ($p = 1.000$, Cohen's $d = 0.0000$)!**
   - Worse, Policy C's static heuristic weights ($\alpha=1.0, \beta=0.35, \gamma=0.25$) ignored module duration (`8`–`24` hours), module complexity, whether an employee was already `in_progress` with a `0.68` score, and individual learning speed—and never learned from observed outcomes.
4. **Binary Skill-Gap Blindness to Transferability:** Because $G_e = S_r \setminus P_e$ treats skills as isolated binary IDs, two employees missing the exact same target skill (e.g., Next.js)—one proficient in adjacent Web/React skills and another transitioning from distant systems/Python skills—received identical gap representations if their within-role cluster counts matched.

---

## 8. What Improvements Were Made Through GitHub Issue #2? (Contextual Bandits)

**Goal (PR #5, merge commit `476023a`):** Justify an adaptive recommendation engine by replacing static heuristics with an online learning **Contextual Bandit (Policy D)** that personalizes module selection to employee learning behavior, beats the `6.83`-step benchmark, and minimizes training hours.

### Key Engineering Additions
1. **Deterministic Spectral Knowledge Graph Embeddings (`knowledge_graph.py`):**
   Added `compute_embeddings(embedding_dim=8)` using truncated SVD over the weighted heterogeneous adjacency matrix, enforcing a sign-canonicalization rule (flipping each singular vector so its largest-magnitude entry is positive) so embeddings are 100% deterministic across BLAS backends. Added `get_employee_embedding` to pool an employee's `mastered` (`1.0x`) and `in_progress` (`0.4x`) skill vectors weighted by assessment score and role relevance.
2. **16-Feature Contextual Bandit Formulation (`contextual_bandit.py`):**
   - **Context ($\mathbf{x}_{e,a} \in \mathbb{R}^{16}$):** Extracted by `BanditContextExtractor`, combining normalized readiness gain ($10 \tilde{w}_{r,a}$), potential efficiency rate ($100 \tilde{w}_{r,a} / (\text{duration} + \epsilon)$), cluster coverage, skill complexity, `is_in_progress`, `prior_assessment_score`, dynamically updated employee `historical_learning_speed` $v_e \in [0.75, 1.35]$, prerequisite fulfillment, spectral graph similarities ($\cos(\mathbf{z}_e, \mathbf{z}_a)$ and $\cos(\mathbf{z}_r - \mathbf{z}_e, \mathbf{z}_a)$), non-linear interaction terms, `cognitive_overload_gap`, and a `threshold_completion_indicator`.
   - **Efficiency Reward Function (`compute_bandit_reward`):**
     $$R(a) = \frac{\Delta \text{Readiness}(a)}{\text{LearningHours}(a) + \epsilon}, \quad \epsilon = 10^{-5}$$
   - **Two Algorithms (`ContextualBanditPolicy`):** Implemented **LinUCB** and **Linear Thompson Sampling**. Because $R(a) \approx 0.003\text{–}0.006$ readiness-points/hour, raw unscaled exploration bonuses would overwhelm predicted rewards; both policies track empirical residual standard deviation $\hat{\sigma}_R = \sqrt{\text{RSS} / \text{dof}}$ online so uncertainty bonuses ($\alpha_{\text{ucb}} \hat{\sigma}_R \sqrt{\mathbf{x}^\top \mathbf{A}^{-1} \mathbf{x}}$ and $\mathcal{N}(\hat{\boldsymbol{\theta}}, (v \hat{\sigma}_R)^2 \mathbf{A}^{-1})$) remain automatically scale-calibrated.
   - **Sub-Millisecond $O(d^2)$ Online Updates & Versioning:** Matrix inverse $\mathbf{A}^{-1}$ is updated incrementally via the Sherman-Morrison rank-1 formula (with exact `np.linalg.inv` stabilization every 250 steps), producing `< 0.65 ms` mean latency and deterministic SHA-256 weight-fingerprinted policy versions (e.g., `cb-linucb-v1.0.0+rev2269.3d641800`) persisted to `models/contextual_bandit_*.joblib`.
3. **Counterfactual Simulator Upgrade (`policy_evaluator.py`):**
   - Modeled policy-agnostic individual learning dynamics (`_simulate_learning_outcome`) factoring in cluster coverage, prior score, spectral graph proximity, learning speed, and cognitive overload on un-scaffolded high-complexity modules.
   - Separated **Common Random Number** streams (`env_rng = default_rng(seed)` vs. `policy_rng = default_rng(seed + 1_000_003)`) so stochastic action sampling in Random or Thompson Sampling never perturbs environment assessment rolls.
   - Warm-started bandits on strictly disjoint employees (`employees_df.drop(sample_emps.index)`) before online cohort evaluation to prevent cross-employee leakage.
4. **Full-Stack Telemetry & SQLite Auto-Migration (`models.py`, `init_db.py`, `recommendations.py`, `frontend/`):**
   Added `policy_version`, `latency_ms`, `reward`, `delta_readiness`, `learning_hours`, and `context_json` to `DBRecommendationLog` with an automatic `PRAGMA table_info` + `ALTER TABLE` startup migration, live bandit updates on `POST /api/recommendations/{employee_id}/complete-module`, `/api/recommendations/bandit/diagnostics`, and Policy D selectors in React.

### Empirical Outcome ($n = 100$ Matched Cohort, Target = 80% Readiness)
- **Policy B (Static Relevance):** `6.93 ± 2.64` steps | `118.8` hrs | `88.0%` completion | `0.02145` reward
- **Policy C (Adaptive Graph Heuristic):** `6.87 ± 2.54` steps ($p = 0.0956$ vs. Static — **not significant**) | `117.6` hrs | `88.6%` completion
- **Policy D (LinUCB):** **`6.62 ± 2.38` steps** ($p = 9.70 \times 10^{-4}$ vs. Static, beating the `6.83` benchmark) | **`105.4` hrs** (**`-13.4` hrs/employee**, $p = 3.32 \times 10^{-13}$, Cohen's $d = 0.783$) | **`94.4%` completion** | `0.46 ms` mean latency
- **Policy D (Thompson Sampling):** **`6.68 ± 2.38` steps** ($p = 6.69 \times 10^{-3}$ vs. Static) | **`106.1` hrs** (**`-12.6` hrs/employee**, $p = 1.08 \times 10^{-11}$) | **`94.2%` completion** | **`0.02264` cumulative reward** | `0.62 ms` mean latency

---

## 9. What Improvements Were Made Through GitHub Issue #3? (Graph Embeddings & Feature Fusion)

**Goal (PR #6, merge commit `615537e`):** Replace purely binary set-difference gap features with learned dense graph representations for skills, occupations, and employee portfolios, fuse them with explicit skill-transferability signals, and benchmark gradient-boosted trees and neural networks.

### Key Engineering Additions
1. **Unsupervised Graph Embedding Pipeline (`backend/app/services/graph_embeddings.py`):**
   Implemented three pure PyTorch + NumPy representation learners over `GraphData` (trained strictly on graph structure—zero employee profiles or target labels, preventing label leakage):
   - **Node2Vec (`train_node2vec`):** Second-order biased random walks ($p=1.0, q=0.5$) + skip-gram negative sampling. Held-out occupation→skill link-prediction AUC: **`0.7805`** (skill nearest-neighbor cluster purity `0.9955`).
   - **TransE (`train_transe`):** Translational relational triples ($\mathbf{h} + \mathbf{r} \approx \mathbf{t}$) over canonical relations (`requires`, `cluster_affinity`, `prerequisite_of`, `related_to`) with margin ranking loss. Link-prediction AUC: **`0.7848`** (purity `0.9773`).
   - **GraphSAGE (`train_graphsage`):** 2-layer mean neighborhood aggregator over node attribute vectors (`node_type`, cluster one-hots, `is_generic`, `complexity`) trained with unsupervised link-prediction loss, plus inductive inference (`graphsage_embed_unseen`) for unseen nodes. Achieved the highest link-prediction AUC (**`0.8210`**) and was selected as primary.
2. **Versioned Storage & Unseen-Competency Fallback (`EmbeddingStore`):**
   Persists compressed artifacts under `models/embeddings/<version>/{embeddings.npz, manifest.json}` where the version string encodes method, dimension, seed, SHA-256 graph hash, parameter hash, and pipeline version (e.g., `emb-graphsage-d16-s42-ge44eb81f47-p6ea2b3-v1.0.0`). Missing or newly introduced skills resolve gracefully through a 4-tier fallback chain: `exact` → `neighbor_mean` → `cluster_centroid` → `global_mean` → `zeros`, tracked per employee via `unseen_skill_fraction`.
3. **Feature Fusion & Transferability Engineering (`backend/app/services/embedding_features.py`):**
   `EmbeddingFeatureBuilder` computes:
   - **Employee Competency Vector:** $\mathbf{E}_{\text{employee}} = \text{Aggregate}(\mathbf{E}_{s_1}, \dots, \mathbf{E}_{s_n})$ (L2-normalized mastery- and relevance-weighted mean over `mastered` `1.0x` and `in_progress` `0.4x` skills).
   - **Target & Gap Vectors:** $\mathbf{E}_{\text{target}}$ (occupation node vector), $\mathbf{E}_{\text{required}}$ (weighted required-skill centroid), and $\mathbf{E}_{\text{gap}} = \mathbf{E}_{\text{target}} - \mathbf{E}_{\text{employee}}$.
   - **6 Explicit Transferability Features:** `transfer_max_sim`, `transfer_top3_sim`, `transfer_weighted_sim` (cosine similarities from gap skill to mastered skills), `transfer_hops_to_mastered` (unweighted shortest-path hops over direct skill–skill edges), `mastered_neighbor_count`, and `skill_gap_alignment` ($\cos(\mathbf{E}_{\text{skill}}, \mathbf{E}_{\text{gap}})$).
   - **64-Feature `fused` Matrix:** Combines `base4` (4) + `EXTENDED_FEATURES` (3) + `TRANSFER_FEATURES` (6) + `FUSION_DIAGNOSTICS` (3) + 48 dense coordinates (`skill_emb_0..15`, `gap_emb_0..15`, `emp_emb_0..15`).
4. **Dense Model Benchmark & Generalization (`embedding_classifier.py`, `run_embedding_experiments.py`):**
   Evaluated **Logistic Regression**, **Random Forest**, **XGBoost**, **LightGBM**, and **MLP** across 4 progressive feature groups (`base4` → `structured_ext` → `structured_ext+transfer` → `fused`) on two targets (`phase7_outcome` and a non-embedding-derived `transfer_difficulty` oracle built from occupation co-requirement Jaccard overlap + cluster membership + noise) using:
   - **Employee `GroupKFold` (5 folds $\times$ 3 seeds = 15 runs):**
     - On `phase7_outcome`, LightGBM improved from **`0.9235` F1** (`base4`, vs. RF `0.8969`) to **`0.9802` F1** (`fused`, ROC-AUC `0.9993`); XGBoost reached **`0.9751` F1**.
     - On `transfer_difficulty`, `base4` models struggled (`0.6103`–`0.6889` F1) because binary gap features lacked skill complexity and cross-cluster transfer signals; adding extended + transfer + fused features lifted **XGBoost to `0.8675` F1** (ROC-AUC `0.9710`) and **LightGBM to `0.8662` F1** (ROC-AUC `0.9708`).
   - **Cross-Domain `LeaveOneGroupOut` (holding out entire occupation clusters):**
     - Gradient-boosted trees generalized best to unseen occupational domains on `transfer_difficulty` (`base4` LightGBM `0.6027` → `fused` LightGBM **`0.8390`**, XGBoost **`0.8461`**), whereas the **MLP overfit dense coordinates on unseen clusters** (`phase7_outcome` LOCO F1 dropping from `0.8828` on `base4` to `0.6246` on `fused`).
   - **Identical-Binary-Gap Discrimination:** Verified on `OCC-016` (Frontend Engineer) that two employees with the **exact same 12 missing skills** and identical binary features (`relevance_weight`, `is_generic`, `cluster_coverage`) but different non-role backgrounds (adjacent cluster vs. distant cluster) produce distinct `emp_emb` vectors, `transfer_weighted_sim` (`0.6349` vs. `0.4993`), and `emp_required_cosine` (`0.8942` vs. `0.8658`), while transparently noting in [embedding_pipeline.md](embedding_pipeline.md) that `transfer_max_sim` (`0.9938`) saturates when both employees already share intra-role mastered skills.

---

## 10. How Does the Complete System Work in Its Current Version?

At commit `615537e` on `main`, ASGP operates through two tightly coupled workflows:

### Workflow A: Reproducible CLI Research & Model Generation Pipeline
1. `python scripts/import_data.py` → Validates ESCO CSVs or generates processed fallback CSVs + `data_quality_report.json`.
2. `python scripts/generate_synthetic_data.py` → Generates the 40-occupation, 220-skill, 600-employee benchmark in `data/synthetic/`.
3. `python scripts/build_knowledge_graph.py` → Builds the 260-node heterogeneous NetworkX graph + SVD spectral embeddings and exports `reports/graph_metrics.json`.
4. `python scripts/train_classifier.py` → Runs Phase 6 & Phase 7 baseline classifiers, exporting `models/random_forest_improved.joblib` and `experiments/results/classifier_results.json`.
5. `python scripts/evaluate_policies.py --cohort-size 100` → Warm-starts and evaluates Policies A, B, C, and D (`LinUCB` & `Thompson Sampling`) under matched Common Random Numbers, saving versioned bandit artifacts (`models/contextual_bandit_*.joblib`) and `experiments/results/policy_evaluation_results.json`.
6. `python scripts/run_ablations.py --sample-size 60` → Runs 7 policy ablation variants and sensitivity sweeps, rendering 300-DPI plots to `experiments/plots/` and `reports/figures/`.
7. `python scripts/run_embedding_experiments.py` → Trains and versions Node2Vec, TransE, and GraphSAGE embeddings (`models/embeddings/`), builds the 64-feature fused dataset, runs the 5-model `GroupKFold` and `LeaveOneGroupOut` benchmarks, and writes `experiments/results/embedding_experiment_results.json`.
8. `pytest backend/tests/ -v` → Runs **25 automated unit, statistical-cohort, and FastAPI integration tests** across 7 test modules.

### Workflow B: Live Full-Stack Decision-Support Web Application
1. **Startup (`backend/app/main.py`):** Lifespan hook runs `init_and_seed_database()`, creating SQLite tables in `data/asgp.db`, migrating `recommendation_logs` telemetry columns idempotently, and seeding occupations, skills, edges, modules, and 600 employees.
2. **Interactive Inspection (`Dashboard`, `Employees`, `GapAnalysis` pages):** React queries `/api/occupations`, `/api/graph/elements`, `/api/employees`, and `/api/gaps/{employee_id}` to display readiness progress, interactive graph structure, and per-skill criticality probabilities. *(Current architectural boundary: `/api/gaps/{employee_id}` currently scores live requests with the lightweight 4-feature `random_forest_improved.joblib`, while the 64-feature GraphSAGE + LightGBM/XGBoost pipeline is executed via `embedding_classifier.py` and surfaced through experiment artifacts.)*
3. **Adaptive Bandit Recommendations & Online Feedback (`Recommendations` page):**
   - `GET /api/recommendations/{employee_id}?policy=contextual_bandit` (or `thompson_sampling`, `adaptive`, `static`, `random`) scores eligible modules in `< 1 ms`, logs an impression row with `policy_version`, `latency_ms`, and `context_json` in `DBRecommendationLog`, and returns top contextual feature attributions.
   - `POST /api/recommendations/{employee_id}/complete-module` updates the employee's SQLite skill state, computes $\Delta \text{Readiness}$ and $R(a)$, updates the in-memory `ContextualBanditPolicy` via Sherman-Morrison rank-1 updates (incrementing its revision hash), and logs the reward outcome.
   - `POST /api/recommendations/{employee_id}/override` records human managerial overrides with mandatory justification strings.
4. **Counterfactual Policy Simulator & Experiments (`Simulator`, `Experiments`, `Admin` pages):** Runs live single-employee episodes (`/api/simulator/run-episode`), matched cohort benchmarks (`/api/simulator/compare-cohort`), and serves experiment JSONs/CSVs.

---

## 11. Engineering Problems & Solutions Ledger

Every entry below reflects an actual issue encountered and resolved in the codebase and commit history:

| Problem | Why it happened | Solution implemented | How it was validated |
|---|---|---|---|
| **1. Phase 6 Critical-Gap Label Circularity** | The reference paper defined `is_critical = 1` if `relevance_weight >= 66.7th percentile` per occupation while feeding `relevance_weight` as input Feature #1 (`ml_classifier.py`). | Implemented `DeterministicThresholdClassifier` to expose the circularity (87.02% RF importance on `relevance_weight`), added explicit `circularity_disclosure` in JSON/UI, and introduced `GroupKFold` by `employee_id` + a multi-attribute role-vulnerability rubric in Phase 7. | `scripts/audit_analysis.py` proved 6,137/6,137 (100%) threshold match in Phase 6 ($F_1 = 0.8980$ deterministic vs. $0.8800$ RF), while on Phase 7 the 1D rule dropped to $F_1 = 0.6118$ vs. RF $0.8941$. |
| **2. Cross-Employee Data Leakage in Random 70/30 Splits** | An employee has ~10 missing skill gaps sharing `possessed_skills_count` and `cluster_coverage`; standard `train_test_split` placed rows from the same employee in both train and test sets. | Replaced random splitting with `sklearn.model_selection.GroupKFold(n_splits=5)` grouped on `employee_id` across multiple random seeds (`ml_classifier.py`, `embedding_classifier.py`). | Verified across 25 fold-seed runs (Phase 7, 95% CI `[0.8901, 0.8982]`) and 15 fold-seed runs (Issue #3) with zero employee overlap between train and test folds. |
| **3. Confounded Simulation Seeds Creating False Policy C Superiority** | Early `PolicyEvaluator.evaluate_cohort` passed constant seeds (`43`, `44`, `45`) across all 100 employees; seed `44` drew more random assessment failures than seed `45`, inflating Static steps to `7.67` vs. Adaptive `6.19`. | Assigned independent, matched per-employee seeds (`emp_seed = random_seed * 1000 + idx`) and later split `env_rng` from `policy_rng` (`seed + 1_000_003`) for strict Common Random Numbers counterfactuals (`policy_evaluator.py`). | `scripts/audit_analysis.py` (`audit_matched_seeds_policy_results.json`) proved Policy B and heuristic Policy C were actually tied at `6.83 ± 2.50` steps ($p = 1.000$, $d = 0.0000$). |
| **4. Heuristic Policy C Delivered Zero Step or Time Gain Over Static Policy B** | Fixed rule `1.0*w + 0.35*cov + 0.25*prereq` ignored module `duration_hours` (12–24h uncorrelated with primary relevance, $r = 0.025$), skill `complexity`, `in_progress` partial scores, and employee learning speed, and never updated from feedback. | Formulated skill recommendation as **Policy D (Contextual Bandit)** in `contextual_bandit.py` with 16-D employee/graph context, efficiency reward $R(a) = \Delta\text{Readiness}/(\text{Hours}+\epsilon)$, **LinUCB** & **Thompson Sampling**, and Sherman-Morrison online updates. | Matched 100-employee cohort (`policy_evaluation_results.json`) & `test_matched_cohort_bandit_outperforms_static_baseline`: LinUCB achieved `6.62` vs. `6.93` steps ($p = 9.70 \times 10^{-4}$) and `105.4` vs. `118.8` hrs (`-13.4` hrs, $p = 3.32 \times 10^{-13}$). |
| **5. Bandit Exploration Bonus Scale Mismatch & SVD Sign Instability** | Reward $R(a) = \Delta\text{Readiness}/\text{Hours}$ has magnitude $\sim 0.003$, so unscaled UCB bonuses ($\alpha \sqrt{\mathbf{x}^\top \mathbf{A}^{-1}\mathbf{x}} \approx 0.05$) swamped exploitation; meanwhile `np.linalg.svd` singular vectors can flip signs across platforms. | Added online empirical residual std tracking ($\hat{\sigma}_R = \sqrt{\text{RSS}/\text{dof}}$) to auto-scale LinUCB and Thompson Sampling uncertainty (`contextual_bandit.py`), and enforced positive max-magnitude column canonicalization on SVD embeddings (`knowledge_graph.py`). | `test_knowledge_graph_spectral_embeddings` verified bit-identical rebuilds (`< 1e-9`), and both LinUCB (`6.62` steps, `0.46 ms`) and Thompson Sampling (`6.68` steps, `0.62 ms`) converged cleanly. |
| **6. Existing SQLite Databases Breaking on New Telemetry Columns** | SQLAlchemy's `Base.metadata.create_all()` does not add new columns (`policy_version`, `latency_ms`, `reward`, `delta_readiness`, `learning_hours`, `context_json`) to an already-existing `data/asgp.db` `recommendation_logs` table. | Implemented idempotent `_ensure_recommendation_log_columns()` in `backend/app/database/init_db.py` inspecting `PRAGMA table_info(recommendation_logs)` and executing `ALTER TABLE ... ADD COLUMN` on startup. | Verified in `test_api_integration.py` (`test_contextual_bandit_api_diagnostics_logging_and_simulator`) against persistent SQLite DB with 4 passed API tests. |
| **7. Binary Skill Gaps ($G_e = S_r \setminus P_e$) Ignored Latent Skill Transferability** | Binary set difference treated all unmastered skills as isolated nodes without structural similarity; furthermore, `gensim` and `torch_geometric` were unavailable in the environment. | Built dependency-light pure PyTorch/NumPy **Node2Vec**, **TransE**, and **GraphSAGE** in `graph_embeddings.py` + versioned `EmbeddingStore` with 4-tier unseen-skill fallback, and fused $\mathbf{E}_{\text{employee}}$, $\mathbf{E}_{\text{target}}$, $\mathbf{E}_{\text{gap}}$ with transferability features in `embedding_features.py`. | Held-out link prediction (`GraphSAGE` AUC `0.8210`), `test_graph_embeddings.py` (7 tests passing), and `GroupKFold` benchmark lifting LightGBM F1 from `0.6866` (`base4`) to `0.8662` (`fused`) and XGBoost to `0.8675` on `transfer_difficulty`. |
| **8. Degenerate Skill-Graph Hop Distance (`1.0` Everywhere)** | During Issue #3 development, adding co-requirement edges between skills sharing an occupation connected every required skill of an occupation in 1 hop (`mean = 1.0, std = 0.0`), destroying structural distance variance. | Restricted `_build_hop_matrix()` in `embedding_features.py` (commit `16da79b`) exclusively to direct skill–skill relations (`prerequisite_of`, `related_to`, `cluster_affinity`). | Verified non-degenerate hop distribution (`mean = 3.58`, `std = 2.09`, range `[1.0, 6.0]`) and positive discrimination (+`0.4167` mean hop difference) in `identical_binary_gap_demo`. |
| **9. Neural MLP Overfitting Dense Embeddings on Unseen Occupation Domains** | On `LeaveOneGroupOut` across the 8 occupation clusters, `MLPClassifier` memorized training-cluster embedding coordinates and degraded sharply when tested on an entire held-out occupational domain. | Benchmarked regularized tree ensembles (**XGBoost**, **LightGBM**) alongside MLP under `LeaveOneGroupOut` (`embedding_classifier.py`) and documented the failure mode transparently in `embedding_pipeline.md`. | `embedding_experiment_results.json` showed `LeaveOneGroupOut` MLP F1 fell from `0.8828` (`base4`) to `0.6246` (`fused`) on Phase 7, whereas LightGBM (`0.8883`) and XGBoost (`0.8861`) improved over `base4` (`0.8691` / `0.8676`). |
