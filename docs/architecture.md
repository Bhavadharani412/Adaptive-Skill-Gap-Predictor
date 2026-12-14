# ASGP System Architecture & Technical Component Specification

## 1. System Overview

The **Adaptive Skill Gap Predictor (ASGP)** is an end-to-end machine learning, graph-representation, and contextual-bandit decision-support platform designed to optimize post-recruitment employee onboarding and training pathways.

**In Simple English:** ASGP connects an organization's job-and-skill map (Knowledge Graph) to individual employee assessment records (SQLite), turns skills and employees into mathematical vectors (Embeddings & Feature Fusion), predicts which missing skills are critical or hard to transfer (Random Forest / LightGBM / XGBoost), and recommends the single most time-efficient next course using an online-learning **Contextual Bandit** exposed through a **FastAPI** backend and **React + TypeScript** web interface.

```mermaid
graph TD
    subgraph Data & Storage Layer
        ESCO["ESCO Taxonomy CSVs / Synthetic Fallback<br/>(data_importer.py)"]
        Synthetic["Baseline Cohort Generator (seed=42)<br/>40 Occs, 220 Skills, 600 Emps<br/>(synthetic_generator.py)"]
        SQLite[("SQLite Database (data/asgp.db)<br/>7 ORM Tables + Auto-Migration<br/>(models.py, init_db.py)")]
    end

    subgraph Knowledge Graph & Embedding Layer
        KG["Heterogeneous NetworkX DiGraph<br/>260 Nodes, 1,942 Directed Edges<br/>+ 8-D SVD Spectral Vectors<br/>(knowledge_graph.py)"]
        PyTorchEmb["Unsupervised Graph Embeddings (16-D)<br/>Node2Vec | TransE | GraphSAGE<br/>+ Versioned EmbeddingStore<br/>(graph_embeddings.py)"]
    end

    subgraph Feature Engineering & Predictive ML Layer
        GapAnalyzer["Skill Gap Analyzer (G_e = S_r \ P_e)<br/>4 Structured Features + Readiness<br/>(gap_analyzer.py)"]
        BaselineML["Baseline Criticality Classifiers<br/>Det. Rule | Logistic Reg | Random Forest<br/>(ml_classifier.py)"]
        FusionBuilder["Feature Fusion Builder (64 Features)<br/>E_employee, E_target, E_gap + Transferability<br/>(embedding_features.py)"]
        DenseML["Upgraded Dense Classifiers<br/>XGBoost | LightGBM | MLP<br/>GroupKFold & LeaveOneClusterOut<br/>(embedding_classifier.py)"]
    end

    subgraph Recommendation, Bandit & Simulation Layer
        RecEngine["Recommendation Engine<br/>Policies A (Random), B (Static), C (Heuristic)<br/>(recommendation_engine.py)"]
        PolicyD["Policy D: Contextual Bandit (16-D Context)<br/>LinUCB & Linear Thompson Sampling<br/>Sherman-Morrison Online Updates<br/>(contextual_bandit.py)"]
        Evaluator["Matched Cohort Simulator & Ablations<br/>Common Random Numbers + Wilcoxon Tests<br/>(policy_evaluator.py, ablation_study.py)"]
    end

    subgraph API & Presentation Layer
        FastAPI["FastAPI REST Backend (8 Routers)<br/>/occupations /employees /gaps /recommendations<br/>/simulator /experiments /admin /health"]
        Frontend["React 18 + Vite + TypeScript SPA<br/>7 Interactive Pages"]
    end

    ESCO --> KG
    Synthetic --> KG
    Synthetic --> SQLite
    KG --> PyTorchEmb
    KG --> GapAnalyzer
    SQLite --> GapAnalyzer
    GapAnalyzer --> BaselineML
    PyTorchEmb --> FusionBuilder
    GapAnalyzer --> FusionBuilder
    FusionBuilder --> DenseML
    KG --> RecEngine & PolicyD
    GapAnalyzer --> RecEngine & PolicyD
    PolicyD --> RecEngine
    RecEngine --> Evaluator
    SQLite --> FastAPI
    BaselineML --> FastAPI
    RecEngine --> FastAPI
    Evaluator --> FastAPI
    FastAPI --> Frontend
```

---

## 2. Knowledge Graph Schema & Spectral Embeddings

The core domain model is a heterogeneous attributed directed graph $\mathcal{G} = (\mathcal{V}, \mathcal{E}, \mathcal{W})$:

1. **Vertex Sets $\mathcal{V} = \mathcal{V}_{occ} \cup \mathcal{V}_{skl}$:**
   - $\mathcal{V}_{occ}$: 40 occupation nodes (`primary_cluster_id`, `secondary_cluster_id`, `title`, `source`).
   - $\mathcal{V}_{skl}$: 220 skill nodes partitioned across 8 latent functional clusters, including 26 (~12%) cross-cutting generic skills (`cluster_id`, `is_generic`, `complexity` $\in [0.30, 0.95]$).
2. **Edge Sets $\mathcal{E}$ (1,942 directed edges across 971 undirected pairs):**
   - **Bipartite Requirement Edges $(o, s) \in \mathcal{E}_{req}$ (`requires`):** Occupation $o$ requires skill $s$ with weight $w_{o,s} \in [0.40, 0.98]$ and tier (`primary_domain`, `secondary_domain`, `cross_cutting`).
   - **Reciprocal Support Edges $(s, o) \in \mathcal{E}_{sup}$ (`supports`):** Enables inverse lookup of occupation demand from skill nodes.
   - **Intra-cluster Affinity Edges $(s_i, s_j) \in \mathcal{E}_{rel}$ (`cluster_affinity`):** Connects adjacent skills within each cluster ($w=0.65$) when explicit skill–skill CSV links are absent.
   - **Prerequisite Edges $(s_p, s_t) \in \mathcal{E}_{pre}$ (`prerequisite_of` / `has_prerequisite`):** Directed pedagogical dependencies.
3. **Sign-Canonicalized SVD Embeddings (`compute_embeddings`):**
   Truncated SVD on the weighted adjacency matrix $\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ extracts $k=8$-dimensional L2-normalized vectors $\mathbf{z}_v$ (flipping each column of $\mathbf{U}_k$ so its maximum-magnitude entry is positive for cross-platform determinism), used for sub-millisecond online bandit context extraction.

---

## 3. Skill-Gap, Graph-Embedding & Feature Fusion Formulations

### 3.1 Baseline Binary Gap & 4-Feature Vector (`gap_analyzer.py`)
For employee $e$ assigned to occupation $r$, let $S_r = \{s \in \mathcal{V}_{skl} \mid (r, s) \in \mathcal{E}_{req}\}$ and $P_e = \{s \in \mathcal{V}_{skl} \mid \text{state}(e, s) = \text{mastered}\}$:

$$G_e = S_r \setminus P_e$$

Baseline structured feature vector $\mathbf{x}_{e,s}^{(4)} = [w_{r,s},\; g_s,\; |P_e|,\; \text{ClusterCoverage}(e, c_s)]^\top$.

### 3.2 Unsupervised Dense Graph Embeddings & Feature Fusion (`graph_embeddings.py`, `embedding_features.py`)
To capture non-linear transferability across skills (e.g., React proficiency accelerating Next.js mastery compared to a Python-only background), 16-dimensional node representations $\mathbf{E}_v \in \mathbb{R}^{16}$ are learned unsupervised via **Node2Vec**, **TransE**, or **GraphSAGE** (primary; `0.821` held-out link AUC):

$$\mathbf{E}_{\text{employee}} = \text{Normalize}\!\left(\sum_{s \in M_e \cup I_e} \alpha_s \cdot \text{score}(e, s) \cdot w_{r,s} \cdot \mathbf{E}_s\right), \quad \alpha_s = \begin{cases} 1.0 & \text{if mastered} \\ 0.4 & \text{if in\_progress} \end{cases}$$

$$\mathbf{E}_{\text{gap}} = \mathbf{E}_{\text{target}} - \mathbf{E}_{\text{employee}}$$

These dense vectors are fused with extended structured attributes (`skill_complexity`, `prerequisite_fulfilment`, `required_coverage_ratio`), 6 explicit transferability metrics (`transfer_max_sim`, `transfer_top3_sim`, `transfer_weighted_sim`, `transfer_hops_to_mastered`, `mastered_neighbor_count`, `skill_gap_alignment`), and 3 portfolio diagnostics into a **64-feature `fused` representation** (see [data_dictionary.md](data_dictionary.md)).

---

## 4. Recommendation Policies & Role-Readiness Optimization

Role readiness is tracked after every module completion:

$$\text{Readiness}(e) = \frac{\sum_{s \in P_e \cap S_r} w_{r,s}}{\sum_{s \in S_r} w_{r,s}}, \qquad \text{Target: } \text{Readiness}(e) \ge 0.80 \text{ within } 50 \text{ steps}$$

- **Policy A (`random`):** $a^* \sim \text{Uniform}(G_e)$.
- **Policy B (`static`):** $a^* = \arg\max_{s \in G_e} w_{r,s}$ (preserved greedy numerator baseline).
- **Policy C (`adaptive`):** $a^* = \arg\max_{s \in G_e} \left[ 1.0 \cdot w_{r,s} + 0.35 \cdot \text{ClusterCoverage}(e, c_s) + 0.25 \cdot \text{PrereqScore}(e, s) \right]$.
- **Policy D (`contextual_bandit` — `linucb` & `thompson_sampling`):**
  Constructs a 16-dimensional joint employee-occupation-action context $\mathbf{x}_{e,a} \in \mathbb{R}^{16}$ and learns online to maximize readiness gain per learning hour:
  $$R(a) = \frac{\Delta \text{Readiness}(a)}{\text{LearningHours}(a) + \epsilon}, \quad \epsilon = 10^{-5}$$
  - **LinUCB:** $a^* = \arg\max_{a \in G_e} \left[ \hat{\boldsymbol{\theta}}^\top \mathbf{x}_{e,a} + \alpha_{\text{ucb}} \hat{\sigma}_R \sqrt{\mathbf{x}_{e,a}^\top \mathbf{A}^{-1} \mathbf{x}_{e,a}} \right]$
  - **Thompson Sampling:** $\tilde{\boldsymbol{\theta}} \sim \mathcal{N}(\hat{\boldsymbol{\theta}}, (v \hat{\sigma}_R)^2 \mathbf{A}^{-1}), \quad a^* = \arg\max_{a \in G_e} \tilde{\boldsymbol{\theta}}^\top \mathbf{x}_{e,a}$
  Updated online via $O(d^2)$ Sherman-Morrison rank-1 inverse updates with SHA-256 weight-fingerprinted versioning.

---

## 5. Component-by-Component Technical Reference

Each subsystem below is explained in simple English first, followed by exact code locations, classes/functions, integration wiring, test coverage, and remaining limitations.

### 5.1 Taxonomy Importer (`ESCOImporter`)
- **Simple English:** Reads raw European Commission ESCO CSV files, cleans up duplicates or broken links, and converts them into clean CSV tables—or generates a safe small demo dataset if no ESCO files are on disk.
- **Technical Details & File:** `backend/app/services/data_importer.py` (CLI: `scripts/import_data.py`).
  - **Key Classes/Functions:** `ESCOImporter.find_esco_files()`, `run_import()`, `_resolve_column()` (case-insensitive header matching for `conceptUri`, `preferredLabel`, `relationType`), `_process_esco()`, `_generate_synthetic_fallback()`.
  - **Connections:** Reads `data/raw/esco/*.csv` → writes `data/processed/{occupations,skills,occupation_skill_edges,skill_relationships}.csv` and `data_quality_report.json` → consumed by `admin.py` (`/api/admin/quality-report`, `/api/admin/import-dataset`) and `init_db.py`.
  - **How Tested:** `backend/tests/test_data_importer.py` (`test_synthetic_fallback_generation`, `test_esco_importer_column_resolution`).
  - **Limitations:** Real ESCO CSVs are not bundled in Git; when importing raw ESCO without pre-existing cluster labels, `cluster_id` defaults to `0` unless post-clustered.

### 5.2 Deterministic Synthetic Cohort Generator (`SyntheticBaselineGenerator`)
- **Simple English:** Creates a reproducible virtual company of 40 tech jobs, 220 skills across 8 specialties, 220 courses, and 600 newly hired employees with realistic partial knowledge and 10% unassessed gaps.
- **Technical Details & File:** `backend/app/services/synthetic_generator.py` (CLI: `scripts/generate_synthetic_data.py`).
  - **Key Classes/Functions:** `SyntheticBaselineGenerator.generate()`, `_generate_skills()`, `_generate_occupations()`, `_generate_occupation_skill_edges()` (Beta-distributed weights by tier), `_generate_training_modules()`, `_generate_employees()`.
  - **Practical Example:** For `OCC-016` (Frontend Engineer, primary Cluster 3 Web/Mobile), primary skills get weights in $[0.65, 0.98]$, secondary cluster skills $[0.50, 0.85]$, and generic skills (e.g., `SKL-001` Git) $[0.40, 0.75]$.
  - **Connections:** Writes `data/synthetic/*.csv` + `metadata.json` → primary input to `OccupationSkillKnowledgeGraph`, `init_db.py`, and all experiment scripts.
  - **How Tested:** Implicitly verified across all fixture-backed tests (`40` occs, `220` skills, `26` generic skills asserted in `test_knowledge_graph_construction`).
  - **Limitations:** Initial possession probabilities and module durations follow parametric distributions rather than empirical enterprise HR logs.

### 5.3 Heterogeneous Knowledge Graph (`OccupationSkillKnowledgeGraph`)
- **Simple English:** Stores jobs and skills as a connected network in memory so the system can instantly look up what a job requires, which skills belong to the same domain, what prerequisites a skill has, and what each node's 8-number spectral coordinate is.
- **Technical Details & File:** `backend/app/services/knowledge_graph.py` (CLI: `scripts/build_knowledge_graph.py`).
  - **Key Classes/Functions:** `OccupationSkillKnowledgeGraph.build_from_directory()`, `build()`, `get_required_skills()`, `get_prerequisites()`, `get_skill_complexity()`, `compute_embeddings()` (sign-canonicalized SVD), `get_node_embedding()`, `get_employee_embedding()`, `compute_metrics()`, `to_cytoscape_elements()`.
  - **Connections:** Cached as a singleton via `get_shared_kg()` in `backend/app/api/routers/occupations.py` and injected into `SkillGapAnalyzer`, `RecommendationEngine`, `ContextualBanditPolicy`, `PolicyEvaluator`, `GraphData`, and `EmbeddingFeatureBuilder`.
  - **How Tested:** `backend/tests/test_knowledge_graph.py` (`test_knowledge_graph_construction`, `test_knowledge_graph_queries`, `test_knowledge_graph_spectral_embeddings`).
  - **Limitations:** Held in process memory (`networkx.DiGraph`); suitable up to tens of thousands of ESCO nodes, after which a dedicated graph store or sparse CSR adjacency backend would be preferable.

### 5.4 Skill-Gap & Readiness Analyzer (`SkillGapAnalyzer`)
- **Simple English:** Compares an employee's current skill record against their target job's required skills, handles untested skills safely, calculates their current percentage readiness, and extracts the 4 baseline gap features.
- **Technical Details & File:** `backend/app/services/gap_analyzer.py`.
  - **Key Classes/Functions:** `UnassessedPolicy` (`PESSIMISTIC`, `OPTIMISTIC`, `IN_PROGRESS_ONLY`), `SkillGapAnalyzer.compute_employee_gaps()`, `compute_readiness()`, `generate_dataset_gap_features()`.
  - **Practical Example:** If an employee has mastered skills totaling weight `7.2` out of `14.4` required for `OCC-001`, `compute_readiness` returns `0.5000` (50.0%). Any `not_assessed` skill is included in `gaps` under `PESSIMISTIC` but skipped under `OPTIMISTIC`.
  - **Connections:** Called by `employees.py`, `gaps.py`, `recommendations.py`, `RecommendationEngine`, `ContextualBanditPolicy`, `PolicyEvaluator`, and `EmbeddingFeatureBuilder`.
  - **How Tested:** `backend/tests/test_gap_analyzer.py` (`test_gap_computation_and_features`, `test_readiness_calculation`).
  - **Limitations:** Readiness treats `in_progress` skills as `0` contribution until fully `mastered` (`state == "mastered"`), creating a step-function jump upon passing an assessment.

### 5.5 Baseline Critical-Gap Classifier & Circularity Auditor (`CriticalGapClassifierService`)
- **Simple English:** Trains Logistic Regression and Random Forest models on the 4 baseline features to predict whether a missing skill is a critical vulnerability, while proving why the reference paper's original target label was circular.
- **Technical Details & File:** `backend/app/services/ml_classifier.py` (CLI: `scripts/train_classifier.py`, audited by `scripts/audit_analysis.py`).
  - **Key Classes/Functions:** `DeterministicThresholdClassifier`, `CriticalGapClassifierService.assign_paper_baseline_labels()`, `assign_simulated_outcome_labels()`, `run_paper_reproduction()`, `run_improved_evaluation()` (5-fold `GroupKFold` $\times$ 5 seeds).
  - **Connections:** Saves `models/random_forest_improved.joblib` (loaded live by `backend/app/api/routers/gaps.py`) and `experiments/results/classifier_results.json` (served by `/api/experiments/classifier`).
  - **How Tested:** Exercised end-to-end via `test_end_to_end_employee_workflow` (`/api/gaps/{emp_id}`) and verified by `scripts/audit_analysis.py`.
  - **Limitations:** As documented in [audit_report.md](audit_report.md), Phase 7's label (`rel_impact >= 0.055 and cluster_coverage < 0.50`) is a two-feature vulnerability rubric rather than an empirical post-training failure log.

### 5.6 Unsupervised Graph Embedding Pipeline (`GraphData`, `EmbeddingStore`)
- **Simple English:** Learns 16-number dense coordinate vectors for every job and skill from graph connections alone using three neural/walk algorithms (Node2Vec, TransE, GraphSAGE), versions them on disk, and provides sensible fallback vectors if a brand-new skill appears.
- **Technical Details & File:** `backend/app/services/graph_embeddings.py`.
  - **Key Classes/Functions:** `GraphData.from_kg()`, `EmbeddingStore` (`version`, `get()`, `save()`, `load()`), `train_node2vec()`, `train_transe()`, `transe_score()`, `train_graphsage()`, `graphsage_embed_unseen()`, `evaluate_link_prediction()`.
  - **Connections:** Consumes `OccupationSkillKnowledgeGraph` → saves versioned bundles under `models/embeddings/<version>/` → feeds `EmbeddingFeatureBuilder`.
  - **How Tested:** `backend/tests/test_graph_embeddings.py` (`test_embeddings_shape_norm_and_determinism[node2vec|transe|graphsage]`, `test_store_roundtrip_and_unseen_fallback`, `test_graphsage_inductive_unseen_node`).
  - **Limitations:** Pure-Python random-walk generation in `train_node2vec` takes ~25–39s on 260 nodes (vs. ~1–2s for vectorized PyTorch `train_transe` and `train_graphsage`), so massive ESCO graphs should prefer `GraphSAGE` or Cython/C++ walk samplers.

### 5.7 Feature Fusion & Dense Classifier Benchmark (`EmbeddingFeatureBuilder`, `embedding_classifier.py`)
- **Simple English:** Combines an employee's mastered skill vectors into a single personal knowledge vector, measures how close each missing skill is to what the employee already knows (both by vector cosine and graph hops), and benchmarks XGBoost, LightGBM, and MLP against Random Forest and Logistic Regression.
- **Technical Details & Files:** `backend/app/services/embedding_features.py` and `backend/app/services/embedding_classifier.py` (CLI: `scripts/run_embedding_experiments.py`).
  - **Key Classes/Functions:** `EmbeddingFeatureBuilder.employee_embedding()`, `target_embedding()`, `required_embedding()`, `hops()`, `build_employee_features()`, `build_dataset()`, `column_groups()`; `TransferProximityOracle`, `label_transfer_difficulty()`, `make_model()`, `groupkfold_benchmark()`, `leave_cluster_out_benchmark()`, `paired_fold_test()`.
  - **Practical Example:** Two Frontend Engineer candidates (`OCC-016`) missing the exact same 12 skills have identical `relevance_weight` and `cluster_coverage`, but Candidate A (who knows extra Web/Mobile skills) gets `transfer_weighted_sim = 0.6349` and `emp_required_cosine = 0.8942`, while Candidate B (who knows distant Cybersecurity/Systems skills) gets `0.4993` and `0.8658`.
  - **Connections:** Outputs `experiments/results/embedding_experiment_results.json`.
  - **How Tested:** `backend/tests/test_graph_embeddings.py` (`test_fusion_features_and_identical_binary_gap`, `test_missing_skill_records_and_unknown_skill_handled`).
  - **Limitations:** Currently operates as an offline benchmark pipeline; live `/api/gaps/{employee_id}` still uses the 4-feature Random Forest artifact for low-latency REST scoring.

### 5.8 Contextual Bandit Module (`ContextualBanditPolicy`, `BanditContextExtractor`)
- **Simple English:** An online-learning recommendation brain (Policy D) that looks at 16 signals about the employee and each candidate course, picks the course expected to deliver the most readiness per hour of study (balancing safe picks with smart exploration), and updates itself immediately whenever an employee finishes a module.
- **Technical Details & File:** `backend/app/services/contextual_bandit.py`.
  - **Key Classes/Functions:** `BanditAlgorithm` (`LINUCB`, `THOMPSON_SAMPLING`), `compute_bandit_reward()`, `BanditContextExtractor.extract_action_context()`, `estimate_baseline_learning_speed()`, `ContextualBanditPolicy.select_action()`, `update()` (Sherman-Morrison rank-1 update), `_explain_top_drivers()`, `get_diagnostics()`, `save()`, `load()`, `clone()`.
  - **Connections:** Embedded inside `RecommendationEngine`, persisted to `models/contextual_bandit_{policy,linucb,thompson_sampling}.joblib` + `.manifest.json`, and exposed live via `/api/recommendations/bandit/diagnostics`.
  - **How Tested:** `backend/tests/test_contextual_bandit.py` (4 unit tests covering reward properties, 16-D extraction, LinUCB/Thompson online updates, version hash mutation, and disk round-trip).
  - **Limitations:** Linear reward assumption ($\boldsymbol{\theta}^\top \mathbf{x}_{e,a}$) relies on explicit interaction features in `BanditContextExtractor` rather than deep non-linear representations; live singleton state is process-local unless flushed to disk.

### 5.9 Multi-Policy Recommendation Engine (`RecommendationEngine`)
- **Simple English:** The unified dispatcher that runs Policy A (Random), Policy B (Static), Policy C (Heuristic Graph), or Policy D (Contextual Bandit), formats human-readable explanations, tracks millisecond latency, and routes assessment outcomes back to the bandit.
- **Technical Details & File:** `backend/app/services/recommendation_engine.py`.
  - **Key Classes/Functions:** `RecommendationPolicy`, `RecommendationExplanation`, `RecommendationEngine.recommend_next()`, `record_feedback()`, `_is_critical_gap()`.
  - **Connections:** Used by `routers/recommendations.py`, `routers/simulator.py`, `PolicyEvaluator`, and `AblationStudyService`.
  - **How Tested:** `backend/tests/test_recommendations_and_simulator.py` (`test_policies_recommend_modules`).
  - **Limitations:** Recommends one next module per step (`top-1` sequential policy) rather than multi-course parallel bundles.

### 5.10 Policy Evaluator & Ablation Service (`PolicyEvaluator`, `AblationStudyService`)
- **Simple English:** A virtual training ground that clones the exact same 100 employees across all 4 policies with matched random number streams so we can prove statistically (using paired Wilcoxon tests) whether one policy reaches 80% readiness faster and in fewer hours than another.
- **Technical Details & Files:** `backend/app/services/policy_evaluator.py` and `backend/app/services/ablation_study.py` (CLIs: `scripts/evaluate_policies.py`, `scripts/run_ablations.py`).
  - **Key Classes/Functions:** `PolicyEvaluator._simulate_learning_outcome()`, `simulate_episode()` (separated `env_rng` and `policy_rng`), `warm_start_bandit()` (disjoint employees), `evaluate_cohort()`, `_paired_wilcoxon()`; `AblationStudyService.run_policy_ablations()` (7 variants), `run_sensitivity_cluster_strength()`, `run_sensitivity_readiness_target()`, `generate_all_plots()`.
  - **Connections:** Writes `experiments/results/policy_evaluation_results.json`, `ablation_results.json`, `ablation_summary.csv`, `models/contextual_bandit_*.joblib`, and PNG figures; exposed via `/api/simulator/*` and `/api/experiments/*`.
  - **How Tested:** `backend/tests/test_recommendations_and_simulator.py` (`test_simulation_episode`, `test_matched_cohort_bandit_outperforms_static_baseline`).
  - **Limitations:** Cognitive overload and effective-hour curves in `_simulate_learning_outcome` are calibrated domain simulations rather than live randomized controlled human trials.

### 5.11 Persistence & Modular FastAPI Routers (`models.py`, `init_db.py`, `routers/*`)
- **Simple English:** Stores employees, skills, modules, and audit logs in SQLite (automatically adding new tracking columns without breaking older database files) and exposes clean REST endpoints validated by Pydantic V2 schemas.
- **Technical Details & Files:** `backend/app/main.py`, `backend/app/database/{models,session,init_db}.py`, `backend/app/schemas/schemas.py`, `backend/app/api/routers/{health,occupations,employees,gaps,recommendations,simulator,experiments,admin}.py`.
  - **Key Functions:** `init_and_seed_database()`, `_ensure_recommendation_log_columns()` (`PRAGMA table_info` live migration), `get_recommendations()`, `complete_module_and_assess()`, `override_recommendation()`, `get_bandit_diagnostics()`.
  - **How Tested:** `backend/tests/test_api_integration.py` (4 end-to-end HTTP `TestClient` tests covering health, catalog queries, employee creation → gap analysis → recommendation → module completion, bandit diagnostics, audit logs, and episode simulation).
  - **Limitations:** No authentication/RBAC layer (designed for local research and single-tenant decision-support demos).

### 5.12 React + TypeScript Frontend SPA (`frontend/src/*`)
- **Simple English:** A 7-tab interactive web dashboard where HR managers and engineers can inspect employee readiness, explore skill gaps, switch between Policies A–D, simulate assessments or enter managerial overrides, and view statistical experiment tables.
- **Technical Details & Files:** `frontend/src/App.tsx`, `services/api.ts`, `types/index.ts`, `pages/{Dashboard,Employees,GapAnalysis,Recommendations,Simulator,Experiments,Admin}.tsx`.
  - **Connections:** Communicates with FastAPI `/api/*` via typed `fetch` wrappers in `services/api.ts`.
  - **How Tested:** Verified via TypeScript compiler + Vite production build (`npm run build`).
  - **Limitations:** `Experiments.tsx` currently renders Tabs 1–3 (`classifier_results.json`, `policy_evaluation_results.json`, `ablation_results.json`); `embedding_experiment_results.json` is currently an offline CLI/JSON research artifact.
