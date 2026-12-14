# ASGP Personal Study Guide & Technical Interview Preparation

This guide is designed to help you master every layer of the **Adaptive Skill Gap Predictor (ASGP)** and explain your engineering decisions clearly, honestly, and confidently in software engineering, machine learning, and data science interviews.

For exact database schemas and feature lists, cross-reference [data_dictionary.md](data_dictionary.md); for the chronological commit history and problem-solution table, see [project_journey.md](project_journey.md).

---

## Part 1: Ready-to-Speak Project Pitches

### 1.1 The 30-Second Pitch (Recruiter Screen / Quick Intro)
> "I built the **Adaptive Skill Gap Predictor (ASGP)**, a full-stack machine learning and knowledge-graph platform that accelerates post-recruitment employee onboarding. Instead of giving every new hire a static training checklist, ASGP models occupations and skills as a heterogeneous knowledge graph, uses **GraphSAGE embeddings and gradient-boosted trees** to capture skill transferability across adjacent domains, and uses **Contextual Bandits (LinUCB and Thompson Sampling)** to dynamically recommend the next best training module. On a 100-employee matched cohort benchmark, our contextual bandit reaches the 80% role-readiness target in **6.62 steps vs. 6.93 for static ranking** ($p = 9.7 \times 10^{-4}$) while **saving 13.4 training hours per employee** at sub-millisecond inference latency."

### 1.2 The 1-Minute Pitch (Hiring Manager / Technical Intro)
> "When new engineers join a company, static onboarding catalogs waste training hours because they treat skills as isolated checkboxes and ignore individual learning behavior. I built **ASGP**—a Python, FastAPI, PyTorch, scikit-learn/LightGBM, and React/TypeScript decision-support system—to solve both competency modeling and adaptive training sequencing.
>
> First, we reproduced a published occupation–skill knowledge-graph paper (40 occupations, 220 skills across 8 clusters, 600 employees) and ran a strict methodological audit. That audit uncovered two hidden flaws: the baseline criticality label was 100% circular with an input feature, and heuristic graph recommendations actually tied static relevance at **6.83 steps** once random seeds were properly matched per employee.
>
> That drove two major upgrades. First, we replaced static rules with an online **Contextual Bandit (Policy D)** using **LinUCB and Linear Thompson Sampling** with Sherman-Morrison $O(d^2)$ updates to optimize readiness gain per learning hour—cutting training time by **13.4 hours per employee** ($p = 3.3 \times 10^{-13}$) and lifting module completion from **88.0% to 94.4%**. Second, we built a pure PyTorch **Node2Vec, TransE, and GraphSAGE** embedding pipeline (`0.821` link-prediction AUC) with feature fusion so gradient-boosted models (`LightGBM` / `XGBoost`) distinguish employees who have the exact same binary skill gap but different transferable backgrounds."

### 1.3 The 3-Minute Deep-Dive Walkthrough ("Tell Me About Your Most Complex Project")
> "**1. Problem & Baseline Architecture (45s):**
> Post-recruitment onboarding is an optimization problem: an occupation requires weighted skills $S_r$, a new hire already masters $P_e$, and we want them to reach 80% weighted role readiness in minimal steps and hours. I architected ASGP as a modular full-stack platform: an ESCO taxonomy importer and deterministic synthetic generator (`seed=42`), a 260-node heterogeneous `NetworkX` knowledge graph, a `FastAPI` + `SQLAlchemy`/`SQLite` backend with human-in-the-loop managerial overrides, and a 7-page `React + TypeScript` web interface.
>
> **2. The Scientific Audit — Finding What Was Broken (45s):**
> Rather than taking high metrics at face value, I wrote an audit suite (`scripts/audit_analysis.py`). In the reference paper's critical-gap classifier, Random Forest got `0.880` F1, which looked great—until I noticed the target label was defined as the top-third quantile of `relevance_weight`, which was also Feature #1 (87% feature importance). A zero-parameter threshold rule actually beat the ML model (`0.898` F1), so we switched to employee-grouped `GroupKFold` cross-validation to eliminate cross-employee leakage. Even more importantly, in the policy simulator, fixing a seed-assignment bug (`seeds 43, 44, 45` → matched per-employee Common Random Numbers) revealed that our heuristic graph recommender (Policy C) achieved **6.83 steps**—identical to greedy static ranking (Policy B). Heuristic rules couldn't justify their complexity.
>
> **3. Upgrade 1 — Contextual Bandits for Sequential Personalization (45s):**
> To genuinely beat the static baseline, I formulated module recommendation as a **Contextual Bandit (Policy D)** in `contextual_bandit.py`. Each candidate action is represented by a 16-dimensional context vector combining sign-canonicalized SVD graph embeddings, cluster coverage, `in_progress` partial scores, dynamically tracked employee learning speed, and module duration/complexity. Both **LinUCB** and **Linear Thompson Sampling** optimize efficiency reward $R(a) = \Delta\text{Readiness}(a) / (\text{LearningHours}(a) + \epsilon)$. Using online residual-variance scaling and rank-1 Sherman-Morrison matrix inverse updates, Policy D runs in **0.46 ms**, beats static ranking at **6.62 vs. 6.93 steps** ($p = 9.7 \times 10^{-4}$), saves **13.4 learning hours per employee**, and updates live via `/complete-module` with SHA-256 weight-fingerprinted policy versions.
>
> **4. Upgrade 2 — Graph Embeddings & Feature Fusion for Transferability (45s):**
> Finally, binary set difference ($G_e = S_r \setminus P_e$) couldn't tell the difference between a React engineer and a Python backend engineer both missing Next.js. I built a pure PyTorch unsupervised embedding pipeline (`graph_embeddings.py`) comparing **Node2Vec**, **TransE**, and **GraphSAGE** (where GraphSAGE led held-out link prediction at **0.821 AUC** and supports inductive unseen-skill inference plus a 4-tier fallback store). Fusing employee, target-role, and gap vectors ($\mathbf{E}_{\text{gap}} = \mathbf{E}_{\text{target}} - \mathbf{E}_{\text{employee}}$) with direct skill-graph hop and cosine transfer features lifted **XGBoost/LightGBM F1 from ~0.69 to ~0.87** on transfer-sensitive prediction and generalized across held-out occupation clusters where an MLP overfit (`0.846` XGBoost vs. `0.753` MLP). Everything is verified by 25 automated Pytest tests."

---

## Part 2: Core Concept Study Guide (Simple English First → Technical Deep Dive)

### 2.1 End-to-End Live Execution Flow
- **Simple English:** When a manager or employee opens the web app, the backend loads the occupation–skill graph into memory once, reads the employee's current skill states from SQLite, calculates how ready they are for their role, asks the chosen policy (e.g., LinUCB Contextual Bandit) to score every missing skill module, logs the recommendation with its version and latency, and updates the bandit's brain online as soon as the employee completes an assessment.
- **Technical Request Lifecycle:**

```mermaid
sequenceDiagram
    participant UI as React SPA (Recommendations.tsx)
    participant API as FastAPI (routers/recommendations.py)
    participant KG as Shared KG (knowledge_graph.py)
    participant GA as SkillGapAnalyzer (gap_analyzer.py)
    participant CB as ContextualBanditPolicy (contextual_bandit.py)
    participant DB as SQLite (models.py / asgp.db)

    UI->>API: GET /api/recommendations/EMP-0001?policy=contextual_bandit
    API->>DB: Query DBEmployee, DBEmployeeSkill, DBTrainingModule
    API->>KG: get_shared_kg() (260 nodes + 8-D SVD embeddings)
    API->>GA: compute_readiness() & compute_employee_gaps()
    API->>CB: select_action() -> 16-D context x_{e,a} for each gap
    CB-->>API: Best module + UCB breakdown + top 3 linear drivers + latency_ms
    API->>DB: INSERT DBRecommendationLog (policy_version, latency_ms, context_json)
    API-->>UI: RecommendationResponse JSON

    UI->>API: POST /api/recommendations/EMP-0001/complete-module (score=0.88)
    API->>DB: Update DBEmployeeSkill -> state='mastered'
    API->>GA: Recompute new_readiness -> delta_readiness
    API->>CB: record_feedback() -> R(a) = delta / (hours + eps), Sherman-Morrison update
    API->>DB: INSERT completion DBRecommendationLog (reward, new policy_version)
    API-->>UI: Updated readiness, bandit_reward, new policy_version
```

---

### 2.2 Machine Learning & Validation Strategy (`ml_classifier.py`, `embedding_classifier.py`)
- **Simple English:** We want a classifier to predict whether a specific missing skill for a specific employee is a high-priority bottleneck (or high-friction to learn). Because each employee has ~10 missing skills, randomly splitting rows 70/30 leaks that employee's profile into both train and test sets. Grouping by `employee_id` (`GroupKFold`) forces the model to generalize to brand-new employees, and holding out an entire occupation cluster (`LeaveOneGroupOut`) tests whether the model works on a brand-new job family.
- **Technical Deep Dive:**
  - **GroupKFold (`n_splits=5`):** Partitions the 600 employees into 5 disjoint employee sets across multiple seeds (`[42, 101, 202, 303, 404]` in Phase 7; `[42, 101, 202]` in Issue #3), computing 95% confidence intervals ($\bar{x} \pm 1.96 \cdot \text{SEM}$).
  - **LeaveOneGroupOut (`LeaveOneGroupOut` on `occupation_cluster`):** Trains on 7 occupational clusters and tests on the 8th completely unseen cluster, repeating for all 8 clusters.
  - **Why Tree Ensembles Beat MLP on Tabular + Embedding Fusion:** In `embedding_experiment_results.json`, `LightGBM` (`0.8883` F1) and `XGBoost` (`0.8861` F1) generalized cleanly across unseen occupation clusters on `phase7_outcome`, whereas `MLPClassifier` (`64 -> 32` ReLU) collapsed from `0.8865` (`GroupKFold`) to **`0.6246`** (`LeaveOneGroupOut`). Why? An unconstrained dense neural layer assigns heavy weights to cluster-specific embedding coordinates seen during training; when tested on a held-out cluster living in a different subspace, its linear combinations extrapolate poorly, whereas axis-aligned gradient-boosted decision trees partition structured + similarity scalars robustly and regularize irrelevant embedding dimensions via column subsampling (`colsample_bytree=0.8`).

---

### 2.3 Contextual Bandits (`backend/app/services/contextual_bandit.py`)
- **Simple English:** A regular recommender uses a frozen formula forever. A full Reinforcement Learning agent (like PPO) plans 10 steps ahead but needs tens of thousands of episodes to converge. A **Contextual Bandit** is the sweet spot for HR training: at each step, it looks at the employee's current context and each candidate course, balances **exploitation** (picking the course with the highest predicted readiness gain per hour) with **exploration** (trying courses it is still uncertain about), observes the real outcome after the assessment, and immediately updates its weights.
- **Technical Deep Dive:**
  - **Linear Reward Model:** Assumes $\mathbb{E}[R(a) \mid \mathbf{x}_{e,a}] = \boldsymbol{\theta}^{*\top} \mathbf{x}_{e,a}$ with $\mathbf{x}_{e,a} \in \mathbb{R}^{16}$. Ridge regression maintains precision matrix $\mathbf{A}_t = \lambda \mathbf{I} + \sum_{\tau=1}^t \mathbf{x}_\tau \mathbf{x}_\tau^\top$ and reward vector $\mathbf{b}_t = \sum_{\tau=1}^t r_\tau \mathbf{x}_\tau$, giving posterior mean $\hat{\boldsymbol{\theta}}_t = \mathbf{A}_t^{-1} \mathbf{b}_t$.
  - **LinUCB Selection:** Deterministic upper confidence bound:
    $$a_t = \arg\max_{a \in G_e} \left( \hat{\boldsymbol{\theta}}_t^\top \mathbf{x}_{e,a} + \alpha_{\text{ucb}} \hat{\sigma}_R \sqrt{\mathbf{x}_{e,a}^\top \mathbf{A}_t^{-1} \mathbf{x}_{e,a}} \right)$$
  - **Linear Thompson Sampling Selection:** Probabilistic posterior sampling once per decision step:
    $$\tilde{\boldsymbol{\theta}}_t \sim \mathcal{N}\!\left(\hat{\boldsymbol{\theta}}_t,\; (v \hat{\sigma}_R)^2 \mathbf{A}_t^{-1}\right), \qquad a_t = \arg\max_{a \in G_e} \tilde{\boldsymbol{\theta}}_t^\top \mathbf{x}_{e,a}$$
  - **Sherman-Morrison $O(d^2)$ Inverse Update:** Instead of inverting a $16 \times 16$ matrix from scratch on every API call ($O(d^3)$), `ContextualBanditPolicy.update` applies the exact rank-1 identity:
    $$(\mathbf{A} + \mathbf{x}\mathbf{x}^\top)^{-1} = \mathbf{A}^{-1} - \frac{(\mathbf{A}^{-1}\mathbf{x})(\mathbf{A}^{-1}\mathbf{x})^\top}{1 + \mathbf{x}^\top \mathbf{A}^{-1} \mathbf{x}}$$
    with an exact `np.linalg.inv(self.A)` recalibration every 250 updates to prevent floating-point drift.
  - **Scale-Calibrated Exploration ($\hat{\sigma}_R$):** Because $R(a) = \Delta\text{Readiness} / (\text{Hours} + \epsilon)$ lies around `0.003`–`0.006`, multiplying uncertainty by the online residual standard deviation $\hat{\sigma}_R = \sqrt{\text{RSS} / (n - d)}$ makes `alpha_ucb=0.35` dimensionless and invariant to reward units.

---

### 2.4 Knowledge Graph Embeddings & Feature Fusion (`graph_embeddings.py`, `embedding_features.py`)
- **Simple English:** On a flat spreadsheet, "React", "Next.js", and "Penetration Testing" are just three unrelated strings (`SKL-101`, `SKL-109`, `SKL-130`). Graph embeddings turn every skill and occupation into a 16-number coordinate vector so that skills sharing similar roles, prerequisites, and neighborhoods land close together in vector space. Then, averaging an employee's mastered skill vectors gives an "employee knowledge coordinate" $\mathbf{E}_{\text{employee}}$, and subtracting it from the target job's vector gives a directional "gap vector" $\mathbf{E}_{\text{gap}} = \mathbf{E}_{\text{target}} - \mathbf{E}_{\text{employee}}$.
- **Technical Comparison of the 4 Embedding Approaches in ASGP:**

| Method | Where Implemented | Core Mechanism | Inductive on Unseen Nodes? | Held-Out Link AUC |
|---|---|---|---|---|
| **Sign-Canonicalized SVD** | `knowledge_graph.py` (`compute_embeddings`) | Truncated SVD ($\mathbf{U}_k \sqrt{\boldsymbol{\Sigma}_k}$) of weighted adjacency matrix; fast (<2 ms), deterministic. Used inside Policy D's 16-D bandit context. | No (requires matrix rebuild) | N/A (fast online context) |
| **Node2Vec** | `graph_embeddings.py` (`train_node2vec`) | Biased 2nd-order random walks ($p=1.0$ return, $q=0.5$ outward DFS bias) + skip-gram negative sampling. | No (transductive lookup table; uses store fallback) | `0.7805` (purity `0.9955`) |
| **TransE** | `graph_embeddings.py` (`train_transe`) | Models typed triples $(h, r, t)$ via $\mathbf{e}_h + \mathbf{r} \approx \mathbf{e}_t$ with margin ranking loss $\max(0, \gamma + d_+ - d_-)$. | No (transductive; uses store fallback) | `0.7848` (purity `0.9773`) |
| **GraphSAGE** | `graph_embeddings.py` (`train_graphsage`) | 2-layer neural mean aggregator over node attributes $[\mathbf{x}_v \,\|\, \text{MEAN}_{u \in \mathcal{N}(v)} \mathbf{x}_u]$ trained via unsupervised link-prediction loss. | **Yes** (`graphsage_embed_unseen` + 4-tier store fallback) | **`0.8210`** (Selected Primary) |

---

## Part 3: Technical Interview Questions & Code-Grounded Answers

### Q1: Why didn't you just sort missing skills by job relevance weight ($w_{r,s}$) and call it a day?
**Answer:** We actually tested that exact baseline—it's **Policy B (Static Relevance)**! Under pure greedy step counting where every course has the same pass rate and duration, sorting by $w_{r,s}$ descending is hard to beat because $w_{r,s}$ is the exact numerator of role readiness. However, in our dataset (and real corporate training), primary-domain course durations vary from **12 to 24 hours** with virtually zero correlation to relevance weight ($r = 0.025$), employees already have `in_progress` partial mastery (`0.50–0.74`) on ~30% of gaps, and jumping cold into a `0.92`-complexity module without cluster foundation triggers high failure risk (`in_progress` retry penalty). Policy B blindly picks a 24-hour high-failure course with $w=0.92$ over a 12-hour `in_progress` course with $w=0.89$. Our Contextual Bandit (**Policy D**) learns this trade-off from feedback, cutting mean steps from **6.93 to 6.62** ($p = 9.7 \times 10^{-4}$) and saving **13.4 training hours per employee** ($p = 3.3 \times 10^{-13}$).

### Q2: Tell me about a bug or flaw you discovered in your own evaluation and how you fixed it.
**Answer:** Two great examples from `scripts/audit_analysis.py` ([audit_report.md](audit_report.md)):
1. **The Simulation Seed Bug:** Early on, `PolicyEvaluator.evaluate_cohort` passed constant seeds `43`, `44`, and `45` to `simulate_episode` for Policies A, B, and C across every employee. Because seed `44` happened to generate unluckier assessment rolls than seed `45`, Policy C appeared to beat Policy B (`6.19` vs. `7.67` steps, $p = 5 \times 10^{-17}$). When I fixed it to assign matched per-employee seeds (`42000 + idx`) and split `env_rng` from `policy_rng` (Common Random Numbers), Policy B and heuristic Policy C were actually tied at **6.83 steps** ($p = 1.000$). Finding that honest null result is what motivated replacing heuristic Policy C with Contextual Bandits.
2. **The `1.0`-Hop Collapse Bug:** In `EmbeddingFeatureBuilder._build_hop_matrix`, I initially added co-requirement links between skills required by the same occupation. When I checked feature summary stats, `transfer_hops_to_mastered` had `mean = 1.0, std = 0.0`—every required skill for an employee's target role was trivially 1 hop from their mastered required skills! Restricting the hop graph strictly to direct skill–skill edges (`prerequisite_of`, `related_to`, `cluster_affinity`) restored real structural variance (`mean = 3.58, std = 2.09`).

### Q3: How did you prevent data leakage when adding graph embeddings to cross-validation?
**Answer:** Three safeguards:
1. **Unsupervised Graph-Only Training:** Node2Vec, TransE, and GraphSAGE in `graph_embeddings.py` train *strictly* on occupation–skill and skill–skill taxonomy edges (`GraphData.from_kg(kg)`). They never see `employees.csv`, `employee_skills.csv`, or any target label $y$.
2. **Employee-Grouped Splits:** All classifier benchmarks use `GroupKFold(n_splits=5)` grouped by `employee_id`, and Contextual Bandit warm-starting trains strictly on `employees_df.drop(sample_emps.index)` so zero test employees leak into training.
3. **Transparent Transductive Caveat:** We explicitly disclose in `docs/embedding_pipeline.md` that while no labels leak, `LeaveOneGroupOut` across occupation clusters is *transductive* with respect to graph topology because the held-out cluster's taxonomy nodes exist in the unlabelled ESCO/KG graph during unsupervised embedding pre-training.

### Q4: Compare LinUCB and Thompson Sampling in your implementation. Which performed better and why?
**Answer:** Both share the exact same 16-D ridge-regression sufficient statistics ($\mathbf{A}, \mathbf{A}^{-1}, \mathbf{b}, \hat{\boldsymbol{\theta}}$) in `ContextualBanditPolicy`, differing only in exploration:
- **LinUCB** adds a deterministic confidence ellipsoid $\alpha_{\text{ucb}} \hat{\sigma}_R \sqrt{\mathbf{x}^\top \mathbf{A}^{-1} \mathbf{x}}$ (`0.46 ms` mean latency, **6.62 mean steps**, **105.4 hours**, **94.4% completion**).
- **Linear Thompson Sampling** draws $\tilde{\boldsymbol{\theta}} \sim \mathcal{N}(\hat{\boldsymbol{\theta}}, (v \hat{\sigma}_R)^2 \mathbf{A}^{-1})$ (`0.62 ms` mean latency due to `multivariate_normal` sampling, **6.68 mean steps**, **106.1 hours**, and slightly higher cumulative reward **0.02264 vs. 0.02249**).
LinUCB is our default production policy (`contextual_bandit`) because it is ~26% faster per call, deterministic given the current state (easier to audit in HR decision support), and achieved slightly fewer steps (`6.62` vs. `6.68`).

### Q5: Why did you choose Contextual Bandits instead of full Reinforcement Learning (like DQN or PPO)?
**Answer:** Three practical reasons:
1. **Short Episode Horizon:** Reaching 80% readiness takes ~6–7 module completions per employee. Full sequential RL (MDP value bootstrapping) has high variance on short horizons and typically needs $10^4\text{–}10^5$ episodes, whereas our ridge-regularized 16-D Contextual Bandit outperforms Static Policy B even from cold start within a 100-employee cohort and converges tightly after 250 warm-start episodes (~2,200 step updates).
2. **Explicit Myopic-Plus-Scaffolding Context:** Including `cognitive_overload_gap`, `cluster_coverage`, and `threshold_completion_indicator` directly in $\mathbf{x}_{e,a}$ captures most of the sequential prerequisite structure inside a bandit formulation.
3. **Interpretability & Sub-Millisecond Latency:** Linear parameters $\hat{\boldsymbol{\theta}} \odot \mathbf{x}_{e,a}$ let `_explain_top_drivers()` decompose every recommendation into human-readable attributions (e.g., `potential_efficiency_rate(+0.0041)`) in `0.46 ms`, which black-box policy networks cannot natively provide. `ContextualBanditPolicy` is still structured cleanly so PPO can be added later for long-horizon career pathing.

### Q6: How does your system handle cold-start employees or a brand-new skill added to the catalog?
**Answer:**
- **Cold-Start Employee (Zero Training History):**
  1. In `ContextualBanditPolicy.get_employee_learning_speed`, if `employee_id` has zero logged completions, it falls back to `estimate_baseline_learning_speed(skill_records)` (derived from onboarding diagnostic scores, or neutral `0.55 -> 0.98x` if completely unassessed) and blends toward observed EMA speed via $\frac{\text{attempts}}{\text{attempts} + 2}$.
  2. In `EmbeddingFeatureBuilder.employee_embedding`, if an employee has zero mastered/in-progress skills, $\mathbf{E}_{\text{employee}} = \mathbf{0}$, $\mathbf{E}_{\text{gap}} = \mathbf{E}_{\text{target}}$, and `transfer_hops_to_mastered` defaults cleanly to `max_hops = 6.0` with finite outputs (verified by `test_missing_skill_records_and_unknown_skill_handled`).
  3. Under `UnassessedPolicy.PESSIMISTIC`, unassessed skills default safely to missing gaps.
- **Unseen / New Competency Node:**
  1. **Inductive GraphSAGE:** `graphsage_embed_unseen(state, features, neighbor_ids)` computes a normalized embedding on the fly from the new skill's attributes (cluster, generic flag, complexity) and mean-pooled neighbor activations without retraining.
  2. **4-Tier `EmbeddingStore.get` Fallback:** Resolves missing IDs via `exact` → `neighbor_mean` → `cluster_centroid` → `global_mean` → `zeros` and surfaces `unseen_skill_fraction` as a diagnostic feature so downstream classifiers know how much of the profile relied on fallback vectors (verified by `test_store_roundtrip_and_unseen_fallback`).

### Q7: Why did GraphSAGE outperform Node2Vec and TransE on held-out link prediction (`0.821` vs. `0.781` / `0.785`), while Node2Vec had higher skill cluster purity (`0.996` vs. `0.909`)?
**Answer:** That trade-off comes directly from their objective functions!
- **Node2Vec** runs biased walks ($p=1, q=0.5$) mostly *within* dense intra-cluster co-occurrence neighborhoods, so skills in the same cluster get nearly identical vectors (`99.55%` nearest-neighbor cluster purity). However, when we hold out 15% of `occupation -> skill` edges, pure walk co-occurrence loses cross-type signal for low-degree or cross-cluster secondary skills (`0.7805` AUC).
- **GraphSAGE** aggregates 2-hop neighborhood features *and* explicit node attribute vectors (`node_type`, primary/secondary cluster one-hots, `is_generic`, `complexity`). That attribute + neighborhood combination predicts cross-cluster and secondary `occupation -> skill` requirement links much better (**`0.8210` AUC**), even though mixing secondary-cluster occupation neighbors slightly blurs pure single-cluster nearest-neighbor boundaries (`90.91%` purity).

### Q8: Do dense embeddings always add huge value over engineered graph-transfer features? Be honest about what your ablations showed.
**Answer:** Being honest here is one of the strongest findings of Issue #3! On our `transfer_difficulty` benchmark (`embedding_experiment_results.json`), moving LightGBM from the original 4 binary-gap features (`base4`: **`0.6866` F1**) to `structured_ext` (+complexity, prerequisites, required coverage: **`0.8353` F1**) and `+transfer` (+cosine/hop similarities computed *from* the embeddings: **`0.8633` F1**) delivered almost the entire gain, while appending the raw 48 dense coordinates (`fused`: **`0.8662` F1**, XGBoost **`0.8675` F1**) added only ~`+0.003` F1. Meanwhile, on `phase7_outcome`, appending the dense vectors jumped LightGBM from `0.9388` to `0.9802` in `GroupKFold`, *but* `LeaveOneGroupOut` only moved from `0.8839` to `0.8883`—showing that part of the `0.9802` jump was trees using dense occupation vectors as an occupation-identity lookup for total role weight! That taught a huge practical ML lesson: **low-dimensional, domain- meaningful similarity scalars derived from embeddings (`cos(E_skill, E_mastered)`, `cos(E_emp, E_req)`) generalize much more reliably for tree models than dumping raw dense coordinates into tabular datasets.**

### Q9: How do you ensure reproducibility and model versioning across experiments and production API restarts?
**Answer:**
1. **Explicit Local RNGs:** All generators use `np.random.default_rng(seed)` and `torch.Generator().manual_seed(seed)` rather than mutating global random state.
2. **Content-Addressable Embedding Versions:** `EmbeddingStore.version` hashes the sorted graph edge list (`graph_hash`) and sorted JSON hyperparameters (`emb-graphsage-d16-s42-ge44eb81f47-p6ea2b3-v1.0.0`), saving `embeddings.npz` + `manifest.json`.
3. **Bandit Weight Fingerprinting:** `ContextualBanditPolicy.policy_version` hashes `self.theta.tobytes()` with SHA-256 alongside the online revision count (`cb-linucb-v1.0.0+rev2269.3d641800`), saving `joblib` + `.manifest.json` artifacts and logging `policy_version` on every `DBRecommendationLog` row in SQLite.

### Q10: What are the current limitations of ASGP, and what would you build next if deploying this in a real enterprise?
**Answer:** Four transparent limitations up to the current commit:
1. **Synthetic Evaluation Data:** Although `ESCOImporter` parses real European Commission ESCO CSVs, raw ESCO files aren't bundled in the repo, and both learner assessment trajectories (`PolicyEvaluator._simulate_learning_outcome`) and `transfer_difficulty` labels are synthetic parametric models—not real human LMS logs. Next step: ingest official ESCO v1.2 CSVs and fit/evaluate off-policy (IPS / Doubly Robust OPE) on real historical corporate LMS completion logs.
2. **Live `/api/gaps` vs. Offline Fused Classifier Boundary:** Live `GET /api/gaps/{employee_id}` (`gaps.py`) still scores criticality with the fast 4-feature `random_forest_improved.joblib`, while the 64-feature GraphSAGE + LightGBM model lives in the offline `embedding_classifier.py` benchmark. Wiring `EmbeddingFeatureBuilder` + `LightGBM` into `/api/gaps` is a natural next integration step.
3. **Process-Local Bandit Singleton:** `_SHARED_BANDIT` in `recommendations.py` updates in memory on `/complete-module` (while audit rows persist to SQLite). In a multi-worker Gunicorn/Kubernetes deployment, concurrent workers would diverge unless parameter updates are persisted atomically to PostgreSQL/Redis or periodically aggregated.
4. **Statistical Fold Correlation:** Multi-seed `GroupKFold` Wilcoxon p-values across 15 folds share underlying data across seeds, so they are treated as indicative alongside `LeaveOneGroupOut` results.
