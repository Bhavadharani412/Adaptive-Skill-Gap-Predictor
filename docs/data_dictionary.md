# ASGP Data Dictionary, Feature Matrices & Artifact Schemas

This document defines all relational database tables, CSV schemas, machine learning feature matrices (4-feature baseline, 16-feature Contextual Bandit context, and 64-feature Graph-Embedding fusion representation), and serialized model manifests used across ASGP.

---

## 1. Entities, Relational Tables & CSV Schemas

Implemented in `backend/app/database/models.py` (SQLite `data/asgp.db`) and `data/synthetic/*.csv` / `data/processed/*.csv`.

### 1.1 `occupations` (`DBOccupation` & `occupations.csv`)
| Column Name | Data Type | Nullable | Description | Example / Range |
|---|---|---|---|---|
| `occupation_id` | String(50) | NO (PK) | Unique canonical identifier for occupation | `OCC-001` .. `OCC-040` |
| `title` | String(200) | NO | Standard occupational job title | `Data Scientist`, `Frontend Engineer` |
| `description` | Text | YES | Summary of role responsibilities | `Designs and trains predictive models...` |
| `primary_cluster_id` | Integer | NO | Index of primary functional skill cluster | `0` to `7` |
| `primary_cluster_name` | String(100) | YES | Human-readable title of primary cluster | `Machine Learning & AI` |
| `secondary_cluster_id` | Integer | NO | Index of secondary functional skill cluster | `0` to `7` |
| `secondary_cluster_name`| String(100) | YES | Title of secondary cluster | `Data Engineering & Databases` |
| `source` | String(50) | NO | Provenance marker | `synthetic_baseline`, `ESCO` |

---

### 1.2 `skills` (`DBSkill` & `skills.csv`)
| Column Name | Data Type | Nullable | Description | Example / Range |
|---|---|---|---|---|
| `skill_id` | String(50) | NO (PK) | Canonical skill identifier | `SKL-001` .. `SKL-220` |
| `name` | String(200) | NO | Preferred competency or skill name | `PyTorch Deep Learning` |
| `skill_type` | String(50) | NO | Taxonomy classification | `skill/competence`, `knowledge` |
| `cluster_id` | Integer | NO | Latent functional cluster index | `0` to `7` |
| `cluster_name` | String(100) | YES | Title of assigned functional cluster | `Machine Learning & AI` |
| `is_generic` | Boolean | NO | Indicator if skill is cross-occupational (~12%) | `True`, `False` |
| `complexity` | Float | NO | Conceptual complexity tier | `0.30` to `0.95` |
| `source` | String(50) | NO | Origin of skill entity | `synthetic_baseline`, `ESCO` |

---

### 1.3 `occupation_skill_edges` (`DBOccupationSkillEdge` & `occupation_skill_edges.csv`)
| Column Name | Data Type | Nullable | Description | Example / Range |
|---|---|---|---|---|
| `id` | Integer | NO (PK) | Auto-increment relational primary key (DB only) | `1` .. `759` |
| `occupation_id` | String(50) | NO (FK) | Identifier of parent occupation | `OCC-001` |
| `skill_id` | String(50) | NO (FK) | Identifier of required skill | `SKL-002` |
| `relation_type` | String(50) | NO | Importance category | `essential`, `optional` |
| `relevance_weight`| Float | NO | Quantitative importance weight $w_{r,s}$ | `0.40` to `0.98` |
| `tier` | String(50) | YES | Domain hierarchy level | `primary_domain`, `secondary_domain`, `cross_cutting` |
| `source` | String(50) | NO | Origin of edge | `synthetic_baseline`, `ESCO` |

---

### 1.4 `skill_relationships` (`data/processed/skill_relationships.csv`)
| Column Name | Data Type | Nullable | Description | Example / Range |
|---|---|---|---|---|
| `skill_id_1` | String(50) | NO | Source (or prerequisite) skill identifier | `SKL-003` |
| `skill_id_2` | String(50) | NO | Target (or dependent/related) skill identifier | `SKL-019` |
| `relation_type` | String(50) | NO | Directed prerequisite or symmetric relatedness | `prerequisite`, `related` |
| `weight` | Float | NO | Relationship affinity strength | `0.65` to `0.90` |

*(Note: When `skill_relationships.csv` is absent in `data/synthetic/`, `OccupationSkillKnowledgeGraph._add_cluster_cooccurrence_edges()` synthesizes bidirectional `cluster_affinity` edges with weight `0.65` between adjacent intra-cluster skills.)*

---

### 1.5 `employees` (`DBEmployee` & `employees.csv`)
| Column Name | Data Type | Nullable | Description | Example / Range |
|---|---|---|---|---|
| `employee_id` | String(50) | NO (PK) | Unique employee identifier | `EMP-0001` .. `EMP-0600` |
| `name` | String(150) | NO | Full name of employee | `Jordan Chen_12` |
| `email` | String(150) | NO (Unique)| Internal company email address | `emp-0012@corp.asgp.internal` |
| `occupation_id` | String(50) | NO (FK) | Assigned target occupational role | `OCC-002` |
| `department` | String(100) | NO | Organizational business unit | `Engineering & Technology` |
| `hired_date` | String(50) | NO | Date of recruitment onboarding | `2026-01-15` |
| `created_at` | DateTime | YES | Database row creation timestamp (DB only) | UTC datetime |

---

### 1.6 `employee_skills` (`DBEmployeeSkill` & `employee_skills.csv`)
| Column Name | Data Type | Nullable | Description | Example / Range |
|---|---|---|---|---|
| `id` | Integer | NO (PK) | Auto-increment primary key (DB only) | `1` .. `11385` |
| `employee_id` | String(50) | NO (FK) | Target employee | `EMP-0012` |
| `skill_id` | String(50) | NO (FK) | Evaluated skill entity | `SKL-011` |
| `state` | String(30) | NO | Current assessment mastery status | `not_assessed`, `not_mastered`, `in_progress`, `mastered` |
| `assessment_score`| Float | YES | Diagnostic or module exam score | `0.10` to `0.98` (or `None` if `not_assessed`) |
| `updated_at` | DateTime | NO | Timestamp of latest state change | ISO 8601 UTC timestamp |

---

### 1.7 `training_modules` (`DBTrainingModule` & `training_modules.csv`)
| Column Name | Data Type | Nullable | Description | Example / Range |
|---|---|---|---|---|
| `module_id` | String(50) | NO (PK) | Identifier of instructional unit | `MOD-001` .. `MOD-220` |
| `target_skill_id` | String(50) | NO (Unique FK) | Skill addressed by curriculum | `SKL-001` .. `SKL-220` |
| `title` | String(200) | NO | Course or curriculum title | `Applied Training: Feature Engineering` |
| `description` | Text | YES | Module syllabus summary | `Comprehensive hands-on training...` |
| `duration_hours`| Integer | NO | Nominal completion duration $\text{LearningHours}(a)$ | `8` to `24` hours |
| `difficulty_level`| String(30) | NO | Pedagogical complexity tier | `beginner`, `intermediate`, `advanced` |
| `learning_cost` | Float | NO | Composite cognitive/time cost unit | `15.0` to `45.5` |
| `assessment_pass_threshold` | Float | NO | Score required to transition to `mastered` | `0.75` |

---

### 1.8 `recommendation_logs` (`DBRecommendationLog` — Audit & Bandit Feedback Table)
Automatically migrated on existing SQLite databases via `_ensure_recommendation_log_columns()` in `backend/app/database/init_db.py`:

| Column Name | Data Type | Nullable | Description | Example / Range |
|---|---|---|---|---|
| `id` | Integer | NO (PK) | Auto-increment audit log primary key | `1`, `2`, ... |
| `employee_id` | String(50) | NO (FK) | Employee receiving recommendation or assessment | `EMP-0001` |
| `module_id` | String(50) | NO (FK) | Recommended, overridden, or completed module | `MOD-042` |
| `target_skill_id` | String(50) | NO | Target skill of `module_id` | `SKL-042` |
| `policy_used` | String(50) | NO | Policy or event identifier | `random`, `static`, `adaptive`, `contextual_bandit`, `thompson_sampling`, `human_override`, `completed_assessment` |
| `policy_version` | String(120) | YES | Deterministic semantic + weight-hash version | `cb-linucb-v1.0.0+rev2269.3d641800` |
| `composite_score` | Float | YES | Policy ranking score (or exam score on completion) | `0.0` to `100.0` |
| `latency_ms` | Float | YES | Wall-clock recommendation latency in milliseconds | `0.05` to `2.50` ms |
| `reward` | Float | YES | Observed bandit efficiency reward $R(a)$ on completion | `0.0000` to `0.0150` |
| `delta_readiness` | Float | YES | Observed role-readiness increase $\Delta \text{Readiness}$ | `0.0000` to `0.1000` |
| `learning_hours` | Float | YES | Learning hours consumed during module completion | `4.0` to `24.0` |
| `context_json` | Text | YES | JSON-serialized 16-element bandit context vector $\mathbf{x}_{e,a}$ | `[1.0, 0.612, 5.10, ...]` |
| `rationale` | Text | YES | Human-readable attribution or completion summary | `Selected via Policy D (Contextual Bandit...` |
| `is_overridden` | Boolean | NO | True if manager overrode algorithmic pick | `False`, `True` |
| `override_reason` | Text | YES | Mandatory human justification when `is_overridden=True` | `Upcoming sprint requires immediate SQL work` |
| `created_at` | DateTime | NO | UTC timestamp of impression, override, or completion | UTC datetime |

---

## 2. Machine Learning & Bandit Feature Schemas

### 2.1 Baseline 4-Feature Gap Matrix (`SkillGapAnalyzer`, `ml_classifier.py`)
Extracted for all `6,137` missing skill gaps across `600` employees:

| Index | Feature Name | Type | Range | Formula / Description |
|---|---|---|---|---|
| 1 | `relevance_weight` | Float | $[0.40, 0.98]$ | Direct occupation–skill edge weight $w_{r,s}$. |
| 2 | `is_generic` | Int | $\{0, 1\}$ | `1` if skill is cross-cutting generic, else `0`. |
| 3 | `possessed_skills_count` | Int | $[0, 22]$ | Count of `mastered` skills $|P_e|$ held by employee. |
| 4 | `cluster_coverage` | Float | $[0.00, 1.00]$ | $\frac{|P_e \cap S_r \cap \mathcal{C}(s)|}{|S_r \cap \mathcal{C}(s)|}$ within candidate skill's cluster. |
| Target | `is_critical` | Int | $\{0, 1\}$ | **Phase 6:** $w_{r,s} \ge Q_{0.667}(S_r)$ (circular). **Phase 7:** $\frac{w_{r,s}}{\sum_{k \in S_r} w_{r,k}} \ge 0.055 \land \text{cluster\_coverage} < 0.50$. |

---

### 2.2 Contextual Bandit 16-Feature Action-Context Vector (`BanditContextExtractor`, Issue #2)
Extracted per `(employee, occupation, candidate_gap_module)` in `backend/app/services/contextual_bandit.py` ($\mathbf{x}_{e,a} \in \mathbb{R}^{16}$, where $\tilde{w}_{r,a} = w_{r,a} / \sum_{s \in S_r} w_{r,s}$):

| Dim | Feature Name | Range / Scale | Description |
|---|---|---|---|
| `0` | `bias` | `1.0` | Intercept term. |
| `1` | `scaled_readiness_gain` | $\approx [0.2, 1.0]$ | $10 \cdot \tilde{w}_{r,a}$ (scaled readiness increase if mastered). |
| `2` | `potential_efficiency_rate` | $\approx [0.1, 1.2]$ | $100 \cdot \frac{\tilde{w}_{r,a}}{\text{duration\_hours}(a) + \epsilon}$ (theoretical max reward $\times 100$). |
| `3` | `cluster_coverage` | $[0.0, 1.0]$ | Employee mastery coverage in skill $a$'s cluster. |
| `4` | `skill_complexity` | $[0.30, 0.95]$ | Intrinsic conceptual complexity of skill $a$. |
| `5` | `is_in_progress` | $\{0.0, 1.0\}$ | `1.0` if employee already has partial `in_progress` state on skill $a$. |
| `6` | `prior_assessment_score` | $[0.10, 0.74]$ | Existing assessment score on skill $a$ (defaults to `0.30` if unassessed). |
| `7` | `historical_learning_speed` | $[0.75, 1.35]$ | Dynamically updated employee learning velocity $v_e$ (blending baseline & online EMA). |
| `8` | `prerequisite_fulfillment` | $[0.0, 1.0]$ | Fraction of knowledge-graph prerequisites of skill $a$ already mastered. |
| `9` | `graph_emp_skill_similarity` | $[-1.0, 1.0]$ | Spectral SVD cosine similarity $\cos(\mathbf{z}_e, \mathbf{z}_a)$. |
| `10` | `graph_occ_gap_alignment` | $[-1.0, 1.0]$ | Alignment with residual role vector $\cos\!\left(\frac{\mathbf{z}_r - \mathbf{z}_e}{\|\mathbf{z}_r - \mathbf{z}_e\|}, \mathbf{z}_a\right)$. |
| `11` | `gain_x_cluster_coverage` | $[0.0, 1.0]$ | Interaction $10 \cdot \tilde{w}_{r,a} \cdot \text{cluster\_coverage}$. |
| `12` | `gain_x_prior_score` | $[0.0, 0.8]$ | Interaction $10 \cdot \tilde{w}_{r,a} \cdot \text{prior\_assessment\_score}$. |
| `13` | `gain_x_simplicity` | $[0.0, 0.7]$ | Interaction $10 \cdot \tilde{w}_{r,a} \cdot (1 - \text{complexity}(a))$. |
| `14` | `cognitive_overload_gap` | $[0.0, 0.75]$ | $\max(0,\; \text{complexity}(a) - (0.20 + 0.45 \cdot \text{cov} + 0.40 \cdot \text{prior\_score}))$. |
| `15` | `threshold_completion_indicator` | $\{0.0, 1.0\}$ | `1.0` if mastering skill $a$ alone reaches `target_readiness` ($0.80$). |

---

### 2.3 Fused Graph-Embedding 64-Feature Matrix (`EmbeddingFeatureBuilder`, Issue #3)
Constructed in `backend/app/services/embedding_features.py` (`68` DataFrame columns = `4` identifier/group columns + `64` predictive features for $d = 16$). Progressive column groups returned by `EmbeddingFeatureBuilder.column_groups(dim=16)`:

| Feature Group | Cumulative Count | Columns Included | Description |
|---|---|---|---|
| **Identifiers / Meta** *(non-feature)* | (4 meta cols) | `employee_id`, `occupation_id`, `skill_id`, `occupation_cluster` | Grouping keys for `GroupKFold` (`employee_id`) and `LeaveOneGroupOut` (`occupation_cluster`). |
| **`base4`** | 4 | `relevance_weight`, `is_generic`, `possessed_skills_count`, `cluster_coverage` | Original structured baseline features (Section 2.1). |
| **`structured_ext`** | 7 | `base4` + `skill_complexity`, `prerequisite_fulfilment`, `required_coverage_ratio` | Adds skill complexity, KG prerequisite ratio, and current role readiness ratio. |
| **`structured_ext+transfer`** | 13 | `structured_ext` + `transfer_max_sim`, `transfer_top3_sim`, `transfer_weighted_sim`, `transfer_hops_to_mastered`, `mastered_neighbor_count`, `skill_gap_alignment` | Adds cosine similarities between $\mathbf{E}_{\text{skill}}$ and mastered skills (max, top-3 mean, score-weighted), unweighted direct skill-graph shortest-path hops (capped at `6.0`), 1-hop mastered neighbor count, and $\cos(\mathbf{E}_{\text{skill}}, \mathbf{E}_{\text{gap}})$. |
| **`fused`** | **64** | `structured_ext+transfer` + `emp_target_cosine`, `emp_required_cosine`, `unseen_skill_fraction` + `skill_emb_0..15` (16) + `gap_emb_0..15` (16) + `emp_emb_0..15` (16) | Appends portfolio alignment cosines ($\cos(\mathbf{E}_{\text{employee}}, \mathbf{E}_{\text{target}})$, $\cos(\mathbf{E}_{\text{employee}}, \mathbf{E}_{\text{required}})$), fallback provenance share, and dense 16-D vectors for candidate skill, gap ($\mathbf{E}_{\text{target}} - \mathbf{E}_{\text{employee}}$), and employee. |

**Benchmark Targets (`embedding_classifier.py`):**
- `phase7_outcome` (`25.27%` positive prevalence): Multi-attribute role-vulnerability label from Section 2.1.
- `transfer_difficulty` (`29.88%` positive prevalence): Non-embedding-derived oracle (`TransferProximityOracle`) labeling top 30% of $\text{complexity}(s) \cdot (1 - 0.85 \cdot \overline{\text{prox}}_{\text{top3}}(s, P_e)) + \mathcal{N}(0, 0.03^2)$, where skill proximity is $0.7 \cdot \text{Jaccard}(\text{Occ}(s), \text{Occ}(m)) + 0.3 \cdot \mathbb{I}[c_s = c_m]$.

---

## 3. Versioned Artifact Schemas (`models/`)

1. **Baseline Classifiers (`models/*.joblib`):**
   - `logistic_regression_paper.joblib`: `{"model": LogisticRegression, "scaler": StandardScaler}`
   - `random_forest_paper.joblib`: `{"model": RandomForestClassifier}`
   - `random_forest_improved.joblib`: `{"model": RandomForestClassifier, "features": FEATURE_COLS}`
2. **Contextual Bandit Policies (`models/contextual_bandit_{policy,linucb,thompson_sampling}.joblib` + `.manifest.json`):**
   - Binary `joblib` dict storing `A`, `A_inv`, `b`, `theta`, `rss`, `total_updates`, `cumulative_reward`, `employee_stats`, hyperparameters, and timestamps.
   - Human-readable `.manifest.json` storing `policy_version` (`cb-<algo>-v1.0.0+rev<N>.<sha256_8>`), `latency_ms` (`mean`, `p95`, `max`), and named `feature_weights`.
3. **Graph Embedding Stores (`models/embeddings/<version>/{embeddings.npz, manifest.json}`):**
   - `embeddings.npz`: Compressed NumPy arrays `ids` (`(260,)`) and L2-normalized `vectors` (`(260, 16)`).
   - `manifest.json`: Content-addressed `version` (`emb-<method>-d<dim>-s<seed>-g<graph_hash>-p<param_hash>-v1.0.0`), `params` (including `relation_vectors` for TransE), `node_cluster`, `node_types`, and `neighbors` map for unseen-node fallback.
