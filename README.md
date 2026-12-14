# Adaptive Skill Gap Predictor (ASGP) for Post-Recruitment Employee Training

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com)
[![React 18](https://img.shields.io/badge/React-18.3-61dafb.svg)](https://react.dev/)
[![Vite](https://img.shields.io/badge/Vite-5.4-646cff.svg)](https://vitejs.dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **Research Final-Year Engineering Project:**  
> *"Adaptive Skill Gap Predictor for Post-Recruitment Employee Training Using Occupation–Skill Knowledge Graphs and Adaptive Recommendation"*

---

## 1. Project Overview

The **Adaptive Skill Gap Predictor (ASGP)** is an end-to-end machine learning system and decision-support web platform designed to streamline and accelerate post-recruitment employee onboarding. 

By modeling occupational domains as heterogeneous knowledge graphs, extracting multi-dimensional competency features ($G_e = S_r \setminus P_e$), and executing graph-informed adaptive recommendations, ASGP guides employees to role readiness significantly faster than conventional static catalogs.

### Key Capabilities:
- **Taxonomy Ingestion:** Ingests official ESCO (European Skills, Competences, Qualifications and Occupations) datasets with automatic validation and fallback.
- **Paper Baseline Reproduction:** Exact reproduction of the reference paper (40 occupations, 220 skills across 8 latent clusters, 12% generic competencies, 600 simulated employees).
- **Circularity Discovery & Disclosure:** Experimental analysis showing that baseline critical-gap models achieve high metrics primarily by approximating an arbitrary relevance-weight threshold rule.
- **Scientifically Defensible Evaluation:** Employee-grouped cross-validation (`GroupKFold`), cross-domain `LeaveOneGroupOut` evaluation, and transparent methodological auditing.
- **Graph Embeddings & Feature Fusion:** Unsupervised PyTorch **Node2Vec, TransE, and GraphSAGE** encoders (`0.821` held-out link AUC) with versioned storage, 4-tier unseen-skill fallbacks, competency-gap vectors ($E_{\text{gap}} = E_{\text{target}} - E_{\text{employee}}$), and **XGBoost / LightGBM / MLP** benchmarks.
- **Adaptive & Contextual Bandit Recommendation Engine:** Implements Policies A (Random), B (Static Relevance), C (Heuristic Adaptive Graph), and **Policy D (Contextual Bandit via LinUCB & Linear Thompson Sampling)** optimizing readiness efficiency per learning hour with Sherman-Morrison online feedback updates and SHA-256 policy versioning.
- **Interactive Full-Stack Web App:** Modern, responsive 7-page React + TypeScript interface backed by FastAPI and SQLite with human-in-the-loop managerial overrides.

---

## 2. Technology Stack

- **Backend:** Python 3.12, FastAPI, Uvicorn, SQLAlchemy 2.0, Pydantic V2
- **Machine Learning, Bandits & Graph Representation:** PyTorch (Node2Vec, TransE, GraphSAGE), LightGBM, XGBoost, scikit-learn (Random Forest, Logistic Regression, MLP), NetworkX, SciPy, pandas, NumPy
- **Frontend:** React 18, Vite 5, TypeScript, Custom Vanilla CSS Design System
- **Database:** SQLite (`data/asgp.db` with automatic column migration) and documented PostgreSQL migration path
- **Testing & Artifacts:** Pytest (25 automated tests), Joblib, NPZ + JSON Versioned Manifests, Matplotlib / Seaborn

---

## 3. Quickstart & Installation

### 3.1 Prerequisites
- Python 3.11 or 3.12
- Node.js v18+ and npm

### 3.2 Environment Setup
Clone the repository and install backend dependencies:
```bash
# Install Python dependencies
pip install -r requirements.txt

# Configure environment variables
cp .env.example .env
```

Install frontend dependencies:
```bash
cd frontend
npm install
cd ..
```

---

## 4. Running the System

### 4.1 Launch the FastAPI Backend Server
```bash
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```
API Documentation will be available at:
- Swagger UI: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- ReDoc: [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)

### 4.2 Launch the React + Vite Frontend
In a separate terminal:
```bash
cd frontend
npm run dev
```
Open [http://localhost:5173](http://localhost:5173) in your browser.

---

## 5. Reproducing Research Experiments

All experimental phases can be executed deterministically via CLI scripts:

```bash
# 1. Ingest ESCO taxonomy or generate synthetic fallback
python scripts/import_data.py

# 2. Generate baseline synthetic data (40 occs, 220 skills, 600 emps, seed=42)
python scripts/generate_synthetic_data.py

# 3. Construct knowledge graph & export topological metrics
python scripts/build_knowledge_graph.py

# 4. Train classifiers (Phase 6 paper reproduction & Phase 7 defensible GroupKFold)
python scripts/train_classifier.py

# 5. Evaluate training policies on matched cohort (Wilcoxon signed-rank tests)
python scripts/evaluate_policies.py --cohort-size 100

# 6. Run 7 policy ablations and render publication figures
python scripts/run_ablations.py --sample-size 60

# 6b. Graph embeddings (Node2Vec/TransE/GraphSAGE) + XGBoost/LightGBM/MLP benchmark
python scripts/run_embedding_experiments.py   # see docs/embedding_pipeline.md

# 7. Run full automated test suite (25 tests across 7 modules)
pytest backend/tests/ -v
```

---

## 6. Key Empirical Results

### Critical-Gap Classification (Phase 6 vs Phase 7)
| Experiment Phase | Target Formulation | Random Forest $F_1$ | ROC-AUC | Deterministic Baseline $F_1$ |
|---|---|---|---|---|
| **Phase 6: Paper Reproduction** | Top-1/3 Relevance (Circular) | 0.8800 | 0.9854 | 0.8980 |
| **Phase 7: Defensible Evaluation** | Downstream Readiness Impact | **0.8941** (95% CI: [0.890, 0.898]) | **0.9893** | 0.6118 |

### Policy Performance to 80% Readiness Target (Matched-Seed Protocol, $n = 100$)
| Policy | Mean Steps | Std Dev | Completion Rate | Mean Learning Hours | Cumulative Reward | Mean Latency | Statistical Significance vs Static (Policy B) |
|---|---|---|---|---|---|---|---|
| **Policy A (Random)** | 8.29 | 3.02 | 84.2% | 136.9 hrs | 0.02233 | 0.09 ms | Baseline |
| **Policy B (Static Relevance)** | 6.93 | 2.64 | 88.0% | 118.8 hrs | 0.02145 | 0.06 ms | Reference Static Baseline ($p = 3.68 \times 10^{-13}$ vs Random) |
| **Policy C (Adaptive Graph)** | 6.87 | 2.54 | 88.6% | 117.6 hrs | 0.02147 | 0.09 ms | $p = 0.0956$ (Not Significant vs Static) |
| **Policy D (Contextual Bandit - LinUCB)** | **6.62** | **2.38** | **94.4%** | **105.4 hrs** | **0.02249** | **0.46 ms** | **$p = 9.70 \times 10^{-4}$ steps ($d = 0.34$); $p = 3.32 \times 10^{-13}$ hours (-13.4 hrs, $d = 0.78$)** |
| **Policy D (Contextual Bandit - Thompson Sampling)** | **6.68** | **2.38** | **94.2%** | **106.1 hrs** | **0.02264** | **0.62 ms** | **$p = 6.69 \times 10^{-3}$ steps ($d = 0.26$); $p = 1.08 \times 10^{-11}$ hours (-12.6 hrs, $d = 0.71$)** |

### Graph Embedding & Feature Fusion Benchmark (GraphSAGE `d=16`, Employee `GroupKFold`, $F_1$ / ROC-AUC)
| Target Formulation | Feature Set | Logistic Reg | Random Forest | XGBoost | LightGBM | MLP |
|---|---|---|---|---|---|---|
| **Phase 7 Role Vulnerability** | `base4` (4 cols) | 0.7836 / 0.9532 | 0.8969 / 0.9903 | 0.9147 / 0.9938 | 0.9235 / 0.9949 | 0.8769 / 0.9809 |
| | `fused` (64 cols) | 0.8277 / 0.9691 | 0.9149 / 0.9897 | 0.9751 / 0.9989 | **0.9802 / 0.9993** | 0.8865 / 0.9848 |
| **Skill Transfer Difficulty** | `base4` (4 cols) | 0.6404 / 0.8022 | 0.6752 / 0.8401 | 0.6889 / 0.8553 | 0.6866 / 0.8544 | 0.6103 / 0.8100 |
| | `fused` (64 cols) | 0.8327 / 0.9626 | 0.8496 / 0.9614 | **0.8675 / 0.9710** | 0.8662 / 0.9708 | 0.8430 / 0.9636 |
*(See [`docs/embedding_pipeline.md`](docs/embedding_pipeline.md) for `LeaveOneGroupOut` cross-cluster generalization results and methodological caveats.)*

---

## 7. Project Documentation

Comprehensive study, interview, architectural, and research guides are located in `docs/`:
- [`docs/project_journey.md`](docs/project_journey.md): Complete chronological development story (Baseline → Audit → Issue #2 Contextual Bandits → Issue #3 Graph Embeddings) and engineering problem-solution ledger.
- [`docs/interview_guide.md`](docs/interview_guide.md): Personal study guide with 30s / 1m / 3m pitches, execution sequence diagrams, concept walk-throughs, and code-grounded technical interview Q&A.
- [`docs/architecture.md`](docs/architecture.md): Layered system architecture, Mermaid pipeline diagrams, mathematical formulations, and component-by-component technical reference cards.
- [`docs/embedding_pipeline.md`](docs/embedding_pipeline.md): Unsupervised Node2Vec, TransE, and GraphSAGE pipeline, versioned `EmbeddingStore`, 4-tier unseen-skill fallbacks, feature fusion, and benchmark caveats.
- [`docs/data_dictionary.md`](docs/data_dictionary.md): Schema documentation for all 8 relational/CSV tables, 4-D baseline features, 16-D bandit context, 64-D fused embedding features, and model manifests.
- [`docs/audit_report.md`](docs/audit_report.md): Historical R&R methodological audit uncovering Phase 6 circularity and the fixed-seed simulation artifact.
- [`docs/responsible_use_policy.md`](docs/responsible_use_policy.md): Ethical governance, Policy C & D explainability decomposition, demographic neutrality, and human managerial override guidelines.
- [`docs/reproducibility_checklist.md`](docs/reproducibility_checklist.md): Deterministic seed specifications and CLI verification checklist across all 8 scripts and 25 automated tests.
- [`docs/implementation_status.md`](docs/implementation_status.md): Phase-by-phase (Phases 1–17) implementation progress and artifact verification matrix.
- [`docs/research_paper.md`](docs/research_paper.md): Original baseline draft academic paper artifact.
