"""
Benchmark of dense-embedding-capable classifiers on fused graph-embedding features.

Models   : Logistic Regression, Random Forest (existing), XGBoost, LightGBM, MLP
Features : base4 (existing) | structured_ext | structured_ext+transfer | fused (+dense embeddings)
Targets  : (1) phase7_outcome   - existing role-readiness-impact label (non-circular Phase 7)
           (2) transfer_difficulty - synthetic transfer-sensitive 'slow to acquire' label; depends on
               latent skill proximity derived from occupation co-requirement overlap + cluster
               membership, i.e. NOT computed from the learned embeddings, and noise-perturbed.
CV       : GroupKFold by employee_id (multi-seed, shuffled groups) and leave-one-occupation-cluster-out.
"""
from __future__ import annotations

import logging
import warnings
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from backend.app.services.embedding_features import EmbeddingFeatureBuilder
from backend.app.services.knowledge_graph import OccupationSkillKnowledgeGraph
from backend.app.services.ml_classifier import CriticalGapClassifierService

logger = logging.getLogger(__name__)
MODEL_NAMES = ["logistic_regression", "random_forest", "xgboost", "lightgbm", "mlp"]


def make_model(name: str, seed: int, class_balance: float = 1.0):
    if name == "logistic_regression":
        return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed))
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=150, max_depth=8, class_weight="balanced", random_state=seed, n_jobs=-1)
    if name == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.08, subsample=0.9, colsample_bytree=0.8,
            scale_pos_weight=class_balance, eval_metric="logloss", random_state=seed, n_jobs=4, verbosity=0,
        )
    if name == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(
            n_estimators=200, max_depth=5, num_leaves=24, learning_rate=0.08, subsample=0.9, subsample_freq=1,
            colsample_bytree=0.8, class_weight="balanced", random_state=seed, n_jobs=4, verbose=-1,
        )
    if name == "mlp":
        return make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, early_stopping=True, max_iter=300, random_state=seed),
        )
    raise ValueError(name)


def label_phase7(kg: OccupationSkillKnowledgeGraph, df: pd.DataFrame) -> np.ndarray:
    svc = CriticalGapClassifierService(kg)
    return svc.assign_simulated_outcome_labels(df[["employee_id", "occupation_id", "relevance_weight", "cluster_coverage"]])["is_critical"].to_numpy()


class TransferProximityOracle:
    """Latent skill proximity (not derived from learned embeddings): occupation co-requirement Jaccard + same cluster."""

    def __init__(self, kg: OccupationSkillKnowledgeGraph):
        self.kg = kg
        self.occ_sets: Dict[str, set] = {}
        for o, req in kg.occ_required_skills.items():
            for s in req:
                self.occ_sets.setdefault(s, set()).add(o)

    def proximity(self, a: str, b: str) -> float:
        oa, ob = self.occ_sets.get(a, set()), self.occ_sets.get(b, set())
        union = len(oa | ob)
        jac = len(oa & ob) / union if union else 0.0
        same = 1.0 if self.kg.get_skill_cluster(a) == self.kg.get_skill_cluster(b) else 0.0
        return 0.7 * jac + 0.3 * same


def label_transfer_difficulty(
    kg: OccupationSkillKnowledgeGraph, df: pd.DataFrame, emp_skills_df: pd.DataFrame,
    seed: int = 42, noise_std: float = 0.03, positive_quantile: float = 0.70,
) -> np.ndarray:
    """1 = high-friction skill for this employee: complexity * (1 - transfer) + noise above fixed quantile."""
    oracle = TransferProximityOracle(kg)
    rng = np.random.default_rng(seed)
    mastered: Dict[str, List[str]] = (
        emp_skills_df[emp_skills_df["state"] == "mastered"].groupby("employee_id")["skill_id"].apply(list).to_dict()
    )
    latent = np.zeros(len(df))
    for i, (e, s) in enumerate(zip(df["employee_id"].to_numpy(), df["skill_id"].to_numpy())):
        prox = sorted((oracle.proximity(s, m) for m in mastered.get(e, [])), reverse=True)
        transfer = float(np.mean(prox[:3])) if prox else 0.0
        latent[i] = float(kg.graph.nodes[s].get("complexity", 0.5)) * (1.0 - 0.85 * transfer)
    thr = float(np.quantile(latent, positive_quantile))
    return ((latent + rng.normal(0, noise_std, size=len(latent))) > thr).astype(int)


def _metrics(y, pred, prob) -> Dict[str, float]:
    return {
        "f1": f1_score(y, pred, zero_division=0), "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, prob) if len(np.unique(y)) > 1 else float("nan"),
    }


def _summ(vals: Sequence[float]) -> Dict[str, float]:
    v = np.asarray(vals, dtype=float)
    ci = 1.96 * float(stats.sem(v)) if len(v) > 1 else 0.0
    return {"mean": round(float(v.mean()), 4), "ci95": round(ci, 4)}


def groupkfold_benchmark(
    X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, models: Sequence[str], seeds: Sequence[int], n_splits: int = 5,
) -> Dict[str, Any]:
    balance = float((y == 0).sum() / max(1, (y == 1).sum()))
    out: Dict[str, Any] = {}
    for m in models:
        acc: Dict[str, List[float]] = {k: [] for k in ("f1", "precision", "recall", "roc_auc")}
        for seed in seeds:
            gkf = GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            for tr, te in gkf.split(X, y, groups):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    mdl = make_model(m, seed, balance)
                    mdl.fit(X.iloc[tr].to_numpy(), y[tr])
                    prob = mdl.predict_proba(X.iloc[te].to_numpy())[:, 1]
                # fixed 0.5 threshold for all models (class-balanced training)
                for k, v in _metrics(y[te], (prob >= 0.5).astype(int), prob).items():
                    acc[k].append(v)
        out[m] = {k: _summ(v) for k, v in acc.items()}
        out[m]["_f1_per_fold"] = [round(float(x), 5) for x in acc["f1"]]
    return out


def leave_cluster_out_benchmark(
    X: pd.DataFrame, y: np.ndarray, clusters: np.ndarray, models: Sequence[str], seed: int = 42,
) -> Dict[str, Any]:
    balance = float((y == 0).sum() / max(1, (y == 1).sum()))
    out: Dict[str, Any] = {}
    for m in models:
        per_cluster: Dict[str, Dict[str, float]] = {}
        for tr, te in LeaveOneGroupOut().split(X, y, clusters):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mdl = make_model(m, seed, balance)
                mdl.fit(X.iloc[tr].to_numpy(), y[tr])
                prob = mdl.predict_proba(X.iloc[te].to_numpy())[:, 1]
            mt = _metrics(y[te], (prob >= 0.5).astype(int), prob)
            per_cluster[str(int(clusters[te][0]))] = {k: round(float(v), 4) for k, v in mt.items()}
        mean = {k: round(float(np.nanmean([c[k] for c in per_cluster.values()])), 4) for k in ("f1", "precision", "recall", "roc_auc")}
        worst = {k: round(float(np.nanmin([c[k] for c in per_cluster.values()])), 4) for k in ("f1", "roc_auc")}
        out[m] = {"mean": mean, "worst_cluster": worst, "per_held_out_cluster": per_cluster}
    return out


def paired_fold_test(f1_a: Sequence[float], f1_b: Sequence[float]) -> Dict[str, float]:
    """Paired Wilcoxon on per-fold F1 (b - a). Folds are not fully independent; treat p as indicative."""
    a, b = np.asarray(f1_a), np.asarray(f1_b)
    d = b - a
    if np.allclose(d, 0):
        return {"mean_delta_f1": 0.0, "p_value": 1.0}
    return {"mean_delta_f1": round(float(d.mean()), 4), "p_value": round(float(stats.wilcoxon(a, b).pvalue), 6)}
