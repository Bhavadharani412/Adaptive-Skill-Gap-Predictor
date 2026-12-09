from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
import logging
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import joblib
import numpy as np
import pandas as pd

from backend.app.services.gap_analyzer import SkillGapAnalyzer
from backend.app.services.knowledge_graph import OccupationSkillKnowledgeGraph

logger = logging.getLogger(__name__)


class BanditAlgorithm(str, Enum):
    """Supported contextual bandit exploration-exploitation algorithms."""
    LINUCB = "linucb"
    THOMPSON_SAMPLING = "thompson_sampling"


def compute_bandit_reward(
    delta_readiness: float,
    learning_hours: float,
    epsilon: float = 1e-5
) -> float:
    r"""
    Computes the efficiency-normalized contextual bandit reward:

        R(a) = \Delta Readiness(a) / (LearningHours(a) + \epsilon)

    Measures downstream role readiness improvement per learning hour consumed.
    """
    safe_delta = max(0.0, float(delta_readiness))
    safe_hours = max(0.0, float(learning_hours))
    denom = safe_hours + max(1e-9, float(epsilon))
    return float(safe_delta / denom)


@dataclass
class BanditActionScore:
    """Detailed scoring breakdown for a candidate skill module action."""
    skill_id: str
    module_id: str
    expected_reward: float
    exploration_bonus: float
    acquisition_score: float
    context_vector: np.ndarray
    top_context_drivers: List[str] = field(default_factory=list)


@dataclass
class BanditInteractionRecord:
    """Audit and feedback record for a contextual bandit interaction."""
    employee_id: str
    occupation_id: str
    module_id: str
    target_skill_id: str
    algorithm: str
    policy_version: str
    predicted_reward: float
    exploration_bonus: float
    actual_reward: float
    delta_readiness: float
    learning_hours: float
    passed: bool
    critical_gap_reduced: bool
    latency_ms: float
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class BanditContextExtractor:
    """
    Constructs the joint context-action feature representation x_{e, a} in R^d
    combining:
      1. Knowledge Graph spectral embeddings (employee subgraph, target occupation, skill)
      2. Existing employee competencies, prior partial mastery, and prerequisites
      3. Historical employee learning speed (dynamically updated from feedback)
      4. Target occupation readiness impact and module complexity/duration attributes
    """

    FEATURE_NAMES: List[str] = [
        "bias",
        "scaled_readiness_gain",
        "potential_efficiency_rate",
        "cluster_coverage",
        "skill_complexity",
        "is_in_progress",
        "prior_assessment_score",
        "historical_learning_speed",
        "prerequisite_fulfillment",
        "graph_emp_skill_similarity",
        "graph_occ_gap_alignment",
        "gain_x_cluster_coverage",
        "gain_x_prior_score",
        "gain_x_simplicity",
        "cognitive_overload_gap",
        "threshold_completion_indicator",
    ]

    def __init__(self, kg: OccupationSkillKnowledgeGraph, epsilon: float = 1e-5):
        self.kg = kg
        self.epsilon = epsilon

    @property
    def dim(self) -> int:
        return len(self.FEATURE_NAMES)

    @staticmethod
    def estimate_baseline_learning_speed(skill_records: List[Dict[str, Any]]) -> float:
        """
        Estimates an employee's baseline learning speed multiplier from their
        observed assessment score distribution (bounded in [0.80, 1.25]).
        """
        scores: List[float] = []
        for rec in skill_records:
            sc = rec.get("assessment_score")
            if sc is not None and pd.notnull(sc):
                scores.append(float(sc))
        mean_score = float(np.mean(scores)) if scores else 0.55
        return float(np.clip(0.65 + 0.60 * mean_score, 0.80, 1.25))

    def extract_action_context(
        self,
        occupation_id: str,
        gap_info: Dict[str, Any],
        module_info: Dict[str, Any],
        skill_records: List[Dict[str, Any]],
        mastered_skill_ids: Set[str],
        current_readiness: float,
        target_readiness: float = 0.80,
        historical_learning_speed: Optional[float] = None,
        emp_embedding: Optional[np.ndarray] = None,
        occ_embedding: Optional[np.ndarray] = None,
        total_occ_weight: Optional[float] = None,
    ) -> np.ndarray:
        """Builds the d-dimensional feature vector x_{e,a} for candidate skill gap `gap_info`."""
        s_id = str(gap_info["skill_id"])
        req_map = self.kg.get_required_skills(occupation_id)
        tot_w = total_occ_weight if (total_occ_weight and total_occ_weight > 0) else sum(req_map.values())
        tot_w = max(tot_w, 1e-8)

        rel_weight = float(gap_info["relevance_weight"])
        rel_gain = rel_weight / tot_w
        cov = float(gap_info.get("cluster_coverage", 0.0))
        comp = self.kg.get_skill_complexity(s_id)

        state = str(gap_info.get("current_state", "not_assessed"))
        in_prog = 1.0 if state == "in_progress" else 0.0
        raw_score = gap_info.get("current_score")
        prior_score = float(raw_score) if (raw_score is not None and pd.notnull(raw_score)) else 0.30

        speed = (
            float(historical_learning_speed)
            if historical_learning_speed is not None
            else self.estimate_baseline_learning_speed(skill_records)
        )

        prereqs = self.kg.get_prerequisites(s_id)
        if prereqs:
            prereq_ratio = sum(1.0 for p in prereqs if p in mastered_skill_ids) / float(len(prereqs))
        else:
            prereq_ratio = 1.0

        z_e = emp_embedding if emp_embedding is not None else self.kg.get_employee_embedding(skill_records, occupation_id)
        z_r = occ_embedding if occ_embedding is not None else self.kg.get_node_embedding(occupation_id)
        z_a = self.kg.get_node_embedding(s_id)

        sim_emp_skill = float(np.dot(z_e, z_a))
        gap_vec = z_r - z_e
        gap_norm = float(np.linalg.norm(gap_vec))
        if gap_norm > 1e-8:
            sim_occ_gap = float(np.dot(gap_vec / gap_norm, z_a))
        else:
            sim_occ_gap = 0.0

        duration_hours = max(1.0, float(module_info.get("duration_hours", 10.0)))
        efficiency_rate = rel_gain / (duration_hours + self.epsilon)

        foundation = 0.20 + 0.45 * cov + 0.40 * prior_score
        overload_gap = max(0.0, comp - foundation)
        finishes_target = 1.0 if rel_gain >= max(0.0, target_readiness - current_readiness - 1e-9) else 0.0

        return np.array(
            [
                1.0,
                rel_gain * 10.0,
                efficiency_rate * 100.0,
                cov,
                comp,
                in_prog,
                prior_score,
                speed,
                prereq_ratio,
                sim_emp_skill,
                sim_occ_gap,
                rel_gain * cov * 10.0,
                rel_gain * prior_score * 10.0,
                rel_gain * (1.0 - comp) * 10.0,
                overload_gap,
                finishes_target,
            ],
            dtype=np.float64,
        )


class ContextualBanditPolicy:
    """
    Contextual Bandit Recommendation Module supporting:
      - LinUCB (Linear Upper Confidence Bound)
      - Linear Thompson Sampling (Bayesian linear posterior sampling)

    Features:
      - Employee-specific context vectors (graph embeddings, competencies, learning speed, target role)
      - Online Sherman-Morrison O(d^2) covariance updates from observed rewards
      - Variance-calibrated exploration bonuses
      - Policy versioning, weight fingerprinting, artifact serialization, and latency tracking
      - Structured interface extensible to sequential RL policies (e.g., PPO)
    """

    SEMANTIC_VERSION = "1.0.0"

    def __init__(
        self,
        kg: OccupationSkillKnowledgeGraph,
        algorithm: BanditAlgorithm = BanditAlgorithm.LINUCB,
        alpha_ucb: float = 0.35,
        ts_exploration_scale: float = 0.35,
        l2_reg: float = 1.0,
        epsilon: float = 1e-5,
        initial_noise_std: float = 0.003,
        seed: int = 42,
    ):
        self.kg = kg
        self.gap_analyzer = SkillGapAnalyzer(kg)
        self.algorithm = BanditAlgorithm(algorithm)
        self.alpha_ucb = float(alpha_ucb)
        self.ts_exploration_scale = float(ts_exploration_scale)
        self.l2_reg = max(1e-6, float(l2_reg))
        self.epsilon = float(epsilon)
        self.initial_noise_std = float(initial_noise_std)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

        self.extractor = BanditContextExtractor(kg, epsilon=self.epsilon)
        self.dim = self.extractor.dim

        # Ridge regression / Bayesian linear model sufficient statistics
        self.A: np.ndarray = np.eye(self.dim, dtype=np.float64) * self.l2_reg
        self.A_inv: np.ndarray = np.eye(self.dim, dtype=np.float64) / self.l2_reg
        self.b: np.ndarray = np.zeros(self.dim, dtype=np.float64)
        self.theta: np.ndarray = np.zeros(self.dim, dtype=np.float64)

        # Online noise variance tracking for scale-calibrated uncertainty
        self.rss: float = 0.0
        self.total_updates: int = 0
        self.cumulative_reward: float = 0.0

        # Employee-specific historical learning speed & completion stats
        self.employee_stats: Dict[str, Dict[str, float]] = {}

        # Recorded interaction feedback log & latency telemetry
        self.interaction_logs: List[BanditInteractionRecord] = []
        self.latency_history_ms: List[float] = []
        self.created_at: str = datetime.now(timezone.utc).isoformat()
        self.updated_at: str = self.created_at

    @property
    def policy_version(self) -> str:
        """Returns deterministic version identifier including algorithm, revision count, and weight hash."""
        digest = hashlib.sha256(self.theta.tobytes()).hexdigest()[:8]
        return f"cb-{self.algorithm.value}-v{self.SEMANTIC_VERSION}+rev{self.total_updates}.{digest}"

    @property
    def noise_std(self) -> float:
        """Empirical residual standard deviation for calibrated exploration."""
        if self.total_updates > self.dim + 4:
            dof = max(1, self.total_updates - self.dim)
            return float(max(1e-5, np.sqrt(self.rss / dof)))
        return self.initial_noise_std

    def get_employee_learning_speed(
        self,
        employee_id: str,
        skill_records: List[Dict[str, Any]]
    ) -> float:
        """
        Retrieves employee's dynamically tracked historical learning speed,
        falling back to baseline competency score estimation for cold-start employees.
        """
        baseline = self.extractor.estimate_baseline_learning_speed(skill_records)
        stats = self.employee_stats.get(employee_id)
        if not stats or stats.get("attempts", 0) <= 0:
            return baseline
        observed_speed = float(stats.get("ema_speed", baseline))
        attempts = float(stats["attempts"])
        blend = min(0.80, attempts / (attempts + 2.0))
        return float(np.clip((1.0 - blend) * baseline + blend * observed_speed, 0.75, 1.35))

    def clone(self, algorithm: Optional[BanditAlgorithm] = None, seed: Optional[int] = None) -> "ContextualBanditPolicy":
        """Creates an isolated deep copy of the bandit policy (useful for matched evaluations)."""
        cloned = ContextualBanditPolicy(
            kg=self.kg,
            algorithm=algorithm or self.algorithm,
            alpha_ucb=self.alpha_ucb,
            ts_exploration_scale=self.ts_exploration_scale,
            l2_reg=self.l2_reg,
            epsilon=self.epsilon,
            initial_noise_std=self.initial_noise_std,
            seed=self.seed if seed is None else seed,
        )
        cloned.A = self.A.copy()
        cloned.A_inv = self.A_inv.copy()
        cloned.b = self.b.copy()
        cloned.theta = self.theta.copy()
        cloned.rss = self.rss
        cloned.total_updates = self.total_updates
        cloned.cumulative_reward = self.cumulative_reward
        cloned.employee_stats = {k: dict(v) for k, v in self.employee_stats.items()}
        return cloned

    def select_action(
        self,
        employee_id: str,
        occupation_id: str,
        gaps: List[Dict[str, Any]],
        skill_records: List[Dict[str, Any]],
        skill_to_module: Dict[str, Dict[str, Any]],
        current_readiness: float,
        target_readiness: float = 0.80,
        rng: Optional[np.random.Generator] = None,
        explore: bool = True,
    ) -> Tuple[Optional[BanditActionScore], List[BanditActionScore], float]:
        """
        Evaluates all eligible gap actions using LinUCB or Linear Thompson Sampling
        and returns (best_action_score, all_ranked_scores, latency_ms).
        """
        t_start = time.perf_counter()
        if not gaps:
            return None, [], 0.0

        mastered_ids: Set[str] = {
            str(r["skill_id"]) for r in skill_records if str(r.get("state")) == "mastered"
        }
        emp_emb = self.kg.get_employee_embedding(skill_records, occupation_id)
        occ_emb = self.kg.get_node_embedding(occupation_id)
        req_map = self.kg.get_required_skills(occupation_id)
        tot_w = sum(req_map.values()) if req_map else 1.0
        learning_speed = self.get_employee_learning_speed(employee_id, skill_records)

        sigma = self.noise_std
        active_rng = rng if rng is not None else self.rng

        # Sample posterior parameter vector once per decision step for Thompson Sampling
        sampled_theta: Optional[np.ndarray] = None
        if self.algorithm == BanditAlgorithm.THOMPSON_SAMPLING and explore:
            cov_scale = (self.ts_exploration_scale * sigma) ** 2
            posterior_cov = cov_scale * self.A_inv
            # Symmetrize for numerical stability
            posterior_cov = 0.5 * (posterior_cov + posterior_cov.T)
            sampled_theta = active_rng.multivariate_normal(self.theta, posterior_cov)

        ranked_actions: List[BanditActionScore] = []
        for g in gaps:
            s_id = str(g["skill_id"])
            mod_info = skill_to_module.get(
                s_id,
                {
                    "module_id": f"MOD-{s_id}",
                    "duration_hours": 10,
                    "difficulty_level": "intermediate",
                    "target_skill_id": s_id,
                },
            )

            x = self.extractor.extract_action_context(
                occupation_id=occupation_id,
                gap_info=g,
                module_info=mod_info,
                skill_records=skill_records,
                mastered_skill_ids=mastered_ids,
                current_readiness=current_readiness,
                target_readiness=target_readiness,
                historical_learning_speed=learning_speed,
                emp_embedding=emp_emb,
                occ_embedding=occ_emb,
                total_occ_weight=tot_w,
            )

            expected_rew = float(self.theta @ x)
            quad_uncertainty = float(np.sqrt(max(0.0, float(x @ self.A_inv @ x))))

            if self.algorithm == BanditAlgorithm.LINUCB:
                bonus = (self.alpha_ucb * sigma * quad_uncertainty) if explore else 0.0
                acq_score = expected_rew + bonus
            else:
                if sampled_theta is not None:
                    acq_score = float(sampled_theta @ x)
                    bonus = acq_score - expected_rew
                else:
                    bonus = 0.0
                    acq_score = expected_rew

            # Cold-start tie-breaking prior before first reward update so step 0 is deterministic & sensible
            if self.total_updates == 0 and abs(expected_rew) < 1e-12:
                prior_heuristic = 0.001 * float(x[2])  # potential_efficiency_rate
                acq_score += prior_heuristic

            top_drivers = self._explain_top_drivers(x)
            ranked_actions.append(
                BanditActionScore(
                    skill_id=s_id,
                    module_id=str(mod_info["module_id"]),
                    expected_reward=expected_rew,
                    exploration_bonus=bonus,
                    acquisition_score=acq_score,
                    context_vector=x,
                    top_context_drivers=top_drivers,
                )
            )

        ranked_actions.sort(key=lambda item: item.acquisition_score, reverse=True)
        latency_ms = (time.perf_counter() - t_start) * 1000.0
        self.latency_history_ms.append(latency_ms)

        return ranked_actions[0], ranked_actions, latency_ms

    def update(
        self,
        context_vector: np.ndarray,
        reward: float,
        employee_id: Optional[str] = None,
        occupation_id: Optional[str] = None,
        module_id: Optional[str] = None,
        target_skill_id: Optional[str] = None,
        delta_readiness: float = 0.0,
        learning_hours: float = 10.0,
        base_duration_hours: Optional[float] = None,
        passed: bool = True,
        assessment_score: Optional[float] = None,
        critical_gap_reduced: bool = False,
        predicted_reward: float = 0.0,
        exploration_bonus: float = 0.0,
        latency_ms: float = 0.0,
        record_log: bool = True,
    ) -> float:
        """
        Performs an online contextual bandit update using observed feedback (x, r):
          - Sherman-Morrison rank-1 inverse update on A^{-1}
          - Ridge accumulator update b <- b + r * x, theta <- A^{-1} b
          - Residual variance & employee historical learning velocity update
        """
        x = np.asarray(context_vector, dtype=np.float64).reshape(-1)
        if x.shape[0] != self.dim:
            raise ValueError(f"Expected context vector of dim {self.dim}, got {x.shape[0]}")

        r_val = float(reward)
        pred_before = float(self.theta @ x)
        residual = r_val - pred_before
        self.rss += residual * residual

        # Rank-1 update to A and Sherman-Morrison update to A_inv
        self.A += np.outer(x, x)
        ax = self.A_inv @ x
        denom = 1.0 + float(x @ ax)
        self.A_inv -= np.outer(ax, ax) / max(1e-12, denom)

        self.total_updates += 1
        # Periodic exact matrix inversion to eliminate floating-point drift
        if self.total_updates % 250 == 0:
            self.A_inv = np.linalg.inv(self.A)

        self.b += r_val * x
        self.theta = self.A_inv @ self.b
        self.cumulative_reward += r_val
        self.updated_at = datetime.now(timezone.utc).isoformat()

        # Update employee-specific historical learning velocity
        if employee_id is not None:
            stats = self.employee_stats.setdefault(
                employee_id,
                {"attempts": 0.0, "passes": 0.0, "ema_speed": 1.0},
            )
            stats["attempts"] += 1.0
            if passed:
                stats["passes"] += 1.0

            ref_hours = float(base_duration_hours) if base_duration_hours else float(learning_hours)
            time_ratio = ref_hours / max(1.0, float(learning_hours))
            outcome_factor = 1.05 if passed else 0.82
            if assessment_score is not None:
                outcome_factor *= float(np.clip(0.75 + 0.35 * float(assessment_score), 0.75, 1.15))
            inst_speed = float(np.clip(time_ratio * outcome_factor, 0.75, 1.35))
            stats["ema_speed"] = 0.65 * stats["ema_speed"] + 0.35 * inst_speed

        if record_log and employee_id and module_id and target_skill_id:
            self.interaction_logs.append(
                BanditInteractionRecord(
                    employee_id=employee_id,
                    occupation_id=occupation_id or "",
                    module_id=module_id,
                    target_skill_id=target_skill_id,
                    algorithm=self.algorithm.value,
                    policy_version=self.policy_version,
                    predicted_reward=predicted_reward,
                    exploration_bonus=exploration_bonus,
                    actual_reward=r_val,
                    delta_readiness=delta_readiness,
                    learning_hours=learning_hours,
                    passed=passed,
                    critical_gap_reduced=critical_gap_reduced,
                    latency_ms=latency_ms,
                )
            )
            # Cap in-memory audit ring buffer at 10,000 entries
            if len(self.interaction_logs) > 10000:
                self.interaction_logs = self.interaction_logs[-10000:]

        return r_val

    def _explain_top_drivers(self, x: np.ndarray, top_k: int = 3) -> List[str]:
        """Decomposes linear reward prediction into top human-readable contextual drivers."""
        if self.total_updates == 0:
            return ["efficiency_prior", "readiness_impact", "cluster_coverage"]

        contributions = self.theta * x
        # Exclude bias index 0
        indexed = [(idx, float(contributions[idx])) for idx in range(1, self.dim)]
        indexed.sort(key=lambda pair: abs(pair[1]), reverse=True)
        labels = []
        for idx, val in indexed[:top_k]:
            fname = self.extractor.FEATURE_NAMES[idx]
            sign = "+" if val >= 0 else "-"
            labels.append(f"{fname}({sign}{abs(val):.4f})")
        return labels

    def get_diagnostics(self) -> Dict[str, Any]:
        """Returns policy versioning, learned feature weights, and latency overhead metrics."""
        lat = np.array(self.latency_history_ms, dtype=np.float64) if self.latency_history_ms else np.array([0.0])
        return {
            "policy_version": self.policy_version,
            "semantic_version": self.SEMANTIC_VERSION,
            "algorithm": self.algorithm.value,
            "context_dimension": self.dim,
            "total_updates": self.total_updates,
            "cumulative_reward": round(self.cumulative_reward, 6),
            "noise_std_estimate": round(self.noise_std, 6),
            "tracked_employees_count": len(self.employee_stats),
            "logged_interactions_count": len(self.interaction_logs),
            "latency_ms": {
                "mean": round(float(np.mean(lat)), 4),
                "p95": round(float(np.percentile(lat, 95)), 4),
                "max": round(float(np.max(lat)), 4),
            },
            "feature_weights": {
                name: round(float(w), 6)
                for name, w in zip(self.extractor.FEATURE_NAMES, self.theta)
            },
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    def save(self, artifact_path: Path) -> Dict[str, Any]:
        """Persists bandit weights, sufficient statistics, and version manifest to disk."""
        artifact_path = Path(artifact_path)
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "policy_version": self.policy_version,
            "semantic_version": self.SEMANTIC_VERSION,
            "algorithm": self.algorithm.value,
            "alpha_ucb": self.alpha_ucb,
            "ts_exploration_scale": self.ts_exploration_scale,
            "l2_reg": self.l2_reg,
            "epsilon": self.epsilon,
            "initial_noise_std": self.initial_noise_std,
            "seed": self.seed,
            "feature_names": self.extractor.FEATURE_NAMES,
            "A": self.A,
            "A_inv": self.A_inv,
            "b": self.b,
            "theta": self.theta,
            "rss": self.rss,
            "total_updates": self.total_updates,
            "cumulative_reward": self.cumulative_reward,
            "employee_stats": self.employee_stats,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }
        joblib.dump(payload, artifact_path)

        manifest_path = artifact_path.with_suffix(".manifest.json")
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(self.get_diagnostics(), f, indent=2)

        return self.get_diagnostics()

    @classmethod
    def load(
        cls,
        artifact_path: Path,
        kg: OccupationSkillKnowledgeGraph,
        algorithm_override: Optional[BanditAlgorithm] = None,
    ) -> "ContextualBanditPolicy":
        """Restores a versioned contextual bandit policy from disk."""
        payload = joblib.load(Path(artifact_path))
        algo = algorithm_override or BanditAlgorithm(payload["algorithm"])
        instance = cls(
            kg=kg,
            algorithm=algo,
            alpha_ucb=payload.get("alpha_ucb", 0.35),
            ts_exploration_scale=payload.get("ts_exploration_scale", 0.35),
            l2_reg=payload.get("l2_reg", 1.0),
            epsilon=payload.get("epsilon", 1e-5),
            initial_noise_std=payload.get("initial_noise_std", 0.003),
            seed=payload.get("seed", 42),
        )
        instance.A = np.asarray(payload["A"], dtype=np.float64)
        instance.A_inv = np.asarray(payload["A_inv"], dtype=np.float64)
        instance.b = np.asarray(payload["b"], dtype=np.float64)
        instance.theta = np.asarray(payload["theta"], dtype=np.float64)
        instance.rss = float(payload.get("rss", 0.0))
        instance.total_updates = int(payload.get("total_updates", 0))
        instance.cumulative_reward = float(payload.get("cumulative_reward", 0.0))
        instance.employee_stats = dict(payload.get("employee_stats", {}))
        instance.created_at = str(payload.get("created_at", instance.created_at))
        instance.updated_at = str(payload.get("updated_at", instance.updated_at))
        return instance
