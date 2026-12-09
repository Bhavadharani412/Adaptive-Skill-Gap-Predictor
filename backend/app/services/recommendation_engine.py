from dataclasses import dataclass
from enum import Enum
import logging
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from backend.app.services.contextual_bandit import (
    BanditAlgorithm,
    ContextualBanditPolicy,
    compute_bandit_reward,
)
from backend.app.services.gap_analyzer import SkillGapAnalyzer, UnassessedPolicy
from backend.app.services.knowledge_graph import OccupationSkillKnowledgeGraph

logger = logging.getLogger(__name__)


class RecommendationPolicy(str, Enum):
    RANDOM = "random"                          # Policy A: Random baseline
    STATIC = "static"                          # Policy B: Static initial relevance ranking
    ADAPTIVE = "adaptive"                      # Policy C: Heuristic graph & cluster-transfer ranking
    CONTEXTUAL_BANDIT = "contextual_bandit"    # Policy D: Contextual Bandit (default LinUCB / configurable)
    LINUCB = "linucb"                          # Policy D (explicit LinUCB alias)
    THOMPSON_SAMPLING = "thompson_sampling"    # Policy D (explicit Thompson Sampling alias)


@dataclass
class RecommendationExplanation:
    skill_id: str
    skill_name: str
    occupation_id: str
    relevance_weight: float
    cluster_id: int
    cluster_name: str
    cluster_transfer_bonus: float
    prerequisite_fulfilled: bool
    is_generic: bool
    predicted_criticality: Optional[int]
    composite_score: float
    policy_used: str
    rationale: str
    policy_version: str = "heuristic-v1.0.0"
    latency_ms: float = 0.0
    expected_reward: Optional[float] = None
    exploration_bonus: Optional[float] = None
    context_vector: Optional[List[float]] = None


class RecommendationEngine:
    """
    Implements the four training policies:
    - Policy A: Random Baseline
    - Policy B: Static Relevance Baseline (preserved reference)
    - Policy C: Graph-Informed Heuristic Adaptive Recommendation
    - Policy D: Contextual Bandit Recommendation (LinUCB & Thompson Sampling)
    """

    POLICY_VERSIONS = {
        RecommendationPolicy.RANDOM: "policy-a-random-v1.0.0",
        RecommendationPolicy.STATIC: "policy-b-static-v1.0.0",
        RecommendationPolicy.ADAPTIVE: "policy-c-adaptive-graph-v1.0.0",
    }

    def __init__(
        self,
        kg: OccupationSkillKnowledgeGraph,
        modules_df_or_map: Any = None,
        modules_df: Any = None,
        alpha: float = 1.0,   # Weight of occupation-skill relevance (Policy C)
        beta: float = 0.35,   # Weight of cluster transfer bonus (Policy C)
        gamma: float = 0.25,  # Weight of prerequisite readiness (Policy C)
        bandit_policy: Optional[ContextualBanditPolicy] = None,
        bandit_algorithm: BanditAlgorithm = BanditAlgorithm.LINUCB,
        target_readiness: float = 0.80,
        autoload_bandit_artifact: bool = True,
    ):
        self.kg = kg
        self.gap_analyzer = SkillGapAnalyzer(kg)
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.target_readiness = target_readiness
        self.skill_to_module: Dict[str, Dict[str, Any]] = {}

        data = modules_df if modules_df is not None else modules_df_or_map
        if data is not None:
            self.load_modules(data)

        if bandit_policy is not None:
            self.bandit_policy = bandit_policy
        else:
            self.bandit_policy = self._init_or_load_bandit(
                algorithm=BanditAlgorithm(bandit_algorithm),
                autoload=autoload_bandit_artifact,
            )

    def _init_or_load_bandit(
        self,
        algorithm: BanditAlgorithm,
        autoload: bool = True,
    ) -> ContextualBanditPolicy:
        if autoload:
            from backend.app.core.config import settings
            candidate_paths = [
                settings.MODELS_DIR / f"contextual_bandit_{algorithm.value}.joblib",
                settings.MODELS_DIR / "contextual_bandit_policy.joblib",
            ]
            for path in candidate_paths:
                if path.exists():
                    try:
                        return ContextualBanditPolicy.load(
                            path, kg=self.kg, algorithm_override=algorithm
                        )
                    except Exception as exc:
                        logger.warning("Failed to load bandit artifact %s: %s", path, exc)
        return ContextualBanditPolicy(kg=self.kg, algorithm=algorithm)

    def load_modules(self, modules_data: Any):
        """Builds lookup index from target_skill_id to training module."""
        if hasattr(modules_data, "iterrows"):
            for _, row in modules_data.iterrows():
                s_id = str(row["target_skill_id"])
                self.skill_to_module[s_id] = {
                    "module_id": str(row["module_id"]),
                    "title": str(row["title"]),
                    "duration_hours": int(row.get("duration_hours", 10)),
                    "difficulty_level": str(row.get("difficulty_level", "intermediate")),
                    "learning_cost": float(row.get("learning_cost", 15.0)),
                    "target_skill_id": s_id,
                }
        elif isinstance(modules_data, dict):
            self.skill_to_module = modules_data

    def _is_critical_gap(self, occupation_id: str, gap_info: Dict[str, Any]) -> int:
        req_map = self.kg.get_required_skills(occupation_id)
        tot_w = sum(req_map.values()) if req_map else 1.0
        rel_impact = float(gap_info["relevance_weight"]) / max(tot_w, 1e-8)
        cov = float(gap_info.get("cluster_coverage", 0.0))
        if (rel_impact >= 0.055 and cov < 0.50) or float(gap_info["relevance_weight"]) >= 0.75:
            return 1
        return 0

    def recommend_next(
        self,
        employee_id: str,
        occupation_id: str,
        current_skills: List[Dict[str, Any]],
        policy: RecommendationPolicy = RecommendationPolicy.ADAPTIVE,
        rng: Optional[np.random.Generator] = None,
        unassessed_policy: UnassessedPolicy = UnassessedPolicy.PESSIMISTIC,
        static_rankings: Optional[List[str]] = None,
        explore: bool = True,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[RecommendationExplanation]]:
        """
        Selects the next training module for the employee based on the specified policy.
        Returns (selected_module_dict, explanation_dataclass) with latency & policy version.
        """
        t_start = time.perf_counter()

        # 1. Identify current missing gaps G_e = S_r \ P_e
        gaps = self.gap_analyzer.compute_employee_gaps(
            employee_id=employee_id,
            occupation_id=occupation_id,
            skill_records=current_skills,
            unassessed_policy=unassessed_policy,
        )

        if not gaps:
            return None, None

        missing_skill_ids = [g["skill_id"] for g in gaps]
        gap_lookup = {g["skill_id"]: g for g in gaps}

        mastered_skill_ids: Set[str] = {
            str(r["skill_id"]) for r in current_skills if str(r.get("state")) == "mastered"
        }

        selected_skill_id: Optional[str] = None
        explanation: Optional[RecommendationExplanation] = None

        if policy == RecommendationPolicy.RANDOM:
            # Policy A: Uniform random choice among remaining gaps
            r_gen = rng if rng is not None else np.random.default_rng()
            selected_skill_id = str(r_gen.choice(missing_skill_ids))
            gap_info = gap_lookup[selected_skill_id]
            latency_ms = (time.perf_counter() - t_start) * 1000.0
            explanation = RecommendationExplanation(
                skill_id=selected_skill_id,
                skill_name=gap_info["skill_name"],
                occupation_id=occupation_id,
                relevance_weight=gap_info["relevance_weight"],
                cluster_id=gap_info["cluster_id"],
                cluster_name=gap_info["cluster_name"],
                cluster_transfer_bonus=0.0,
                prerequisite_fulfilled=True,
                is_generic=bool(gap_info["is_generic"]),
                predicted_criticality=self._is_critical_gap(occupation_id, gap_info),
                composite_score=0.0,
                policy_used="random",
                rationale="Selected via Policy A (Random Baseline) from eligible outstanding skill gaps.",
                policy_version=self.POLICY_VERSIONS[RecommendationPolicy.RANDOM],
                latency_ms=round(latency_ms, 4),
            )

        elif policy == RecommendationPolicy.STATIC:
            # Policy B: Static relevance ranking (preserved baseline)
            if static_rankings is not None:
                for s_id in static_rankings:
                    if s_id in gap_lookup:
                        selected_skill_id = s_id
                        break
            if selected_skill_id is None:
                sorted_gaps = sorted(gaps, key=lambda x: x["relevance_weight"], reverse=True)
                selected_skill_id = sorted_gaps[0]["skill_id"]

            gap_info = gap_lookup[selected_skill_id]
            latency_ms = (time.perf_counter() - t_start) * 1000.0
            explanation = RecommendationExplanation(
                skill_id=selected_skill_id,
                skill_name=gap_info["skill_name"],
                occupation_id=occupation_id,
                relevance_weight=gap_info["relevance_weight"],
                cluster_id=gap_info["cluster_id"],
                cluster_name=gap_info["cluster_name"],
                cluster_transfer_bonus=0.0,
                prerequisite_fulfilled=True,
                is_generic=bool(gap_info["is_generic"]),
                predicted_criticality=self._is_critical_gap(occupation_id, gap_info),
                composite_score=gap_info["relevance_weight"],
                policy_used="static",
                rationale=(
                    f"Selected via Policy B (Static Relevance): Highest fixed relevance weight "
                    f"({gap_info['relevance_weight']:.2f}) for occupation."
                ),
                policy_version=self.POLICY_VERSIONS[RecommendationPolicy.STATIC],
                latency_ms=round(latency_ms, 4),
            )

        elif policy == RecommendationPolicy.ADAPTIVE:
            # Policy C: Heuristic adaptive graph-informed recommendation
            scored_candidates = []
            for g in gaps:
                s_id = g["skill_id"]
                w_rs = g["relevance_weight"]
                c_cov = g["cluster_coverage"]

                prereqs = self.kg.get_prerequisites(s_id)
                all_prereqs_met = all(p in mastered_skill_ids for p in prereqs)
                prereq_score = 1.0 if all_prereqs_met else 0.20
                cluster_bonus = c_cov

                composite_score = (
                    self.alpha * w_rs
                    + self.beta * cluster_bonus
                    + self.gamma * prereq_score
                )
                scored_candidates.append(
                    {
                        "skill_id": s_id,
                        "gap_info": g,
                        "score": composite_score,
                        "cluster_bonus": cluster_bonus,
                        "prereqs_met": all_prereqs_met,
                    }
                )

            scored_candidates.sort(key=lambda x: x["score"], reverse=True)
            top = scored_candidates[0]
            selected_skill_id = top["skill_id"]
            gap_info = top["gap_info"]
            latency_ms = (time.perf_counter() - t_start) * 1000.0

            explanation = RecommendationExplanation(
                skill_id=selected_skill_id,
                skill_name=gap_info["skill_name"],
                occupation_id=occupation_id,
                relevance_weight=gap_info["relevance_weight"],
                cluster_id=gap_info["cluster_id"],
                cluster_name=gap_info["cluster_name"],
                cluster_transfer_bonus=round(top["cluster_bonus"], 3),
                prerequisite_fulfilled=top["prereqs_met"],
                is_generic=bool(gap_info["is_generic"]),
                predicted_criticality=self._is_critical_gap(occupation_id, gap_info),
                composite_score=round(top["score"], 4),
                policy_used="adaptive",
                rationale=(
                    f"Selected via Policy C (Adaptive Graph): Composite score {top['score']:.3f} "
                    f"[Relevance: {gap_info['relevance_weight']:.2f}, Cluster Momentum: {top['cluster_bonus']:.2f}, "
                    f"Prerequisites: {'Met' if top['prereqs_met'] else 'Pending'}]. Target cluster: {gap_info['cluster_name']}."
                ),
                policy_version=self.POLICY_VERSIONS[RecommendationPolicy.ADAPTIVE],
                latency_ms=round(latency_ms, 4),
            )

        elif policy in (
            RecommendationPolicy.CONTEXTUAL_BANDIT,
            RecommendationPolicy.LINUCB,
            RecommendationPolicy.THOMPSON_SAMPLING,
        ):
            # Policy D: Contextual Bandit (LinUCB or Linear Thompson Sampling)
            active_bandit = self.bandit_policy
            if policy == RecommendationPolicy.LINUCB and active_bandit.algorithm != BanditAlgorithm.LINUCB:
                active_bandit = active_bandit.clone(algorithm=BanditAlgorithm.LINUCB)
            elif (
                policy == RecommendationPolicy.THOMPSON_SAMPLING
                and active_bandit.algorithm != BanditAlgorithm.THOMPSON_SAMPLING
            ):
                active_bandit = active_bandit.clone(algorithm=BanditAlgorithm.THOMPSON_SAMPLING)

            current_readiness = self.gap_analyzer.compute_readiness(occupation_id, current_skills)
            best_action, _, _ = active_bandit.select_action(
                employee_id=employee_id,
                occupation_id=occupation_id,
                gaps=gaps,
                skill_records=current_skills,
                skill_to_module=self.skill_to_module,
                current_readiness=current_readiness,
                target_readiness=self.target_readiness,
                rng=rng,
                explore=explore,
            )

            selected_skill_id = best_action.skill_id
            gap_info = gap_lookup[selected_skill_id]
            prereqs = self.kg.get_prerequisites(selected_skill_id)
            all_prereqs_met = all(p in mastered_skill_ids for p in prereqs)
            latency_ms = (time.perf_counter() - t_start) * 1000.0
            algo_label = active_bandit.algorithm.value.upper().replace("_", " ")
            drivers_str = ", ".join(best_action.top_context_drivers)

            # Scale acquisition score to interpretable UI display metric while preserving raw expected_reward
            ui_composite = round(float(best_action.acquisition_score * 100.0), 4)
            policy_label = (
                "contextual_bandit"
                if policy == RecommendationPolicy.CONTEXTUAL_BANDIT
                else policy.value
            )

            explanation = RecommendationExplanation(
                skill_id=selected_skill_id,
                skill_name=gap_info["skill_name"],
                occupation_id=occupation_id,
                relevance_weight=gap_info["relevance_weight"],
                cluster_id=gap_info["cluster_id"],
                cluster_name=gap_info["cluster_name"],
                cluster_transfer_bonus=round(float(gap_info["cluster_coverage"]), 3),
                prerequisite_fulfilled=all_prereqs_met,
                is_generic=bool(gap_info["is_generic"]),
                predicted_criticality=self._is_critical_gap(occupation_id, gap_info),
                composite_score=ui_composite,
                policy_used=policy_label,
                rationale=(
                    f"Selected via Policy D (Contextual Bandit - {algo_label}, {active_bandit.policy_version}): "
                    f"Predicted readiness/hr reward={best_action.expected_reward:.4f} "
                    f"(exploration={best_action.exploration_bonus:+.4f}). "
                    f"Key contextual drivers: [{drivers_str}]."
                ),
                policy_version=active_bandit.policy_version,
                latency_ms=round(latency_ms, 4),
                expected_reward=round(float(best_action.expected_reward), 6),
                exploration_bonus=round(float(best_action.exploration_bonus), 6),
                context_vector=[float(v) for v in best_action.context_vector],
            )

        else:
            raise ValueError(f"Unsupported recommendation policy: {policy}")

        module_info = self.skill_to_module.get(
            selected_skill_id,
            {
                "module_id": f"MOD-{selected_skill_id}",
                "title": f"Training on {gap_lookup[selected_skill_id]['skill_name']}",
                "duration_hours": 10,
                "difficulty_level": "intermediate",
                "learning_cost": 15.0,
                "target_skill_id": selected_skill_id,
            },
        )

        return module_info, explanation

    def record_feedback(
        self,
        employee_id: str,
        occupation_id: str,
        target_skill_id: str,
        module_id: str,
        skills_before: List[Dict[str, Any]],
        delta_readiness: float,
        learning_hours: float,
        passed: bool,
        assessment_score: Optional[float] = None,
        context_vector: Optional[List[float]] = None,
        predicted_reward: float = 0.0,
        exploration_bonus: float = 0.0,
        latency_ms: float = 0.0,
        persist_path: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """
        Records observed employee learning outcome and updates the Contextual Bandit
        strategy online using R(a) = DeltaReadiness(a) / (LearningHours(a) + epsilon).
        """
        reward = compute_bandit_reward(
            delta_readiness=delta_readiness,
            learning_hours=learning_hours,
            epsilon=self.bandit_policy.epsilon,
        )

        mod_info = self.skill_to_module.get(
            target_skill_id,
            {"module_id": module_id, "duration_hours": learning_hours, "target_skill_id": target_skill_id},
        )
        base_dur = float(mod_info.get("duration_hours", learning_hours))

        gaps_before = self.gap_analyzer.compute_employee_gaps(employee_id, occupation_id, skills_before)
        gap_map = {g["skill_id"]: g for g in gaps_before}
        gap_info = gap_map.get(target_skill_id)

        critical_reduced = False
        if passed and gap_info is not None:
            critical_reduced = bool(self._is_critical_gap(occupation_id, gap_info) == 1)

        if context_vector is not None:
            x_vec = np.asarray(context_vector, dtype=np.float64)
        elif gap_info is not None:
            mastered_ids = {
                str(r["skill_id"]) for r in skills_before if str(r.get("state")) == "mastered"
            }
            readiness_before = self.gap_analyzer.compute_readiness(occupation_id, skills_before)
            x_vec = self.bandit_policy.extractor.extract_action_context(
                occupation_id=occupation_id,
                gap_info=gap_info,
                module_info=mod_info,
                skill_records=skills_before,
                mastered_skill_ids=mastered_ids,
                current_readiness=readiness_before,
                target_readiness=self.target_readiness,
                historical_learning_speed=self.bandit_policy.get_employee_learning_speed(
                    employee_id, skills_before
                ),
            )
        else:
            x_vec = None

        if x_vec is not None:
            self.bandit_policy.update(
                context_vector=x_vec,
                reward=reward,
                employee_id=employee_id,
                occupation_id=occupation_id,
                module_id=module_id,
                target_skill_id=target_skill_id,
                delta_readiness=delta_readiness,
                learning_hours=learning_hours,
                base_duration_hours=base_dur,
                passed=passed,
                assessment_score=assessment_score,
                critical_gap_reduced=critical_reduced,
                predicted_reward=predicted_reward,
                exploration_bonus=exploration_bonus,
                latency_ms=latency_ms,
            )
            if persist_path is not None:
                self.bandit_policy.save(persist_path)

        return {
            "reward": round(reward, 6),
            "delta_readiness": round(float(delta_readiness), 4),
            "learning_hours": round(float(learning_hours), 2),
            "critical_gap_reduced": critical_reduced,
            "policy_version": self.bandit_policy.policy_version,
            "total_updates": self.bandit_policy.total_updates,
        }
