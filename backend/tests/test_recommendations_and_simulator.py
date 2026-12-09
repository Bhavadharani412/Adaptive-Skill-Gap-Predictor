import pytest
import pandas as pd
from backend.app.core.config import settings
from backend.app.services.knowledge_graph import OccupationSkillKnowledgeGraph
from backend.app.services.recommendation_engine import (
    RecommendationEngine, RecommendationPolicy
)
from backend.app.services.policy_evaluator import PolicyEvaluator


@pytest.fixture(scope="module")
def setup_services():
    kg = OccupationSkillKnowledgeGraph()
    kg.build_from_directory(settings.DATA_SYNTHETIC_DIR)
    modules_df = pd.read_csv(settings.DATA_SYNTHETIC_DIR / "training_modules.csv")
    engine = RecommendationEngine(kg, modules_df=modules_df)
    evaluator = PolicyEvaluator(kg, engine, target_readiness=0.80, max_budget=20)
    return kg, engine, evaluator


def test_policies_recommend_modules(setup_services):
    kg, engine, evaluator = setup_services
    reqs = kg.get_required_skills("OCC-001")
    req_list = list(reqs.keys())

    # Employee has 3 mastered skills, rest missing
    current_skills = [{"skill_id": s, "state": "mastered"} for s in req_list[:3]]

    # 1. Random
    mod_a, exp_a = engine.recommend_next(
        "EMP-TEST", "OCC-001", current_skills, policy=RecommendationPolicy.RANDOM
    )
    assert mod_a is not None
    assert exp_a.policy_used == "random"

    # 2. Static
    mod_b, exp_b = engine.recommend_next(
        "EMP-TEST", "OCC-001", current_skills, policy=RecommendationPolicy.STATIC
    )
    assert mod_b is not None
    assert exp_b.policy_used == "static"

    # 3. Adaptive
    mod_c, exp_c = engine.recommend_next(
        "EMP-TEST", "OCC-001", current_skills, policy=RecommendationPolicy.ADAPTIVE
    )
    assert mod_c is not None
    assert exp_c.policy_used == "adaptive"
    assert exp_c.composite_score > 0
    assert len(exp_c.rationale) > 0
    assert exp_c.latency_ms >= 0.0

    # 4. Contextual Bandit (Policy D - LinUCB & Thompson Sampling)
    mod_d, exp_d = engine.recommend_next(
        "EMP-TEST", "OCC-001", current_skills, policy=RecommendationPolicy.CONTEXTUAL_BANDIT
    )
    assert mod_d is not None
    assert exp_d.policy_used == "contextual_bandit"
    assert exp_d.policy_version.startswith("cb-")
    assert exp_d.latency_ms >= 0.0
    assert exp_d.context_vector is not None

    mod_ts, exp_ts = engine.recommend_next(
        "EMP-TEST", "OCC-001", current_skills, policy=RecommendationPolicy.THOMPSON_SAMPLING
    )
    assert mod_ts is not None
    assert exp_ts.policy_used == "thompson_sampling"

    # Online feedback update increments version
    prev_version = engine.bandit_policy.policy_version
    fb = engine.record_feedback(
        employee_id="EMP-TEST",
        occupation_id="OCC-001",
        target_skill_id=mod_d["target_skill_id"],
        module_id=mod_d["module_id"],
        skills_before=current_skills,
        delta_readiness=0.06,
        learning_hours=mod_d["duration_hours"],
        passed=True,
        assessment_score=0.92,
        context_vector=exp_d.context_vector,
    )
    assert fb["reward"] > 0.0
    assert fb["policy_version"] != prev_version


def test_simulation_episode(setup_services):
    kg, engine, evaluator = setup_services
    reqs = kg.get_required_skills("OCC-001")
    req_list = list(reqs.keys())
    current_skills = [{"skill_id": s, "state": "mastered"} for s in req_list[:5]]

    episode = evaluator.simulate_episode(
        employee_id="EMP-TEST",
        occupation_id="OCC-001",
        initial_skills=current_skills,
        policy=RecommendationPolicy.ADAPTIVE,
        seed=42
    )

    assert "steps_to_target" in episode
    assert "reached_target" in episode
    assert episode["steps_to_target"] >= 1
    assert len(episode["history"]) == episode["steps_to_target"]
    assert episode["final_readiness"] >= episode["initial_readiness"]
    assert "cumulative_reward" in episode
    assert "learning_completion_rate" in episode
    assert "mean_recommendation_latency_ms" in episode


def test_matched_cohort_bandit_outperforms_static_baseline():
    kg = OccupationSkillKnowledgeGraph()
    kg.build_from_directory(settings.DATA_SYNTHETIC_DIR)
    modules_df = pd.read_csv(settings.DATA_SYNTHETIC_DIR / "training_modules.csv")
    emp_df = pd.read_csv(settings.DATA_SYNTHETIC_DIR / "employees.csv")
    emp_skills_df = pd.read_csv(settings.DATA_SYNTHETIC_DIR / "employee_skills.csv")

    engine = RecommendationEngine(kg, modules_df=modules_df, autoload_bandit_artifact=True)
    evaluator = PolicyEvaluator(kg, engine, target_readiness=0.80, max_budget=50)

    summary = evaluator.evaluate_cohort(
        employees_df=emp_df,
        emp_skills_df=emp_skills_df,
        sample_size=60,
        random_seed=42,
    )

    policies = summary["policies"]
    assert {"random", "static", "adaptive", "contextual_bandit", "thompson_sampling"} <= set(policies.keys())

    cb_stats = policies["contextual_bandit"]
    ts_stats = policies["thompson_sampling"]
    static_stats = policies["static"]

    # Contextual Bandit measurably outperforms Static Baseline & 6.83 benchmark
    assert cb_stats["steps_mean"] < static_stats["steps_mean"]
    assert cb_stats["steps_mean"] < 6.83
    assert cb_stats["mean_learning_hours"] < static_stats["mean_learning_hours"]
    assert cb_stats["learning_completion_rate"] > static_stats["learning_completion_rate"]
    assert cb_stats["mean_step_reward"] > static_stats["mean_step_reward"]
    assert cb_stats["mean_recommendation_latency_ms"] < 20.0

    assert ts_stats["steps_mean"] < static_stats["steps_mean"]
    assert ts_stats["mean_learning_hours"] < static_stats["mean_learning_hours"]

