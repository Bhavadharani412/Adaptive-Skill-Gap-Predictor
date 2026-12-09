from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from backend.app.core.config import settings
from backend.app.services.contextual_bandit import (
    BanditAlgorithm,
    BanditContextExtractor,
    ContextualBanditPolicy,
    compute_bandit_reward,
)
from backend.app.services.gap_analyzer import SkillGapAnalyzer
from backend.app.services.knowledge_graph import OccupationSkillKnowledgeGraph


@pytest.fixture(scope="module")
def bandit_env():
    kg = OccupationSkillKnowledgeGraph()
    kg.build_from_directory(settings.DATA_SYNTHETIC_DIR)
    modules_df = pd.read_csv(settings.DATA_SYNTHETIC_DIR / "training_modules.csv")
    mod_map = {
        str(r["target_skill_id"]): {
            "module_id": str(r["module_id"]),
            "title": str(r["title"]),
            "duration_hours": int(r["duration_hours"]),
            "difficulty_level": str(r["difficulty_level"]),
            "learning_cost": float(r["learning_cost"]),
            "target_skill_id": str(r["target_skill_id"]),
        }
        for _, r in modules_df.iterrows()
    }
    analyzer = SkillGapAnalyzer(kg)
    return kg, mod_map, analyzer


def test_reward_function_properties():
    r1 = compute_bandit_reward(delta_readiness=0.06, learning_hours=12.0, epsilon=1e-5)
    r2 = compute_bandit_reward(delta_readiness=0.06, learning_hours=24.0, epsilon=1e-5)
    r_fail = compute_bandit_reward(delta_readiness=0.0, learning_hours=15.0, epsilon=1e-5)

    assert r1 > r2 > 0.0
    assert abs(r1 - (0.06 / (12.0 + 1e-5))) < 1e-10
    assert r_fail == 0.0
    # Negative delta clamped safely
    assert compute_bandit_reward(delta_readiness=-0.01, learning_hours=10.0) == 0.0


def test_context_extractor_dimensions_and_features(bandit_env):
    kg, mod_map, analyzer = bandit_env
    reqs = list(kg.get_required_skills("OCC-001").keys())
    skill_records = [
        {"skill_id": reqs[0], "state": "mastered", "assessment_score": 0.92},
        {"skill_id": reqs[1], "state": "mastered", "assessment_score": 0.88},
        {"skill_id": reqs[2], "state": "in_progress", "assessment_score": 0.68},
    ]
    gaps = analyzer.compute_employee_gaps("EMP-CTX", "OCC-001", skill_records)
    readiness = analyzer.compute_readiness("OCC-001", skill_records)

    extractor = BanditContextExtractor(kg)
    g = next(item for item in gaps if item["skill_id"] == reqs[2])
    x = extractor.extract_action_context(
        occupation_id="OCC-001",
        gap_info=g,
        module_info=mod_map[g["skill_id"]],
        skill_records=skill_records,
        mastered_skill_ids={reqs[0], reqs[1]},
        current_readiness=readiness,
    )

    assert x.shape == (extractor.dim,)
    assert x[0] == 1.0  # bias
    assert x[5] == 1.0  # is_in_progress
    assert abs(x[6] - 0.68) < 1e-6  # prior_assessment_score
    assert np.all(np.isfinite(x))


@pytest.mark.parametrize("algo", [BanditAlgorithm.LINUCB, BanditAlgorithm.THOMPSON_SAMPLING])
def test_bandit_selection_online_update_and_persistence(bandit_env, tmp_path: Path, algo: BanditAlgorithm):
    kg, mod_map, analyzer = bandit_env
    bandit = ContextualBanditPolicy(kg=kg, algorithm=algo, seed=123)
    v_initial = bandit.policy_version

    reqs = list(kg.get_required_skills("OCC-002").keys())
    skill_records = [{"skill_id": s, "state": "mastered", "assessment_score": 0.90} for s in reqs[:4]]
    gaps = analyzer.compute_employee_gaps("EMP-BANDIT", "OCC-002", skill_records)
    readiness = analyzer.compute_readiness("OCC-002", skill_records)

    best, ranked, latency_ms = bandit.select_action(
        employee_id="EMP-BANDIT",
        occupation_id="OCC-002",
        gaps=gaps,
        skill_records=skill_records,
        skill_to_module=mod_map,
        current_readiness=readiness,
    )

    assert best is not None
    assert len(ranked) == len(gaps)
    assert latency_ms >= 0.0
    assert latency_ms < 50.0  # Sub-millisecond typical, strict <50ms bound

    # Record outcome and verify online learning update & version increment
    rew = compute_bandit_reward(delta_readiness=0.055, learning_hours=11.0)
    bandit.update(
        context_vector=best.context_vector,
        reward=rew,
        employee_id="EMP-BANDIT",
        occupation_id="OCC-002",
        module_id=best.module_id,
        target_skill_id=best.skill_id,
        delta_readiness=0.055,
        learning_hours=11.0,
        base_duration_hours=14.0,
        passed=True,
        assessment_score=0.91,
        critical_gap_reduced=True,
        predicted_reward=best.expected_reward,
        exploration_bonus=best.exploration_bonus,
        latency_ms=latency_ms,
    )

    assert bandit.total_updates == 1
    assert bandit.policy_version != v_initial
    assert len(bandit.interaction_logs) == 1
    assert bandit.get_employee_learning_speed("EMP-BANDIT", skill_records) > 0.80

    # Verify save & load round-trip reproducibility
    save_path = tmp_path / "bandit_test.joblib"
    diag = bandit.save(save_path)
    assert save_path.exists()
    assert save_path.with_suffix(".manifest.json").exists()

    restored = ContextualBanditPolicy.load(save_path, kg=kg)
    assert restored.policy_version == diag["policy_version"]
    assert restored.total_updates == 1
    assert np.allclose(restored.theta, bandit.theta)
