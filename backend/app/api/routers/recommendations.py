from datetime import datetime
import json
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
import numpy as np
from sqlalchemy.orm import Session

from backend.app.api.routers.occupations import get_shared_kg
from backend.app.core.config import settings
from backend.app.database.models import (
    DBEmployee,
    DBEmployeeSkill,
    DBRecommendationLog,
    DBTrainingModule,
)
from backend.app.database.session import get_db
from backend.app.schemas.schemas import (
    CompleteModuleRequest,
    OverrideRequest,
    RecommendationItem,
    RecommendationResponse,
    TrainingModuleResponse,
)
from backend.app.services.contextual_bandit import BanditAlgorithm, ContextualBanditPolicy
from backend.app.services.gap_analyzer import SkillGapAnalyzer
from backend.app.services.recommendation_engine import (
    RecommendationEngine,
    RecommendationPolicy,
)

router = APIRouter(prefix="/recommendations", tags=["Recommendations & Training"])

_SHARED_BANDIT: Optional[ContextualBanditPolicy] = None


def get_shared_bandit() -> ContextualBanditPolicy:
    """Returns process-wide versioned ContextualBanditPolicy instance for online learning."""
    global _SHARED_BANDIT
    kg = get_shared_kg()
    if _SHARED_BANDIT is None or _SHARED_BANDIT.kg is not kg:
        artifact_path = settings.MODELS_DIR / "contextual_bandit_policy.joblib"
        if artifact_path.exists():
            try:
                _SHARED_BANDIT = ContextualBanditPolicy.load(artifact_path, kg=kg)
            except Exception:
                _SHARED_BANDIT = ContextualBanditPolicy(kg=kg, algorithm=BanditAlgorithm.LINUCB)
        else:
            _SHARED_BANDIT = ContextualBanditPolicy(kg=kg, algorithm=BanditAlgorithm.LINUCB)
    return _SHARED_BANDIT


def _build_module_map(db: Session) -> Dict[str, Dict[str, Any]]:
    modules_db = db.query(DBTrainingModule).all()
    return {
        m.target_skill_id: {
            "module_id": m.module_id,
            "title": m.title,
            "duration_hours": m.duration_hours,
            "difficulty_level": m.difficulty_level,
            "learning_cost": m.learning_cost,
            "target_skill_id": m.target_skill_id,
        }
        for m in modules_db
    }


@router.get("/modules", response_model=List[TrainingModuleResponse])
def list_training_modules(limit: int = 100, db: Session = Depends(get_db)):
    return db.query(DBTrainingModule).limit(limit).all()


@router.get("/bandit/diagnostics")
def get_bandit_diagnostics():
    """Returns live Contextual Bandit policy version, feature weights, and latency telemetry."""
    bandit = get_shared_bandit()
    return bandit.get_diagnostics()


@router.get("/logs/{employee_id}")
def get_employee_recommendation_logs(
    employee_id: str,
    limit: int = 50,
    db: Session = Depends(get_db),
):
    emp = db.query(DBEmployee).filter_by(employee_id=employee_id).first()
    if not emp:
        raise HTTPException(status_code=404, detail="Employee not found")

    logs = (
        db.query(DBRecommendationLog)
        .filter_by(employee_id=employee_id)
        .order_by(DBRecommendationLog.id.desc())
        .limit(limit)
        .all()
    )
    return [
        {
            "id": entry.id,
            "employee_id": entry.employee_id,
            "module_id": entry.module_id,
            "target_skill_id": entry.target_skill_id,
            "policy_used": entry.policy_used,
            "policy_version": entry.policy_version,
            "composite_score": entry.composite_score,
            "latency_ms": entry.latency_ms,
            "reward": entry.reward,
            "delta_readiness": entry.delta_readiness,
            "learning_hours": entry.learning_hours,
            "rationale": entry.rationale,
            "is_overridden": entry.is_overridden,
            "override_reason": entry.override_reason,
            "created_at": entry.created_at.isoformat() if entry.created_at else None,
        }
        for entry in logs
    ]


@router.get("/{employee_id}", response_model=RecommendationResponse)
def get_recommendations(
    employee_id: str,
    policy: str = Query(
        "adaptive",
        pattern="^(random|static|adaptive|contextual_bandit|linucb|thompson_sampling)$",
    ),
    db: Session = Depends(get_db),
):
    emp = db.query(DBEmployee).filter_by(employee_id=employee_id).first()
    if not emp:
        raise HTTPException(status_code=404, detail="Employee not found")

    kg = get_shared_kg()
    analyzer = SkillGapAnalyzer(kg)
    mod_map = _build_module_map(db)
    bandit = get_shared_bandit()

    engine = RecommendationEngine(kg, modules_df_or_map=mod_map, bandit_policy=bandit)
    policy_enum = RecommendationPolicy(policy)

    current_skills = [
        {"skill_id": s.skill_id, "state": s.state, "assessment_score": s.assessment_score}
        for s in emp.skills
    ]
    readiness = analyzer.compute_readiness(emp.occupation_id, current_skills)

    mod_info, explanation = engine.recommend_next(
        employee_id=emp.employee_id,
        occupation_id=emp.occupation_id,
        current_skills=current_skills,
        policy=policy_enum,
    )

    recommended_item = None
    if mod_info and explanation:
        recommended_item = RecommendationItem(
            module_id=mod_info["module_id"],
            target_skill_id=explanation.skill_id,
            skill_name=explanation.skill_name,
            occupation_id=explanation.occupation_id,
            relevance_weight=explanation.relevance_weight,
            cluster_name=explanation.cluster_name,
            cluster_transfer_bonus=explanation.cluster_transfer_bonus,
            prerequisite_fulfilled=explanation.prerequisite_fulfilled,
            is_generic=explanation.is_generic,
            predicted_criticality=explanation.predicted_criticality,
            composite_score=explanation.composite_score,
            duration_hours=mod_info.get("duration_hours", 10),
            difficulty_level=mod_info.get("difficulty_level", "intermediate"),
            policy_used=explanation.policy_used,
            policy_version=explanation.policy_version,
            latency_ms=explanation.latency_ms,
            expected_reward=explanation.expected_reward,
            exploration_bonus=explanation.exploration_bonus,
            rationale=explanation.rationale,
        )

        # Record recommendation impression & policy version in DB audit log
        if mod_info["module_id"] in {m["module_id"] for m in mod_map.values()}:
            impression_log = DBRecommendationLog(
                employee_id=emp.employee_id,
                module_id=mod_info["module_id"],
                target_skill_id=explanation.skill_id,
                policy_used=explanation.policy_used,
                policy_version=explanation.policy_version,
                composite_score=explanation.composite_score,
                latency_ms=explanation.latency_ms,
                context_json=(
                    json.dumps(explanation.context_vector)
                    if explanation.context_vector is not None
                    else None
                ),
                rationale=explanation.rationale,
                is_overridden=False,
            )
            db.add(impression_log)
            db.commit()

    # Get alternative recommendations from remaining gaps
    gaps = analyzer.compute_employee_gaps(emp.employee_id, emp.occupation_id, current_skills)
    alt_items = []
    for g in gaps[:5]:
        s_id = g["skill_id"]
        if recommended_item and s_id == recommended_item.target_skill_id:
            continue
        m_meta = mod_map.get(
            s_id,
            {
                "module_id": f"MOD-{s_id}",
                "duration_hours": 10,
                "difficulty_level": "intermediate",
            },
        )
        alt_items.append(
            RecommendationItem(
                module_id=m_meta["module_id"],
                target_skill_id=s_id,
                skill_name=g["skill_name"],
                occupation_id=emp.occupation_id,
                relevance_weight=g["relevance_weight"],
                cluster_name=g["cluster_name"],
                cluster_transfer_bonus=g["cluster_coverage"],
                prerequisite_fulfilled=True,
                is_generic=bool(g["is_generic"]),
                predicted_criticality=1 if g["relevance_weight"] >= 0.75 else 0,
                composite_score=g["relevance_weight"],
                duration_hours=m_meta.get("duration_hours", 10),
                difficulty_level=m_meta.get("difficulty_level", "intermediate"),
                policy_used=policy,
                policy_version=explanation.policy_version if explanation else "v1.0.0",
                rationale=f"Alternative eligible module in cluster '{g['cluster_name']}'.",
            )
        )

    return RecommendationResponse(
        employee_id=emp.employee_id,
        policy=policy,
        policy_version=explanation.policy_version if explanation else None,
        latency_ms=explanation.latency_ms if explanation else 0.0,
        current_readiness=readiness,
        recommended_module=recommended_item,
        alternative_modules=alt_items,
    )


@router.post("/{employee_id}/override")
def override_recommendation(
    employee_id: str,
    req: OverrideRequest,
    db: Session = Depends(get_db),
):
    emp = db.query(DBEmployee).filter_by(employee_id=employee_id).first()
    if not emp:
        raise HTTPException(status_code=404, detail="Employee not found")

    mod = db.query(DBTrainingModule).filter_by(module_id=req.selected_module_id).first()
    if not mod:
        raise HTTPException(status_code=404, detail="Training module not found")

    bandit = get_shared_bandit()
    log_entry = DBRecommendationLog(
        employee_id=employee_id,
        module_id=req.selected_module_id,
        target_skill_id=mod.target_skill_id,
        policy_used="human_override",
        policy_version=bandit.policy_version,
        composite_score=None,
        rationale=f"Human Manager Override: {req.reason}",
        is_overridden=True,
        override_reason=req.reason,
    )
    db.add(log_entry)
    db.commit()

    return {
        "status": "success",
        "message": f"Recommendation successfully overridden to {mod.title}",
        "override_reason": req.reason,
        "policy_version": bandit.policy_version,
    }


@router.post("/{employee_id}/complete-module")
def complete_module_and_assess(
    employee_id: str,
    req: CompleteModuleRequest,
    db: Session = Depends(get_db),
):
    emp = db.query(DBEmployee).filter_by(employee_id=employee_id).first()
    if not emp:
        raise HTTPException(status_code=404, detail="Employee not found")

    mod = db.query(DBTrainingModule).filter_by(module_id=req.module_id).first()
    if not mod:
        raise HTTPException(status_code=404, detail="Training module not found")

    target_skill_id = mod.target_skill_id
    kg = get_shared_kg()
    analyzer = SkillGapAnalyzer(kg)

    skills_before = [
        {"skill_id": s.skill_id, "state": s.state, "assessment_score": s.assessment_score}
        for s in emp.skills
    ]
    readiness_before = analyzer.compute_readiness(emp.occupation_id, skills_before)

    # Determine assessment score & pass status
    if req.score is not None:
        score = req.score
        passed = (
            req.manual_passed
            if req.manual_passed is not None
            else (score >= mod.assessment_pass_threshold)
        )
    else:
        score = round(float(np.random.uniform(0.78, 0.96)), 2)
        passed = True

    new_state = "mastered" if passed else "in_progress"

    emp_skill = (
        db.query(DBEmployeeSkill)
        .filter_by(employee_id=employee_id, skill_id=target_skill_id)
        .first()
    )
    if emp_skill:
        emp_skill.state = new_state
        emp_skill.assessment_score = score
        emp_skill.updated_at = datetime.utcnow()
    else:
        emp_skill = DBEmployeeSkill(
            employee_id=employee_id,
            skill_id=target_skill_id,
            state=new_state,
            assessment_score=score,
        )
        db.add(emp_skill)
    db.flush()

    updated_skills = [
        {"skill_id": s.skill_id, "state": s.state, "assessment_score": s.assessment_score}
        for s in emp.skills
    ]
    new_readiness = analyzer.compute_readiness(emp.occupation_id, updated_skills)
    remaining_gaps = analyzer.compute_employee_gaps(emp.employee_id, emp.occupation_id, updated_skills)

    delta_readiness = max(0.0, float(new_readiness - readiness_before))
    learning_hours = (
        float(req.learning_hours)
        if req.learning_hours is not None
        else float(mod.duration_hours)
    )

    # Update live Contextual Bandit policy using observed feedback
    mod_map = _build_module_map(db)
    bandit = get_shared_bandit()
    engine = RecommendationEngine(kg, modules_df_or_map=mod_map, bandit_policy=bandit)
    fb = engine.record_feedback(
        employee_id=employee_id,
        occupation_id=emp.occupation_id,
        target_skill_id=target_skill_id,
        module_id=req.module_id,
        skills_before=skills_before,
        delta_readiness=delta_readiness,
        learning_hours=learning_hours,
        passed=passed,
        assessment_score=score,
    )

    log = DBRecommendationLog(
        employee_id=employee_id,
        module_id=req.module_id,
        target_skill_id=target_skill_id,
        policy_used="completed_assessment",
        policy_version=fb["policy_version"],
        composite_score=score,
        reward=fb["reward"],
        delta_readiness=delta_readiness,
        learning_hours=learning_hours,
        rationale=(
            f"Module completed with score {score:.2f} "
            f"({'PASSED - Mastered' if passed else 'FAILED - In Progress'}, "
            f"DeltaReadiness={delta_readiness:.4f}, Hours={learning_hours:.1f}, "
            f"Reward={fb['reward']:.5f})"
        ),
        is_overridden=False,
    )
    db.add(log)
    db.commit()

    return {
        "status": "success",
        "employee_id": employee_id,
        "module_completed": mod.title,
        "assessment_score": score,
        "passed": passed,
        "new_skill_state": new_state,
        "updated_readiness": new_readiness,
        "delta_readiness": round(delta_readiness, 4),
        "learning_hours": learning_hours,
        "bandit_reward": fb["reward"],
        "policy_version": fb["policy_version"],
        "remaining_gaps_count": len(remaining_gaps),
    }
