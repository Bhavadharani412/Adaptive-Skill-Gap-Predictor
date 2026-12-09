import pytest
from pathlib import Path
from backend.app.core.config import settings
from backend.app.services.knowledge_graph import OccupationSkillKnowledgeGraph


def test_knowledge_graph_construction():
    kg = OccupationSkillKnowledgeGraph()
    data_dir = settings.DATA_SYNTHETIC_DIR
    metrics = kg.build_from_directory(data_dir)

    assert metrics["occupation_nodes_count"] == 40
    assert metrics["skill_nodes_count"] == 220
    assert metrics["generic_skills_count"] == 26
    assert metrics["num_clusters"] == 8
    assert metrics["total_edges"] > 0
    assert metrics["connected_components_count"] >= 1


def test_knowledge_graph_queries():
    kg = OccupationSkillKnowledgeGraph()
    kg.build_from_directory(settings.DATA_SYNTHETIC_DIR)

    reqs = kg.get_required_skills("OCC-001")
    assert isinstance(reqs, dict)
    assert len(reqs) > 0

    # Every weight must be bounded in [0.4, 1.0]
    for w in reqs.values():
        assert 0.4 <= w <= 1.0

    cluster_id = kg.get_skill_cluster("SKL-001")
    assert cluster_id is not None
    assert 0 <= cluster_id < 8

    elements = kg.to_cytoscape_elements(max_skills=20)
    assert len(elements) > 0


def test_knowledge_graph_spectral_embeddings():
    kg = OccupationSkillKnowledgeGraph()
    kg.build_from_directory(settings.DATA_SYNTHETIC_DIR)

    occ_emb = kg.get_node_embedding("OCC-001")
    skl_emb = kg.get_node_embedding("SKL-001")
    assert occ_emb.shape == (8,)
    assert skl_emb.shape == (8,)
    assert abs(float((occ_emb ** 2).sum()) - 1.0) < 1e-5

    reqs = list(kg.get_required_skills("OCC-001").keys())
    emp_emb = kg.get_employee_embedding(
        [{"skill_id": s, "state": "mastered", "assessment_score": 0.9} for s in reqs[:4]],
        occupation_id="OCC-001"
    )
    assert emp_emb.shape == (8,)
    assert abs(float((emp_emb ** 2).sum()) - 1.0) < 1e-5

    # Rebuilding produces identical deterministic embeddings
    kg2 = OccupationSkillKnowledgeGraph()
    kg2.build_from_directory(settings.DATA_SYNTHETIC_DIR)
    assert (abs(kg2.get_node_embedding("OCC-001") - occ_emb) < 1e-9).all()

