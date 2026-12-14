import numpy as np
import pandas as pd
import pytest

from backend.app.core.config import settings
from backend.app.services.embedding_features import EmbeddingFeatureBuilder
from backend.app.services.graph_embeddings import (
    EmbeddingStore, GraphData, graphsage_embed_unseen, train_embeddings, train_graphsage,
)
from backend.app.services.knowledge_graph import OccupationSkillKnowledgeGraph


@pytest.fixture(scope="module")
def env():
    kg = OccupationSkillKnowledgeGraph()
    kg.build_from_directory(settings.DATA_SYNTHETIC_DIR)
    g = GraphData.from_kg(kg)
    return kg, g


@pytest.mark.parametrize("method", ["node2vec", "transe", "graphsage"])
def test_embeddings_shape_norm_and_determinism(env, method):
    kg, g = env
    kwargs = {"num_walks": 3, "epochs": 1} if method == "node2vec" else {}
    a = train_embeddings(g, method, dim=8, seed=7, **kwargs)
    b = train_embeddings(g, method, dim=8, seed=7, **kwargs)
    assert len(a.vectors) == g.n
    v = a.vectors["OCC-001"]
    assert v.shape == (8,) and abs(np.linalg.norm(v) - 1.0) < 1e-6
    assert np.allclose(a.vectors["SKL-001"], b.vectors["SKL-001"], atol=1e-6)
    assert a.version == b.version


def test_store_roundtrip_and_unseen_fallback(env, tmp_path):
    kg, g = env
    store = train_embeddings(g, "graphsage", dim=8)
    path = store.save(tmp_path)
    loaded = EmbeddingStore.load(path)
    assert loaded.version == store.version
    assert np.allclose(loaded.vectors["SKL-010"], store.vectors["SKL-010"])

    vec, prov = loaded.get("SKL-DOES-NOT-EXIST", neighbor_ids=["SKL-001", "SKL-002"])
    assert prov == "neighbor_mean" and vec.shape == (8,)
    cluster = kg.get_skill_cluster("SKL-100")
    _, prov = loaded.get("NEW-SKILL", cluster_id=cluster)
    assert prov == "cluster_centroid"
    _, prov = loaded.get("NEW-SKILL")
    assert prov == "global_mean"


def test_graphsage_inductive_unseen_node(env):
    kg, g = env
    store, state = train_graphsage(g, dim=8, epochs=50)
    feats = g.node_features[g.node_index["SKL-010"]]
    z = graphsage_embed_unseen(state, feats, ["SKL-009", "SKL-011"])
    assert z.shape == (8,) and abs(np.linalg.norm(z) - 1.0) < 1e-5


def test_fusion_features_and_identical_binary_gap(env):
    kg, g = env
    store = train_embeddings(g, "graphsage", dim=8)
    b = EmbeddingFeatureBuilder(kg, store)
    occ = "OCC-016"
    req = kg.get_required_skills(occ)
    target = max(req, key=req.get)
    cl = kg.get_skill_cluster(target)
    others = [s for s in req if s != target]
    base = [{"skill_id": s, "state": "mastered", "assessment_score": 0.9} for s in others[:6]]
    near = [s for s in kg.get_cluster_skills(cl) if s not in req][:4]
    far = [s for s in kg.get_cluster_skills((cl + 4) % 8) if s not in req][:4]
    ra = {r["skill_id"]: r for r in b.build_employee_features("A", occ, base + [{"skill_id": s, "state": "mastered", "assessment_score": 0.9} for s in near])}
    rb = {r["skill_id"]: r for r in b.build_employee_features("B", occ, base + [{"skill_id": s, "state": "mastered", "assessment_score": 0.9} for s in far])}
    assert set(ra) == set(rb) and target in ra  # identical binary gap
    assert all(ra[s]["relevance_weight"] == rb[s]["relevance_weight"] for s in ra)
    # ...but different employee embeddings / transferability signals
    assert any(abs(ra[s]["emp_emb_0"] - rb[s]["emp_emb_0"]) > 1e-6 for s in ra)
    assert any(abs(ra[s]["transfer_weighted_sim"] - rb[s]["transfer_weighted_sim"]) > 1e-6 for s in ra)
    row = ra[target]
    assert all(f"gap_emb_{k}" in row for k in range(8))


def test_missing_skill_records_and_unknown_skill_handled(env):
    kg, g = env
    b = EmbeddingFeatureBuilder(kg, train_embeddings(g, "transe", dim=8))
    rows = b.build_employee_features("E0", "OCC-001", [])  # no skills at all
    assert rows and all(np.isfinite(r["transfer_max_sim"]) for r in rows)
    rows = b.build_employee_features("E1", "OCC-001", [{"skill_id": "SKL-UNSEEN", "state": "mastered", "assessment_score": 0.9}])
    assert rows and rows[0]["unseen_skill_fraction"] == 1.0
