"""
Embedding feature fusion for the ASGP gap model.

For every (employee, missing-skill) pair this module produces:

  Structured (existing)  : relevance_weight, is_generic, possessed_skills_count, cluster_coverage
  Structured (extended)  : skill_complexity, prerequisite_fulfilment, required_coverage_ratio
  Transferability        : cosine similarity of the gap skill to the employee's mastered skills
                           (max / top-3 mean / score-weighted), graph hops to nearest mastered
                           skill, number of mastered graph neighbours, similarity to the
                           competency-gap vector
  Dense embeddings       : E_skill (d), E_gap = E_target - E_employee (d), E_employee (d)
  Fusion diagnostics     : cos(E_employee, E_target), cos(E_employee, E_required),
                           fraction of the employee's skills resolved via fallback

    E_employee = Aggregate(E_s1 ... E_sn)   (mastery- and relevance-weighted mean, L2-normalised)
    E_gap      = E_target - E_employee

Skills that are absent from the embedding store (previously unseen competencies) are resolved by
`EmbeddingStore.get` (neighbour mean -> cluster centroid -> global mean -> zeros).
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Set

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

from backend.app.services.gap_analyzer import SkillGapAnalyzer, UnassessedPolicy
from backend.app.services.graph_embeddings import EmbeddingStore
from backend.app.services.knowledge_graph import OccupationSkillKnowledgeGraph

logger = logging.getLogger(__name__)

BASE_FEATURES = ["relevance_weight", "is_generic", "possessed_skills_count", "cluster_coverage"]
EXTENDED_FEATURES = ["skill_complexity", "prerequisite_fulfilment", "required_coverage_ratio"]
TRANSFER_FEATURES = [
    "transfer_max_sim", "transfer_top3_sim", "transfer_weighted_sim", "transfer_hops_to_mastered",
    "mastered_neighbor_count", "skill_gap_alignment",
]
FUSION_DIAGNOSTICS = ["emp_target_cosine", "emp_required_cosine", "unseen_skill_fraction"]


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(a @ b / (na * nb))


class EmbeddingFeatureBuilder:
    def __init__(
        self,
        kg: OccupationSkillKnowledgeGraph,
        store: EmbeddingStore,
        max_hops: int = 6,
    ):
        self.kg = kg
        self.store = store
        self.dim = store.dim
        self.analyzer = SkillGapAnalyzer(kg)
        self.max_hops = max_hops
        self._build_hop_matrix()

    # -- graph hop distance over skill nodes (undirected, edges between skills only) --
    def _build_hop_matrix(self) -> None:
        skills = sorted(self.kg.skill_ids)
        self._skill_idx = {s: i for i, s in enumerate(skills)}
        rows, cols = [], []
        for u, v in self.kg.graph.edges():
            if u in self._skill_idx and v in self._skill_idx:
                rows.append(self._skill_idx[u]); cols.append(self._skill_idx[v])
        n = len(skills)
        # Only direct skill-skill relations (prerequisite / related / cluster affinity) define hops;
        # occupation-mediated links would collapse every required skill to the same distance.
        mat = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
        self._hops = shortest_path(mat, directed=False, unweighted=True)

    def hops(self, a: str, b: str) -> float:
        ia, ib = self._skill_idx.get(a), self._skill_idx.get(b)
        if ia is None or ib is None:
            return float(self.max_hops)
        h = self._hops[ia, ib]
        return float(min(h, self.max_hops)) if np.isfinite(h) else float(self.max_hops)

    # -- vector helpers -----------------------------------------------------------------
    def _skill_vec(self, skill_id: str) -> (np.ndarray, str):
        attrs = self.kg.graph.nodes.get(skill_id, {})
        nbrs = [n for n in self.kg.graph.neighbors(skill_id)] if skill_id in self.kg.graph else None
        return self.store.get(
            skill_id, neighbor_ids=nbrs, cluster_id=attrs.get("cluster_id"), node_type="skill"
        )

    def employee_embedding(
        self, skill_records: Sequence[Dict[str, Any]], occupation_id: Optional[str] = None
    ) -> (np.ndarray, float, List[str]):
        """
        Aggregate(E_s1..E_sn): weighted mean over mastered (full weight) and in-progress (0.4x)
        skills, weighted by assessment score and by occupation relevance when known.
        Returns (embedding, unseen_fraction, mastered_ids).
        """
        req = self.kg.get_required_skills(occupation_id) if occupation_id else {}
        acc = np.zeros(self.dim)
        tot = 0.0
        unseen = 0
        counted = 0
        mastered: List[str] = []
        for r in skill_records:
            s = str(r["skill_id"])
            state = str(r.get("state", "not_assessed"))
            if state not in ("mastered", "in_progress"):
                continue
            sc = r.get("assessment_score")
            sc = float(sc) if sc is not None and pd.notnull(sc) else (0.9 if state == "mastered" else 0.6)
            w = sc * (1.0 if state == "mastered" else 0.4) * float(req.get(s, 0.5))
            vec, prov = self._skill_vec(s)
            counted += 1
            if prov != "exact":
                unseen += 1
            acc += w * vec
            tot += w
            if state == "mastered":
                mastered.append(s)
        if tot <= 1e-9:
            return np.zeros(self.dim), 0.0, mastered
        e = acc / tot
        n = np.linalg.norm(e)
        return (e / n if n > 1e-9 else e), (unseen / max(1, counted)), mastered

    def target_embedding(self, occupation_id: str) -> np.ndarray:
        vec, _ = self.store.get(occupation_id, node_type="occupation")
        return vec

    def required_embedding(self, occupation_id: str) -> np.ndarray:
        req = self.kg.get_required_skills(occupation_id)
        if not req:
            return np.zeros(self.dim)
        acc = sum(w * self._skill_vec(s)[0] for s, w in req.items())
        n = np.linalg.norm(acc)
        return acc / n if n > 1e-9 else acc

    # -- main API -------------------------------------------------------------------------
    def build_employee_features(
        self,
        employee_id: str,
        occupation_id: str,
        skill_records: Sequence[Dict[str, Any]],
        unassessed_policy: UnassessedPolicy = UnassessedPolicy.PESSIMISTIC,
    ) -> List[Dict[str, Any]]:
        gaps = self.analyzer.compute_employee_gaps(
            employee_id, occupation_id, list(skill_records), unassessed_policy
        )
        if not gaps:
            return []
        e_emp, unseen_frac, mastered = self.employee_embedding(skill_records, occupation_id)
        e_tgt = self.target_embedding(occupation_id)
        e_req = self.required_embedding(occupation_id)
        e_gap = e_tgt - e_emp
        score_of = {
            str(r["skill_id"]): (float(r["assessment_score"]) if r.get("assessment_score") is not None and pd.notnull(r.get("assessment_score")) else 0.9)
            for r in skill_records if str(r.get("state")) == "mastered"
        }
        mastered_set: Set[str] = set(mastered)
        req_map = self.kg.get_required_skills(occupation_id)
        req_total_w = max(sum(req_map.values()), 1e-9)
        req_cov = sum(w for s, w in req_map.items() if s in mastered_set) / req_total_w
        m_vecs = [self._skill_vec(m)[0] for m in mastered]
        m_scores = np.array([score_of.get(m, 0.9) for m in mastered]) if mastered else np.array([])
        emp_tgt_cos = _cos(e_emp, e_tgt)
        emp_req_cos = _cos(e_emp, e_req)

        rows: List[Dict[str, Any]] = []
        for g in gaps:
            s = str(g["skill_id"])
            e_s, _ = self._skill_vec(s)
            if m_vecs:
                sims = np.array([float(e_s @ mv) for mv in m_vecs])
                order = np.sort(sims)[::-1]
                max_sim = float(order[0])
                top3 = float(np.mean(order[:3]))
                wsim = float(np.sum(sims * m_scores) / max(np.sum(m_scores), 1e-9))
                hop = min(self.hops(s, m) for m in mastered)
                nb_count = sum(1 for m in mastered if self.hops(s, m) <= 1.0)
            else:
                max_sim = top3 = wsim = 0.0
                hop = float(self.max_hops)
                nb_count = 0
            prereqs = self.kg.get_prerequisites(s)
            prereq_ok = (sum(1 for p in prereqs if p in mastered_set) / len(prereqs)) if prereqs else 1.0
            row: Dict[str, Any] = {
                "employee_id": employee_id, "occupation_id": occupation_id, "skill_id": s,
                "occupation_cluster": self.kg.graph.nodes[occupation_id].get("primary_cluster_id", -1)
                if occupation_id in self.kg.graph else -1,
                **{k: g[k] for k in BASE_FEATURES},
                "skill_complexity": self.kg.graph.nodes[s].get("complexity", 0.5),
                "prerequisite_fulfilment": prereq_ok,
                "required_coverage_ratio": req_cov,
                "transfer_max_sim": max_sim, "transfer_top3_sim": top3, "transfer_weighted_sim": wsim,
                "transfer_hops_to_mastered": hop, "mastered_neighbor_count": nb_count,
                "skill_gap_alignment": _cos(e_s, e_gap),
                "emp_target_cosine": emp_tgt_cos, "emp_required_cosine": emp_req_cos,
                "unseen_skill_fraction": unseen_frac,
            }
            for k in range(self.dim):
                row[f"skill_emb_{k}"] = float(e_s[k])
                row[f"gap_emb_{k}"] = float(e_gap[k])
                row[f"emp_emb_{k}"] = float(e_emp[k])
            rows.append(row)
        return rows

    def build_dataset(self, employees_df: pd.DataFrame, emp_skills_df: pd.DataFrame) -> pd.DataFrame:
        by_emp = emp_skills_df.groupby("employee_id")
        all_rows: List[Dict[str, Any]] = []
        for _, emp in employees_df.iterrows():
            e_id, o_id = str(emp["employee_id"]), str(emp["occupation_id"])
            recs = by_emp.get_group(e_id).to_dict("records") if e_id in by_emp.groups else []
            all_rows.extend(self.build_employee_features(e_id, o_id, recs))
        return pd.DataFrame(all_rows)

    # -- column groups ----------------------------------------------------------------------
    def embedding_columns(self) -> List[str]:
        d = self.dim
        return [f"{p}_emb_{k}" for p in ("skill", "gap", "emp") for k in range(d)]

    @staticmethod
    def column_groups(dim: int) -> Dict[str, List[str]]:
        emb = [f"{p}_emb_{k}" for p in ("skill", "gap", "emp") for k in range(dim)]
        return {
            "base4": list(BASE_FEATURES),
            "structured_ext": BASE_FEATURES + EXTENDED_FEATURES,
            "structured_ext+transfer": BASE_FEATURES + EXTENDED_FEATURES + TRANSFER_FEATURES,
            "fused": BASE_FEATURES + EXTENDED_FEATURES + TRANSFER_FEATURES + FUSION_DIAGNOSTICS + emb,
        }
