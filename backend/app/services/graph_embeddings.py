"""
ESCO / occupation-skill knowledge-graph embedding pipeline.

Implements three unsupervised representation-learning approaches (pure NumPy + PyTorch,
no gensim / PyG dependency):

  * Node2Vec  - biased random walks (p, q) + skip-gram with negative sampling (baseline)
  * TransE    - translational relation model  h + r ~ t
  * GraphSAGE - 2-layer mean-aggregator encoder trained with link-prediction loss;
                inductive (can embed previously unseen skills from attributes + neighbours)

Embeddings are learned from graph structure only (never from employee data or labels),
so using them as features inside employee-grouped cross-validation does not leak targets.
All trainers are deterministic given a seed. Results are persisted in a versioned
`EmbeddingStore` (npz + JSON manifest keyed by method / dim / graph hash / params).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from backend.app.services.knowledge_graph import OccupationSkillKnowledgeGraph

logger = logging.getLogger(__name__)

EMBEDDING_PIPELINE_VERSION = "1.0.0"
SUPPORTED_METHODS = ("node2vec", "transe", "graphsage")
# Edge types that carry unique semantics (the others are reciprocal duplicates)
_CANONICAL_EDGE_TYPES = {"requires", "prerequisite_of", "related_to", "cluster_affinity"}


# --------------------------------------------------------------------------------------
# Graph snapshot
# --------------------------------------------------------------------------------------
@dataclass
class GraphData:
    """Immutable-ish numeric snapshot of the knowledge graph used by all embedders."""
    nodes: List[str]
    node_index: Dict[str, int]
    # Undirected weighted edge list (i, j, w), each pair once
    edges: List[Tuple[int, int, float]]
    # Typed directed triples (head, relation, tail) for TransE
    triples: List[Tuple[int, int, int]]
    relations: List[str]
    node_features: np.ndarray  # (N, F) attribute matrix (for GraphSAGE / unseen nodes)
    node_types: Dict[str, str]
    node_cluster: Dict[str, int]

    @property
    def n(self) -> int:
        return len(self.nodes)

    def graph_hash(self) -> str:
        h = hashlib.sha256()
        for i, j, w in sorted(self.edges):
            h.update(f"{self.nodes[i]}|{self.nodes[j]}|{w:.4f};".encode())
        return h.hexdigest()[:10]

    def adjacency(self, weighted: bool = True) -> np.ndarray:
        a = np.zeros((self.n, self.n), dtype=np.float64)
        for i, j, w in self.edges:
            val = w if weighted else 1.0
            a[i, j] = val
            a[j, i] = val
        return a

    @classmethod
    def from_kg(
        cls,
        kg: OccupationSkillKnowledgeGraph,
        drop_pairs: Optional[Set[Tuple[str, str]]] = None,
        exclude_nodes: Optional[Set[str]] = None,
    ) -> "GraphData":
        """
        Builds a snapshot. `drop_pairs` (unordered node pairs) are removed - used for
        held-out link prediction; `exclude_nodes` are removed entirely (unseen-skill tests).
        """
        drop = {frozenset(p) for p in (drop_pairs or set())}
        excl = set(exclude_nodes or set())
        all_nodes = sorted(kg.graph.nodes())
        nodes = [n for n in all_nodes if n not in excl]
        idx = {n: i for i, n in enumerate(nodes)}

        pair_w: Dict[Tuple[int, int], float] = {}
        rel_names: List[str] = []
        triples: List[Tuple[int, int, int]] = []
        seen_triples: Set[Tuple[int, str, int]] = set()
        for u, v, d in kg.graph.edges(data=True):
            if u not in idx or v not in idx:
                continue
            if frozenset((u, v)) in drop:
                continue
            w = float(d.get("weight", 0.5))
            a, b = sorted((idx[u], idx[v]))
            pair_w[(a, b)] = max(pair_w.get((a, b), 0.0), w)
            et = str(d.get("edge_type", "related_to"))
            if et in _CANONICAL_EDGE_TYPES:
                if et not in rel_names:
                    rel_names.append(et)
                key = (idx[u], et, idx[v])
                rev = (idx[v], et, idx[u])
                # symmetric relations stored once
                if et in ("related_to", "cluster_affinity") and rev in seen_triples:
                    continue
                if key not in seen_triples:
                    seen_triples.add(key)
                    triples.append((idx[u], rel_names.index(et), idx[v]))
        edges = [(i, j, w) for (i, j), w in sorted(pair_w.items())]

        node_types: Dict[str, str] = {}
        node_cluster: Dict[str, int] = {}
        n_clusters = max([int(c) for c in kg.cluster_map.keys()] + [0]) + 1
        feats = np.zeros((len(nodes), 3 + 2 * n_clusters + 2), dtype=np.float64)
        for n in nodes:
            attrs = kg.graph.nodes[n]
            i = idx[n]
            t = str(attrs.get("node_type", "skill"))
            node_types[n] = t
            if t == "occupation":
                feats[i, 0] = 1.0
                pc = int(attrs.get("primary_cluster_id", 0))
                sc = int(attrs.get("secondary_cluster_id", 0))
                node_cluster[n] = pc
                feats[i, 3 + min(pc, n_clusters - 1)] = 1.0
                feats[i, 3 + n_clusters + min(sc, n_clusters - 1)] = 0.5
            else:
                feats[i, 1] = 1.0
                c = int(attrs.get("cluster_id", 0))
                node_cluster[n] = c
                feats[i, 3 + min(c, n_clusters - 1)] = 1.0
                feats[i, 2] = 1.0 if attrs.get("is_generic", False) else 0.0
                feats[i, -2] = float(attrs.get("complexity", 0.5))
        return cls(nodes, idx, edges, triples, rel_names, feats, node_types, node_cluster)


# --------------------------------------------------------------------------------------
# Versioned store
# --------------------------------------------------------------------------------------
@dataclass
class EmbeddingStore:
    """Dense vectors for skills & occupations with versioning and unseen-node handling."""
    vectors: Dict[str, np.ndarray]
    dim: int
    method: str
    seed: int
    params: Dict[str, Any]
    graph_hash: str
    node_cluster: Dict[str, int] = field(default_factory=dict)
    node_types: Dict[str, str] = field(default_factory=dict)
    neighbors: Dict[str, List[str]] = field(default_factory=dict)
    pipeline_version: str = EMBEDDING_PIPELINE_VERSION

    @property
    def version(self) -> str:
        p = hashlib.sha256(json.dumps(self.params, sort_keys=True, default=str).encode()).hexdigest()[:6]
        return f"emb-{self.method}-d{self.dim}-s{self.seed}-g{self.graph_hash}-p{p}-v{self.pipeline_version}"

    def has(self, node_id: str) -> bool:
        return node_id in self.vectors

    def _cluster_centroid(self, cluster_id: int, node_type: Optional[str]) -> Optional[np.ndarray]:
        members = [
            v for n, v in self.vectors.items()
            if self.node_cluster.get(n) == cluster_id
            and (node_type is None or self.node_types.get(n) == node_type)
        ]
        return np.mean(members, axis=0) if members else None

    def get(
        self,
        node_id: str,
        neighbor_ids: Optional[Iterable[str]] = None,
        cluster_id: Optional[int] = None,
        node_type: Optional[str] = "skill",
    ) -> Tuple[np.ndarray, str]:
        """
        Returns (vector, provenance). Fallback chain for missing / unseen competencies:
        exact -> mean of known graph neighbours -> cluster centroid -> global mean -> zeros.
        """
        if node_id in self.vectors:
            return self.vectors[node_id], "exact"
        nbs = [n for n in (neighbor_ids or self.neighbors.get(node_id, [])) if n in self.vectors]
        if nbs:
            return np.mean([self.vectors[n] for n in nbs], axis=0), "neighbor_mean"
        if cluster_id is not None:
            c = self._cluster_centroid(int(cluster_id), node_type)
            if c is not None:
                return c, "cluster_centroid"
        if self.vectors:
            return np.mean(list(self.vectors.values()), axis=0), "global_mean"
        return np.zeros(self.dim), "zeros"

    def save(self, base_dir: Path) -> Path:
        out = Path(base_dir) / self.version
        out.mkdir(parents=True, exist_ok=True)
        ids = sorted(self.vectors)
        np.savez_compressed(out / "embeddings.npz", ids=np.array(ids), vectors=np.stack([self.vectors[i] for i in ids]))
        manifest = {
            "version": self.version, "pipeline_version": self.pipeline_version,
            "method": self.method, "dim": self.dim, "seed": self.seed, "params": self.params,
            "graph_hash": self.graph_hash, "num_nodes": len(ids),
            "node_cluster": self.node_cluster, "node_types": self.node_types, "neighbors": self.neighbors,
        }
        with open(out / "manifest.json", "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, default=str)
        return out

    @classmethod
    def load(cls, path: Path) -> "EmbeddingStore":
        path = Path(path)
        with open(path / "manifest.json", "r", encoding="utf-8") as f:
            m = json.load(f)
        z = np.load(path / "embeddings.npz", allow_pickle=False)
        vecs = {str(i): v for i, v in zip(z["ids"], z["vectors"])}
        return cls(
            vectors=vecs, dim=int(m["dim"]), method=m["method"], seed=int(m["seed"]),
            params=m["params"], graph_hash=m["graph_hash"],
            node_cluster={k: int(v) for k, v in m.get("node_cluster", {}).items()},
            node_types=m.get("node_types", {}), neighbors=m.get("neighbors", {}),
            pipeline_version=m.get("pipeline_version", EMBEDDING_PIPELINE_VERSION),
        )


def _neighbor_map(g: GraphData) -> Dict[str, List[str]]:
    nb: Dict[str, List[str]] = {n: [] for n in g.nodes}
    for i, j, _ in g.edges:
        nb[g.nodes[i]].append(g.nodes[j])
        nb[g.nodes[j]].append(g.nodes[i])
    return nb


def _make_store(g: GraphData, emb: np.ndarray, method: str, dim: int, seed: int, params: Dict[str, Any]) -> EmbeddingStore:
    emb = np.asarray(emb, dtype=np.float64)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = np.where(norms > 1e-9, emb / np.maximum(norms, 1e-9), 0.0)
    return EmbeddingStore(
        vectors={n: emb[i] for i, n in enumerate(g.nodes)},
        dim=dim, method=method, seed=seed, params=params, graph_hash=g.graph_hash(),
        node_cluster=dict(g.node_cluster), node_types=dict(g.node_types), neighbors=_neighbor_map(g),
    )


def _torch():
    import torch  # local import keeps module importable without torch for non-embedding code paths
    return torch


# --------------------------------------------------------------------------------------
# Node2Vec
# --------------------------------------------------------------------------------------
def train_node2vec(
    g: GraphData, dim: int = 16, walk_length: int = 30, num_walks: int = 20, window: int = 5,
    p: float = 1.0, q: float = 0.5, negatives: int = 5, epochs: int = 5, lr: float = 0.02,
    batch_size: int = 4096, seed: int = 42,
) -> EmbeddingStore:
    """Node2Vec: second-order biased walks + skip-gram negative sampling (torch)."""
    torch = _torch()
    rng = np.random.default_rng(seed)
    n = g.n
    nbrs: List[List[int]] = [[] for _ in range(n)]
    wts: List[List[float]] = [[] for _ in range(n)]
    for i, j, w in g.edges:
        nbrs[i].append(j); wts[i].append(w)
        nbrs[j].append(i); wts[j].append(w)
    nbr_sets = [set(x) for x in nbrs]

    walks: List[List[int]] = []
    for _ in range(num_walks):
        for start in rng.permutation(n):
            walk = [int(start)]
            if not nbrs[start]:
                walks.append(walk); continue
            while len(walk) < walk_length:
                cur = walk[-1]
                cand = nbrs[cur]
                if not cand:
                    break
                base = np.asarray(wts[cur], dtype=np.float64)
                if len(walk) == 1:
                    probs = base
                else:
                    prev = walk[-2]
                    bias = np.array([
                        1.0 / p if c == prev else (1.0 if c in nbr_sets[prev] else 1.0 / q) for c in cand
                    ])
                    probs = base * bias
                probs = probs / probs.sum()
                walk.append(int(cand[rng.choice(len(cand), p=probs)]))
            walks.append(walk)

    centers, contexts = [], []
    for walk in walks:
        for pos, c in enumerate(walk):
            lo, hi = max(0, pos - window), min(len(walk), pos + window + 1)
            for k in range(lo, hi):
                if k != pos:
                    centers.append(c); contexts.append(walk[k])
    centers_t = torch.tensor(centers, dtype=torch.long)
    contexts_t = torch.tensor(contexts, dtype=torch.long)

    torch.manual_seed(seed)
    in_emb = torch.nn.Parameter(torch.randn(n, dim) * (0.5 / dim))
    out_emb = torch.nn.Parameter(torch.zeros(n, dim))
    opt = torch.optim.Adam([in_emb, out_emb], lr=lr)
    gen = torch.Generator().manual_seed(seed)
    m = len(centers_t)
    for _ in range(epochs):
        perm = torch.randperm(m, generator=gen)
        for s in range(0, m, batch_size):
            b = perm[s:s + batch_size]
            c, o = centers_t[b], contexts_t[b]
            neg = torch.randint(0, n, (len(b), negatives), generator=gen)
            ce = in_emb[c]
            pos_score = (ce * out_emb[o]).sum(-1)
            neg_score = torch.bmm(out_emb[neg], ce.unsqueeze(-1)).squeeze(-1)
            loss = -(torch.nn.functional.logsigmoid(pos_score).mean() + torch.nn.functional.logsigmoid(-neg_score).sum(-1).mean())
            opt.zero_grad(); loss.backward(); opt.step()
    params = dict(walk_length=walk_length, num_walks=num_walks, window=window, p=p, q=q,
                  negatives=negatives, epochs=epochs, lr=lr)
    return _make_store(g, in_emb.detach().numpy(), "node2vec", dim, seed, params)


# --------------------------------------------------------------------------------------
# TransE
# --------------------------------------------------------------------------------------
def train_transe(
    g: GraphData, dim: int = 16, margin: float = 1.0, epochs: int = 200, lr: float = 0.02,
    batch_size: int = 512, seed: int = 42,
) -> EmbeddingStore:
    """TransE with margin ranking loss and unit-norm entity constraint."""
    torch = _torch()
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    n, r = g.n, max(1, len(g.relations))
    trip = torch.tensor(g.triples if g.triples else [(0, 0, 0)], dtype=torch.long)
    ent = torch.nn.Parameter(torch.nn.functional.normalize(torch.randn(n, dim), dim=-1))
    rel = torch.nn.Parameter(torch.nn.functional.normalize(torch.randn(r, dim), dim=-1))
    opt = torch.optim.Adam([ent, rel], lr=lr)
    m = len(trip)
    for _ in range(epochs):
        perm = torch.randperm(m, generator=gen)
        for s in range(0, m, batch_size):
            b = trip[perm[s:s + batch_size]]
            h, ri, t = b[:, 0], b[:, 1], b[:, 2]
            corrupt_head = torch.rand(len(b), generator=gen) < 0.5
            rnd = torch.randint(0, n, (len(b),), generator=gen)
            hn = torch.where(corrupt_head, rnd, h)
            tn = torch.where(corrupt_head, t, rnd)
            e = torch.nn.functional.normalize(ent, dim=-1)
            pos = (e[h] + rel[ri] - e[t]).norm(dim=-1)
            neg = (e[hn] + rel[ri] - e[tn]).norm(dim=-1)
            loss = torch.relu(margin + pos - neg).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    final = torch.nn.functional.normalize(ent.detach(), dim=-1).numpy()
    store = _make_store(g, final, "transe", dim, seed, dict(margin=margin, epochs=epochs, lr=lr))
    store.params["relation_vectors"] = {
        name: [round(float(x), 6) for x in rel.detach().numpy()[i]] for i, name in enumerate(g.relations)
    }
    return store


def transe_score(store: EmbeddingStore, head: str, relation: str, tail: str) -> float:
    """Plausibility of (head, relation, tail): negative L2 distance ||h + r - t||."""
    rv = np.asarray(store.params["relation_vectors"][relation])
    return -float(np.linalg.norm(store.vectors[head] + rv - store.vectors[tail]))


# --------------------------------------------------------------------------------------
# GraphSAGE (mean aggregator, unsupervised link-prediction loss)
# --------------------------------------------------------------------------------------
class _SageModel:
    def __init__(self, in_dim: int, hidden: int, out_dim: int, seed: int):
        torch = _torch()
        torch.manual_seed(seed)
        self.torch = torch
        self.w1 = torch.nn.Linear(2 * in_dim, hidden)
        self.w2 = torch.nn.Linear(2 * hidden, out_dim)

    def parameters(self):
        return list(self.w1.parameters()) + list(self.w2.parameters())

    def forward(self, x, a_norm):
        t = self.torch
        h1 = t.relu(self.w1(t.cat([x, a_norm @ x], dim=-1)))
        return self.w2(t.cat([h1, a_norm @ h1], dim=-1)), h1


def train_graphsage(
    g: GraphData, dim: int = 16, hidden: int = 32, epochs: int = 300, lr: float = 0.01,
    negatives: int = 5, seed: int = 42,
) -> Tuple[EmbeddingStore, Dict[str, Any]]:
    """
    GraphSAGE encoder. Returns (store, inductive_state). Input features are node attributes
    (type, cluster, generic flag, complexity) so unseen skills can be embedded inductively.
    """
    torch = _torch()
    x = torch.tensor(g.node_features, dtype=torch.float32)
    adj = torch.tensor(g.adjacency(weighted=False), dtype=torch.float32)
    deg = adj.sum(1, keepdim=True).clamp(min=1.0)
    a_norm = adj / deg
    model = _SageModel(x.shape[1], hidden, dim, seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)
    pos = torch.tensor([(i, j) for i, j, _ in g.edges] or [(0, 0)], dtype=torch.long)
    n = g.n
    for _ in range(epochs):
        z, _ = model.forward(x, a_norm)
        z = torch.nn.functional.normalize(z, dim=-1)
        ps = (z[pos[:, 0]] * z[pos[:, 1]]).sum(-1) * 5.0
        neg_j = torch.randint(0, n, (len(pos), negatives), generator=gen)
        ns = (z[pos[:, 0]].unsqueeze(1) * z[neg_j]).sum(-1) * 5.0
        loss = -(torch.nn.functional.logsigmoid(ps).mean() + torch.nn.functional.logsigmoid(-ns).mean())
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        z, h1 = model.forward(x, a_norm)
    store = _make_store(g, z.numpy(), "graphsage", dim, seed, dict(hidden=hidden, epochs=epochs, lr=lr, negatives=negatives))
    state = {"model": model, "x": x, "h1": h1, "nodes": g.nodes, "idx": g.node_index, "n_feat": x.shape[1]}
    return store, state


def graphsage_embed_unseen(
    state: Dict[str, Any], features: np.ndarray, neighbor_ids: Sequence[str]
) -> np.ndarray:
    """Inductive inference for a previously unseen node from attributes + known neighbours."""
    torch = state["model"].torch
    nb_idx = [state["idx"][n] for n in neighbor_ids if n in state["idx"]]
    xf = torch.tensor(features, dtype=torch.float32).unsqueeze(0)
    if nb_idx:
        nx_mean = state["x"][nb_idx].mean(0, keepdim=True)
        nh_mean = state["h1"][nb_idx].mean(0, keepdim=True)
    else:
        nx_mean = torch.zeros_like(xf)
        nh_mean = torch.zeros(1, state["h1"].shape[1])
    with torch.no_grad():
        h1 = torch.relu(state["model"].w1(torch.cat([xf, nx_mean], dim=-1)))
        z = state["model"].w2(torch.cat([h1, nh_mean], dim=-1))
        z = torch.nn.functional.normalize(z, dim=-1)
    return z.squeeze(0).numpy()


# --------------------------------------------------------------------------------------
# Unified entry point & embedding quality evaluation
# --------------------------------------------------------------------------------------
def train_embeddings(g: GraphData, method: str, dim: int = 16, seed: int = 42, **kwargs) -> EmbeddingStore:
    method = method.lower()
    if method == "node2vec":
        return train_node2vec(g, dim=dim, seed=seed, **kwargs)
    if method == "transe":
        return train_transe(g, dim=dim, seed=seed, **kwargs)
    if method == "graphsage":
        return train_graphsage(g, dim=dim, seed=seed, **kwargs)[0]
    raise ValueError(f"Unsupported embedding method '{method}'. Choose from {SUPPORTED_METHODS}.")


def _auc(pos: Sequence[float], neg: Sequence[float]) -> float:
    from sklearn.metrics import roc_auc_score
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    return float(roc_auc_score(y, np.r_[pos, neg]))


def evaluate_link_prediction(
    kg: OccupationSkillKnowledgeGraph, method: str, dim: int = 16, holdout_frac: float = 0.15,
    seed: int = 42, **kwargs,
) -> Dict[str, Any]:
    """
    Held-out occupation->skill 'requires' link prediction. A random fraction of requirement
    edges is removed before training; AUC measures whether held-out true pairs score above
    random non-edges. Also reports cluster purity (nearest-neighbour same-cluster rate).
    """
    rng = np.random.default_rng(seed)
    req_pairs = sorted((o, s) for o, skills in kg.occ_required_skills.items() for s in skills)
    k = max(1, int(len(req_pairs) * holdout_frac))
    held = [req_pairs[i] for i in rng.choice(len(req_pairs), size=k, replace=False)]
    held_set = set(held)
    g = GraphData.from_kg(kg, drop_pairs=held_set)
    store = train_embeddings(g, method, dim=dim, seed=seed, **kwargs)

    all_skills = sorted(kg.skill_ids)
    occs = sorted(kg.occupation_ids)
    full_pairs = set(req_pairs)
    neg_pairs: List[Tuple[str, str]] = []
    while len(neg_pairs) < k:
        o, s = occs[int(rng.integers(len(occs)))], all_skills[int(rng.integers(len(all_skills)))]
        if (o, s) not in full_pairs:
            neg_pairs.append((o, s))

    if method == "transe":
        pos_scores = [transe_score(store, o, "requires", s) for o, s in held]
        neg_scores = [transe_score(store, o, "requires", s) for o, s in neg_pairs]
    else:
        pos_scores = [float(store.vectors[o] @ store.vectors[s]) for o, s in held]
        neg_scores = [float(store.vectors[o] @ store.vectors[s]) for o, s in neg_pairs]

    # Cluster purity of skill nearest neighbours
    sk = [s for s in all_skills if s in store.vectors]
    mat = np.stack([store.vectors[s] for s in sk])
    sim = mat @ mat.T
    np.fill_diagonal(sim, -9)
    nn = sim.argmax(1)
    purity = float(np.mean([kg.get_skill_cluster(sk[i]) == kg.get_skill_cluster(sk[j]) for i, j in enumerate(nn)]))
    return {
        "method": method, "dim": dim, "embedding_version": store.version,
        "heldout_edges": k, "link_prediction_auc": round(_auc(pos_scores, neg_scores), 4),
        "skill_nn_cluster_purity": round(purity, 4),
    }
