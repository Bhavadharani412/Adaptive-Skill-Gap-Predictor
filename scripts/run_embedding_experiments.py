import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.app.core.config import settings
from backend.app.services.embedding_classifier import (
    MODEL_NAMES, groupkfold_benchmark, label_phase7, label_transfer_difficulty,
    leave_cluster_out_benchmark, paired_fold_test,
)
from backend.app.services.embedding_features import EmbeddingFeatureBuilder
from backend.app.services.graph_embeddings import (
    SUPPORTED_METHODS, EmbeddingStore, GraphData, evaluate_link_prediction, train_embeddings,
)
from backend.app.services.knowledge_graph import OccupationSkillKnowledgeGraph


def identical_gap_demo(kg, builder):
    """Two employees with the SAME binary gap on a target skill but different transferable background."""
    occ = "OCC-016"  # Frontend Engineer (cluster 3)
    req = kg.get_required_skills(occ)
    target = max(req, key=req.get)
    tgt_cluster = kg.get_skill_cluster(target)
    others = [s for s in req if s != target]
    base = [{"skill_id": s, "state": "mastered", "assessment_score": 0.9} for s in others[:6]]
    same_cluster = [s for s in kg.get_cluster_skills(tgt_cluster) if s not in req][:4]
    far_cluster = [s for s in kg.get_cluster_skills((tgt_cluster + 4) % 8) if s not in req][:4]
    emp_a = base + [{"skill_id": s, "state": "mastered", "assessment_score": 0.9} for s in same_cluster]
    emp_b = base + [{"skill_id": s, "state": "mastered", "assessment_score": 0.9} for s in far_cluster]
    ra = {r["skill_id"]: r for r in builder.build_employee_features("A", occ, emp_a)}
    rb = {r["skill_id"]: r for r in builder.build_employee_features("B", occ, emp_b)}
    shared_gaps = sorted(set(ra) & set(rb))
    cols = ["transfer_max_sim", "transfer_top3_sim", "transfer_weighted_sim", "transfer_hops_to_mastered", "skill_gap_alignment", "emp_required_cosine"]
    return {
        "occupation": occ, "target_skill": target, "identical_binary_gap": bool(set(ra) == set(rb)),
        "num_shared_gap_skills": len(shared_gaps),
        "binary_features_identical": bool(all(
            all(ra[s][k] == rb[s][k] for k in ("relevance_weight", "is_generic", "cluster_coverage")) for s in shared_gaps
        )),
        "employee_A_transferable_background": "same-cluster adjacent skills",
        "employee_B_transferable_background": "distant-cluster skills",
        "target_skill_features": {
            "A": {k: round(float(ra[target][k]), 4) for k in cols if target in ra},
            "B": {k: round(float(rb[target][k]), 4) for k in cols if target in rb},
        } if target in ra and target in rb else None,
        "mean_feature_gap_over_shared_gaps": {
            k: round(float(np.mean([ra[s][k] - rb[s][k] for s in shared_gaps])), 4) for k in cols
        },
    }


def main():
    ap = argparse.ArgumentParser(description="Graph-embedding feature fusion experiments.")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--dim", type=int, default=16)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 101, 202])
    ap.add_argument("--primary-method", default=None, choices=list(SUPPORTED_METHODS) + [None],
                    help="Embedding used for the full grid; default = best by LightGBM F1 on transfer target")
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    data_dir = Path(args.data_dir) if args.data_dir else settings.DATA_SYNTHETIC_DIR
    out_path = Path(args.output) if args.output else settings.EXPERIMENTS_DIR / "results" / "embedding_experiment_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    emb_dir = settings.MODELS_DIR / "embeddings"

    kg = OccupationSkillKnowledgeGraph()
    kg.build_from_directory(data_dir)
    emp_df = pd.read_csv(data_dir / "employees.csv")
    es_df = pd.read_csv(data_dir / "employee_skills.csv")
    graph = GraphData.from_kg(kg)
    results = {"data_dir": str(data_dir), "embedding_dim": args.dim, "seeds": args.seeds}

    print("\n--- 1. Embedding quality (held-out occupation->skill link prediction) ---")
    stores, quality = {}, {}
    for m in SUPPORTED_METHODS:
        t = time.time()
        quality[m] = evaluate_link_prediction(kg, m, dim=args.dim)
        stores[m] = train_embeddings(graph, m, dim=args.dim)
        path = stores[m].save(emb_dir)
        quality[m]["artifact"] = str(path.relative_to(settings.BASE_DIR)).replace("\\", "/")
        print(f"  {m:10s} AUC={quality[m]['link_prediction_auc']} purity={quality[m]['skill_nn_cluster_purity']} ({time.time()-t:.0f}s)")
    results["embedding_quality"] = quality

    def dataset(method):
        b = EmbeddingFeatureBuilder(kg, stores[method])
        df = b.build_dataset(emp_df, es_df)
        return b, df

    print("\n--- 2. Embedding method comparison (LightGBM, fused features) ---")
    targets_cache, method_cmp = {}, {}
    for m in SUPPORTED_METHODS:
        b, df = dataset(m)
        if "y" not in targets_cache:
            targets_cache["y"] = {"phase7_outcome": label_phase7(kg, df),
                                  "transfer_difficulty": label_transfer_difficulty(kg, df, es_df)}
        groups = df["employee_id"].to_numpy()
        cols = EmbeddingFeatureBuilder.column_groups(args.dim)["fused"]
        method_cmp[m] = {t: groupkfold_benchmark(df[cols], y, groups, ["lightgbm"], args.seeds)["lightgbm"]
                         for t, y in targets_cache["y"].items()}
        print(f"  {m:10s} phase7 F1={method_cmp[m]['phase7_outcome']['f1']['mean']}  transfer F1={method_cmp[m]['transfer_difficulty']['f1']['mean']}")
    results["embedding_method_comparison"] = method_cmp
    primary = args.primary_method or max(method_cmp, key=lambda k: method_cmp[k]["transfer_difficulty"]["f1"]["mean"])
    results["primary_method"] = primary
    print(f"\nPrimary embedding for full grid: {primary} ({stores[primary].version})")
    results["primary_embedding_version"] = stores[primary].version

    builder, df = dataset(primary)
    y_all = targets_cache["y"]
    groups = df["employee_id"].to_numpy()
    clusters = df["occupation_cluster"].to_numpy()
    groups_cols = EmbeddingFeatureBuilder.column_groups(args.dim)
    results["label_prevalence"] = {t: round(float(y.mean()), 4) for t, y in y_all.items()}
    results["num_gap_rows"] = int(len(df))

    print("\n--- 3. Model x feature-set grid (GroupKFold by employee, 5 folds x seeds) ---")
    grid = {}
    for t, y in y_all.items():
        grid[t] = {}
        for gname, cols in groups_cols.items():
            res = groupkfold_benchmark(df[cols], y, groups, MODEL_NAMES, args.seeds)
            grid[t][gname] = res
            line = "  ".join(f"{m[:6]}={res[m]['f1']['mean']:.3f}/{res[m]['roc_auc']['mean']:.3f}" for m in MODEL_NAMES)
            print(f"  [{t[:8]}|{gname[:22]:22s}] F1/AUC: {line}")
    results["groupkfold_grid"] = grid

    results["fused_vs_base4_paired_tests"] = {
        t: {m: paired_fold_test(grid[t]["base4"][m]["_f1_per_fold"], grid[t]["fused"][m]["_f1_per_fold"]) for m in MODEL_NAMES}
        for t in y_all
    }
    results["fused_vs_structured_ext_paired_tests"] = {
        t: {m: paired_fold_test(grid[t]["structured_ext"][m]["_f1_per_fold"], grid[t]["fused"][m]["_f1_per_fold"]) for m in MODEL_NAMES}
        for t in y_all
    }

    print("\n--- 4. Generalization across occupation groups (leave-one-cluster-out) ---")
    loco = {}
    for t, y in y_all.items():
        loco[t] = {}
        for gname in ("base4", "structured_ext", "fused"):
            loco[t][gname] = leave_cluster_out_benchmark(df[groups_cols[gname]], y, clusters, MODEL_NAMES)
            line = "  ".join(f"{m[:6]}={loco[t][gname][m]['mean']['f1']:.3f}" for m in MODEL_NAMES)
            print(f"  [{t[:8]}|{gname:14s}] mean F1: {line}")
    results["leave_cluster_out"] = loco

    print("\n--- 5. Identical-binary-gap discrimination ---")
    results["identical_binary_gap_demo"] = identical_gap_demo(kg, builder)
    print(json.dumps(results["identical_binary_gap_demo"]["mean_feature_gap_over_shared_gaps"], indent=2))

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to {out_path}\n")


if __name__ == "__main__":
    main()
