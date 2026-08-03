"""
check_candidate_stats.py

Compares candidate-list length and positive/negative composition between
"warm" (user seen in training) and "cold" (user not seen) dev impressions.
This rules in/out whether the near-parity between warm and cold metrics in
evaluate_inductive.py is a real finding or an artifact of the two buckets
having systematically different impression shapes (e.g. cold impressions
having fewer candidates, which tends to inflate AUC/MRR/nDCG on average).

Usage:
    python3 check_candidate_stats.py --graph graph_cache.pt --dev_dir data/MINDsmall_dev/MINDsmall_dev
"""

import argparse

import numpy as np
import torch

from build_graph import load_behaviors, parse_impressions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph", required=True)
    parser.add_argument("--dev_dir", required=True)
    args = parser.parse_args()

    data = torch.load(args.graph, weights_only=False)
    dev_behaviors = load_behaviors(args.dev_dir)

    stats = {
        "warm": {"n_candidates": [], "n_positive": [], "pos_ratio": []},
        "cold": {"n_candidates": [], "n_positive": [], "pos_ratio": []},
    }

    for _, row in dev_behaviors.iterrows():
        pairs = parse_impressions(row["impressions"])
        cand_idxs, labels = [], []
        for nid, label in pairs:
            a_idx = data.news_id_to_idx.get(nid)
            if a_idx is not None:
                cand_idxs.append(a_idx)
                labels.append(label)

        if len(cand_idxs) < 2 or sum(labels) == 0 or sum(labels) == len(labels):
            continue  # same evaluability filter as evaluate.py / evaluate_inductive.py

        cohort = "warm" if row["user_id"] in data.user_id_to_idx else "cold"
        n_cand = len(cand_idxs)
        n_pos = sum(labels)

        stats[cohort]["n_candidates"].append(n_cand)
        stats[cohort]["n_positive"].append(n_pos)
        stats[cohort]["pos_ratio"].append(n_pos / n_cand)

    def report(name, d):
        n = len(d["n_candidates"])
        print(f"{name} (n={n})")
        print(f"  candidates per impression: mean={np.mean(d['n_candidates']):.2f}  "
              f"median={np.median(d['n_candidates']):.1f}  std={np.std(d['n_candidates']):.2f}")
        print(f"  positives per impression:  mean={np.mean(d['n_positive']):.2f}  "
              f"median={np.median(d['n_positive']):.1f}")
        print(f"  positive ratio:            mean={np.mean(d['pos_ratio']):.4f}")
        print()

    report("Warm", stats["warm"])
    report("Cold", stats["cold"])


if __name__ == "__main__":
    main()
