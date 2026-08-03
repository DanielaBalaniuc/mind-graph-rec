"""
evaluate_inductive.py

Extends evaluate.py to handle cold-start users: users in the dev set who
never appeared in the training graph get an on-the-fly embedding computed
as the mean of their reading-history articles' (already-trained) GNN
embeddings, rather than being skipped entirely.

Reports metrics separately for "warm" (seen during training) and "cold"
(never seen) users, plus an overall combined number -- so you can see
directly how much this recovers versus evaluate.py's warm-only numbers.

Fallback chain per user:
  1. Warm user -> use their trained embedding directly (same as evaluate.py).
  2. Cold user with >=1 history article that exists in the training graph
     -> mean-pool those articles' GNN embeddings.
  3. Cold user with no usable history at all -> fall back to the mean
     embedding across all articles (a "typical article" prior -- weak,
     but better than skipping the impression entirely, and it's reported
     separately so it doesn't quietly inflate the cold-user numbers).

Usage:
    python3 evaluate_inductive.py --graph graph_cache.pt --checkpoint checkpoints/best.pt --dev_dir data/MINDsmall_dev/MINDsmall_dev
"""

import argparse

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from build_graph import load_behaviors, parse_impressions
from evaluate import dcg_at_k, ndcg_at_k, mrr
from model import HeteroGraphSAGE
from train import MESSAGE_PASSING_EDGE_TYPES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dev_dir", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    data = torch.load(args.graph, weights_only=False).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = HeteroGraphSAGE(
        num_users=data["user"].num_nodes,
        article_in_dim=data["article"].x.shape[1],
        entity_in_dim=data["entity"].x.shape[1],
        hidden_dim=ckpt["args"]["hidden_dim"],
        out_dim=ckpt["args"]["out_dim"],
        edge_types=MESSAGE_PASSING_EDGE_TYPES,
        attention_on_user=ckpt["args"].get("attention_on_user", False),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    with torch.no_grad():
        x_dict = model(data)
    user_embs = x_dict["user"]
    article_embs = x_dict["article"]
    global_mean_article_emb = article_embs.mean(dim=0)  # last-resort prior

    dev_behaviors = load_behaviors(args.dev_dir)

    # Separate metric buckets so cold-user recovery is visible, not hidden
    # inside one blended average.
    buckets = {"warm": {"auc": [], "mrr": [], "ndcg5": [], "ndcg10": []},
               "cold": {"auc": [], "mrr": [], "ndcg5": [], "ndcg10": []}}
    cold_fallback_used = {"history": 0, "global_mean": 0}

    for _, row in dev_behaviors.iterrows():
        pairs = parse_impressions(row["impressions"])
        cand_idxs, labels = [], []
        for nid, label in pairs:
            a_idx = data.news_id_to_idx.get(nid)
            if a_idx is not None:
                cand_idxs.append(a_idx)
                labels.append(label)

        if len(cand_idxs) < 2 or sum(labels) == 0 or sum(labels) == len(labels):
            continue  # AUC/nDCG undefined without both a positive and a negative

        u_idx = data.user_id_to_idx.get(row["user_id"])
        if u_idx is not None:
            cohort = "warm"
            with torch.no_grad():
                u_emb = user_embs[u_idx].unsqueeze(0)
        else:
            cohort = "cold"
            history = row["history"].split(" ") if row["history"] else []
            hist_idxs = [data.news_id_to_idx[nid] for nid in history if nid in data.news_id_to_idx]
            with torch.no_grad():
                if hist_idxs:
                    u_emb = article_embs[torch.tensor(hist_idxs)].mean(dim=0, keepdim=True)
                    cold_fallback_used["history"] += 1
                else:
                    u_emb = global_mean_article_emb.unsqueeze(0)
                    cold_fallback_used["global_mean"] += 1

        with torch.no_grad():
            c_emb = article_embs[torch.tensor(cand_idxs)]
            scores = model.score(u_emb, c_emb).cpu().numpy()

        labels_arr = np.array(labels)
        buckets[cohort]["auc"].append(roc_auc_score(labels_arr, scores))
        buckets[cohort]["mrr"].append(mrr(scores, labels_arr))
        buckets[cohort]["ndcg5"].append(ndcg_at_k(scores, labels_arr, 5))
        buckets[cohort]["ndcg10"].append(ndcg_at_k(scores, labels_arr, 10))

    def report(name, d):
        n = len(d["auc"])
        if n == 0:
            print(f"{name}: no evaluable impressions")
            return
        print(f"{name} (n={n})")
        print(f"  AUC:     {np.mean(d['auc']):.4f}")
        print(f"  MRR:     {np.mean(d['mrr']):.4f}")
        print(f"  nDCG@5:  {np.mean(d['ndcg5']):.4f}")
        print(f"  nDCG@10: {np.mean(d['ndcg10']):.4f}")

    print("=== Warm users (seen during training, same as evaluate.py) ===")
    report("Warm", buckets["warm"])
    print()
    print("=== Cold users (inductive mean-pooled fallback) ===")
    report("Cold", buckets["cold"])
    print(f"  (of which: {cold_fallback_used['history']} used history mean-pooling, "
          f"{cold_fallback_used['global_mean']} used the global-mean fallback "
          f"with zero usable history)")
    print()

    combined = {
        k: buckets["warm"][k] + buckets["cold"][k] for k in ["auc", "mrr", "ndcg5", "ndcg10"]
    }
    print("=== Combined (all evaluable impressions) ===")
    report("Combined", combined)


if __name__ == "__main__":
    main()
