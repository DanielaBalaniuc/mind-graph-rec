"""
evaluate.py

Evaluates the trained model on a MIND dev/valid split using the dataset's
real impression lists (each impression = one positive + many negatives that
were actually shown to that user). Reports AUC, MRR, nDCG@5, nDCG@10 --
the standard metrics used to benchmark on MIND (comparable to published
NRMS / NAML / LSTUR numbers if you want that comparison for your writeup).

Known limitation (documented, not hidden): this MVP evaluates transductively
-- users/articles in the dev set that never appeared in the training graph
are skipped, since they have no learned embedding yet. Handling that properly
(embedding brand-new articles inductively via a forward pass with their raw
features) is listed as a stretch goal in PROJECT_PLAN.md.
"""

import argparse

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from build_graph import load_behaviors, parse_impressions
from model import HeteroGraphSAGE
from train import MESSAGE_PASSING_EDGE_TYPES


def dcg_at_k(relevances: np.ndarray, k: int) -> float:
    relevances = relevances[:k]
    if relevances.size == 0:
        return 0.0
    discounts = np.log2(np.arange(2, relevances.size + 2))
    return float(np.sum(relevances / discounts))


def ndcg_at_k(scores: np.ndarray, labels: np.ndarray, k: int) -> float:
    order = np.argsort(-scores)
    ranked_labels = labels[order]
    ideal_labels = np.sort(labels)[::-1]
    dcg = dcg_at_k(ranked_labels, k)
    idcg = dcg_at_k(ideal_labels, k)
    return dcg / idcg if idcg > 0 else 0.0


def mrr(scores: np.ndarray, labels: np.ndarray) -> float:
    order = np.argsort(-scores)
    ranked_labels = labels[order]
    hits = np.where(ranked_labels == 1)[0]
    if hits.size == 0:
        return 0.0
    return float(1.0 / (hits[0] + 1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph", required=True, help="Training graph_cache.pt (for node embeddings + id maps)")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dev_dir", required=True, help="Path to MIND dev/valid split directory (contains behaviors.tsv)")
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

    dev_behaviors = load_behaviors(args.dev_dir)

    aucs, mrrs, ndcg5s, ndcg10s = [], [], [], []
    skipped = 0

    for _, row in dev_behaviors.iterrows():
        u_idx = data.user_id_to_idx.get(row["user_id"])
        if u_idx is None:
            skipped += 1
            continue

        pairs = parse_impressions(row["impressions"])
        cand_idxs, labels = [], []
        for nid, label in pairs:
            a_idx = data.news_id_to_idx.get(nid)
            if a_idx is not None:
                cand_idxs.append(a_idx)
                labels.append(label)

        if len(cand_idxs) < 2 or sum(labels) == 0 or sum(labels) == len(labels):
            continue  # AUC/nDCG undefined without both a positive and a negative

        with torch.no_grad():
            u_emb = user_embs[u_idx].unsqueeze(0)                       # (1, dim)
            c_emb = article_embs[torch.tensor(cand_idxs)]               # (num_cand, dim)
            scores = model.score(u_emb, c_emb).cpu().numpy()

        labels = np.array(labels)
        aucs.append(roc_auc_score(labels, scores))
        mrrs.append(mrr(scores, labels))
        ndcg5s.append(ndcg_at_k(scores, labels, 5))
        ndcg10s.append(ndcg_at_k(scores, labels, 10))

    print(f"Evaluated {len(aucs)} impressions (skipped {skipped} with unseen users)")
    print(f"AUC:     {np.mean(aucs):.4f}")
    print(f"MRR:     {np.mean(mrrs):.4f}")
    print(f"nDCG@5:  {np.mean(ndcg5s):.4f}")
    print(f"nDCG@10: {np.mean(ndcg10s):.4f}")


if __name__ == "__main__":
    main()
