"""
export_embeddings.py

Runs once, locally, where torch/torch_geometric are already installed.
Loads the trained graph + checkpoint, does a single forward pass, and
exports lightweight artifacts (plain .npy arrays + .json metadata) that
the deployed app can serve from -- without needing torch, torch_geometric,
or the full graph object at request time.

This is the same "batch-compute embeddings, serve via lightweight lookup"
pattern used in production recommenders: expensive GNN inference happens
once, offline; serving is just an embedding lookup + dot product.

Usage:
    python3 export_embeddings.py --graph graph_cache.pt --checkpoint checkpoints_attention/best.pt --mind_dir data/MINDsmall_train/MINDsmall_train --out_dir artifacts
"""

import argparse
import json
import os

import numpy as np
import torch

from build_graph import load_news
from model import HeteroGraphSAGE
from train import MESSAGE_PASSING_EDGE_TYPES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--mind_dir", required=True, help="Same train dir used to build the graph, for article titles/categories")
    parser.add_argument("--out_dir", default="artifacts")
    parser.add_argument("--num_sample_users", type=int, default=20)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    data = torch.load(args.graph, weights_only=False)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)

    model = HeteroGraphSAGE(
        num_users=data["user"].num_nodes,
        article_in_dim=data["article"].x.shape[1],
        entity_in_dim=data["entity"].x.shape[1],
        hidden_dim=ckpt["args"]["hidden_dim"],
        out_dim=ckpt["args"]["out_dim"],
        edge_types=MESSAGE_PASSING_EDGE_TYPES,
        attention_on_user=ckpt["args"].get("attention_on_user", False),
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    print("Running forward pass to compute final embeddings...")
    with torch.no_grad():
        x_dict = model(data)
    article_embs = x_dict["article"].numpy().astype(np.float32)
    user_embs = x_dict["user"].numpy().astype(np.float32)

    print(f"Article embeddings: {article_embs.shape}")
    print(f"User embeddings:    {user_embs.shape}")

    np.save(os.path.join(args.out_dir, "article_embeddings.npy"), article_embs)
    np.save(os.path.join(args.out_dir, "user_embeddings.npy"), user_embs)

    # id maps: idx -> original id (json keys must be strings, so store as lists)
    idx_to_news_id = [None] * len(data.news_id_to_idx)
    for nid, idx in data.news_id_to_idx.items():
        idx_to_news_id[idx] = nid
    idx_to_user_id = [None] * len(data.user_id_to_idx)
    for uid, idx in data.user_id_to_idx.items():
        idx_to_user_id[idx] = uid

    with open(os.path.join(args.out_dir, "idx_to_news_id.json"), "w") as f:
        json.dump(idx_to_news_id, f)
    with open(os.path.join(args.out_dir, "idx_to_user_id.json"), "w") as f:
        json.dump(idx_to_user_id, f)

    # Article metadata (title/category) for display in the demo UI.
    print("Loading article metadata (titles, categories) ...")
    news_df = load_news(args.mind_dir)
    news_df = news_df.set_index("news_id")
    articles_meta = {}
    for nid in data.news_id_to_idx:
        if nid in news_df.index:
            row = news_df.loc[nid]
            articles_meta[nid] = {
                "title": row["title"],
                "category": row["category"],
                "subcategory": row["subcategory"],
            }
    with open(os.path.join(args.out_dir, "articles_meta.json"), "w") as f:
        json.dump(articles_meta, f)

    # A handful of sample warm users with enough history to make a good demo,
    # so the app has something to show in a "try a real user" dropdown.
    print("Selecting sample users for the demo dropdown ...")
    user_click_counts = {}
    ua_edge = data["user", "clicks", "article"].edge_index
    for u_idx in ua_edge[0].tolist():
        user_click_counts[u_idx] = user_click_counts.get(u_idx, 0) + 1

    # Prefer users with a moderate history (5-15 clicks) -- enough to be
    # interesting, not so much the demo list is unreadable.
    candidates = [u for u, c in user_click_counts.items() if 5 <= c <= 15]
    sample_user_idxs = candidates[: args.num_sample_users] if candidates else list(user_click_counts.keys())[: args.num_sample_users]

    sample_users = []
    for u_idx in sample_user_idxs:
        clicked_article_idxs = ua_edge[1][ua_edge[0] == u_idx].tolist()
        titles = [
            articles_meta.get(idx_to_news_id[a_idx], {}).get("title", "(untitled)")
            for a_idx in clicked_article_idxs[:5]
        ]
        sample_users.append({
            "user_idx": u_idx,
            "user_id": idx_to_user_id[u_idx],
            "num_clicks": len(clicked_article_idxs),
            "sample_history_titles": titles,
        })
    with open(os.path.join(args.out_dir, "sample_users.json"), "w") as f:
        json.dump(sample_users, f)

    print(f"\nDone. Artifacts written to {args.out_dir}/:")
    for fname in os.listdir(args.out_dir):
        path = os.path.join(args.out_dir, fname)
        print(f"  {fname}  ({os.path.getsize(path) / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
