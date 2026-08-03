"""
train.py

Trains the heterogeneous GraphSAGE model with a BPR (Bayesian Personalized
Ranking) loss: for each (user, clicked article, K non-clicked articles from
the same impression) triple, push the clicked article's score above each
non-clicked article's score.

Full-batch message passing (recompute all node embeddings each step) is used
since MINDsmall's graph comfortably fits in memory/CPU. For MINDlarge, switch
to torch_geometric.loader.NeighborLoader for mini-batch sampling instead --
noted as a follow-up, not needed to get a working MVP.
"""

import argparse
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from model import HeteroGraphSAGE

MESSAGE_PASSING_EDGE_TYPES = [
    ("user", "clicks", "article"),
    ("article", "rev_clicks", "user"),
    ("article", "mentions", "entity"),
    ("entity", "rev_mentions", "article"),
]


class TripleDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        u, pos, negs = self.samples[idx]
        return u, pos, negs


def collate(batch):
    users = torch.tensor([b[0] for b in batch], dtype=torch.long)
    pos = torch.tensor([b[1] for b in batch], dtype=torch.long)
    negs = torch.tensor([b[2] for b in batch], dtype=torch.long)  # (batch, K)
    return users, pos, negs


def bpr_loss(pos_scores: torch.Tensor, neg_scores: torch.Tensor) -> torch.Tensor:
    """pos_scores: (batch,)  neg_scores: (batch, K)"""
    diff = pos_scores.unsqueeze(1) - neg_scores  # (batch, K)
    return -F.logsigmoid(diff).mean()


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph", required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--out_dim", type=int, default=64)
    parser.add_argument("--attention_on_user", action="store_true",
                         help="Use GATConv (learned attention) instead of SAGEConv (uniform "
                              "mean) for the article->user aggregation edge only. Ablation "
                              "to test whether attention beats uniform averaging for user "
                              "representation -- see model.py docstring.")
    parser.add_argument("--checkpoint_dir", default="checkpoints")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    set_seed()
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    device = torch.device(args.device)
    data = torch.load(args.graph, weights_only=False).to(device)

    num_users = data["user"].num_nodes
    article_in_dim = data["article"].x.shape[1]
    entity_in_dim = data["entity"].x.shape[1]

    model = HeteroGraphSAGE(
        num_users=num_users,
        article_in_dim=article_in_dim,
        entity_in_dim=entity_in_dim,
        hidden_dim=args.hidden_dim,
        out_dim=args.out_dim,
        edge_types=MESSAGE_PASSING_EDGE_TYPES,
        attention_on_user=args.attention_on_user,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    dataset = TripleDataset(data.train_samples)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate
    )

    print(f"Training on {len(dataset)} triples, {num_users} users, "
          f"{data['article'].x.shape[0]} articles, {data['entity'].x.shape[0]} entities")

    best_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for users, pos, negs in loader:
            users, pos, negs = users.to(device), pos.to(device), negs.to(device)

            optimizer.zero_grad()
            x_dict = model(data)  # recompute embeddings each step (full-batch GNN)

            user_emb = x_dict["user"][users]                     # (batch, out_dim)
            pos_emb = x_dict["article"][pos]                     # (batch, out_dim)
            neg_emb = x_dict["article"][negs]                    # (batch, K, out_dim)

            pos_scores = model.score(user_emb, pos_emb)                       # (batch,)
            neg_scores = model.score(user_emb.unsqueeze(1), neg_emb)          # (batch, K)

            loss = bpr_loss(pos_scores, neg_scores)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * users.size(0)

        avg_loss = total_loss / len(dataset)
        print(f"Epoch {epoch:02d} | BPR loss: {avg_loss:.4f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(
                {"model_state": model.state_dict(), "args": vars(args)},
                os.path.join(args.checkpoint_dir, "best.pt"),
            )

    print(f"Done. Best checkpoint saved to {args.checkpoint_dir}/best.pt")


if __name__ == "__main__":
    main()
