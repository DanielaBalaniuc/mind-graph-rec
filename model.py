"""
model.py

Heterogeneous 2-layer GraphSAGE over (user, article, entity) nodes.

User nodes have no raw features (MIND doesn't give you user attributes),
so they get a trainable embedding table instead -- standard practice for
graph recommenders. Article and entity nodes start from real semantic
features (sentence-transformer title embeddings / MIND's pretrained
knowledge-graph entity embeddings) and are projected into the same
hidden space before message passing.

Ablation: attention_on_user
----------------------------
Part 1/2 of this project found that a user's trained embedding performed
almost identically to a naive mean-pool of their clicked articles'
embeddings -- suggesting most users don't have enough training edges for
the model to learn anything beyond "the average of what they clicked."

By default, a user's embedding is updated via SAGEConv, which aggregates
a UNIFORM MEAN over clicked-article neighbors. Setting
`attention_on_user=True` swaps *only* that one edge type,
(article, rev_clicks, user), to GATConv, which learns a per-neighbor
attention weight instead of averaging uniformly. Every other edge type
(user->article, article<->entity) is left as SAGEConv, so this is a
scoped, single-variable ablation: if attention doesn't help, that's
further evidence the bottleneck is per-user data volume, not the
aggregation function.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HeteroConv, SAGEConv, GATConv

USER_AGGREGATION_EDGE = ("article", "rev_clicks", "user")


class HeteroGraphSAGE(nn.Module):
    def __init__(
        self,
        num_users: int,
        article_in_dim: int,
        entity_in_dim: int,
        hidden_dim: int = 128,
        out_dim: int = 64,
        num_layers: int = 2,
        edge_types=None,
        attention_on_user: bool = False,
        attention_heads: int = 2,
    ):
        super().__init__()
        assert edge_types is not None, "Pass data.edge_types from the built HeteroData graph"
        self.attention_on_user = attention_on_user

        self.user_emb = nn.Embedding(num_users, hidden_dim)
        self.article_proj = nn.Linear(article_in_dim, hidden_dim)
        self.entity_proj = nn.Linear(entity_in_dim, hidden_dim)

        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            conv_dict = {}
            for edge_type in edge_types:
                if attention_on_user and edge_type == USER_AGGREGATION_EDGE:
                    # GAT learns a per-clicked-article attention weight for
                    # this user, instead of SAGEConv's uniform mean.
                    conv_dict[edge_type] = GATConv(
                        (-1, -1), hidden_dim, heads=attention_heads,
                        concat=False, add_self_loops=False,
                    )
                else:
                    conv_dict[edge_type] = SAGEConv((-1, -1), hidden_dim)
            conv = HeteroConv(conv_dict, aggr="mean")
            self.convs.append(conv)

        self.out_proj = nn.ModuleDict(
            {
                "user": nn.Linear(hidden_dim, out_dim),
                "article": nn.Linear(hidden_dim, out_dim),
                "entity": nn.Linear(hidden_dim, out_dim),
            }
        )

    def forward(self, data):
        x_dict = {
            "user": self.user_emb.weight,
            "article": self.article_proj(data["article"].x),
            "entity": self.entity_proj(data["entity"].x),
        }
        edge_index_dict = data.edge_index_dict

        for conv in self.convs:
            x_dict = conv(x_dict, edge_index_dict)
            x_dict = {k: F.relu(v) for k, v in x_dict.items()}

        x_dict = {k: self.out_proj[k](v) for k, v in x_dict.items()}
        return x_dict

    @staticmethod
    def score(user_emb: torch.Tensor, article_emb: torch.Tensor) -> torch.Tensor:
        """Dot-product relevance score, used for both training loss and serving."""
        return (user_emb * article_emb).sum(dim=-1)
