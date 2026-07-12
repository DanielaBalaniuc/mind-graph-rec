"""
build_graph.py

Parses the MIND dataset (small or large) and builds a heterogeneous
PyTorch Geometric graph with three node types: user, article, entity.

Usage:
    python build_graph.py --mind_dir data/raw/MINDsmall/train --out graph_cache.pt

Expects the standard MIND directory layout:
    <mind_dir>/news.tsv
    <mind_dir>/behaviors.tsv
    <mind_dir>/entity_embedding.vec   (or pass --entity_vec explicitly)
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData

NEWS_COLS = [
    "news_id", "category", "subcategory", "title", "abstract",
    "url", "title_entities", "abstract_entities",
]
BEHAVIOR_COLS = ["impression_id", "user_id", "time", "history", "impressions"]


def load_news(mind_dir: str) -> pd.DataFrame:
    path = os.path.join(mind_dir, "news.tsv")
    df = pd.read_csv(path, sep="\t", header=None, names=NEWS_COLS, na_filter=False)
    return df


def load_behaviors(mind_dir: str) -> pd.DataFrame:
    path = os.path.join(mind_dir, "behaviors.tsv")
    df = pd.read_csv(path, sep="\t", header=None, names=BEHAVIOR_COLS, na_filter=False)
    return df


def load_entity_embeddings(path: str) -> dict:
    """Returns {wikidata_id: np.array(dim=100)}."""
    embeddings = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 2:
                continue
            wid = parts[0]
            vec = np.array(parts[1:], dtype=np.float32)
            embeddings[wid] = vec
    return embeddings


def extract_entity_ids(entity_json_str: str) -> list:
    """Parses the Title/Abstract Entities JSON column, returns list of WikidataIds."""
    if not entity_json_str:
        return []
    try:
        items = json.loads(entity_json_str)
    except json.JSONDecodeError:
        return []
    return [item["WikidataId"] for item in items if "WikidataId" in item]


def build_article_text_embeddings(news_df: pd.DataFrame, batch_size: int = 64) -> np.ndarray:
    """
    Encodes article titles with a sentence-transformer model.
    Swap the model name here if you want to compare against a different
    encoder later (e.g. for an ablation on feature quality).
    """
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("all-MiniLM-L6-v2")
    titles = news_df["title"].fillna("").tolist()
    embeddings = model.encode(
        titles, batch_size=batch_size, show_progress_bar=True, convert_to_numpy=True
    )
    return embeddings.astype(np.float32)


def parse_impressions(impressions_str: str):
    """Returns list of (news_id, label) tuples."""
    if not impressions_str:
        return []
    pairs = []
    for tok in impressions_str.split(" "):
        if "-" not in tok:
            continue
        nid, label = tok.rsplit("-", 1)
        pairs.append((nid, int(label)))
    return pairs


def build_train_samples(
    behaviors_df: pd.DataFrame,
    user_id_to_idx: dict,
    news_id_to_idx: dict,
    num_negatives: int = 4,
    seed: int = 42,
) -> list:
    """
    Builds (user_idx, positive_article_idx, [negative_article_idx x K]) triples
    directly from MIND's own impression logs, so negatives reflect what was
    actually shown to the user rather than randomly sampled articles. This is
    the standard MIND training protocol (as used by NRMS / NAML / LSTUR).
    """
    rng = np.random.default_rng(seed)
    samples = []
    for _, row in behaviors_df.iterrows():
        u_idx = user_id_to_idx.get(row["user_id"])
        if u_idx is None:
            continue
        pairs = parse_impressions(row["impressions"])
        pos = [news_id_to_idx[nid] for nid, label in pairs if label == 1 and nid in news_id_to_idx]
        negs = [news_id_to_idx[nid] for nid, label in pairs if label == 0 and nid in news_id_to_idx]
        if not pos or not negs:
            continue
        for p in pos:
            if len(negs) >= num_negatives:
                sampled_negs = rng.choice(negs, size=num_negatives, replace=False).tolist()
            else:
                sampled_negs = rng.choice(negs, size=num_negatives, replace=True).tolist()
            samples.append((u_idx, p, sampled_negs))
    return samples


def build_graph(mind_dir: str, entity_vec_path: str, num_negatives: int = 4) -> HeteroData:
    print("Loading news.tsv ...")
    news_df = load_news(mind_dir)
    news_ids = news_df["news_id"].tolist()
    news_id_to_idx = {nid: i for i, nid in enumerate(news_ids)}

    print("Loading behaviors.tsv ...")
    behaviors_df = load_behaviors(mind_dir)
    user_ids = sorted(behaviors_df["user_id"].unique().tolist())
    user_id_to_idx = {uid: i for i, uid in enumerate(user_ids)}

    print("Loading entity embeddings ...")
    entity_vecs = load_entity_embeddings(entity_vec_path)
    entity_dim = len(next(iter(entity_vecs.values())))

    # Collect entity ids actually referenced by articles, in a stable order.
    print("Extracting article -> entity edges ...")
    article_entity_edges = []  # (article_idx, wikidata_id)
    seen_entities = set()
    for _, row in news_df.iterrows():
        a_idx = news_id_to_idx[row["news_id"]]
        ent_ids = set(extract_entity_ids(row["title_entities"])) | set(
            extract_entity_ids(row["abstract_entities"])
        )
        for wid in ent_ids:
            if wid in entity_vecs:  # only keep entities we have embeddings for
                article_entity_edges.append((a_idx, wid))
                seen_entities.add(wid)

    entity_ids = sorted(seen_entities)
    entity_id_to_idx = {wid: i for i, wid in enumerate(entity_ids)}
    entity_feat = np.stack([entity_vecs[wid] for wid in entity_ids]).astype(np.float32)

    print(f"Nodes: {len(user_ids)} users, {len(news_ids)} articles, {len(entity_ids)} entities")

    print("Building article text embeddings (this can take a few minutes) ...")
    article_feat = build_article_text_embeddings(news_df)

    print("Extracting user -> article click edges ...")
    user_article_edges = []  # (user_idx, article_idx)
    for _, row in behaviors_df.iterrows():
        u_idx = user_id_to_idx[row["user_id"]]

        # Clicks from prior reading history.
        history = row["history"].split(" ") if row["history"] else []
        for nid in history:
            if nid in news_id_to_idx:
                user_article_edges.append((u_idx, news_id_to_idx[nid]))

        # Positive clicks from this impression (label == 1).
        for nid, label in parse_impressions(row["impressions"]):
            if label == 1 and nid in news_id_to_idx:
                user_article_edges.append((u_idx, news_id_to_idx[nid]))

    user_article_edges = list(set(user_article_edges))  # de-dup
    article_entity_idx_edges = [
        (a_idx, entity_id_to_idx[wid]) for a_idx, wid in article_entity_edges
    ]

    print(
        f"Edges: {len(user_article_edges)} user-article, "
        f"{len(article_entity_idx_edges)} article-entity"
    )

    data = HeteroData()
    data["user"].num_nodes = len(user_ids)
    data["article"].x = torch.from_numpy(article_feat)
    data["entity"].x = torch.from_numpy(entity_feat)

    ua = torch.tensor(user_article_edges, dtype=torch.long).t().contiguous()
    ae = torch.tensor(article_entity_idx_edges, dtype=torch.long).t().contiguous()

    data["user", "clicks", "article"].edge_index = ua
    data["article", "rev_clicks", "user"].edge_index = ua.flip(0)
    data["article", "mentions", "entity"].edge_index = ae
    data["entity", "rev_mentions", "article"].edge_index = ae.flip(0)

    print("Building impression-level train samples (real MIND negatives) ...")
    train_samples = build_train_samples(
        behaviors_df, user_id_to_idx, news_id_to_idx, num_negatives=num_negatives
    )
    print(f"Built {len(train_samples)} (user, pos, negs) training triples")

    # Stash id maps + samples as plain attributes for later use (training, evaluation, serving).
    data.news_id_to_idx = news_id_to_idx
    data.user_id_to_idx = user_id_to_idx
    data.entity_id_to_idx = entity_id_to_idx
    data.train_samples = train_samples

    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mind_dir", required=True, help="Path to a MIND split, e.g. data/raw/MINDsmall/train")
    parser.add_argument("--entity_vec", default=None, help="Path to entity_embedding.vec (defaults to <mind_dir>/entity_embedding.vec)")
    parser.add_argument("--out", default="graph_cache.pt")
    args = parser.parse_args()

    entity_vec_path = args.entity_vec or os.path.join(args.mind_dir, "entity_embedding.vec")
    graph = build_graph(args.mind_dir, entity_vec_path)

    torch.save(graph, args.out)
    print(f"Saved graph to {args.out}")
    print(graph)


if __name__ == "__main__":
    main()
