# MIND Graph Recommender

**Try the live demo: [mind-graph-rec-app.streamlit.app](https://mind-graph-rec-app.streamlit.app/)**
(code for the demo: [mind-graph-rec-app](https://github.com/DanielaBalaniuc/mind-graph-rec-app))

A heterogeneous graph neural network recommender built on Microsoft's MIND
news dataset. Users, articles, and knowledge-graph entities are modeled as
nodes in a single graph, and a GraphSAGE model learns embeddings jointly
across all three by passing messages along real relationships (who clicked
what, which entities each article mentions) rather than treating users and
articles as independent embedding lookups.

## Why this project

Most public MIND projects do one of two things: a simple content-based
recommender (embed the title, use cosine similarity) or a collaborative
filtering model (matrix factorization on the click matrix). This project
does neither in isolation — it builds an actual **graph**, and it uses a
part of MIND that most projects skip entirely: MIND ships pretrained
knowledge-graph embeddings (`entity_embedding.vec`) for every Wikidata
entity mentioned in an article's title or abstract. That means "semantic
embeddings of entities and their relationships" — the kind of language you
see in graph-based recommender job postings — is something this project
does concretely, not just conceptually.

| Concept | What this project does |
|---|---|
| Multi-entity recommendation graph | Three node types: `user`, `article`, `entity` (Wikidata entities mentioned in articles) |
| Semantic embeddings of entities & relationships | Articles seeded with sentence-transformer title embeddings; entities seeded with MIND's pretrained knowledge-graph embeddings |
| Graph neural networks | Heterogeneous 2-layer GraphSAGE, message passing across all edge types |
| Candidate generation | Learned user/article embeddings scored by dot product for retrieval |
| Realistic offline evaluation | Trains and evaluates using MIND's actual impression-level negatives (what was really shown to each user), not randomly sampled negatives — avoids overstating offline metrics |
| Inductive / real-time-capable design | GraphSAGE (not a transductive method) — a new article can get an embedding via a forward pass without retraining the whole graph |

## Architecture

**Nodes**
- `user` — one per unique User ID. No raw features; embeddings are learned
  end-to-end via a trainable embedding table (standard for recommender
  graphs where the platform has no user attributes).
- `article` — one per News ID. Features = sentence-transformer embedding
  of the title.
- `entity` — one per unique Wikidata entity mentioned across articles.
  Features = MIND's pretrained 100-dim knowledge-graph embedding.

**Edges**
- `(user, clicks, article)` / reverse — built from each user's reading
  history plus positively-labeled impressions.
- `(article, mentions, entity)` / reverse — built from the Title/Abstract
  Entities column in `news.tsv`.

**Model**: 2-layer heterogeneous GraphSAGE (`HeteroConv` over `SAGEConv`
per edge type) → user and article embeddings → dot-product relevance score.

**Training**: BPR (Bayesian Personalized Ranking) loss. For each impression,
the clicked article is the positive and the non-clicked articles *from that
same impression* are the negatives — real MIND negatives, not random ones.

**Evaluation**: AUC, MRR, nDCG@5, nDCG@10 on the dev split, computed per
impression exactly as the published MIND baselines (NRMS, NAML, LSTUR) are
evaluated, so results are directly comparable.

## Dataset

Microsoft MIND (small or large) — <https://msnews.github.io/>. Download
`MINDsmall_train.zip` and `MINDsmall_dev.zip`, extract them, and note the
paths (used below).

## Setup

```bash
git clone <this-repo-url> mind-graph-rec
cd mind-graph-rec
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## Usage

```bash
# 1. Build the heterogeneous graph from the train split
python build_graph.py --mind_dir /path/to/MINDsmall_train --out graph_cache.pt

# 2. Train
python train.py --graph graph_cache.pt --epochs 10

# 3. Evaluate on the dev split
python evaluate.py --graph graph_cache.pt --checkpoint checkpoints/best.pt --dev_dir /path/to/MINDsmall_dev
```

`--mind_dir` and `--dev_dir` should point directly at the folder containing
`news.tsv` and `behaviors.tsv`.

## Known limitations (documented on purpose, not hidden)

- **Transductive evaluation**: users/articles in the dev set that never
  appeared in the training graph are skipped, since they have no learned
  embedding yet. A production version would need an inductive path for
  brand-new users/articles (the article side already supports this in
  principle, since GraphSAGE can embed a new article from its raw features
  via a forward pass — this just isn't wired into `evaluate.py` yet).
- **Full-batch training**: the training loop recomputes all node
  embeddings every step, which is fine for MINDsmall but won't scale to
  MINDlarge without switching to `torch_geometric.loader.NeighborLoader`
  for mini-batch neighbor sampling.
- **Single relation type between entities isn't modeled yet** — see Roadmap.

## Additional finding: embedding anisotropy, found via the demo app

Building an interactive demo (see [mind-graph-rec-app](https://github.com/DanielaBalaniuc/mind-graph-rec-app))
surfaced a real issue that offline metrics alone hadn't shown: raw cosine
similarity between article embeddings came out uniformly high (0.99+)
regardless of topic, meaning the model was recommending near-random
articles with high confidence scores.

Root cause: every hidden layer's output passes through `ReLU` (forcing it
non-negative) before the final `Linear` projection (`out_proj`) is applied
with no activation after it. Because that Linear layer's *input* is always
non-negative, its outputs end up correlated across nearly every article —
a known anisotropy effect where embeddings cluster in a narrow cone rather
than spreading out to reflect real topical differences.

Fix (no retraining needed): mean-center embeddings before computing cosine
similarity — subtract the average embedding vector from every article's
embedding first. Verified on synthetic data mimicking this exact pattern:
similarity score standard deviation went from 0.0008 (no discrimination)
to 0.19 (~240x more spread) after centering, and the effect was visible in
the live demo too — recommendations went from topically random to
meaningfully on-theme.

Lesson: offline ranking metrics (AUC, MRR, nDCG) can look reasonable even
when the underlying embedding geometry has a real, fixable problem —
building something interactive that a person actually looks at surfaced
this immediately, in a way aggregate metrics didn't.

## Known limitation: recommendation quality varies by category

Testing the deployed demo surfaced a second real issue, distinct from the
anisotropy fix above: recommendations for underrepresented categories
(entertainment, movies, books-related content) are noticeably weaker and
less topically coherent than for well-represented ones (news, sports,
weather, finance).

This tracks directly with category imbalance in MINDsmall itself: `news`
and `sports` each have 14,000-16,000 articles, while `entertainment` has
only around 600 — roughly 25x less signal. With that little training data,
the GNN doesn't get enough examples to carve out a strong, well-separated
embedding region for those categories. After mean-centering removes the
dominant "average article" direction (the anisotropy fix above), what's
left for these under-trained embeddings is mostly noise, which shows up as
recommendations that drift toward whatever categories *do* have strong
signal, regardless of the topic actually selected.

This is a real, unresolved limitation, not something patched by the
anisotropy fix — the two are separate issues. It's also a realistic
production lesson: recommenders systematically underserve long-tail
content unless specifically corrected for (e.g. popularity debiasing,
category-balanced sampling during training) — a natural next roadmap item
if this project continues.

## Roadmap

- [x] Inductive cold-start fallback (mean-pooled history embeddings) —
      recovered dev-set coverage from ~10% to 82%, at parity with trained
      embeddings. See write-up.
- [x] Attention-based user aggregation (GATConv ablation, `--attention_on_user`):
      swapping uniform mean aggregation for learned attention on the
      article→user edge improved warm-user AUC from 0.538 to 0.597 (and
      every other metric moved the same direction) — revising the earlier
      conclusion that per-user data volume, not the aggregation mechanism,
      was the main bottleneck. See write-up.
- [ ] Multi-relational entity edges: MIND also ships
      `relation_embedding.vec` (e.g. "instance of", "part of" relations
      between entities). Adding `(entity, related_to, entity)` edges turns
      this into a true multi-relational knowledge graph.
- [ ] Mini-batch training via `NeighborLoader` for MINDlarge.
- [ ] Blend GNN candidate scores with a simple content-based baseline
      (cosine similarity over title embeddings) to compare a pure-graph
      approach against a pure-content approach head to head.

## License

MIT
