# Short-Video Recommender on KuaiRec

A multi-stage recommender system (candidate retrieval followed by ranking) built on the
[KuaiRec](https://github.com/chongminggao/KuaiRec) short-video dataset.

**Status: work in progress.** Phase 1 is under development; the results table below is filled in
as each phase lands.

## Why KuaiRec

Most recommendation datasets only record feedback on items the production system chose to show,
so offline metrics inherit that system's exposure bias. KuaiRec contains a *fully-observed* block:
1,411 users × 3,327 videos at 99.6% density, where nearly every user's reaction to every video is
known. Models are trained on the usual sparse logs (the "big matrix", 7,176 users × 10,728 videos,
12.5M interactions) and evaluated on the fully-observed block, which works as an offline stand-in
for an online experiment.

## Roadmap

- [ ] **Phase 1** — data pipeline; popularity and BPR matrix-factorization baselines
- [ ] **Phase 2** — two-tower retrieval model with FAISS vector search
- [ ] **Phase 3** — sequential Transformer ranking model
- [ ] **Phase 4** — evaluation and ablations on the fully-observed matrix

## Evaluation protocol

| Split | Source | Used for | Ranking candidates |
|---|---|---|---|
| `train` | big matrix, before the time cutoff | training | – |
| `val` | big matrix, at/after the time cutoff | model selection | whole catalogue, minus items shown in train |
| `test_full` | small matrix (fully observed) | final offline evaluation | small-matrix videos only |

A (user, video) pair is a positive when `watch_ratio >= 2.0`, i.e. the user's watch time is at
least twice the video's length. Metrics: Recall@K, NDCG@K and HitRate@K.

## Results

| Model | Recall@50 (val) | NDCG@50 (val) | Recall@50 (test_full) | NDCG@50 (test_full) |
|---|---|---|---|---|
| Popularity | – | – | – | – |
| BPR-MF | – | – | – | – |

## Quickstart

```bash
uv sync                                  # create the environment
bash scripts/download_data.sh            # download KuaiRec (432 MB) into data/raw/
uv run pytest                            # unit tests
uv run python scripts/prepare_data.py    # raw CSVs -> data/processed/
uv run python scripts/run_baselines.py   # train + evaluate the baselines
```

## Repository layout

```
configs/            experiment configs (YAML)
scripts/            command-line entry points
src/recsys/data/    loading, cleaning, labelling, id mapping, temporal split
src/recsys/models/  Recommender interface, popularity, matrix factorization
src/recsys/eval/    ranking metrics and the shared top-k evaluator
tests/              unit tests
```

## Data and citation

KuaiRec is released by its authors under a Creative Commons licence; see the
[dataset page](https://github.com/chongminggao/KuaiRec) for terms. The data is not redistributed
in this repository.

> Chongming Gao, Shijun Li, Wenqiang Lei, Jiawei Chen, Biao Li, Peng Jiang, Xiangnan He, Jiaxin Mao,
> Tat-Seng Chua. *KuaiRec: A Fully-observed Dataset and Insights for Evaluating Recommender Systems.*
> CIKM 2022.
