# Short-Video Recommender on KuaiRec

A multi-stage recommender system (candidate retrieval followed by ranking) built on the
[KuaiRec](https://github.com/chongminggao/KuaiRec) short-video dataset.

**Status: work in progress.** Phase 1 (data pipeline and baselines) is complete.

## Why KuaiRec

Most recommendation datasets only record feedback on items the production system chose to show,
so offline metrics inherit that system's exposure bias. KuaiRec contains a *fully-observed* block:
1,411 users × 3,327 videos at 99.6% density, where nearly every user's reaction to every video is
known. Models are trained on the usual sparse logs (the "big matrix", 7,176 users × 10,728 videos,
12.5M interactions) and evaluated on the fully-observed block, which works as an offline stand-in
for an online experiment.

## Roadmap

- [x] **Phase 1** — data pipeline; popularity and BPR matrix-factorization baselines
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
| Popularity | 0.0285 | 0.0131 | 0.2166 | 0.4406 |
| BPR-MF | 0.0467 | 0.0229 | 0.2571 | 0.4865 |
### Findings so far

- **The evaluation protocol changes the picture.** Popularity looks strong on the
  fully-observed matrix (HitRate@10 = 1.0, NDCG@10 = 0.63. The ten most popular videos
  are liked by 60% of users, against a 4.6% base rate) but weak on the time-based
  validation split (Recall@50 = 0.029).
- **Why the time split is hard for popularity:** A typical user had already been shown
  22 of the 50 most popular videos before the cutoff, so those are excluded; only 3 of
  the 100 most-liked videos before the cutoff are still in the top 100 after it, and 36%
  of validation positives are on videos with no positive interaction in training
  (26% are videos that first appear after the cutoff).
- **Personalization helps, but the size of the gain depends on the protocol.** BPR-MF
  beats popularity under both protocols, but Recall@50 improves by 64% on the time-based
  split (0.029 → 0.047) and by only 19% on the fully-observed matrix (0.217 → 0.257).
  At the top of the list the two are nearly tied on the fully-observed matrix
  (NDCG@10 0.628 vs 0.642), because the most popular videos are liked by most users.
- **Next: cold-start videos.** MF cannot score videos that had no positive interaction
  in training, which caps its validation recall. Phase 2 adds content features in a
  two-tower retrieval model.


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
