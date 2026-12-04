# SFDCRec

Shared Feature Enhancement and Candidate-Aware Debiasing for Long-Tail Recommendation.

![Framework](images/framework.png)

## Files

- `model.py`: shared feature enhancement, candidate sampling, positive and negative sample debiasing, and contrastive learning. The graph encoder follows LightGCN.
- `data.py`: data loading, interaction graph construction and sparse matrix operations.
- `prepare.py`: interaction filtering, feature extraction, ID mapping and data splitting.
- `train.py`: model training and checkpoint saving.
- `recommend.py`: Top-K recommendation and result export.

## Installation

```bash
pip install -r requirements.txt
```

## Data Preparation

Datasets: [Yelp](https://www.yelp.com/dataset), [Amazon Video Games and Books](https://cseweb.ucsd.edu/~jmcauley/datasets.html).

Interaction records contain `user_id` and `item_id`. Item records contain `item_id` and a list of `semantic_features`. Categorical attributes can also be specified using `--feature-fields`.

```bash
python prepare.py raw --interactions interactions.jsonl --metadata items.jsonl --output data/processed
python prepare.py split --processed data/processed --output data/dataset
```

The preprocessing script supports JSONL, JSON, CSV and TSV files. The default split ratio is 7:1:2.

## Training

```bash
python train.py --data data/dataset --output results/dataset
```

Model checkpoints are saved in `results/dataset/checkpoints`.

## Recommendation

```bash
python recommend.py --data data/dataset --checkpoint results/dataset/checkpoints --topk 30 --output results/recommendations.jsonl
```

The output contains user IDs, recommended item IDs and matching scores.
