# COMP5434 Review Rating Prediction — Code Documentation

Distributed review rating prediction system using PySpark, gradient boosting, and transformer-based embeddings.

## Final Technical Solution

### Best Model: DeBERTa-v3-base + Stacking V3 Ensemble

| Component | Configuration | Kaggle RMSE |
|-----------|---------------|-------------|
| DeBERTa-v3-base | 1M subsample, 5f x 5e, LoRA r=16 | 0.638 (VE only) |
| Stacking V3 ridge+lgb | 9 base models | — |
| Final Blend | VE 60% + Stacking V3 rlg 40% | 0.59770 |

### Training Configuration

The table describes the historical run. The checked-in [1M training script](models/deberta_lora_1m.py) sets **3 folds and 3 epochs**, with batches of 16 and 16 gradient accumulation steps. Its LoRA adapters target the query and value projections. A four-logit classifier models the ordered rating thresholds.

### Final Blending

After steps 6 and 8, the following example illustrates the reported weights with your own arrays. Verify that both prediction arrays follow the same test ID order. Use the named Ridge + LightGBM output because the automatically selected winner can vary.

```python
from pathlib import Path
import numpy as np

models = Path("artifacts/models")
labels = np.load("artifacts/features/y_train.npy")
text = np.load(models / "deberta_lora_fold1_test.npy")
stack = np.load(models / "stacking_v3_ridge+lgb_test.npy")
assert text.shape == stack.shape and text.std() > 0
scale = labels.std() / text.std()
ve = np.clip((text - text.mean()) * scale + labels.mean(), 1, 5)
final_pred = np.clip(0.60 * ve + 0.40 * stack, 1, 5)
```

This produces an in-memory array. The keyword rules from the [presentation](../ppt/slides.pdf) are a separate experiment.

## Project Structure

```
code/
├── README.md               # This file
├── requirements.txt        # Python dependencies
├── config.py               # Configuration constants
├── etl/                    # Data extraction & cleaning
│   ├── run_etl.py          # ETL entry point
│   ├── spark_etl.py        # PySpark ETL logic
│   └── eda.py              # Exploratory data analysis
├── features/               # Feature engineering pipelines
│   ├── run_stats.py        # Statistical features (user/product/category)
│   ├── sentiment.py        # VADER + TextBlob sentiment
│   ├── product_metadata.py # Product metadata features
│   ├── assemble_kfold.py   # Assemble leak-free K-fold features
│   └── ...
├── models/                 # Model training & prediction (15 scripts)
│   ├── deberta_lora_1m.py      # DeBERTa-v3-base LoRA training (1M, 3f x 3e)
│   ├── predict_lora_fold1.py   # DeBERTa fold-1 prediction (OOF + test)
│   ├── deberta_base_full.py    # DeBERTa-v3-base full training
│   ├── deberta_large_full.py   # DeBERTa-v3-large LoRA training
│   ├── xgboost_train.py        # XGBoost base model (TF-IDF)
│   ├── run_mlp.py              # MLP base model (BERT embeddings)
│   ├── train_safe_features.py  # LGB/XGB/CatBoost on safe features
│   ├── ensemble_diverse.py     # Diverse weighted ensemble
│   ├── train_graph_models.py   # Graph-feature base models
│   ├── stacking_v3.py          # Stacking V3 meta-learner
│   ├── submit_stacking_v3.py   # Final submission generator
│   ├── mlp.py                  # MLP architecture definition
│   ├── predict.py              # General prediction utility
│   ├── tfidf_baseline.py       # TF-IDF feature extraction
│   └── __init__.py             # Package initializer
├── ensemble/               # Ensemble and blending utilities
│   └── generate_large_submissions.py
├── utils/                  # Shared utilities
│   ├── spark_session.py    # Spark session factory
│   └── timer.py            # Stage timing utilities
└── tests/                  # Test suite
```

## Model List (15 scripts in code/models/)

| Script | Description | Type |
|--------|-------------|------|
| `deberta_lora_1m.py` | DeBERTa-v3-base LoRA training (1M subsample, 3 folds x 3 epochs) | Transformer training |
| `deberta_base_full.py` | DeBERTa-v3-base full-data training (HPC path) | Transformer training |
| `deberta_large_full.py` | DeBERTa-v3-large LoRA training (3M data) (HPC path) | Transformer training |
| `predict_lora_fold1.py` | DeBERTa fold-1 prediction (test + OOF) | Transformer prediction |
| `predict.py` | General-purpose prediction utility | Transformer prediction |
| `xgboost_train.py` | XGBoost base model on TF-IDF features | Base model |
| `run_mlp.py` | MLP base model on BERT embeddings (768-dim) | Base model |
| `mlp.py` | MLP architecture definition (768→512→256→128→1) | Architecture module |
| `train_safe_features.py` | LightGBM, XGBoost, CatBoost on safe (leak-free) features | Base model |
| `ensemble_diverse.py` | Diverse weighted ensemble (LGB + XGB + MLP) | Base model |
| `train_graph_models.py` | Graph-feature base models (XGBoost + LightGBM) | Base model |
| `tfidf_baseline.py` | TF-IDF feature extraction utility (shared by multiple models) | Feature utility |
| `stacking_v3.py` | Stacking V3 meta-learner (9 base models, 5 meta-learner candidates) | Meta-learner |
| `submit_stacking_v3.py` | Final submission generator (VE + stacking blend) | Submission |
| `__init__.py` | Package initializer | Package |

## Pipeline Execution Order

Run from the repository root. Steps 1-3 prepare the data. Later steps describe separate experiments and require saved inputs beyond the files produced here. Check each stage before starting a long run. Use only trusted checkpoints and token caches.

### Step 1: Install Dependencies

```bash
python -m pip install -r code/requirements.txt
```

Spark requires a compatible JDK. The [requirements file](requirements.txt) covers the core environment. For sentiment and LoRA, also install the packages below. Model weights and the VADER lexicon must be available locally or downloadable.

```bash
python -m pip install nltk textblob peft sentencepiece
```

### Step 2: Data Setup

See the [data files and join keys](#data-setup).

### Step 3: ETL Pipeline

```bash
python code/etl/run_etl.py
```

Outputs: `artifacts/etl/train.parquet`, `artifacts/etl/test.parquet`, `artifacts/etl/prodinfo.parquet`

### Step 4: Feature Engineering

```bash
# Statistical features (PySpark)
python code/features/run_stats.py

# Sentiment features
python code/features/sentiment.py

# Product metadata features
python code/features/product_metadata.py
```

Before [K-fold assembly](features/assemble_kfold.py), check `artifacts/features/`. The three scripts above do not supply all required inputs. You also need fold-specific user, product and category statistics, price and time features, text lengths, target encodings, BERT features, user/item embeddings and product embeddings with their ID map. See the [feature scripts](features/) and the file reads in the assembler.

```bash
python code/features/assemble_kfold.py
```

Outputs: `artifacts/features/user_stats.parquet`, `product_stats.parquet`, `category_stats.parquet`, `sentiment.parquet`, `product_metadata.parquet`, `X_train_kfold.parquet`, `X_test_kfold.parquet`, `y_train.npy`

### Step 5: DeBERTa Training

The 1M experiment reads `artifacts/models/train_tokens_1m.npz`, `artifacts/models/test_tokens.npz` and the matching `artifacts/features/y_train_1m.npy`. The full label vector from step 4 cannot substitute for the subsample. The final comparison also loads `stacking_v2_test.npy`. Check GPU capacity and the [path notes](#hpc-path-notes) first.

```bash
# DeBERTa-v3-base LoRA (1M subsample, 3 folds x 3 epochs)
python code/models/deberta_lora_1m.py

# Optional: DeBERTa-v3-large LoRA (3M data, 3-fold x 3-epoch)
python code/models/deberta_large_full.py
```

The 1M run writes checkpoints in `artifacts/models/checkpoints_v3base_1m/` and saves the fold average as `artifacts/models/deberta_v3base_1m_test.npy`.

### Step 6: DeBERTa Prediction

This is a separate fold-1 experiment. [The predictor](models/predict_lora_fold1.py) expects `checkpoints_lora/fold1_epoch1.pt`, `test_tokens.npz` and `train_tokens.npz` under `artifacts/models/`, plus the full `artifacts/features/y_train.npy`. Step 5 does not create this checkpoint.

```bash
python code/models/predict_lora_fold1.py
```

Outputs: `artifacts/models/deberta_lora_fold1_test.npy`, `artifacts/models/deberta_lora_fold1_oof.npy`

### Step 7: Base Model Training

Prepare TF-IDF features, BERT embeddings and expanded graph features before running the corresponding models. The diverse ensemble can reuse cached LightGBM predictions or train them from precomputed character TF-IDF matrices. Check the [nine configured inputs](models/stacking_v3.py) including `lgb_tfidf_oof.npy` and `lgb_tfidf_test.npy` before stacking.

```bash
# XGBoost on TF-IDF features
python code/models/xgboost_train.py

# MLP on BERT embeddings
python code/models/run_mlp.py

# LightGBM / XGBoost / CatBoost on safe features
python code/models/train_safe_features.py

# Diverse weighted ensemble (LGB + XGB + MLP)
python code/models/ensemble_diverse.py

# Graph-feature base models
python code/models/train_graph_models.py
```

Outputs (per model): `artifacts/models/{model_name}_oof.npy`, `artifacts/models/{model_name}_test.npy`

### Step 8: Stacking Ensemble

Keep out-of-fold (OOF) predictions aligned with the training labels and test predictions aligned with the IDs in `artifacts/etl/test.parquet`. Check which models loaded and which combination won on OOF error. The selected model can differ from the Ridge + LightGBM blend in the report.

```bash
python code/models/stacking_v3.py
```

Outputs: `artifacts/models/stacking_v3_oof.npy`, `artifacts/models/stacking_v3_test.npy`, `artifacts/models/stacking_v3_results.json`

### Step 9: Final Submission

Check for the test Parquet file, `y_train.npy`, `deberta_lora_fold1_test.npy` and `stacking_v3_test.npy`. Verify row order before blending because the script combines arrays by position.

```bash
python code/models/submit_stacking_v3.py
```

This writes local CSV files under `output/`, including `submission-stacking-v3-standalone.csv` and
`submission-deb1m-ve90-sv3-10.csv`. The script tries DeBERTa weights of 95%, 90%, 85%, 80% and 75%
with Stacking V3. It neither generates the [historical 60/40 blend](../docs/progress/2026-06-20-ve-stacking-ratio-optimization.md)
nor uploads predictions to Kaggle.

## HPC Path Notes

Check the `ROOT` settings in [base training](models/deberta_base_full.py) and [large training](models/deberta_large_full.py) before running them outside the original environment. Feature scripts with relative paths expect the repository root as the working directory.

## Dependencies

See [step 1](#step-1-install-dependencies) for installation.

Key packages:

- `pyspark==3.4.1` — Distributed data processing
- `torch>=2.0` — Deep learning framework
- `transformers>=4.30` — Pre-trained language models
- `peft>=0.5` — LoRA adaptation
- `lightgbm>=4.0` — Gradient boosting
- `xgboost>=1.7` — Gradient boosting
- `catboost>=1.2` — Gradient boosting
- `pandas>=2.0` — Data manipulation
- `scikit-learn>=1.3` — ML utilities
- `mlflow>=2.5` — Experiment tracking
- `optuna>=3.3` — Hyperparameter optimization
- `gensim>=4.3` — Word embeddings
- `pyarrow>=12.0` — Parquet I/O
- `sentence-transformers>=2.2` — Sentence embeddings

## Data Setup

Obtain the competition files through your course access. Keep them in `data/` and out of version control.

| File | Fields and purpose |
| --- | --- |
| `train.csv` | Review `id`, `title`, `comment`, `user_id`, `parent_prod_id`, `helpful_vote`, `timestamp` and target `rating` (1-5) |
| `test.csv` | Same review fields without the target |
| `prodInfo.csv` | Join on `parent_prod_id` for product title, price, features, store, rating count and categories |
| `sample_submission.csv` | Expected `id,rating` output format |

## Known Issues

### Gradient Checkpointing vs LoRA

In one large-model run, the LoRA weights stayed at zero. The team disabled gradient checkpointing and reduced the batch size. See the [training investigation](../docs/changelog/2026-06-27-training-status.md) for the affected configuration.

## Experiments

### VE Ratio Optimization

| VE% | V3 rlg% | Kaggle RMSE |
|-----|---------|-------------|
| 90% | 10% | 0.61725 |
| 85% | 15% | 0.61115 |
| 50% | 50% | 0.60073 |
| 55% | 45% | 0.59862 |
| 60% | 40% | 0.59770 (best) |
| 30% | 70% | 0.62090 |

### Ablation Studies

| Experiment | Kaggle RMSE | vs Baseline |
|------------|-------------|-------------|
| Baseline (V2 Ridge) | 0.61734 | — |
| + Graph features | 0.61746 | +0.00012 |
| + Ridge+LGB meta-learner | 0.61725 | -0.00009 |
| 3M BS=16x16 | 0.74265 | +0.12531 |
| 1M + 3f x 3e | 1.53602 | +0.91868 |

## Team

[PolyU COMP5434 Team 9](../README.md#team-and-use)

## License

Academic project — not for commercial use.
