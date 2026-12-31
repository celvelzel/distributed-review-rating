# Distributed Review Rating Prediction

[中文版](README_zh.md) · [English](README.md)

Predict a rating from 1 to 5 stars for each e-commerce review and export the results as a CSV. This PolyU COMP5434 project lets you explore how review text, product details and reviewer history contribute to a prediction.

[Quick start](#quick-start) · [Results](#results) · [How it works](#how-it-works) · [Run the pipeline](#run-the-pipeline) · [Documentation](#documentation)

## Quick start

To explore the experiments, open [tech_dashboard.html](tech_dashboard.html) from a local checkout in any modern browser. On Windows, run this in PowerShell from the repository root.

```powershell
Start-Process ./tech_dashboard.html
```

The **Chinese-language dashboard** opens offline. You can inspect the recorded scores and blend weights without Python, a GPU or competition data. It shows a snapshot from June 27, 2026. To work with the course data, follow the [pipeline guide](code/README.md#pipeline-execution-order).

## Results

### Read the leaderboard

Lower root mean squared error (RMSE) means predictions were closer to the ratings. The dashboard compares a three-model baseline with a blend that includes a fine-tuned language model. The [course slides, pp. 8-9](ppt/slides.pdf) report a further experiment with title rules.

| Experiment | Reported Kaggle RMSE |
| --- | ---: |
| LightGBM, XGBoost and neural network baseline | 0.69931 |
| 60% calibrated text prediction + 40% stacked prediction | **0.59770** |
| Same blend with 10 keyword pairs applied to review titles | **0.58296** |

![Dashboard showing the baseline, five ranked submissions and the 60/40 blend](docs/assets/dashboard-overview.png)

*The dashboard stops at the model blend. The extra rules map explicit titles such as "Five stars" directly to a rating. The scores above are historical results, not a fresh evaluation.*

### Compare blend weights

In the lower-left table, moving the text weight from 90% to 60% reduced RMSE from 0.61725 to 0.59770. Reducing it further to 50% raised RMSE to 0.60073. See the [experiment log](docs/progress/2026-06-20-ve-stacking-ratio-optimization.md) for the tested combinations.

![Dashboard comparing model runs and highlighting the lowest RMSE at 60% text and 40% stacking](docs/assets/dashboard-detail.png)

*Both screenshots come from the bundled dashboard. Its training status and rankings reflect that snapshot.*

## How it works

1. **Prepare the reviews.** Spark cleans the text, derives time features and joins each review to its product. The default session runs on local CPU cores.
2. **Make two predictions.** A DeBERTa text model reads the title and comment. Variance expansion (VE) adjusts the spread of its predictions toward the spread of training ratings. In parallel, Stacking V3 learns how to combine predictions from models using text, metadata and reviewer-product relationships.
3. **Blend and export.** The reported model combines the two estimates at 60/40. Each output row contains the original review `id` and a decimal `rating` between 1 and 5.

## Run the pipeline

For the first data-processing stage, use a Python environment with a Spark-compatible JDK and put the authorized course files `train.csv`, `test.csv` and `prodInfo.csv` in `data/`. From the repository root, run

```bash
python -m pip install -r code/requirements.txt
python code/etl/run_etl.py
```

Check `artifacts/etl/` for three Parquet datasets and `metrics.json`. Continue with [feature preparation, training and export](code/README.md#step-4-feature-engineering). The later stages require additional packages, cached features and compatible model checkpoints.

**Reproduction limits.** The [CSV generator](code/models/submit_stacking_v3.py) writes local candidates with text weights from 75% to 95% in five-point increments. It does not generate the reported 60/40 blend, apply the title rules or upload files to Kaggle. The [60/40 example](code/README.md#final-blending) shows the calculation with saved predictions. Check the exported IDs against `sample_submission.csv` before using a candidate.

## Team and use

PolyU COMP5434 Big Data Computing · Team 9 · Instructor Prof. Jieming SHI

MA Jiyuan, Yee Lok CHIU, ZHANG Boxin and YANG Ziting

Academic use only. Keep competition data and model artifacts out of version control.

## Documentation

| Goal | Start here |
| --- | --- |
| Check the input schema and evaluation rules | [Course specification](docs/specification/COMP5434_Project_Specification.pdf) |
| Run individual stages and check their inputs | [Code and reproduction guide](code/README.md) |
| Understand where Spark is used | [Distributed computing analysis](docs/reports/distributed-computing-analysis.md) |
| Inspect the models behind the ensemble | [Ensemble guide](docs/designs/ensemble-composition-guide.md) · [Stacking experiments](docs/changelog/2026-06-18-stacking-v3-ablation-study.md) |
| Review the reported results and resource costs | [Project report](docs/reports/2026-06-23-project-report-v1.md) · [Presentation](ppt/slides.pdf) |
