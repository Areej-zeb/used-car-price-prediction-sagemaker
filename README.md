# Used Car Price Prediction

End-to-end regression project: clean and prepare a used-car listings dataset locally with scikit-learn, then train and evaluate an XGBoost model on Amazon SageMaker.

## Results

| Metric | Value |
|---|---|
| RMSE | $8,285 |
| MAE | $5,712 |
| R² | 0.86 |

XGBoost, default hyperparameters, no tuning.

## Structure

```
part_a_eda_preprocessing.ipynb   Local EDA, cleaning, feature engineering, ColumnTransformer pipeline, train/test split
train-week5-areej.ipynb          SageMaker training job, evaluation, interactive prediction demo
used_cars.csv                    Raw source data
data/                            Preprocessed train.csv / test.csv (SageMaker XGBoost input format)
artifacts/                       Fitted preprocessing pipeline + feature metadata
screenshot/                      AWS console screenshots referenced in the writeup
WRITEUP.md                       Full technical writeup — every decision, and the why behind it
WALKTHROUGH.md                   Condensed version for a quick walkthrough
```

## Approach

**Part A — local preprocessing**
- Cleaned raw text fields (price, mileage), handled missing values based on *why* each column was missing rather than a single blanket strategy
- Found and fixed a data-corruption bug that a common reference notebook for this dataset gets wrong (mislabels ~45 gas cars as electric)
- Engineered numeric features (horsepower, engine displacement, cylinder count) out of a free-text engine description via regex
- Collapsed a 61-value transmission field into 4 meaningful categories
- Removed statistical outliers, built a `ColumnTransformer` (scaling + one-hot encoding) fit only on the training split, exported SageMaker-ready CSVs

**Part B — training on SageMaker**
- S3 bucket with train/test data under separate prefixes
- IAM execution role scoped to that one bucket
- `ml.t3.medium` notebook instance; training job on a separate `ml.m5.large` instance using the built-in XGBoost algorithm
- Evaluated on the held-out test set without deploying a real-time endpoint — model scored locally instead
- Notebook instance stopped immediately after evaluation

Full detail, including issues hit along the way and how they were resolved, is in [WRITEUP.md](WRITEUP.md).

## Stack

Python · pandas · scikit-learn · XGBoost · AWS SageMaker · AWS S3 · AWS IAM
