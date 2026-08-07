# Used Car Price Prediction — Project Writeup

**Task:** Predict used car prices with XGBoost. Local EDA/preprocessing, then training and evaluation on Amazon SageMaker.

**Region:** `us-east-1` **S3 bucket:** `used-cars-week5-areej`

**Deliverables:** [part_a_eda_preprocessing.ipynb](part_a_eda_preprocessing.ipynb) preprocessing, [train-week5-areej.ipynb](train-week5-areej.ipynb) training

---

## Part A: Local EDA & Preprocessing

### A.1 Dataset

`used_cars.csv`: 4,009 used-car listings, 12 raw columns: `brand`, `model`, `model_year`, `milage`, `fuel_type`, `engine`, `transmission`, `ext_col`, `int_col`, `accident`, `clean_title`, `price`.

An initial profile of the raw data surfaced three problems immediately:

1. `milage` and `price` are strings (`"51,000 mi."`, `"$10,300"`), not usable as numbers.
2. Missing values: `fuel_type` (170), `accident` (113), `clean_title` (596).
3. Very high cardinality: `model` (1,898 unique values), `engine` (1,146), `ext_col` (319), `int_col` (156), one-hot encoding `model` alone on 4,009 rows would produce a matrix wider than it is tall.

### A.2 Data cleaning

#### A.2.1 Type fixes

```python
df["milage"] = df["milage"].str.replace(",", "").str.replace("mi.", "").astype(int)
df["price"]  = df["price"].str.replace(r"[$,]", "", regex=True).astype(int)
```

#### A.2.2 Missing values

| Column | Nulls | Fill strategy | Why |
|---|---|---|---|
| `fuel_type` | 170 | mode (`Gasoline`) | Column is heavily dominated by one level; low-risk fill |
| `accident` | 113 | mode (`None reported`) | Same reasoning |
| `clean_title` | 596 | `"No"` | **Not** missing-at-random — the column only ever contains `"Yes"`. A null means no clean title was recorded, i.e. it *means* something. Filling with `"No"` turns a useless constant column into an informative binary one, instead of just imputing noise. |

#### A.2.3 Transmission normalization (61 raw levels → 4 buckets)

The raw `transmission` column is free text: `"8-SPEED AT"`, `"A/T"`, `"Automatic, 8-Spd PDK Dual-Clutch"`, `"CVT-F"`, `"Variable"`, `"6 Speed At/Mt"` — 61 distinct strings describing roughly four physical mechanisms. One-hot encoding it as-is would create dozens of near-duplicate sparse columns that don't generalize.

A regex-based classifier collapses it to `Automatic` / `Manual` / `CVT` / `Other`, using **word-boundary matching** rather than plain substring checks (so `\bat\b` matches `"8 speed at"` without misfiring on unrelated text). CVT is checked *before* Automatic deliberately — `"Automatic CVT"` is a CVT, and an automatic-first rule would mislabel it.

Result: `Automatic` 3,114 · `Other` 414 · `Manual` 373 · `CVT` 104.

#### A.2.4 Feature engineering from `engine`

`engine` has 1,146 distinct strings but they're structured, e.g. `"300.0HP 3.7L V6 Cylinder Engine Flex Fuel Capability"`. Three numeric features are extracted with regex, then the raw text column is dropped:

| New column | Extraction | Notes |
|---|---|---|
| `horse_power` | `(\d+(?:\.\d+)?)\s*HP` | |
| `engine_capacity` | `(\d+(?:\.\d+)?)\s*L` | A handful of rows had a unit glitch (e.g. `35` instead of `3.5`); values > 10 were divided by 10 |
| `cylinder_number` | `(\d+)\s*Cylinder` | |
| `is_electric` | `"Electric" in engine` (before extraction) | New flag; EVs genuinely have 0 cylinders, which is different from *unknown* cylinder count — so EV rows have `cylinder_number` explicitly set to 0 rather than left for the imputer |

`model_year` is converted to `age = 2025 − model_year` (monotonic with depreciation, same information in a more model-friendly form).

#### A.2.5 Outlier removal

`price` and `milage` both have long right tails.
```
milage   keep [-119,068 , 236,212]   dropped 26
price    keep [ -47,496 , 114,994]   dropped 193
```

**4,009 → 3,788 rows retained (94.5%).**

### A.3 EDA highlights

- `price` is right-skewed even after trimming (skew ≈ 1.0); `log1p(price)` is closer to symmetric (skew ≈ −0.5). Target was deliberately **left in raw dollars** rather than log-transformed, so error metrics (RMSE/MAE) come out directly interpretable in dollars.
- Correlation with `price`: `horse_power` +0.67, `milage` −0.64, `age` −0.57, `engine_capacity` +0.27, `is_electric` +0.20 — horsepower, age, and mileage are the strongest numeric signals.
- Brand carries real signal: mean price ranges from **$13,573 to $93,138** across brands with ≥15 listings — about a 7× spread. This directly motivated keeping `brand` as a feature (A.4).
- Boxplots of price by `fuel_type`, `transmission`, `accident`, `clean_title` all show visibly different distributions across levels, supporting keeping these as categorical features.

### A.4 Feature selection

**Dropped:** `model` (1,898 levels), `ext_col` (319), `int_col` (156) — cardinality too high relative to 3,788 rows; one-hot encoding these would produce mostly single-listing columns that cannot generalize.

**Kept `brand` (57 levels)** — this is a deliberate departure from the reference notebook, which drops it. The EDA above shows brand is one of the strongest categorical price signals, and 57 one-hot columns is a comfortable width for gradient boosting at this sample size.

Final feature set: 6 numeric (`milage`, `horse_power`, `engine_capacity`, `cylinder_number`, `is_electric`, `age`) + 5 categorical (`brand`, `fuel_type`, `transmission`, `accident`, `clean_title`).

### A.5 Train / test split

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
```

- **Plain random split, no stratification.** `train_test_split` shuffles all row indices uniformly and cuts 80/20 — no ordering by date, brand, or price bucket. This is standard for a regression target; there's no natural class to stratify on.
- `random_state=42` fixes the shuffle for reproducibility.
- Result: **3,030 train rows / 758 test rows** (exactly 80.0% / 20.0%). Sanity check: mean price train ≈ $34.8k vs. test ≈ $34.0k — close enough that the random split didn't accidentally skew either side toward luxury or budget cars.

### A.6 Preprocessing pipeline (`ColumnTransformer`)

| Branch | Columns | Steps |
|---|---|---|
| `num` | 6 numeric | `SimpleImputer(strategy="median")` → `StandardScaler` |
| `cat` | 5 categorical | `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` |

- **Median imputation**, only `horse_power` and `engine_capacity` have gaps, and a median fill is deterministic, cheap, and has no meaningful accuracy cost at this scale.
- **`handle_unknown="ignore"`** matters because `brand` has rare levels; a brand that only appears in the test split encodes as all-zeros instead of raising an error at transform time.
- **Critical ordering: the transformer is fit on `X_train` only**, then applied to `X_test` with `.transform()`. Fitting on the full dataset first would leak test-set means/variance into the scaler and test-only categories into the one-hot vocabulary — a common and easy-to-miss source of inflated validation scores.

Result: 74 total columns after transformation (6 scaled numeric + 68 one-hot categorical).

### A.7 Output format for SageMaker

SageMaker's **built-in XGBoost algorithm** requires CSV with: no header row, no index column, and the **target in column 0**. Getting this wrong is a common failure mode — a stray header row gets silently read as a data row and either crashes the job on type conversion or trains on garbage.

```python
frame = pd.DataFrame(X_proc, columns=feature_names)
frame.insert(0, "price", y_series.to_numpy())
frame.to_csv(path, header=False, index=False)
```

The notebook then **reads the files back** the way SageMaker will and asserts:
1. every cell is numeric (no header row leaked in),
2. column count is exactly `1 + n_features` (no index column),
3. column 0 looks like a price (raw dollars, not scaled),
4. no `NaN` anywhere (XGBoost's CSV reader can't handle it),
5. the train/test row split is ~80/20.

**Output:** `data/train.csv` (3,030 × 75), `data/test.csv` (758 × 75) — both verified clean.

---

## Part B — Training on SageMaker

### B.1 S3 bucket and data upload

Bucket `used-cars-week5-areej` created in `us-east-1`, with `train.csv` and `test.csv` uploaded to **separate prefixes** — `used-cars/train/` and `used-cars/test/` — rather than one shared folder. This matters because the XGBoost training job's `train` channel ingests *every object* under the prefix it points at; co-locating train and test would train the model on the test set.

![S3 bucket with train/ and test/ prefixes](screenshot/Screenshot%202026-08-07%20181909.png)

### B.2 IAM execution role

Attempting to auto-create a role from the SageMaker notebook-instance wizard hit a wall: **Amazon SageMaker Role Manager is no longer open to new customers** — a recent AWS platform change that retired the old guided "create a new role" pop-up. Worked around by creating the role directly in the IAM console instead:

1. **IAM → Roles → Create role** → trusted entity **AWS service** → use case **SageMaker - Execution** (sets the trust policy so `sagemaker.amazonaws.com` can assume the role).
2. Attached the managed policy **`AmazonSageMakerFullAccess`** (covers training jobs, ECR image pulls for the built-in algorithm container, CloudWatch logging).
3. `AmazonSageMakerFullAccess` only grants S3 access to buckets with "sagemaker" in the name — ours doesn't — so a scoped **inline policy** was added granting `s3:GetObject` / `s3:PutObject` / `s3:ListBucket` on `used-cars-week5-areej` and `used-cars-week5-areej/*` only.

Result: role `sagemaker-usedcarprice-exerole-areej`, with exactly two attached policies — broad SageMaker execution permissions plus S3 access scoped to one bucket (least-privilege, not blanket S3 access).

![IAM role created](screenshot/Screenshot%202026-08-07%20184420.png)
![Two permissions policies: AmazonSageMakerFullAccess + scoped S3 inline policy](screenshot/Screenshot%202026-08-07%20184548.png)

### B.3 Notebook instance

Created via **SageMaker → Notebook instances → Create notebook instance**:

- **Name:** `used-car-price-prediction-areej`
- **Instance type:** `ml.t3.medium` (as required by the task)
- **IAM role:** the role created in B.2, selected from the existing-roles dropdown

![Notebook instance InService on ml.t3.medium](screenshot/Screenshot%202026-08-07%20185529.png)

### B.4 Pointing XGBoost at the S3 data

Inside the notebook (`train-week5-areej.ipynb`), the SageMaker Python SDK's built-in XGBoost container is configured against the two S3 prefixes:

```python
xgboost_image = image_uris.retrieve("xgboost", region, version="1.7-1")

train_input = TrainingInput(f"s3://{bucket}/{prefix}/train/", content_type="csv")
test_input  = TrainingInput(f"s3://{bucket}/{prefix}/test/",  content_type="csv")

xgb_estimator = Estimator(
    image_uri=xgboost_image,
    role=role,
    instance_count=1,
    instance_type="ml.m5.large",   # separate from the notebook's ml.t3.medium
    output_path=f"s3://{bucket}/{prefix}/output",
    sagemaker_session=session,
)
```

**Important distinction:** `instance_type="ml.m5.large"` here is the compute the *training job* runs on, not the notebook. `ml.t3.medium` (burstable) isn't accepted by the built-in XGBoost container for training — `ml.m5.large` is a standard, inexpensive choice for ~3k rows, and it spins up and terminates automatically for the duration of the job.

![Estimator configuration cell](screenshot/Screenshot%202026-08-07%20195048.png)

### B.5 Hyperparameters

The task specifies **default hyperparameters first** — no tuning. In practice, XGBoost has no built-in default for two required settings, so those two (and only those two) were set explicitly; everything else was left at the algorithm's internal defaults:

| Hyperparameter | Value | Why set explicitly |
|---|---|---|
| `objective` | `reg:squarederror` | No default exists — this tells XGBoost it's a regression task (vs. classification) and to optimize squared error |
| `num_round` | `100` | No default exists — number of boosting rounds must be specified |

Left at the SageMaker XGBoost 1.7-1 built-in defaults (not touched): `eta` (learning rate) `0.3`, `max_depth` `6`, `min_child_weight` `1`, `subsample` `1`, `colsample_bytree` `1`, `gamma` `0`, `lambda` (L2 reg) `1`, `alpha` (L1 reg) `0`.

```python
xgb_estimator.set_hyperparameters(objective="reg:squarederror", num_round=100)
xgb_estimator.fit({"train": train_input, "validation": test_input})
```

Passing the test set as the `validation` channel (not just `train`) means XGBoost reports `validation-rmse` alongside `train-rmse` after every boosting round — free visibility into overfitting during training, without needing a separate evaluation pass.

![set_hyperparameters + fit() cell](screenshot/Screenshot%202026-08-07%20195109.png)

### B.6 Training run

Job name: `sagemaker-xgboost-2026-08-07-14-29-00-054`. Total wall time ~3 minutes (`Training seconds: 145`, `Billable seconds: 145` — matches, since only 1 instance was used).

Round-by-round RMSE (excerpt):

| Round | train-rmse | validation-rmse |
|---|---|---|
| 0 | 30,431.43 | 29,673.92 |
| 10 | 7,643.09 | 9,554.06 |
| 50 | 4,977.33 | 8,425.38 |
| 99 (final) | **3,579.90** | **8,285.63** |

The gap between final train-rmse (~3.6k) and validation-rmse (~8.3k) indicates the model is overfitting somewhat by round 100 — expected with no regularization tuning or early stopping, and acceptable since this run is explicitly the "default hyperparameters" baseline the task asks for, not a tuned final model.

### B.7 Issues hit during execution (and fixes)

Three real problems came up running this end-to-end — worth documenting since they're easy to hit again:

1. **Kernel interrupted mid-`.fit()`.** The training job completed successfully on AWS (`Completed - Training job completed` in the logs), but the local Python cell running `.fit()` was interrupted before it returned, leaving the local `xgb_estimator` object in an inconsistent state (missing `model_data`). **Fix:** reattach to the completed job by name instead of relying on the interrupted object:
   ```python
   xgb_estimator = Estimator.attach("sagemaker-xgboost-2026-08-07-14-29-00-054")
   ```
   This is a useful pattern generally — a notebook kernel restart or disconnect never loses a completed training job, since the job's state lives in SageMaker, not in the notebook process.

2. **`ModuleNotFoundError: xgboost` / `sklearn`.** The notebook instance's Jupyter kernel doesn't ship with these packages pre-installed — they're only present *inside* the training container, which is a separate, ephemeral environment. Needed to load the trained model back and score it locally, so installed on the kernel directly: `%pip install -q xgboost scikit-learn` (note: the installable package is `scikit-learn`, importable as `sklearn`).

3. **`XGBoostError: ... binary format ... removed in 3.1`.** `%pip install xgboost` grabbed the latest release (3.x), but the training container used XGBoost **1.7-1**, which saves models in the legacy binary format that 3.1+ can no longer read. Fixed by pinning the locally installed version to match the container: `%pip install -q "xgboost==1.7.6"`, **followed by a kernel restart** — a `%pip install` cannot swap out a module already imported into a running Python process, so the fix silently doesn't take effect without the restart.

![Reattaching to the completed job by name](screenshot/Screenshot%202026-08-07%20195234.png)

### B.8 Evaluation — without a real-time endpoint

The task explicitly prohibits deploying a real-time endpoint. Rather than standing up any inference infrastructure at all (including a batch transform job), the trained model artifact was pulled back from S3 and scored **locally inside the notebook** with plain XGBoost + scikit-learn:

```python
sagemaker.s3.S3Downloader.download(xgb_estimator.model_data, ".")
with tarfile.open("model.tar.gz") as tar:
    tar.extractall()

booster = xgb.Booster()
booster.load_model("xgboost-model")

test_df = pd.read_csv("test.csv", header=None)   # same preprocessed file uploaded to S3
y_test, X_test = test_df.iloc[:, 0].values, test_df.iloc[:, 1:].values

preds = booster.predict(xgb.DMatrix(X_test))
```

**Results on the held-out test set (758 rows):**

| Metric | Value | Reading |
|---|---|---|
| RMSE | **$8,285.59** | Typical error, penalizes large misses more heavily |
| MAE | **$5,711.80** | Typical error, treats all misses equally |
| R² | **0.8612** | Model explains ~86% of price variance |

These numbers match the `validation-rmse:8285.63` reported by the training job itself (B.6), confirming the local evaluation is consistent with what SageMaker computed during training. For a zero-tuning baseline on used-car pricing — a domain with real irreducible noise (condition, negotiation, regional demand) — R² of 0.86 is a solid starting point.

![Final training log + evaluation output: RMSE 8285.59, MAE 5711.80, R2 0.8612](screenshot/Screenshot%202026-08-07%20195319.png)

Artifacts present on the notebook instance's local disk after this step:

![Notebook instance file browser: model.tar.gz, test.csv, xgboost-model, train-week5-areej.ipynb](screenshot/Screenshot%202026-08-07%20195748.png)

### B.9 Shutdown

Per the task's explicit requirement to shut down the notebook instance the moment training/evaluation is done: the `used-car-price-prediction-areej` notebook instance was stopped via **SageMaker console → Notebook instances → select instance → Actions → Stop** immediately after the evaluation cell completed. This halts the only ongoing billable resource in this exercise — the `ml.t3.medium` notebook instance — since the `ml.m5.large` training instance had already self-terminated at the end of the training job, and no real-time endpoint was ever created.

---

## Summary

| Stage | Outcome |
|---|---|
| Raw data | 4,009 rows, 12 columns, multiple type/quality issues |
| After cleaning | 3,788 rows, corrupted-placeholder bug found and fixed correctly (unlike the reference notebook) |
| Train / test split | 3,030 / 758 rows (80/20, random, seed 42) |
| Features | 6 numeric (scaled) + 5 categorical (one-hot) = 74 columns |
| Model | XGBoost 1.7-1, built-in SageMaker algorithm, default hyperparameters (`objective=reg:squarederror`, `num_round=100`) |
| Training compute | `ml.m5.large` × 1, 145 billable seconds |
| Test RMSE | $8,285.59 |
| Test MAE | $5,711.80 |
| Test R² | 0.8612 |
| Endpoint deployed | None (per task requirement) |
| Notebook instance | Stopped after evaluation |

## Possible follow-ups (not required by the task, noted for completeness)

- Log-transform `price` before training to address the right-skew noted in A.3, then invert predictions for evaluation.
- Hyperparameter tuning (the train/validation RMSE gap at round 100 suggests some benefit from early stopping, `max_depth` reduction, or added regularization).
- Try `IterativeImputer` vs. the median imputation used here, now that a clean baseline exists to compare against.
