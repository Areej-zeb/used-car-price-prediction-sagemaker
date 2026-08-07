# Used Car Price Prediction 

## The task

Predict used car prices with XGBoost. Two phases: clean and prepare the data locally (**Part A**), then train and evaluate the model on AWS SageMaker (**Part B**) — without ever standing up a live prediction endpoint.

---

## Part A — Local data prep

**1. Started with messy raw data.**
4,009 car listings. Price and mileage were stored as text (`"$10,300"`, `"51,000 mi."`), ~600 values were missing, and some columns had far too many unique values to use directly — 1,898 distinct car models for 4,009 rows, for example.

**2. Cleaned the data and engineered features.**
Converted price/mileage to numbers, collapsed 61 messy transmission labels down to 4 categories, and pulled horsepower / engine size / cylinder count out of a free-text engine field using pattern matching.

**3. Removed extreme outliers** — a $2.9M listing, a 405,000-mile car — with a statistical range check. Kept 94.5% of the data.

**4. Built a preprocessing pipeline** that scales numeric columns and one-hot encodes categories. Critically, it's fit *only* on the training data, so the test set never leaks into that step — a common source of misleadingly good results if done wrong.

**5. Split 80/20 and exported** to the exact CSV format SageMaker's XGBoost expects — no headers, target price in the first column.

---

## Part B — Training on SageMaker

**1. Set up the AWS infrastructure.**
Created an S3 bucket, and an IAM role scoped to grant SageMaker access to just that one bucket. (AWS had just retired their old "auto-create role" wizard — Role Manager — so this was built manually in IAM instead, one extra step.)

![S3 bucket with train/test data uploaded](screenshot/Screenshot%202026-08-07%20181909.png)
![IAM execution role created](screenshot/Screenshot%202026-08-07%20184420.png)

**2. Spun up a SageMaker notebook instance** — `ml.t3.medium`, the smallest/cheapest option, since this instance is only for writing and running code, not the actual training compute.

![Notebook instance running](screenshot/Screenshot%202026-08-07%20185529.png)

**3. Pointed the built-in XGBoost algorithm at the S3 data** and ran a training job with **default hyperparameters** — no tuning, per the assignment. Only two settings had to be set explicitly (regression objective, number of boosting rounds); everything else used XGBoost's built-in defaults. Training itself ran on a separate, larger instance that spun up and shut itself down automatically when done.

![Setting hyperparameters and launching the training job](screenshot/Screenshot%202026-08-07%20195109.png)

**4. Evaluated the model without deploying a live endpoint** — a hard requirement of the assignment. Pulled the trained model file back down and scored it locally inside the notebook, instead of standing up any inference infrastructure.

**5. Shut down the notebook instance immediately** after evaluation to stop billing.

---

## Results

![Training log and final evaluation metrics](screenshot/Screenshot%202026-08-07%20195319.png)

| Metric | Value |
|---|---|
| RMSE | $8,285 |
| MAE | $5,712 |
| R² | 0.86 |

The model explains ~86% of price variance, right out of the box, with zero tuning.

## Bonus — predicting a price interactively

To make the model tangible beyond the batch test-set numbers above, the same trained model and preprocessing pipeline can also answer a one-off "what would this car sell for?" question — entered by hand, scored locally in the notebook. No live endpoint involved; it's just a function call against the already-loaded model, not a deployed server.

Example: a hypothetical 2020 Toyota, 45,000 miles, 280 hp V6, automatic, no accident, clean title →

![Interactive price prediction for a sample car](screenshot/Screenshot%202026-08-08%20000403.png)

**Predicted price: $34,658** — lines up well with real Toyota SUVs/trucks of similar age and mileage in the raw dataset (mostly $32k–$40k), a good sanity check that the model learned something sensible rather than memorizing numbers.
