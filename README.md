# Credit Card Default Prediction

Predicts whether a credit card client will default on next month's payment, using the
UCI "Default of Credit Card Clients" dataset (30,000 clients in Taiwan, April–September 2005).
The whole project lives in one notebook, [`credit_card_default_model.ipynb`](credit_card_default_model.ipynb),
which goes from raw data to a tuned stacking ensemble and answers the dataset's two research questions.

## Results at a glance

All models are scored with stratified 10-fold cross-validation on the training set (23,972 clients)
and checked once on a held-out test set (5,993 clients). Precision, recall and F1 are for the "default" class.

| Model | CV ROC AUC | Test ROC AUC |
|---|---|---|
| Logistic regression (baseline, L1) | 0.769 | 0.760 |
| Logistic regression (tuned) | 0.770 | 0.759 |
| Random forest (tuned) | 0.788 | 0.777 |
| **Stacking ensemble (LR + RF + tree → LR)** | **0.789** | **0.777** |

The final stacking ensemble reaches 0.76 accuracy on the test set, with 0.63 recall and 0.46 precision
for defaulters (the classes are imbalanced, ~22% default).

**What predicts default?**
- **Repayment history dominates.** The number of late months, the worst delay and the most recent
  repayment status (`PAY_0`) lead every ranking.
- **Credit use and capacity come next:** utilization (bill ÷ credit limit), the credit limit and recent payments.
- **Demographics matter least.** Default rates do differ by sex, education, marital status and age
  (all chi-square p < 0.001), but by only a few percentage points, and the models barely use them once
  payment history is known. `SEX` could likely be dropped, which helps with fairness, at little cost.

## Notebook walkthrough

1. **Load dataset** – downloads `uciml/default-of-credit-card-clients-dataset` from Kaggle with
   `kagglehub`, falling back to the local copy in `data/dataset.xls`.
2. **Prepare training data** – documents every column, removes 35 duplicate clients, merges undocumented
   `EDUCATION` codes, adds engineered features (delinquency count / max / mean, monthly and mean utilization,
   payment ratios, mean bill and payment) and makes a stratified 80/20 split. Preprocessing one-hot encodes
   demographics, ordinal-encodes repayment status, log-transforms skewed money amounts and scales numbers.
3. **Baseline model** – class-balanced, L1-regularized logistic regression.
4. **Compare data-preparation choices** – four encoding variants scored under identical cross-validation.
   One-hot repayment status gives the best linear model.
5. **Test and optimize the baseline** – cross-validation, ROC curve and a `GridSearchCV` over `C` and L1/L2.
6. **Compare models** – decision tree and random forest against the baseline, then tune the random forest
   (`max_depth`, `min_samples_leaf`).
7. **Ensemble learning** – soft voting and stacking over logistic regression, random forest and a decision tree.
   Each base learner keeps its own preprocessing pipeline so nothing leaks between folds.
8. **Answer the dataset's two questions** – default rate by demographic group with chi-square tests, and
   feature strength via single-feature ROC AUC and permutation importance.

Throughout, every encoder and scaler is fit inside the cross-validation folds, and the test set is only
used for final checks.

## Team and responsibilities

CS 4661 – Introduction to Data Science, Cal State LA (Fall 2026), Prof. Mohammad Pourhomayoun.

| Member | Role | Contributions |
|---|---|---|
| Elliot Gong | Preprocessing and training | Data loading and cleaning, feature engineering, baseline model, encoding comparison, feature-importance analysis |
| Angel Martinez | Cross-validation | Stratified 10-fold cross-validation setup, with the same folds reused for tuning and model comparison |
| Joshua Xotoy | Ensemble learning | Decision tree, soft-voting and stacking ensembles |
| Miguel Valadez | Testing | Logistic regression tuning, ROC curves, baseline vs. tuned model comparison |

## Getting started

Requires Python 3.11+.

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\Activate.ps1
```

```powershell
pip install -r requirements.txt
```

Then open `credit_card_default_model.ipynb` in Jupyter or VS Code and run all cells. A full run takes a few
minutes, mostly for the grid searches and ensembles. If the Kaggle download fails (for example offline),
the notebook reads `data/dataset.xls` instead.

## Repository layout

```
credit_card_default_model.ipynb   # the full analysis
data/dataset.xls                  # local copy of the UCI dataset (fallback)
requirements.txt                  # Python dependencies
```

## Data source

Yeh, I. C., & Lien, C. H. (2009). *The comparisons of data mining techniques for the predictive accuracy
of probability of default of credit card clients.* Expert Systems with Applications, 36(2), 2473–2480.
Available from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
and [Kaggle](https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset).

## License

[MIT](LICENSE)
