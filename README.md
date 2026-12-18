# Imbalanced Classification: Hand-Tuned Ensembles vs. AutoML

Predicting which bank customers will sign up for a term deposit after a marketing campaign, when only about 11% of customers do. Built for DATA 660 at the University of Maryland Global Campus.

![The accuracy paradox](figures/accuracy_paradox.png)

## The accuracy paradox

With an 89/11 class split, a model can score 90% accuracy while missing most of the customers the campaign is looking for. The two most accurate models here caught only 21% and 44% of subscribers:

| Model | Accuracy | Sensitivity (subscribers caught) | Balanced accuracy |
|---|---|---|---|
| Random forest (AutoML) | 90.1% | 21.4% | 59.9% |
| XGBoost (AutoML) | **90.3%** | 43.9% | 69.9% |
| Gradient boosting, hand-tuned + SMOTE | 88.5% | 55.2% | 73.7% |
| **Logistic regression (AutoML)** | 82.5% | **73.5%** | **78.6%** |

For a marketing team, a missed subscriber is lost revenue while an extra call is cheap. So **logistic regression is the right choice despite the lowest accuracy**: it catches about three times as many subscribers as the random forest and two-thirds more than XGBoost.

## Approach

**1. Hand-built ensembles** (`notebooks/01_ensembles_smote.ipynb`)
- Cleaned "unknown" values, dropped columns that were mostly missing, and one-hot encoded categories.
- Balanced the training data with SMOTE, applied only to the training split to avoid leakage.
- Trained base and tuned random forest and gradient boosting models, plus a stacking ensemble.
- Evaluated with balanced accuracy and F1 rather than plain accuracy.

| Model | Accuracy | Balanced accuracy | F1 |
|---|---|---|---|
| Random forest (base) | 88.5% | 65.6% | 0.882 |
| Random forest (tuned: 300 trees, depth 10) | 87.6% | 69.1% | 0.880 |
| Gradient boosting (base) | 88.0% | 72.9% | 0.886 |
| **Gradient boosting (tuned)** | **88.5%** | **73.7%** | **0.891** |
| Stacking ensemble | 88.2% | 72.0% | 0.887 |

**2. AutoML with PyCaret** (`notebooks/02_pycaret_automl.ipynb`)
- Same data with an 80/20 split and PyCaret's built-in SMOTE (`fix_imbalance=True`).
- Compared the top candidates (random forest, LightGBM, XGBoost, logistic regression and a linear SVM), then scored each on sensitivity, specificity and balanced accuracy.

**Takeaway:** AutoML found a better model faster, but only once the metric matched the business goal. Choosing the metric is the part automation can't do for you.

*Note:* the two notebooks clean the data slightly differently, so the comparison is directional rather than exact.

## Data

The notebooks use a course version of the UCI *Bank Marketing* dataset (`bank marketing campaign.csv`, not included here). The original is available from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/222/bank+marketing).

## Running it

```bash
pip install pandas numpy scikit-learn imbalanced-learn pycaret matplotlib seaborn
```

## Author

Caleb Hetrick · M.S. Data Analytics (AI & Machine Learning), University of Maryland Global Campus
