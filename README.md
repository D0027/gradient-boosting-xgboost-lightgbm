<div align="center">

# 🚀 Gradient Boosting for Credit Risk
### XGBoost vs LightGBM vs HistGradientBoosting: an honest comparison

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-189FDD)
![LightGBM](https://img.shields.io/badge/LightGBM-02569B)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)

</div>

---

## 🎯 Objective

Predict whether a loan will **default** (`loan_status = 1`) from borrower and loan details, and understand **how gradient boosting actually works**:

- learning rate vs number of trees
- early stopping
- built-in feature importance vs permutation importance
- an **honest** comparison with Logistic Regression and Random Forest (including the parts where tuning didn't help)

**Dataset:** [Credit Risk Dataset](https://www.kaggle.com/datasets/laotse/credit-risk-dataset): 32,581 loans, 11 features, 21.82% defaults.

---

## ⚡ Highlights

| Result | Value |
|---|---|
| 🥇 Best CV model | **XGBoost**, ROC-AUC **0.9485 ± 0.0029** (5-fold) |
| 🧪 Test ROC-AUC (early-stopped XGBoost) | **0.9529** (6,482 loans, used once) |
| 🌲 Random Forest / 📈 Logistic Regression (CV) | 0.9299 / 0.8631 |
| 🤝 XGBoost vs LightGBM vs HistGB | within **~0.004** CV AUC: practically tied |
| 🎚️ Learning rate 0.3 vs 0.03 | best at **70** vs **1,234** trees |
| 🎛️ Randomized search | **didn't help** (0.9481 vs 0.9485 CV AUC) |
| ⚖️ Threshold 0.5 → 0.3 | missed defaults 352 → 274, false alarms 44 → 168 |

---

## 🔄 Pipeline

```mermaid
flowchart LR
    A[📥 Load CSV] --> B[🔎 EDA]
    B --> C[🧹 Clean<br/>duplicates + impossible values]
    C --> D[✂️ Stratified split<br/>80/20]
    D --> E[🧱 Baselines<br/>Dummy · LogReg · RF]
    D --> F[🌲 Boosters<br/>HistGB · XGBoost · LightGBM]
    F --> G[🎚️ Learning rate<br/>vs trees]
    G --> H[⏹️ Early stopping]
    H --> I[🎛️ Randomized search]
    E --> J[🧪 Test set<br/>used once]
    I --> J
    J --> K[🏷️ Feature importance]
    J --> L[⚖️ Thresholds +<br/>error analysis]
```

---

## 📂 Project Structure

```
gradient-boosting-xgboost-lightgbm/
├── data/
│   └── credit_risk_dataset.csv          # the dataset
├── images/                              # all plots used below
├── gradient_boosting_credit_risk.ipynb  # executed notebook with outputs
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🔎 Step 1–3: Data, EDA and Cleaning

![EDA overview](images/01_eda_overview.png)

- **21.82%** default rate → imbalanced, so I track **ROC-AUC** and **PR-AUC**, not just accuracy.
- `loan_grade` is a very strong signal: default rate goes from **10.0% (A)** to **98.4% (G)**, with a big jump from **C (20.7%)** to **D (59.0%)**.
- Cleaning: dropped **165 duplicates**, **5 rows with age > 100** (max was 144) and **2 rows with employment length > 60** (max was 123) → **32,409 rows**.
- Missing values (`loan_int_rate` 3,116, `person_emp_length` 895) are **left as NaN** for the boosters (they learn where missing values go) and imputed **inside the pipeline** for LogReg / RF, so there's no leakage.

---

## 🧱🌲 Step 4–6: Baselines vs Boosting (5-fold CV on the training set)

![CV comparison](images/02_cv_comparison.png)

| Model | CV ROC-AUC | CV PR-AUC | CV Accuracy |
|---|---|---|---|
| **XGBoost** | **0.9485 ± 0.0029** | **0.9053** | 0.9348 |
| LightGBM | 0.9465 ± 0.0019 | 0.9033 | 0.9355 |
| HistGradientBoosting | 0.9449 ± 0.0026 | 0.9010 | 0.9348 |
| Random Forest (300 trees) | 0.9299 ± 0.0035 | 0.8815 | 0.9292 |
| Logistic Regression | 0.8631 ± 0.0046 | 0.7066 | 0.8541 |
| Dummy (prior) | 0.5000 | 0.2187 | 0.7813 |

- A dummy model already gets **78% accuracy** while knowing nothing. That's why accuracy is not the main metric.
- All three boosters beat Random Forest by **~0.015–0.019 AUC**. The gap **between** boosters (~0.004) is about the size of the fold-to-fold noise.

---

## 🎚️ Step 7: Learning Rate vs Number of Trees

![Learning rate vs trees](images/03_learning_rate_vs_trees.png)

| Learning rate | Best #trees | Best val log-loss | Val log-loss @1,500 | Train log-loss @1,500 |
|---|---|---|---|---|
| 0.3 | 70 | 0.1977 | 0.3135 | 0.0032 |
| 0.1 | 373 | 0.1939 | 0.2316 | 0.0211 |
| 0.03 | 1,234 | **0.1907** | 0.1918 | 0.0859 |

- A big learning rate peaks early and then **overfits hard** (train loss → 0.0032 while validation loss climbs).
- A small learning rate needs more trees but gives a slightly better and **much flatter** (more forgiving) curve.

---

## ⏹️ Step 8: Early Stopping (lr = 0.03, patience 100)

| Model | Best #trees | Validation ROC-AUC |
|---|---|---|
| XGBoost | 1,234 | 0.9493 |
| LightGBM | 972 | 0.9481 |
| HistGradientBoosting | 576 | 0.9444 |

The final models are refitted on the full training set with these tree counts. (HistGB uses its own internal 10% split, so it's not perfectly comparable.)

---

## 🎛️ Step 9: Does Tuning Help?

A randomized search (20 combinations × 3 folds) over learning rate, depth, subsampling and regularization:

- Best 3-fold AUC: **0.9468**
- Same 5 folds as the other models: tuned **0.9481** vs default **0.9485** → **tuning did not help.** With good defaults and a sensible learning rate, the data, not the hyperparameters, is the limit.

---

## 🧪 Step 10: Test Set (6,482 loans, 1,418 defaults, used once)

![ROC and PR curves](images/04_roc_pr_curves.png)

| Model | ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| XGBoost (tuned) | 0.9541 | 0.9143 | 0.9411 | 0.9735 | 0.7511 | 0.8479 |
| **XGBoost (early-stopped)** | 0.9529 | 0.9132 | 0.9389 | 0.9604 | 0.7518 | 0.8434 |
| LightGBM (early-stopped) | 0.9527 | 0.9136 | 0.9400 | 0.9716 | 0.7475 | 0.8450 |
| HistGradientBoosting | 0.9493 | 0.9085 | 0.9383 | 0.9678 | 0.7426 | 0.8404 |
| Random Forest | 0.9358 | 0.8911 | 0.9334 | 0.9695 | 0.7179 | 0.8250 |
| Logistic Regression | 0.8639 | 0.6939 | 0.8485 | 0.7234 | 0.4979 | 0.5898 |

- The tuned model came out on top here even though it was slightly behind in CV. The top four are within **~0.005 AUC** on one split, so that's **noise**. I keep the early-stopped XGBoost (chosen before looking at the test set) as the main model.
- The boosters are very **precise (~0.96–0.97)** but **miss about a quarter of defaults** at threshold 0.5.

---

## 🏷️ Step 11: Feature Importance: Gain vs Permutation

![Feature importance](images/05_feature_importance.png)

| Feature | Gain share | Permutation ΔAUC (test) |
|---|---|---|
| person_income | 0.0550 | **0.1061** |
| loan_percent_income | 0.1913 | 0.1007 |
| loan_grade | **0.3441** | 0.0847 |
| person_home_ownership | 0.2208 | 0.0830 |
| loan_intent | 0.0873 | 0.0469 |
| loan_int_rate | 0.0177 | 0.0058 |
| cb_person_default_on_file | 0.0103 | -0.0002 |

- **The two methods disagree:** gain puts `loan_grade` first, but permutation puts `person_income` first. Gain measures training-loss reduction from splits; permutation measures how much the **test** score drops when a feature is shuffled.
- `loan_int_rate` barely matters because it's largely set by `loan_grade` (redundant information).
- ⚠️ Importance shows what the model uses, **not causation**.

---

## ⚖️ Step 12: Threshold Trade-off and Error Analysis

![Threshold and confusion matrix](images/06_threshold_confusion.png)

| Threshold | Caught defaults | Missed defaults | False alarms | Precision | Recall |
|---|---|---|---|---|---|
| 0.2 | 1,194 | 224 | 385 | 0.7562 | 0.8420 |
| 0.3 | 1,144 | 274 | 168 | 0.8720 | 0.8068 |
| 0.5 | 1,066 | 352 | 44 | 0.9604 | 0.7518 |

- Moving from 0.5 to 0.3 catches **78 more defaults** for **124 more false alarms**, with almost the same F1. In lending a missed default usually costs more, so the threshold should come from real costs.
- Grade **C** is the hardest grade (accuracy **0.901**).
- Missed defaults **look like safe borrowers**: median loan-to-income **0.14 vs 0.30**, interest rate **11.86 vs 14.22**, income **53,775 vs 38,000** compared with caught defaults. The reason they defaulted isn't in the data.

---

## ✅ Conclusion

1. **Gradient boosting was the best family** on this tabular data, clearly ahead of Random Forest and Logistic Regression in CV and on the test set.
2. **XGBoost, LightGBM and HistGradientBoosting are practically tied.**
3. **Smaller learning rate + early stopping** gave the best and most stable results.
4. **Hyperparameter tuning didn't help** here, and I report that honestly.
5. **Permutation importance > gain importance** for understanding what the model relies on.
6. The threshold should be chosen from **business costs**, not left at 0.5.

⚠️ *Caveats: one dataset, one 6,482-row test split; small AUC differences are noise. This is a learning project, not a real credit-scoring system (no fairness audit, calibration check or time-based validation).*

---

## ▶️ How to Run

**Locally**
```bash
git clone https://github.com/D0027/gradient-boosting-xgboost-lightgbm.git
cd gradient-boosting-xgboost-lightgbm
pip install -r requirements.txt
jupyter notebook gradient_boosting_credit_risk.ipynb
```

**On Kaggle**
1. Create → New Notebook → File → Import Notebook → upload the `.ipynb`
2. Add Input → **Credit Risk Dataset** (laotse)
3. Run All. The loader finds the CSV automatically.

---

## 🎤 Interview Questions

<details>
<summary><b>1. What is gradient boosting?</b></summary>

An ensemble that builds small trees one after another; each new tree fits the gradient of the loss (the current errors) of all previous trees, scaled by the learning rate.
</details>

<details>
<summary><b>2. Bagging (Random Forest) vs boosting?</b></summary>

Bagging trains deep trees in parallel on bootstrap samples and averages them (reduces variance). Boosting trains shallow trees sequentially to fix errors (reduces bias). Here boosting won: 0.9485 vs 0.9299 CV AUC.
</details>

<details>
<summary><b>3. What does the learning rate do?</b></summary>

It shrinks each tree's contribution. lr 0.3 was best at 70 trees, lr 0.03 at 1,234 trees with a better validation log-loss (0.1907 vs 0.1977).
</details>

<details>
<summary><b>4. What happens if you add too many trees?</b></summary>

Overfitting. With lr 0.3, validation log-loss rose from 0.1977 to 0.3135 at 1,500 trees while training log-loss fell to 0.0032.
</details>

<details>
<summary><b>5. How does early stopping work?</b></summary>

Watch a validation metric after each tree and stop when it hasn't improved for N rounds (100 here), keeping the best iteration. The validation set comes from the training data, never the test set.
</details>

<details>
<summary><b>6. XGBoost vs LightGBM vs HistGradientBoosting?</b></summary>

All are histogram-based boosters with native missing-value handling. XGBoost adds L1/L2 regularization on leaf weights, LightGBM grows trees leaf-wise, HistGB is scikit-learn's own version. Here they were within ~0.004 CV AUC.
</details>

<details>
<summary><b>7. How do boosters handle missing values?</b></summary>

At each split they learn a default direction for NaNs, so the 3,116 missing interest rates stayed as NaN.
</details>

<details>
<summary><b>8. Why not use accuracy?</b></summary>

A dummy model that always predicts "no default" already gets 78.1% accuracy. ROC-AUC and PR-AUC aren't fooled by the imbalance.
</details>

<details>
<summary><b>9. Did hyperparameter tuning help?</b></summary>

No: 0.9481 CV AUC vs 0.9485 for the default XGBoost. On the test set it was slightly ahead (0.9541 vs 0.9529), but that's within noise.
</details>

<details>
<summary><b>10. Gain importance vs permutation importance?</b></summary>

Gain = training-loss reduction from splits on a feature (biased). Permutation = drop in test score when the feature is shuffled. Gain put loan_grade first (34.4%); permutation put person_income first (ΔAUC 0.1061).
</details>

<details>
<summary><b>11. Why is loan_int_rate unimportant?</b></summary>

It's mostly determined by loan_grade, so the information is redundant; shuffling it dropped AUC by only 0.0058.
</details>

<details>
<summary><b>12. How would you pick the decision threshold?</b></summary>

From the cost of errors. At 0.5: 352 missed defaults, 44 false alarms. At 0.3: 274 missed, 168 false alarms. Pick it on validation data using real costs.
</details>

---

## 👤 Author

**Deepak Yadav**

[![GitHub](https://img.shields.io/badge/GitHub-D0027-181717?logo=github)](https://github.com/D0027)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-deepakyadav027-0A66C2?logo=linkedin)](https://www.linkedin.com/in/deepakyadav027)
[![Portfolio](https://img.shields.io/badge/Portfolio-d0027.github.io-FF5722?logo=googlechrome&logoColor=white)](https://d0027.github.io)

⭐ If you found this useful, consider giving the repo a star!
