# ML Algorithms Comparer

A comparative supervised machine learning benchmark evaluating six classification algorithms across both **balanced** and **heavily imbalanced (`1:20`)** datasets. The repository implements an end-to-end tabular pipeline—from feature extraction and standardization to cross-metric model evaluation and undersampling analysis.

---

## Project Overview

| Specification | Details |
| :--- | :--- |
| **Task** | Supervised binary/multi-class classification under balanced and imbalanced regimes |
| **Algorithms Benchmarked** | Decision Tree, Bagging, AdaBoost, Gradient Boosting, Random Forest, Naive Bayes |
| **Imbalance Scenario** | `1:20` minority-to-majority ratio, mitigated via Random Undersampling |
| **Evaluation Metrics** | Accuracy, Precision, Recall, F1-Score, ROC Curve & AUC |
| **Stack** | Python · Scikit-learn · Pandas · NumPy · Matplotlib |

---

## Data Processing Pipeline

1. **Data Cleaning & Feature Engineering:** Extracts structured numerical features (`calcul_des_caracteristiques.py`) and exports processed feature tables to CSV (`caracteristiques.csv`).
2. **Train/Test Splitting:** Partitions the feature matrix for leakage-free evaluation.
3. **Feature Standardization:** Applies Z-score normalization via `StandardScaler` fit on training partitions.
4. **Class Imbalance Handling:** Evaluates minority-class degradation at a `1:20` class ratio and benchmarks **Random Undersampling** to recover minority-class recall.

---

## Results Overview

| Algorithm | Balanced Performance | Imbalanced Robustness |
| :--- | :---: | :---: |
| **Gradient Boosting** [4] | Excellent | Excellent |
| **Random Forest** [3] | Excellent | Excellent |
| **Bagging** [1] | Very Good | Good |
| **Decision Tree** | Good | Moderate |
| **AdaBoost** [2] | Good | Moderate |
| **Naive Bayes** | Poor | Poor |

### Key Findings
- **Ensemble dominance:** Bagging, Gradient Boosting, and Random Forest consistently outperformed single-estimator baselines on balanced splits.
- **Imbalance sensitivity:** Introducing a `1:20` skew severely degraded minority-class recall across simpler classifiers, masking failures when evaluated on accuracy alone.
- **Robustness under skew:** Random Forest and Gradient Boosting maintained the strongest precision–recall and ROC-AUC stability under class imbalance, whereas Naive Bayes underperformed across most metrics.

---

## Repository Structure

```text
ML-Algorithms-Comparer/
├── caracteristiques.csv              # Extracted feature dataset
├── calcul_des_caracteristiques.py    # Feature extraction and preprocessing pipeline
├── analyse_comparative_algorithme.py # Multi-algorithm training and metric comparison
├── analyse_classe_desequilibre.py    # 1:20 class-imbalance study and undersampling analysis
└── README.md                         # Project documentation
```

---

## Quick Start

```bash
git clone [https://github.com/gtfrans2re/ML-Algorithms-Comparer.git](https://github.com/gtfrans2re/ML-Algorithms-Comparer.git)
cd ML-Algorithms-Comparer

python -m venv .venv && source .venv/bin/activate
pip install pandas numpy scikit-learn matplotlib

# 1. Extract and export features
python calcul_des_caracteristiques.py

# 2. Run balanced multi-algorithm benchmark
python analyse_comparative_algorithme.py

# 3. Run imbalanced (1:20) and undersampling evaluation
python analyse_classe_desequilibre.py
```

---

## Future Improvements

- **Hyperparameter Optimization:** Systematic tuning via `GridSearchCV` / `RandomizedSearchCV` or Bayesian search.
- **Advanced Imbalance Strategies:** Benchmark **SMOTE** [5], class-weighted cost-sensitive losses, and precision–recall threshold calibration.
- **Model & Dataset Scaling:** Extend the benchmark to larger tabular datasets and gradient-boosted frameworks (XGBoost / LightGBM) or neural tabular baselines.

---

## References

1. Breiman, L. (1996). *Bagging Predictors*. Machine Learning, 24(2), 123–140.
2. Freund, Y., & Schapire, R. E. (1997). *A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting*. Journal of Computer and System Sciences, 55(1), 119–139.
3. Breiman, L. (2001). *Random Forests*. Machine Learning, 45(1), 5–32.
4. Friedman, J. H. (2001). *Greedy Function Approximation: A Gradient Boosting Machine*. The Annals of Statistics, 29(5), 1189–1232.
5. Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). *SMOTE: Synthetic Minority Over-sampling Technique*. Journal of Artificial Intelligence Research, 16, 321–357.
6. Pedregosa, F., Varoquaux, G., Gramfort, A., et al. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825–2830.

---

## Contributors

- **Francois Gonothi Toure** ([@gtfrans2re](https://github.com/gtfrans2re))
- **Martial Zachée Kaljob Kollo** ([@kaljob](https://github.com/kaljob))
