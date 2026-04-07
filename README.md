# ML Algorithms Comparer

This project was developed as part of the **INF7370 – Machine Learning** course. It focuses on the **implementation, evaluation, and comparison of multiple supervised learning algorithms** on both **balanced and imbalanced datasets**.

The goal is to understand how different models behave under varying data distributions, particularly in the context of **classification problems involving class imbalance**.

---

## Project Objectives

- Implement and analyze multiple **classification algorithms**
- Compare their performance using standard metrics:
  - Accuracy
  - Precision / Recall
  - F1-score
  - AUC (ROC Curve)
- Study the impact of **class imbalance** on model performance
- Apply **data preprocessing and feature engineering techniques**
- Evaluate and interpret model results

---

## Algorithms Implemented

- Decision Tree  
- Bagging  
- AdaBoost  
- Gradient Boosting  
- Random Forest  
- Naive Bayes  

These models were evaluated on:
- Balanced dataset  
- Imbalanced dataset (minority class detection)

---

## Key Findings

- **Ensemble methods** (Bagging, Gradient Boosting, Random Forest) achieved the best performance on balanced data  
- **Class imbalance significantly reduces recall** for the minority class  
- **Random Forest and Gradient Boosting** are more robust to imbalance  
- **Naive Bayes performed the worst** across most metrics  
- Proper handling of imbalance is crucial for real-world applications  

---

## Data Processing Pipeline

- Data cleaning and preparation  
- Feature engineering  
- Train/test split  
- **Z-score normalization** using `StandardScaler`  
- Export of processed datasets to CSV  

---

## Handling Class Imbalance

- Ratio: **1:20 (minority vs majority class)**  
- Technique used: **Random UnderSampling**  

---

## Repository Structure

```
ML-Algorithms-Comparer/
│
├── INF7370_H25_TP1_Francois_et_Martial.pdf
├── caracteristiques.csv
│
├── calcul_des_caracteristiques.py
├── analyse_comparative_algorithme.py
├── analyse_classe_desequilibre.py
│
└── README.md
```

---

## How to Run

```bash
git clone https://github.com/your-username/ML-Algorithms-Comparer.git
cd ML-Algorithms-Comparer

pip install pandas numpy scikit-learn matplotlib

python calcul_des_caracteristiques.py
python analyse_comparative_algorithme.py
python analyse_classe_desequilibre.py
```

---

## Evaluation Metrics

- Accuracy  
- Precision  
- Recall  
- F1-score  
- ROC Curve & AUC  

---

## Results Overview

| Algorithm           | Balanced Performance | Imbalanced Robustness |
|--------------------|--------------------|----------------------|
| Decision Tree      | Good               | Moderate             |
| Bagging            | Very Good          | Good                 |
| AdaBoost           | Good               | Moderate             |
| Gradient Boosting  | Excellent          | Excellent            |
| Random Forest      | Excellent          | Excellent            |
| Naive Bayes        | Poor               | Poor                 |

---

## Report

See full report: `INF7370_H25_TP1_Francois_et_Martial.pdf`

---

## Technologies Used

- Python  
- Scikit-learn  
- Pandas  
- NumPy  
- Matplotlib  

---

## thors

- Francois Gonothi Toure  
- Martial Zachée Kaljob Kollo  

---

## Future Improvements

- Hyperparameter tuning (GridSearch / RandomSearch)  
- Advanced imbalance techniques (SMOTE, cost-sensitive learning)  
- Deep Learning approaches  
- Larger datasets  

---

## Final Note

This project highlights the importance of:
- Choosing the right algorithm  
- Properly preprocessing data  
- Handling class imbalance effectively  

These are critical steps for building **robust real-world machine learning systems**.
