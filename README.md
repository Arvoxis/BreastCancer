<div align="center">

# Breast Cancer Classification

**Benign vs malignant tumour classification on the Wisconsin Diagnostic dataset. A tuned RBF SVM reaches 98.2% test accuracy and 0.997 ROC-AUC.**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-SVM-F7931E?logo=scikit-learn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-notebook-F37626?logo=jupyter&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

</div>

---

## What it is

One notebook, [`BreastCancer.ipynb`](BreastCancer.ipynb), taking the dataset from raw CSV to an evaluated model in eight steps:

1. **Ingestion**: 569 samples × 32 columns (`data.csv`)
2. **Cleaning**: null check, drop `id`
3. **Feature engineering**: encode diagnosis (B = 0, M = 1); group the 30 features into mean / SE / worst
4. **EDA**: class balance (357 benign, 212 malignant), correlation heatmap, pairplots
5. **Split and scale**: 80/20 split, `StandardScaler`
6. **Model**: SVM with an RBF kernel
7. **Tuning**: `GridSearchCV` over `C` and `gamma` with stratified 5-fold CV, compared against four other classifiers
8. **Evaluation**: confusion matrix, classification report, leak-free pipeline CV, ROC curve

## Results

Held-out test set, 114 samples:

| Model | Accuracy | ROC-AUC |
|---|---|---|
| **SVM (RBF, C=10, γ=0.01)** | **0.9825** | 0.9971 |
| Logistic Regression | 0.9737 | 0.9974 |
| Random Forest | 0.9649 | 0.9972 |
| Gradient Boosting | 0.9474 | 0.9954 |
| K-Nearest Neighbours | 0.9474 | 0.9815 |

The tuned SVM misses 2 of 43 malignant cases and produces no false positives (malignant recall 0.95,
precision 1.00). 5-fold CV accuracy with the scaler fit inside each fold: **0.981 ± 0.018**.

The most important features (Random Forest) are `perimeter_worst`, `area_worst`, `concave points_mean`,
`radius_worst` and `concave points_worst`.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook BreastCancer.ipynb
```

## Data

[Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic),
UCI Machine Learning Repository. Features are computed from digitised images of fine-needle aspirates.

> This is a learning project, not a medical tool.
