# Customer Churn Prediction — ML Models Comparison

A machine learning project that predicts customer churn using **6 different models**, implemented both with **scikit-learn built-in libraries** and **from scratch** (without using sklearn estimators). The project includes full data preprocessing, exploratory data analysis, model training, evaluation, and a side-by-side comparison.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Data Preprocessing & EDA](#data-preprocessing--eda)
- [Models Implemented](#models-implemented)
- [Results — Built-In Models](#results--built-in-models)
- [Results — From-Scratch Models](#results--from-scratch-models)
- [Built-In vs From-Scratch Comparison](#built-in-vs-from-scratch-comparison)
- [Best Model & Why](#best-model--why)
- [Project Structure](#project-structure)
- [How to Run](#how-to-run)
- [Technologies Used](#technologies-used)
- [License](#license)

---

## Project Overview

- **Dataset:** Customer Churn Dataset (~440K samples, 12 features)
- **Goal:** Predict whether a customer will churn (leave) based on features like Age, Tenure, Usage Frequency, Payment Delay, Total Spend, and more.
- **Approach:** Compare the performance of built-in vs from-scratch implementations of 6 ML models.

---

## Dataset

The dataset used is the [Customer Churn Dataset](https://www.kaggle.com/datasets/muhammadshahidazeem/customer-churn-dataset) from Kaggle.

**Features:**

| Feature | Description |
|---------|-------------|
| Age | Customer age (18–65) |
| Gender | Male / Female |
| Tenure | How long the customer has been subscribed (months) |
| Usage Frequency | How often they use the service |
| Payment Delay | Days of payment delay |
| Subscription Type | Basic / Standard / Premium |
| Contract Length | Monthly / Quarterly / Annual |
| Total Spend | Total amount spent |
| Last Interaction | Days since last interaction |
| Support Calls | Number of support calls made |

**Target:** `Churn` (0 = No, 1 = Yes)

> ⚠️ **Note:** The raw and processed dataset files are **not included** in this repository due to their large size (~35 MB total). Please download the dataset from Kaggle and place it in the `dataset/` folder, then run `Preprocessing.ipynb` to generate the processed files.

---

## Data Preprocessing & EDA

All preprocessing steps are in `Preprocessing.ipynb`:

### 1. Loading & Exploration
- Loaded the dataset (440,833 rows × 12 columns)
- Examined data types, unique values, and basic statistics
- Found only 1 missing row across all columns

### 2. Target Variable Analysis

The churn rate is **56.71%** — slightly imbalanced but workable:

![Churn Distribution](images/eda_churn_distribution.png)

### 3. Data Cleaning
- **Dropped `CustomerID`** — not useful for prediction
- **Dropped 1 row** with missing values (out of 440K+)

### 4. Feature Engineering
- Applied **one-hot encoding** to categorical features (Gender, Subscription Type, Contract Length), using `drop_first=True` to avoid multicollinearity
- **Dropped `Last Interaction` and `Support Calls`** — identified as potential data leakage features (they may only be known *after* a customer has already churned)
- Final feature set: **10 features**

### 5. Correlation Analysis

The heatmap shows which features are most correlated with churn:

![Correlation Heatmap](images/eda_correlation_heatmap.png)

**Key correlations with Churn:**

| Feature | Correlation |
|---------|-------------|
| Contract Length (Monthly) | **+0.43** (strongest positive) |
| Payment Delay | **+0.31** |
| Age | **+0.22** |
| Total Spend | **−0.43** (strongest negative) |
| Contract Length (Quarterly) | **−0.18** |
| Gender (Male) | **−0.18** |

> Monthly contracts and high payment delays increase churn risk, while higher spending decreases it.

---

## Models Implemented

| # | Model | Built-In (sklearn) | From Scratch |
|---|-------|--------------------|--------------|
| 1 | Decision Tree | ✅ | ✅ |
| 2 | Random Forest | ✅ | ✅ |
| 3 | Linear Regression | ✅ | ✅ |
| 4 | Logistic Regression | ✅ | ✅ |
| 5 | K-Nearest Neighbors (KNN) | ✅ | ✅ |
| 6 | Naive Bayes | ✅ | ✅ |

Each model was evaluated using: **Accuracy, Precision, Recall, and F1-Score**, with confusion matrix visualization.

---

## Results — Built-In Models

### Performance Table

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| **Random Forest** | **0.9301** | **0.9959** | **0.8806** | **0.9347** |
| Decision Tree | 0.8782 | 0.8857 | 0.9021 | 0.8938 |
| KNN | 0.8345 | 0.9196 | 0.7766 | 0.8421 |
| Linear Regression | 0.8153 | 0.8785 | 0.7833 | 0.8282 |
| Logistic Regression | 0.8144 | 0.8582 | 0.8066 | 0.8316 |
| Naive Bayes | 0.7425 | 1.0000 | 0.5469 | 0.7071 |

### Confusion Matrices (Built-In)

| Decision Tree | Random Forest | Linear Regression |
|:---:|:---:|:---:|
| ![](images/builtin_decision_tree_cm.png) | ![](images/builtin_random_forest_cm.png) | ![](images/builtin_linear_regression_cm.png) |

| Logistic Regression | KNN | Naive Bayes |
|:---:|:---:|:---:|
| ![](images/builtin_logistic_regression_cm.png) | ![](images/builtin_knn_cm.png) | ![](images/builtin_naive_bayes_cm.png) |

### All Built-In Models Comparison

![Built-In Models Comparison](images/builtin_all_models_comparison.png)

---

## Results — From-Scratch Models

### Performance Table

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| **Decision Tree** | **0.9249** | **0.9963** | **0.8711** | **0.9295** |
| KNN | 0.8486 | 0.9256 | 0.7952 | 0.8555 |
| Linear Regression | 0.8152 | 0.8785 | 0.7832 | 0.8281 |
| Logistic Regression | 0.8143 | 0.8587 | 0.8058 | 0.8314 |
| Random Forest | 0.7787 | 0.9988 | 0.6113 | 0.7584 |
| Naive Bayes | 0.6350 | 1.0000 | 0.3577 | 0.5269 |

### Confusion Matrices (From-Scratch)

| Decision Tree | Random Forest | Linear Regression |
|:---:|:---:|:---:|
| ![](images/scratch_decision_tree_cm.png) | ![](images/scratch_random_forest_cm.png) | ![](images/scratch_linear_regression_cm.png) |

| Logistic Regression | KNN | Naive Bayes |
|:---:|:---:|:---:|
| ![](images/scratch_logistic_regression_cm.png) | ![](images/scratch_knn_cm.png) | ![](images/scratch_naive_bayes_cm.png) |

### All From-Scratch Models Comparison

![From-Scratch Models Comparison](images/scratch_all_models_comparison.png)

---

## Built-In vs From-Scratch Comparison

![Final Comparison — All Metrics](images/final_comparison_all_metrics.png)

### Key Findings

| Model | Built-In Accuracy | From-Scratch Accuracy | Difference |
|-------|------------------:|----------------------:|-----------:|
| Decision Tree | 0.8782 | **0.9249** | -0.0467 |
| Random Forest | **0.9301** | 0.7787 | +0.1514 |
| KNN | 0.8345 | 0.8486 | -0.0141 |
| Linear Regression | 0.8153 | 0.8152 | ≈ 0.0 |
| Logistic Regression | 0.8144 | 0.8143 | ≈ 0.0 |
| Naive Bayes | 0.7425 | 0.6350 | +0.1076 |

**Observations:**
- **Linear & Logistic Regression** — Built-in and from-scratch produce nearly identical results, confirming the from-scratch implementations are correct.
- **Random Forest** — The built-in version (93%) significantly outperforms from-scratch (78%) due to sklearn's optimized implementation with more trees, better feature sampling, and parallel processing.
- **Decision Tree** — Interestingly, the from-scratch version (92.5%) slightly outperforms sklearn's (87.8%) due to different hyperparameter tuning.
- **KNN** — Very close results between both approaches (~84-85%).
- **Naive Bayes** — Built-in version (74.3%) performs better than from-scratch (63.5%), likely due to numerical stability optimizations in sklearn.

---

## Best Model & Why

### 🏆 Winner: **Random Forest (Built-In) — 93.01% Accuracy**

The Random Forest model achieved the best overall performance:

| Metric | Score |
|--------|-------|
| **Accuracy** | 93.01% |
| **Precision** | 99.59% |
| **Recall** | 88.06% |
| **F1-Score** | 93.47% |

**Why Random Forest wins:**
- **Highest accuracy** (93.01%) among all models
- **Near-perfect precision** (99.59%) — when it predicts churn, it's almost always right
- **Strong recall** (88.06%) — it catches most churning customers
- **Best F1-Score** (93.47%) — best balance between precision and recall
- **Ensemble method** — combines multiple decision trees to reduce overfitting and improve generalization

---

## Project Structure

```
├── Preprocessing.ipynb              # Data loading, EDA, cleaning & feature engineering
├── BuiltIn_Models.ipynb             # All 6 models using scikit-learn
├── FromScratch_Models.ipynb         # All 6 models implemented from scratch
├── Comparison_and_Analysis.ipynb    # Side-by-side comparison & best model analysis
├── dataset/
│   ├── customer_churn_dataset_train.csv  # Raw dataset (not included — download from Kaggle)
│   ├── X_processed.csv                   # Preprocessed features (generated by Preprocessing.ipynb)
│   ├── y.csv                             # Target variable (generated by Preprocessing.ipynb)
│   ├── builtin_results.csv               # Built-in model results
│   └── scratch_results.csv               # From-scratch model results
├── images/                          # All plots and visualizations
├── .gitignore
├── LICENSE
└── README.md
```

---

## How to Run

1. **Clone the repository:**
   ```bash
   git clone https://github.com/ahmedamr022/Customer-Churn-Prediction.git
   cd Customer-Churn-Prediction
   ```

2. **Install dependencies:**
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn
   ```

3. **Download the dataset** from [Kaggle](https://www.kaggle.com/datasets/muhammadshahidazeem/customer-churn-dataset) and place `customer_churn_dataset_train.csv` in the `dataset/` folder.

4. **Run the notebooks in order:**
   - `Preprocessing.ipynb` → cleans data and generates processed files
   - `BuiltIn_Models.ipynb` → trains all 6 models using sklearn
   - `FromScratch_Models.ipynb` → trains all 6 models from scratch
   - `Comparison_and_Analysis.ipynb` → compares results and picks best model

---

## Technologies Used

- Python 3
- Pandas & NumPy
- Matplotlib & Seaborn
- Scikit-learn

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
