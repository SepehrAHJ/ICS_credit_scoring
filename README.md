
# 🧠 Loan Default Prediction with Imbalanced Data

## 🔍 Overview
This project focuses on building a binary classification model to predict loan defaults in the presence of **high class imbalance** (~89% non-defaults vs. 11% defaults).  
The primary objective is to maximize **Recall** for class 1 (defaults), minimizing missed defaulters — which is critical in credit risk settings — while keeping **Precision** at acceptable levels to avoid excessive false positives.

We conducted extensive model evaluation and comparison across multiple classifiers, and selected the final model based on performance on a **holdout test set**.

---

## 📌 Key Highlights

- Compared **4 different models** on the validation set:
  - Logistic Regression
  - Random Forest
  - LightGBM
  - XGBoost

- Final testing was done on:
  - ✅ `Logistic Regression`
  - ✅ `BalancedBaggingClassifier` using `LightGBM` as base estimator

- Used **custom threshold optimization** based on **F2-Score** to prioritize Recall over Precision.

---

## 📊 Dataset

- **Source**: An anonymized loan dataset provided as part of a technical task.
- **Split**:
  - Training Set: ~373,000 samples
  - Validation Set: ~74,000 samples
  - Test Set: ~93,000 samples
- **Target**: Binary (`0`: No default, `1`: Default)
- **Features**: Mix of numerical and categorical variables (loan amount, credit history, etc.)
- **Class Distribution**:
  - Class 0 (non-defaults): ~89%
  - Class 1 (defaults): ~11%

---

## ⚙️ Setup Instructions

### 1. Clone the Repository
```bash
git clone https://github.com/SepehrAHJ/loan-default-prediction.git
cd loan-default-prediction
```

### 2. Create Virtual Environment & Install Dependencies
```bash
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -r requirements.txt
```

### 3. Prepare Data
Place the dataset files in the `data/` directory:
- `train_features.csv`, `train_target.csv`
- `valid_features.csv`, `valid_target.csv`
- `test_features.csv`, `test_target.csv`

### 4. Run Preprocessing
```bash
python src/preprocess.py
```

---

## 🧪 Model Evaluation

### ✅ Final Models Evaluated on Test Set:

| Model                               | Precision | Recall | F1-Score | AUC    |
|-------------------------------------|-----------|--------|----------|--------|
| **Logistic Regression**             | 0.176     | 0.677  | 0.279    | 0.698  |
| **BalancedBagging (LightGBM)**      | 0.44      | 0.00   | 0.01     | ~0.65  |

> **Conclusion**: Despite its simplicity, **Logistic Regression** significantly outperformed LightGBM ensemble on recall and F1, and was selected as the final model.

---

## 📁 Project Structure

```
loan-default-prediction/
├── data/                  # Raw and processed data
├── notebooks/             # Jupyter notebooks for EDA and modeling
├── outputs/               # Evaluation plots and metrics
├── src/                   # Modular source code (training, utils, etc.)
├── models/                # Saved models (e.g. model_final.pkl)
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation
```

---

## 📈 Sample Validation Results (BalancedBagging with LightGBM)

```
Recall:     0.7618
Precision:  0.1673
F1-Score:   0.2744
F2-Score:   ~0.4452

Confusion Matrix (validation):
[[TN=53,326, FP=13,124]
 [FN=1,942,  TP=6,214]]
```

---

## ⚠️ Limitations & Future Work

### Known Issues:
- **Precision is low**: High false positives could cause unnecessary loan rejections.
- **Threshold tuning used validation data**, which may lead to leakage if reused.

### Potential Improvements:
- Tune thresholds using **cross-validation**.
- Apply **probability calibration** to improve reliability.
- Engineer additional domain-informed features.
- Try **SMOTE variants** or cost-sensitive learning strategies.
- Investigate **model stacking** or **Bayesian optimization** for better generalization.

---

## 👤 Author

**Sepehr Ahmadi**  
📧 [sepehrahmadi74j@gmail.com]  
🔗 GitHub: [https://github.com/SepehrAHJ](https://github.com/SepehrAHJ)

---

## 📝 License

This project is licensed under the MIT License.
