# Credit Card Default Prediction

This project predicts whether a credit card client will default on their payment next month based on their demographic details, credit limit, billing statements, and past payment history.

I built this as a classification pipeline using the **Default of Credit Card Clients** dataset (`30,000` records, `25` columns).

---

## Project Overview

1. **Data Exploration & Cleaning**
   - Loaded the Excel dataset (`default of credit card clients.xls`) with `header=1`.
   - Checked dataset shape (`30000, 25`), data types, and confirmed there are no missing values.
   - Cleaned undocumented category values:
     - `EDUCATION`: Mapped `0`, `5`, and `6` to `4` (`Others`).
     - `MARRIAGE`: Mapped `0` to `3` (`Others`).
   - Renamed the target column `default payment next month` to `default`.

2. **Exploratory Data Analysis (EDA)**
   - Visualized the distribution of default vs. non-default cases.
   - Compared default rates across education levels (`1=Grad`, `2=Uni`, `3=HS`, `4=Others`).
   - Plotted age distribution stacked by default status using histograms and KDE curves.

3. **Preprocessing**
   - Dropped `ID` and separated features (`X`) from the target (`y`).
   - Performed a stratified **80/20 train-test split** (`random_state=42`).
   - Standardized features using `StandardScaler`.

4. **Modeling & Evaluation**
   - Trained and evaluated two tree-based classifiers:
     - **Random Forest Classifier** (`n_estimators=100`, `max_depth=10`, `random_state=42`)
     - **XGBoost Classifier** (`n_estimators=100`, `max_depth=5`, `learning_rate=0.1`, `eval_metric='logloss'`, `random_state=42`)
   - Generated a confusion matrix heatmap for the Random Forest model.
   - Plotted feature importances from Random Forest to see which factors drive default predictions the most.

---

## Model Performance

Tested on `6,000` holdout samples:

| Model | Accuracy | ROC-AUC | Default (`1`) Precision | Default (`1`) Recall | Default (`1`) F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **0.8172** | **0.7734** | 0.66 | 0.35 | 0.46 |
| **XGBoost** | **0.8187** | **0.7780** | 0.67 | 0.36 | 0.47 |

> **Note:** Both models perform very well at identifying non-defaulters (`recall = 0.95`, `f1-score = 0.89`), while recall on the minority class (`default = 1`) is lower due to class imbalance. XGBoost slightly edges out Random Forest on both accuracy and ROC-AUC.

---

## Tech Stack

- **Python**
- **Pandas & NumPy** (Data manipulation)
- **Matplotlib & Seaborn** (Visualization)
- **Scikit-learn** (Preprocessing, Random Forest, Metrics)
- **XGBoost** (Gradient boosting classifier)

---

## How to Run

1. Upload or place `default of credit card clients.xls` in your working directory (the notebook currently uses `/content/default of credit card clients.xls` for Google Colab).
2. Install the required libraries if you haven't already:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn xgboost xlrd
   ```
3. Run the notebook cells sequentially from top to bottom.

---

## Next Steps (Ideas for Improvement)

- Address class imbalance using `class_weight='balanced'`, `scale_pos_weight`, or SMOTE to improve recall for defaulting clients.
- Tune hyperparameters with `GridSearchCV` or `RandomizedSearchCV`.
- Adjust the classification probability threshold instead of using the default `0.5`.