# Telecom Customer Churn Prediction and Retention Strategy

### GCI World 2026 Winter Final Assignment
**Matsuo-Iwasawa Laboratory, The University of Tokyo**

---

## 1. Competition Overview

| **Category** | **Details** |
|---|---|
| Program | GCI Global 2026|
| Institution | The University of Tokyo |
| Laboratory | Matsuo-Iwasawa Laboratory |
| Assignment | GCI World 2026 Final Assignment |
| Problem Type | Binary Classification |
| Objective | Predict customer churn and develop data-driven retention strategies |
| Target Variable | `churn` |
| Input Data | `Client.csv`, `Record.csv` |
| Development Environment | Python / Google Colab / Jupyter Notebook |

## 2. Problem Statement

Customer churn is a major challenge for telecommunications companies. This project analyses historical customer and usage records from Company A, identifies patterns associated with churn, and builds a machine learning model that predicts which customers are likely to leave. The findings are translated into a targeted retention strategy.

The target variable, `churn`, indicates whether a customer churned between 31 and 60 days after the observation date.

## 3. Dataset

| **File** | **Description** |
|---|---|
| `Client.csv` | Account-level information: tenure, plan, demographics, household and handset details (100,000 rows, 50 columns) |
| `Record.csv` | Mean monthly usage, billing and call-quality metrics, plus the `churn` target (100,000 rows, 51 columns) |

The two tables were joined on `Customer_ID`, giving 100,000 rows and 100 columns (69 float, 10 integer, 21 text).

**Data quality checks**
- `Customer_ID` is unique and has no missing values in both tables.
- The inner join matched all 100,000 records.
- No exact duplicate rows were found.
- Columns with the most missing values: `numbcars` (49.4%), `dwllsize` (38.3%), `HHstatin` (37.9%), `ownrent` (33.7%), `dwlltype` (31.9%), `lor` (30.2%), `income` (25.4%).


## 4. Project Objective

1. Understand the structure and quality of the customer and usage data.
2. Identify differences between churned and retained customers.
3. Prepare the data and train classification models to predict churn.
4. Evaluate the models with suitable metrics.
5. Interpret the model and identify churn-related factors.
6. Propose a retention strategy and estimate its financial impact under stated assumptions.

## 5. Workflow

| **Stage** | **Process** |
|---|---|
| 1 | Load and merge `Client.csv` and `Record.csv` |
| 2 | Data quality analysis (IDs, duplicates, missing values) |
| 3 | Exploratory data analysis and churn comparisons |
| 4 | Preprocessing with a leakage-safe pipeline |
| 5 | Model training (Logistic Regression baseline, XGBoost) |
| 6 | Evaluation, feature importance and SHAP |
| 7 | Risk segmentation and business scenario analysis |

## 6. Data Preprocessing

- `Customer_ID` and the target were separated from the 98 input features.
- Stratified 70/30 train-test split (`random_state=42`): 70,000 training rows and 30,000 test rows, with a churn rate of about 49.56% in both.
- Numeric features: median imputation and standard scaling.
- Categorical features: most-frequent imputation and one-hot encoding (unseen categories ignored).
- Preprocessing was fitted on training data only.
- No new features were engineered. Tenure and equipment-age groups were used for exploration only.

## 7. Exploratory Data Analysis

**Target distribution.** 50,438 customers stayed (50.4%) and 49,562 churned (49.6%). The classes are almost balanced, which is unusual for telecom, so accuracy is a meaningful metric here.

**Equipment age.** Churners hold older handsets: mean `eqpdays` is 421.1 days for churners versus 363.3 days for stayers. Churn rises steadily from the newest to the oldest equipment-age quartile.

**Correlation with churn**

| **Feature** | **Correlation** |
|---|---:|
| `eqpdays` (equipment age) | 0.113 |
| `mou_Mean` (minutes of use) | -0.057 |
| `custcare_Mean` (customer-care calls) | -0.036 |
| `months` (tenure) | 0.021 |
| `rev_Mean` (monthly revenue) | -0.011 |

All links are weak. Churn by tenure quartile is not a straight line: the medium-tenure group churns most and the shortest-tenure group least. Revenue and usage are strongly correlated with each other (0.706), so they act as overlapping signals. A pairplot showed no clean separation of churners and stayers on any single variable.

## 8. Model Development and Validation

The task is formulated as supervised binary classification. Two models were trained on the same training set and evaluated on the same held-out test set (30,000 customers).

| **Model** | **Configuration** |
|---|---|
| Logistic Regression (baseline) | `max_iter=1000`, `class_weight='balanced'` |
| XGBoost (champion) | 150 trees, learning rate 0.05, max depth 6, `eval_metric='logloss'`, `random_state=42` |

### 8.1 Evaluation Metrics

| **Metric** | **Purpose** |
|---|---|
| Accuracy | Share of all predictions that are correct |
| Precision | Share of predicted churners who actually churned |
| Recall | Share of actual churners that were identified |
| F1-score | Balance of precision and recall |
| ROC-AUC | Ability to rank churners above stayers |
| Confusion Matrix | Correct and incorrect predictions per class |

Recall protects revenue by catching leavers. Precision protects the retention budget by avoiding offers to customers who would have stayed.

### 8.2 Model Results (30,000 test customers)

| **Model** | **Accuracy** | **Precision** | **Recall** | **F1-score** | **ROC-AUC** |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.5959 | 0.5892 | 0.6101 | 0.5995 | 0.6295 |
| XGBoost | 0.6327 | 0.6236 | 0.6532 | 0.6381 | 0.6897 |

Average precision (precision-recall curve): XGBoost 0.676, Logistic Regression 0.604.

A separate 300-tree XGBoost model (section 6 of the notebook) scored accuracy 0.6357. Its confusion matrix on the test set: 9,454 stayers correctly kept, 5,677 false alarms, 5,252 missed churners and 9,617 churners correctly flagged.

The notebook uses a single train-test split. It includes no cross-validation or hyperparameter tuning.

## 9. Model Interpretation

**Top features by XGBoost gain importance (300-tree model):** `eqpdays` (43.2), `months` (33.3), `refurb_new` (29.1), `mou_Mean` (20.2), `hnd_price` (18.7), `infobase` (16.9), `uniqsubs` (14.8), `totmrc_Mean` (14.5), `asl_flag` (14.5), `change_mou` (14.1).

**SHAP summary (first 1,000 test customers, 150-tree model).** Top 10 drivers: `eqpdays`, `months`, `change_mou`, `mou_Mean`, `hnd_price`, `uniqsubs`, `totmrc_Mean`, `avgqty`, `lor`, `drop_vce_Mean`. In the SHAP plot, risk tends to be higher when the handset is older, minutes of use are falling, the handset price is lower, the recurring charge is lower and more voice calls are dropped. The effect of tenure is uneven.

Feature importance shows association, not cause.

## 10. Proposed Customer Retention Strategy

The model scores every customer each month. The retention team ranks customers by score, starts with the top 20%, and matches each offer to the customer's main risk signal. A control group receives no offer so that real saves can be measured.

| **Customer Risk Indicator (from the model)** | **Suggested Retention Action** |
|---|---|
| Older handset (`eqpdays`) | Trade-in or upgrade offer |
| Falling usage (`change_mou`) | Plan review and personalised engagement |
| More dropped voice calls (`drop_vce_Mean`) | Network-quality check and service follow-up |

## 11. Technologies and Libraries

| **Category** | **Tools and Libraries** |
|---|---|
| Language | Python |
| Data Manipulation | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn, XGBoost |
| Interpretability | SHAP |
| Environment | Google Colab |

