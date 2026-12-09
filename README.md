# Telco Customer Churn Prediction

A machine learning project to predict whether a telecom customer is
likely to churn, using customer account, service, and billing
information.

## Project Workflow

-   **Data cleaning:** removed `customerID` and duplicates, converted
    `TotalCharges` to numeric, handled missing values, and standardized
    categorical labels.
-   **EDA:** explored churn distribution and relationships with contract
    type, internet service, payment method, support services, tenure,
    and charges.
-   **Preprocessing:** median/mean imputation and scaling for numerical
    features; most-frequent imputation and one-hot encoding for
    categorical features.
-   **Modeling:** compared Logistic Regression, Random Forest, and
    XGBoost using 5-fold stratified cross-validation.
-   **Imbalance handling:** applied SMOTE inside the training pipeline
    to avoid data leakage.
-   **Tuning:** optimized XGBoost with RandomizedSearchCV using PR-AUC.
-   **Threshold selection:** selected a 0.67 probability threshold using
    out-of-fold training predictions.

## Dataset

Telco Customer Churn dataset: [Kaggle --
Blastchar](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

Place `Telco-Customer-Churn.csv` in the project directory before running
the notebook.

## Features Used

The model uses the following eight features:

-   **Categorical:** `Contract`, `InternetService`, `TechSupport`,
    `OnlineSecurity`, `PaymentMethod`
-   **Numerical:** `tenure`, `MonthlyCharges`, `TotalCharges`

Target: `Churn` (`Yes` / `No`).

## Model Evaluation

PR-AUC was used as the primary model-selection metric because churn is
the minority class (approximately 27%).

  Model                       Cross-validation PR-AUC
  ------------------------- -------------------------
  Logistic Regression                            0.64
  XGBoost (before tuning)                        0.61
  Random Forest                                  0.56
  Tuned XGBoost                                 0.657

### Tuned XGBoost --- Test Set

Evaluated at a decision threshold of **0.67**:

  Metric        Score
  ----------- -------
  Precision      0.63
  Recall         0.59
  F1-score       0.61
  ROC-AUC        0.84
  PR-AUC         0.65

The model identified 219 of 372 churners in the test set. The threshold
can be lowered when identifying more potential churners (higher recall)
is more important than avoiding false alarms.

## Saved Artifacts

The notebook exports:

-   `xgb_model.pkl` --- fitted preprocessing, SMOTE and XGBoost
    pipeline.
-   `target_label_encoder.pkl` --- target label encoder.
-   `threshold.json` --- selected prediction threshold (`0.67`).

## Run the Notebook

1.  Clone/download this project and place the dataset CSV in the project
    directory.

2.  Install the required packages:

    ``` bash
    pip install numpy pandas matplotlib seaborn scikit-learn imbalanced-learn xgboost joblib jupyter
    ```

3.  Start Jupyter and run the notebook:

    ``` bash
    jupyter notebook
    ```

## Key Takeaway

Contract type, internet service, support services, tenure, and monthly
charges show useful relationships with churn. The project demonstrates
an end-to-end classification workflow, including leakage-aware
preprocessing, class-imbalance handling, model comparison,
hyperparameter tuning, and decision-threshold selection.
