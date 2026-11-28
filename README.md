# Credit Card Fraud Detection

Can a model spot fraudulent card transactions when only 0.39% of transactions are fraud? This project engineers behavioural features for each card, compares three classifiers using a time-based split (training on the past, testing on the future), and explains which signals drive the predictions.

## Results (test set: November to December 2020)

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| **Random Forest** | **0.796** | **0.995** | **0.677** | **0.772** | **0.721** |
| Decision Tree | 0.612 | 0.985 | 0.607 | 0.734 | 0.665 |
| Logistic Regression | 0.170 | 0.938 | 0.258 | 0.515 | 0.344 |
| Always predict "legitimate" | 0.003 | 0.500 | 0 | 0 | 0 |

The Random Forest catches about 77% of fraud (426 of 552 cases), with roughly one false alarm per 1,000 legitimate transactions. Always predicting "legitimate" is 99.74% accurate but catches no fraud, so accuracy is not used to compare models.

## Approach

- **Feature engineering:** time of day, night-time flag, customer age, customer-to-merchant distance, and per-card behaviour computed only from each card's earlier transactions (time since the previous transaction, transactions in the last 24 hours, amount compared with the card's average).
- **Time-based split:** train on June to September, choose the decision threshold on October, and test on November to December, so the model always predicts the future from the past.
- **Imbalance:** the training set is undersampled to 20 legitimate transactions per fraud; validation and test keep the real fraud rate.
- **Model selection:** logistic regression, decision tree and random forest, tuned with 5-fold stratified grid search on PR-AUC.
- **Explainability:** permutation importance and logistic regression coefficients.

## Key findings

- Transaction **category**, **amount** and **night-time** activity are the strongest fraud signals.
- Logistic regression has a reasonable ROC-AUC but poor precision: fraud depends on combinations of signals that a linear model cannot capture.
- Cross-validation PR-AUC (0.953) was higher than test PR-AUC (0.796), because the rebalanced training data contains far more fraud (about 5%) than the test months (0.26%).

## Limitations and next steps

- The dataset is simulated, so real fraud patterns may be more varied.
- The threshold maximises F1; a bank would set it by weighing the cost of missed fraud against blocking genuine customers.
- Next: try gradient boosting (XGBoost or LightGBM), retrain regularly as fraud patterns change, and serve the model through an API.

## How to run it

1. Download `fraudTest.csv` from the [Kaggle dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection).
2. Open `Credit_Card_Fraud_Detection.ipynb` in Google Colab and upload `fraudTest.csv`.
3. Click **Runtime → Run all**.

## Tech stack

Python · pandas · NumPy · scikit-learn · matplotlib · seaborn

## Data

[Credit Card Transactions Fraud Detection Dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection) by kartik2112 on Kaggle. The data is not included in this repository; download it from Kaggle.

## Author

**Nursena Ozdemir**: Computing graduate (BSc, 2:1) and MSc Data Science student. Aspiring AI engineer.

[LinkedIn]: (https://www.linkedin.com/in/nursena-ozdemir-6890b8292/)
[GitHub]: (https://github.com/NursenaOzdemir001)
