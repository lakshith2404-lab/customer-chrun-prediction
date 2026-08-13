# Customer Churn Prediction System

A machine learning-based project that predicts whether a customer is likely to leave a service. The project uses the Telco Customer Churn dataset and applies data preprocessing, exploratory data analysis, and multiple machine learning algorithms.

## Objective

The main objective of this project is to identify customers who are likely to churn by analyzing their demographic, service, and account information.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- Streamlit
- Visual Studio Code

## Machine Learning Models

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-Score
- Classification Report

## Dataset

The project uses the Telco Customer Churn dataset containing 7,043 customer records and 21 original attributes.

Important features include:

- Gender
- Senior Citizen
- Partner
- Dependents
- Tenure
- Internet Service
- Contract
- Payment Method
- Monthly Charges
- Total Charges
- Churn

### Target Variable

- Yes → Customer Churned
- No → Customer Stayed

## Project Structure

```text
Customer-Churn-Prediction/
│
├── dataset/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│
├── 01_data_loading.py
├── 02_data_preprocessing.py
├── 03_eda.py
├── 04_model_training.py
├── 05_model_evaluation.py
├── 06_prediction.py
├── app.py
├── requirements.txt
├── .gitignore
└── README.md