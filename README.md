# Customer Churn Prediction

## Project Overview
This project uses machine learning to predict whether a telecommunications customer is likely to leave or continue using a service. It uses customer account information, subscription details and service usage patterns to generate predictions.

## Dataset
The project uses the Telco Customer Churn dataset, containing customer information and churn status.

## Machine Learning
Two classification algorithms were explored:
- Logistic Regression
- Random Forest Classifier

Logistic Regression was selected as the final model based on its evaluation results.

## Application
The Streamlit application allows users to enter customer details and receive a prediction of whether the customer is likely to stay or leave, alongside the estimated probability.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- Streamlit

## Project Files
- `Customer_churn_prediction.ipynb` – Data analysis, preprocessing, model training and evaluation.
- `streamlit_app.py` – Streamlit prediction application.
- `customer_churn_model.pkl` – Saved machine learning model and preprocessing objects.
- `requirements.txt` – Required Python libraries.

## Run Locally
Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run streamlit_app.py
```