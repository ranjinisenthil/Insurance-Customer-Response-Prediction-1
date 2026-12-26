# 🚗 Insurance Customer Response Prediction

## 📌 Project Overview

This project focuses on predicting whether a customer is likely to respond positively to a vehicle insurance offer.

The project uses Machine Learning techniques to analyze customer information and predict customer interest in vehicle insurance.

An interactive web application has been developed using Streamlit to make predictions based on user inputs.

## 🎯 Project Objectives

- Analyze customer demographics and insurance-related information.
- Perform Exploratory Data Analysis (EDA).
- Identify factors associated with customer responses.
- Build a Machine Learning classification model.
- Predict customer interest in vehicle insurance.
- Deploy the trained model using Streamlit Community Cloud.

## 📊 Dataset Description

The dataset contains customer demographic information, vehicle details, and insurance-related attributes.

### Important Features

- Gender
- Age
- Driving_License
- Region_Code
- Previously_Insured
- Vehicle_Age
- Vehicle_Damage
- Annual_Premium
- Policy_Sales_Channel
- Vintage

### Target Variable

**Response**

- 0: Customer is not interested in the insurance offer.
- 1: Customer is interested in the insurance offer.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Streamlit
- GitHub

## 🔍 Project Workflow

### 1. Data Preprocessing

- Checked dataset information and data types.
- Identified missing values.
- Checked duplicate records.
- Removed unnecessary columns.
- Prepared numerical and categorical features.

### 2. Exploratory Data Analysis

Performed univariate and bivariate analysis to understand customer characteristics and their relationship with insurance responses.

### 3. Data Preparation

Prepared the dataset for Machine Learning using appropriate encoding and feature scaling techniques.

### 4. Model Development

Developed a Logistic Regression classification model to predict customer responses.

### 5. Model Evaluation

Evaluated the classification model to understand its predictive performance.

### 6. Streamlit Application

Developed an interactive Streamlit application that accepts customer details and predicts customer interest in vehicle insurance.

### 7. Deployment

Deployed the Streamlit application using Streamlit Community Cloud.

## 📈 Key Observation

Exploratory Data Analysis revealed that the target variable is imbalanced.

Approximately:

- 87.7% of customers did not respond positively.
- 12.2% of customers responded positively.

This indicates that the majority of customers were not interested in the insurance offer.

## 🚀 Live Application

Try the deployed Streamlit application:

**[Click Here to Open the Application](https://insurance-customer-response-prediction-1.streamlit.app)

## 📁 Project Files

- `app.py` - Streamlit application code.
- `insurance_model.pkl` - Trained Machine Learning model.
- `onehot_encoder.pkl` - Saved categorical encoder.
- `scaler.pkl` - Saved feature scaler.
- `feature_columns.pkl` - Saved feature column information.
- `requirements.txt` - Required Python libraries.

## 🔮 Future Improvements

- Compare additional classification algorithms.
- Explore hyperparameter tuning.
- Improve predictions for the minority class.
- Add more interactive visualizations.
- Enhance the Streamlit application interface.

## 👩‍💻 Author

**Ranjini**

Data Science Capstone Project

Insurance Customer Response Prediction
