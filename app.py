import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Insurance Customer Response Prediction",
    page_icon="🚗"
)

# Load saved model and preprocessing objects
folder = Path(__file__).resolve().parent

model = joblib.load(folder / "insurance_model.pkl")
encoder = joblib.load(folder / "onehot_encoder.pkl")
scaler = joblib.load(folder / "scaler.pkl")
feature_columns = joblib.load(folder / "feature_columns.pkl")

st.title("🚗 Insurance Customer Response Prediction")

st.write(
    "Enter customer details to predict whether the customer "
    "is likely to be interested in vehicle insurance."
)

st.subheader("Customer Information")

# Customer input fields
gender = st.selectbox("Gender", ["Female", "Male"])

age = st.number_input(
    "Age",
    min_value=18,
    max_value=100,
    value=35
)

driving_license = st.selectbox(
    "Driving License",
    [0, 1]
)

region_code = st.selectbox(
    "Region Code",
    [int(x) for x in encoder.categories_[0]]
)

previously_insured = st.selectbox(
    "Previously Insured",
    [0, 1]
)

vehicle_age = st.selectbox(
    "Vehicle Age",
    ["< 1 Year", "1-2 Year", "> 2 Years"]
)

vehicle_damage = st.selectbox(
    "Vehicle Damage",
    ["No", "Yes"]
)

annual_premium = st.number_input(
    "Annual Premium",
    min_value=0.0,
    value=30000.0
)

policy_sales_channel = st.selectbox(
    "Policy Sales Channel",
    [int(x) for x in encoder.categories_[1]]
)

vintage = st.number_input(
    "Vintage (Days)",
    min_value=0,
    value=150
)

# Prediction
if st.button("Predict Customer Response"):

    customer_data = pd.DataFrame({
        "Gender": [gender],
        "Age": [age],
        "Driving_License": [driving_license],
        "Region_Code": [float(region_code)],
        "Previously_Insured": [previously_insured],
        "Vehicle_Age": [vehicle_age],
        "Vehicle_Damage": [vehicle_damage],
        "Annual_Premium": [annual_premium],
        "Policy_Sales_Channel": [float(policy_sales_channel)],
        "Vintage": [vintage]
    })

    # Binary encoding
    binary_mapping = {
        "Gender": {"Female": 0, "Male": 1},
        "Vehicle_Damage": {"No": 0, "Yes": 1}
    }

    for col, mapping in binary_mapping.items():
        customer_data[col] = customer_data[col].map(mapping)

    # Ordinal encoding
    ordinal_mapping = {
        "< 1 Year": 0,
        "1-2 Year": 1,
        "> 2 Years": 2
    }

    customer_data["Vehicle_Age"] = (
        customer_data["Vehicle_Age"].map(ordinal_mapping)
    )

    # One-Hot Encoding
    onehot_cols = ["Region_Code", "Policy_Sales_Channel"]

    customer_ohe = encoder.transform(
        customer_data[onehot_cols]
    )

    # Handle dense or sparse encoder output
    if hasattr(customer_ohe, "toarray"):
        customer_ohe = customer_ohe.toarray()

    customer_ohe_df = pd.DataFrame(
        customer_ohe,
        columns=encoder.get_feature_names_out(onehot_cols),
        index=customer_data.index
    )

    customer_encoded = pd.concat(
        [
            customer_data.drop(columns=onehot_cols),
            customer_ohe_df
        ],
        axis=1
    )

    # Apply StandardScaler to the original numerical columns
    numerical_features = [
        "Age",
        "Annual_Premium",
        "Vintage"
    ]

    customer_encoded[numerical_features] = scaler.transform(
        customer_encoded[numerical_features]
    )

    # Match the exact training feature order
    customer_encoded = customer_encoded.reindex(
        columns=feature_columns,
        fill_value=0
    )

    # Predict probability
    probability = model.predict_proba(customer_encoded)[0, 1]

    # Apply your selected classification threshold
    threshold = 0.3

    st.subheader("Prediction Result")

    if probability >= threshold:
        st.success(
            "Customer is likely to be interested in vehicle insurance!"
        )
    else:
        st.warning(
            "Customer is less likely to be interested in vehicle insurance."
        )

    st.metric(
        "Predicted Probability",
        f"{probability:.2%}"
    )

    st.write("Classification Threshold:", threshold)