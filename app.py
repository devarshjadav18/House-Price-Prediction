import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

# Load dataset and train model
@st.cache_resource
def train_model():
    df = pd.read_csv(Path(__file__).parent / "dataset.csv")

    df = df[["location", "size", "total_sqft", "bath", "price"]]
    df = df.dropna().copy()

    df["bhk"] = pd.to_numeric(
        df["size"].str.split().str[0],
        errors="coerce"
    )

    def convert_sqft(value):
        try:
            parts = str(value).split("-")
            if len(parts) == 2:
                return (float(parts[0]) + float(parts[1])) / 2
            return float(value)
        except ValueError:
            return np.nan

    df["total_sqft"] = df["total_sqft"].apply(convert_sqft)
    df["location"] = df["location"].str.strip()
    df = df.dropna()

    # Remove inconsistent records
    df = df[
        (df["bhk"] > 0) &
        (df["total_sqft"] / df["bhk"] >= 300) &
        (df["price"] > 0) &
        (df["bath"] > 0) &
        (df["bath"] <= df["bhk"] + 2)
    ].copy()

    # Group rare locations
    counts = df["location"].value_counts()
    df["location"] = df["location"].apply(
        lambda x: x if counts[x] >= 10 else "Other"
    )

    X = df[["location", "total_sqft", "bhk", "bath"]]
    y = df["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    preprocessor = ColumnTransformer(
        [("location", OneHotEncoder(handle_unknown="ignore"), ["location"])],
        remainder="passthrough"
    )

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression())
    ])

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    return model, df, y_test, predictions


model, df, y_test, predictions = train_model()

# Application heading
st.title("🏠 House Price Prediction System")
st.subheader("Machine Learning Based Real Estate Price Estimator")
st.write("Predict house prices in Bengaluru using Linear Regression.")

st.divider()

# Sidebar inputs
st.sidebar.header("Enter Property Details")

location = st.sidebar.selectbox(
    "Select Location",
    sorted(df["location"].unique())
)

area = st.sidebar.number_input(
    "Total Area (Sq. Ft.)",
    min_value=300,
    max_value=20000,
    value=1200,
    step=100
)

bhk = st.sidebar.selectbox(
    "Number of Bedrooms (BHK)",
    [1, 2, 3, 4, 5, 6]
)

bath = st.sidebar.selectbox(
    "Number of Bathrooms",
    [1, 2, 3, 4, 5, 6]
)

# Prediction
if st.sidebar.button("Predict House Price", use_container_width=True):

    if area / bhk < 300 or bath > bhk + 2:
        st.warning("Please enter realistic property details.")

    else:
        input_data = pd.DataFrame({
            "location": [location],
            "total_sqft": [area],
            "bhk": [bhk],
            "bath": [bath]
        })

        price = model.predict(input_data)[0]

        if price > 0:
            st.success("Prediction Completed Successfully!")
            st.metric("Estimated House Price", f"₹ {price:,.2f} Lakhs")
        else:
            st.warning("Model could not provide a reliable positive estimate.")

        st.write("Location:", location)
        st.write("Area:", area, "Sq. Ft.")
        st.write("Bedrooms:", bhk)
        st.write("Bathrooms:", bath)

# Model performance
st.divider()
st.header("📊 Model Performance")

col1, col2, col3 = st.columns(3)

col1.metric("Cleaned Records", len(df))
col2.metric("R² Score", f"{r2_score(y_test, predictions):.3f}")
col3.metric("Mean Absolute Error", f"{mean_absolute_error(y_test, predictions):.2f} Lakh")

# Graph
st.subheader("Actual Price vs Predicted Price")

fig, ax = plt.subplots(figsize=(8, 4))
ax.scatter(y_test, predictions, alpha=0.4, color="royalblue")

low = min(y_test.min(), predictions.min())
high = max(y_test.max(), predictions.max())

ax.plot([low, high], [low, high], "r--")
ax.set_xlabel("Actual Price (Lakhs)")
ax.set_ylabel("Predicted Price (Lakhs)")
ax.set_title("Linear Regression Performance")

st.pyplot(fig)
plt.close(fig)

# Dataset preview
st.subheader("📋 Dataset Preview")
st.dataframe(df.head(10), use_container_width=True)

st.divider()
st.caption("Educational ML project using Bengaluru House Price Data.")
st.caption("Estimates are based on historical data, not current market valuations.")