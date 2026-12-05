
# ==========================================
# HOUSE PRICE PREDICTION USING MACHINE LEARNING
# Author: Harsh Mishra
# ==========================================

# 1. Import Libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import joblib


# 2. Load Dataset

df = pd.read_csv("kc-house-data.csv")

print("Dataset Loaded Successfully!")
print(df.head())

print("\nDataset Information:")
print(df.info())


# 3. Data Cleaning

# Remove unnecessary columns
df = df.drop(columns=["id", "date"], errors="ignore")

# Remove invalid bedroom and bathroom records
df = df[
    (df["bedrooms"] > 0) &
    (df["bathrooms"] <= 30)
].copy()

# Remove rows with missing target values
df = df.dropna(subset=["price"])

print("\nDataset Shape After Cleaning:", df.shape)


# 4. Feature Selection

# Independent Variables
X = df[["sqft_living", "bedrooms", "zipcode"]]

# Dependent Variable
y = df["price"]


# 5. Train-Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)


# 6. Data Preprocessing

numeric_features = ["sqft_living", "bedrooms"]
categorical_features = ["zipcode"]

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)


# 7. Build Machine Learning Model

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ))
])


# 8. Train Model

print("\nTraining Model...")

model.fit(X_train, y_train)

print("Model Training Completed!")


# 9. Model Prediction

y_pred = model.predict(X_test)


# 10. Model Evaluation

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

print("\n========== MODEL PERFORMANCE ==========")

print("Mean Absolute Error:", round(mae, 2))
print("Mean Squared Error:", round(mse, 2))
print("Root Mean Squared Error:", round(rmse, 2))
print("R2 Score:", round(r2, 4))

print("=======================================")


# 11. Compare Actual vs Predicted Prices

results = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": y_pred
})

print("\nPrediction Results:")
print(results.head(10))


# 12. Visualize Actual vs Predicted Prices

plt.figure(figsize=(8, 5))

plt.scatter(y_test, y_pred, alpha=0.4)

plt.xlabel("Actual House Price")
plt.ylabel("Predicted House Price")

plt.title("Actual vs Predicted House Prices")

plt.tight_layout()
plt.show()


# 13. Save Trained Model

joblib.dump(model, "house_price_model.pkl")

print("\nModel Saved Successfully!")


# 14. Predict Price for a New House

new_house = pd.DataFrame({
    "sqft_living": [2000],
    "bedrooms": [3],
    "zipcode": [98178]
})

predicted_price = model.predict(new_house)

print("\n========== NEW HOUSE PREDICTION ==========")

print("Living Area:", new_house["sqft_living"].iloc[0], "sqft")
print("Bedrooms:", new_house["bedrooms"].iloc[0])
print("Zipcode:", new_house["zipcode"].iloc[0])

print("Estimated House Price: $", round(predicted_price[0], 2))

print("==========================================")
