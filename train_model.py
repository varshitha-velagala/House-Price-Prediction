# ==========================================
# HOUSE PRICE PREDICTION - MODEL TRAINING
# ==========================================

import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ==========================================
# STEP 1: LOAD DATASET
# ==========================================

data = pd.read_csv("Housing.csv")

print("Dataset loaded successfully!")

print("\nFirst 5 rows:")
print(data.head())

print("\nDataset Shape:")
print(data.shape)

print("\nColumn Names:")
print(data.columns.tolist())


# ==========================================
# STEP 2: CHECK DATASET
# ==========================================

print("\nMissing Values:")
print(data.isnull().sum())

print("\nDuplicate Rows:")
print(data.duplicated().sum())


# ==========================================
# STEP 3: DATA CLEANING
# ==========================================

# Remove duplicate rows
data = data.drop_duplicates()

# Remove rows where target price is missing
data = data.dropna(subset=["price"])


# ==========================================
# STEP 4: DEFINE FEATURES AND TARGET
# ==========================================

X = data.drop("price", axis=1)

y = data["price"]


print("\nInput Features:")
print(X.columns.tolist())

print("\nTarget Variable:")
print("price")


# ==========================================
# STEP 5: DEFINE COLUMN TYPES
# ==========================================

numerical_features = [
    "area",
    "bedrooms",
    "bathrooms",
    "stories",
    "parking"
]

categorical_features = [
    "mainroad",
    "guestroom",
    "basement",
    "hotwaterheating",
    "airconditioning",
    "prefarea",
    "furnishingstatus"
]


# ==========================================
# STEP 6: PREPROCESS CATEGORICAL FEATURES
# ==========================================

# Convert categorical values such as:
# yes/no
# furnished/semi-furnished/unfurnished
# into numerical representation

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore"
            ),
            categorical_features
        )
    ],
    remainder="passthrough"
)


# ==========================================
# STEP 7: CREATE MACHINE LEARNING MODEL
# ==========================================

model = RandomForestRegressor(
    n_estimators=300,
    random_state=42
)


# ==========================================
# STEP 8: CREATE COMPLETE ML PIPELINE
# ==========================================

pipeline = Pipeline(
    steps=[
        ("preprocessing", preprocessor),
        ("model", model)
    ]
)


# ==========================================
# STEP 9: TRAIN-TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Data:", X_train.shape)

print("Testing Data:", X_test.shape)


# ==========================================
# STEP 10: TRAIN MODEL
# ==========================================

print("\nTraining the model...")

pipeline.fit(
    X_train,
    y_train
)

print("Model trained successfully!")


# ==========================================
# STEP 11: MAKE PREDICTIONS
# ==========================================

predictions = pipeline.predict(
    X_test
)


# ==========================================
# STEP 12: MODEL EVALUATION
# ==========================================

mae = mean_absolute_error(
    y_test,
    predictions
)

mse = mean_squared_error(
    y_test,
    predictions
)

rmse = np.sqrt(mse)

r2 = r2_score(
    y_test,
    predictions
)


print("\n==============================")
print("MODEL PERFORMANCE")
print("==============================")

print(
    f"Mean Absolute Error: ₹{mae:,.2f}"
)

print(
    f"Root Mean Squared Error: ₹{rmse:,.2f}"
)

print(
    f"R² Score: {r2:.4f}"
)


# ==========================================
# STEP 13: SHOW SAMPLE PREDICTIONS
# ==========================================

results = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": predictions
})

print("\nSample Predictions:")

print(
    results.head(10)
)


# ==========================================
# STEP 14: SAVE COMPLETE PIPELINE
# ==========================================

with open(
    "house_price_model.pkl",
    "wb"
) as file:

    pickle.dump(
        pipeline,
        file
    )


print(
    "\nModel saved successfully "
    "as house_price_model.pkl"
)

print("\nTraining completed!")