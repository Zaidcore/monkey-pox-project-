
import pandas as pd
import numpy as np
import joblib
import json

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load dataset
df = pd.read_csv("C:/Users/zaid/Downloads/DATA.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# Remove Patient ID
if "Patient_ID" in df.columns:
    df.drop(columns=["Patient_ID"], inplace=True)

# Clean target column
target = "MonkeyPox"

if target not in df.columns:
    raise ValueError("MonkeyPox column not found in DATA.csv")

df = df.dropna(subset=[target])

# Convert target labels into binary values
def convert_target(value):
    value = str(value).strip().lower()

    if value in ["positive", "1", "true"]:
        return 1
    elif value in ["negative", "0", "false"]:
        return 0
    else:
        raise ValueError(f"Unknown target label: {value}")

y = df[target].apply(convert_target)
X = df.drop(columns=[target])

# Clean feature values
for col in X.columns:
    if X[col].dtype == "object":
        X[col] = X[col].replace({
            "Positive": 1,
            "Negative": 0,
            "True": 1,
            "False": 0
        })

# Identify numerical and categorical columns
numeric_cols = X.select_dtypes(
    include=["number", "bool"]
).columns.tolist()

categorical_cols = [
    col for col in X.columns
    if col not in numeric_cols
]

# Preprocessing
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_cols),
        ("cat", categorical_transformer, categorical_cols)
    ]
)

# Random Forest model
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=32,
        max_depth=7,
        max_features="sqrt",
        min_samples_leaf=1,
        random_state=42
    ))
])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train model
print("\nTraining Random Forest model...")

model.fit(X_train, y_train)

# Evaluate model
prediction = model.predict(X_test)

print("\nModel Evaluation")
print("Training Accuracy:",
      accuracy_score(y_train, model.predict(X_train)))

print("Testing Accuracy:",
      accuracy_score(y_test, prediction))

print("\nClassification Report:")
print(classification_report(y_test, prediction))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, prediction))

# Save model
joblib.dump(model, "monkeypox_model.pkl")

# Save input information for Streamlit
schema = {}

for col in X.columns:

    if col in numeric_cols:
        values = pd.to_numeric(X[col], errors="coerce").dropna()

        schema[col] = {
            "type": "number",
            "min": float(values.min()),
            "max": float(values.max()),
            "default": float(values.median())
        }

    else:
        options = sorted(
            X[col].dropna().astype(str).unique().tolist()
        )

        schema[col] = {
            "type": "category",
            "options": options
        }

with open("feature_schema.json", "w") as f:
    json.dump(schema, f, indent=4)

print("\nModel saved successfully!")
print("Files created:")
print("1. monkeypox_model.pkl")
print("2. feature_schema.json")
