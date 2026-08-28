import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# 1. LOAD DATASET
# ============================================================

DATASET_PATH = "dataset/shelf_life.csv"

df = pd.read_csv(DATASET_PATH)

print("\nDataset loaded successfully!")
print(f"Number of rows: {len(df)}")

print("\nDataset:")
print(df)


# ============================================================
# 2. SELECT FEATURES
# ============================================================

features = [
    "temp",
    "humidity",
    "co2_ppm",
    "raw_gas"
]

target = "rsl_hours"

X = df[features]
y = df[target]


# ============================================================
# 3. SPLIT DATA
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# ============================================================
# 4. CREATE RANDOM FOREST MODEL
# ============================================================

model = RandomForestRegressor(
    n_estimators=200,
    max_depth=8,
    min_samples_leaf=1,
    random_state=42
)


# ============================================================
# 5. TRAIN MODEL
# ============================================================

print("\nTraining model...")

model.fit(X_train, y_train)

print("Model training completed!")


# ============================================================
# 6. TEST MODEL
# ============================================================

predictions = model.predict(X_test)


# ============================================================
# 7. CALCULATE METRICS
# ============================================================

mae = mean_absolute_error(y_test, predictions)

mse = mean_squared_error(y_test, predictions)

rmse = mse ** 0.5

r2 = r2_score(y_test, predictions)


print("\n===================================")
print("MODEL PERFORMANCE")
print("===================================")

print(f"MAE  : {mae:.2f} hours")
print(f"RMSE : {rmse:.2f} hours")
print(f"R²   : {r2:.2f}")


# ============================================================
# 8. SHOW ACTUAL VS PREDICTED
# ============================================================

results = pd.DataFrame({
    "Actual RSL (hours)": y_test.values,
    "Predicted RSL (hours)": predictions
})

results["Error (hours)"] = (
    results["Actual RSL (hours)"]
    - results["Predicted RSL (hours)"]
)

print("\n===================================")
print("ACTUAL VS PREDICTED")
print("===================================")

print(results.to_string(index=False))


# ============================================================
# 9. FEATURE IMPORTANCE
# ============================================================

importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\n===================================")
print("FEATURE IMPORTANCE")
print("===================================")

print(importance.to_string(index=False))


# ============================================================
# 10. SAVE MODEL
# ============================================================

MODEL_DIRECTORY = "models"

os.makedirs(
    MODEL_DIRECTORY,
    exist_ok=True
)

MODEL_PATH = os.path.join(
    MODEL_DIRECTORY,
    "shelf_life_model.pkl"
)

joblib.dump(
    model,
    MODEL_PATH
)

print("\n===================================")
print("MODEL SAVED")
print("===================================")

print(f"Location: {MODEL_PATH}")


# ============================================================
# 11. TEST WITH LIVE TELEMETRY
# ============================================================

live_data = [[
    15.8,    # temperature
    82,      # humidity
    1120,    # CO2
    1850     # gas
]]

predicted_hours = model.predict(
    live_data
)[0]

predicted_hours = max(
    0,
    predicted_hours
)

predicted_days = predicted_hours / 24


print("\n===================================")
print("LIVE TELEMETRY PREDICTION")
print("===================================")

print(f"Temperature : 15.8 °C")
print(f"Humidity    : 82 %")
print(f"CO2         : 1120 ppm")
print(f"Raw Gas     : 1850")

print("\nPredicted remaining shelf life:")

print(f"{predicted_hours:.2f} hours")

print(f"{predicted_days:.2f} days")

print("\n===================================")