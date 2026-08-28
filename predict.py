import joblib


# ============================================================
# 1. LOAD TRAINED MODEL
# ============================================================

MODEL_PATH = "models/shelf_life_model.pkl"

model = joblib.load(MODEL_PATH)

print("Shelf-life model loaded successfully!")


# ============================================================
# 2. INPUT SENSOR DATA
# ============================================================

# Replace these values with your actual CyberSense telemetry

temperature = 31
humidity = 90
co2_ppm = 1350
raw_gas = 1600


# ============================================================
# 3. PREPARE INPUT
# ============================================================

# IMPORTANT:
# The order MUST match the order used during training:
#
# temp
# humidity
# co2_ppm
# raw_gas

sensor_data = [[
    temperature,
    humidity,
    co2_ppm,
    raw_gas
]]


# ============================================================
# 4. MAKE PREDICTION
# ============================================================

predicted_hours = model.predict(sensor_data)[0]


# ============================================================
# 5. PREVENT NEGATIVE SHELF LIFE
# ============================================================

predicted_hours = max(0, predicted_hours)


# ============================================================
# 6. CONVERT HOURS → DAYS
# ============================================================

predicted_days = predicted_hours / 24


# ============================================================
# 7. DISPLAY RESULT
# ============================================================

print("\n===================================")
print("CYBERSENSE SHELF-LIFE PREDICTION")
print("===================================")

print(f"Temperature : {temperature} °C")
print(f"Humidity    : {humidity} %")
print(f"CO₂         : {co2_ppm} ppm")
print(f"Raw Gas     : {raw_gas}")

print("\n-----------------------------------")

print(
    f"Predicted Remaining Shelf Life:"
)

print(
    f"{predicted_hours:.2f} hours"
)

print(
    f"{predicted_days:.2f} days"
)

print("===================================")