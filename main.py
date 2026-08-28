"""FastAPI service for shelf-life predictions."""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import AliasChoices, BaseModel, ConfigDict, Field


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "shelf_life_model.pkl"
FEATURES = ["temp", "humidity", "co2_ppm", "raw_gas"]
SUPPORTED_CROPS = ("mango", "potato", "tomato", "apple")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.models = {}
    for crop in SUPPORTED_CROPS:
        crop_model_path = BASE_DIR / "models" / f"{crop}_shelf_life_model.pkl"
        if crop_model_path.is_file():
            app.state.models[crop] = joblib.load(crop_model_path)

    # Backward compatibility with the original mango-only model.
    if "mango" not in app.state.models and MODEL_PATH.is_file():
        app.state.models["mango"] = joblib.load(MODEL_PATH)

    if not app.state.models:
        raise RuntimeError("No trained shelf-life model was found in the models directory.")
    yield


app = FastAPI(
    title="Shelf-Life Prediction API",
    version="1.0.0",
    description="Predict remaining shelf life from environmental sensor readings.",
    lifespan=lifespan,
)


class SensorReadings(BaseModel):
    """Sensor values required by the model."""

    model_config = ConfigDict(populate_by_name=True)

    crop: Literal["mango", "potato", "tomato", "apple"] = Field(
        default="mango",
        description="Crop whose shelf-life model should be used.",
    )
    temperature: float = Field(
        validation_alias=AliasChoices("temperature", "temperatur"),
        description="Temperature in degrees Celsius.",
    )
    humidity: float = Field(ge=0, le=100, description="Relative humidity as a percentage.")
    co2_ppm: float = Field(ge=0, description="Carbon dioxide concentration in ppm.")
    raw_gas: float = Field(ge=0, description="Raw gas sensor value.")


class PredictionResponse(BaseModel):
    crop: str
    input_data: SensorReadings
    predicted_shelf_life_hours: float
    predicted_shelf_life_days: float


@app.get("/health")
def health() -> dict[str, str]:
    """Confirm the API and trained model are ready."""
    return {"status": "ok", "available_crops": ", ".join(app.state.models)}


@app.get("/crops")
def available_crops() -> dict[str, list[str]]:
    """List crops whose trained model is currently available."""
    return {"available_crops": sorted(app.state.models)}


@app.post("/predict", response_model=PredictionResponse)
def predict(readings: SensorReadings) -> PredictionResponse:
    """Return the model's remaining shelf-life prediction."""
    try:
        model = app.state.models.get(readings.crop)
        if model is None:
            raise HTTPException(
                status_code=404,
                detail=(
                    f"The {readings.crop} model is not trained yet. "
                    f"Available crops: {', '.join(sorted(app.state.models))}."
                ),
            )
        input_frame = pd.DataFrame(
            [[readings.temperature, readings.humidity, readings.co2_ppm, readings.raw_gas]],
            columns=FEATURES,
        )
        predicted_hours = max(0.0, float(model.predict(input_frame)[0]))
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=500, detail="Prediction could not be calculated.") from error

    return PredictionResponse(
        crop=readings.crop,
        input_data=readings,
        predicted_shelf_life_hours=round(predicted_hours, 2),
        predicted_shelf_life_days=round(predicted_hours / 24, 2),
    )
