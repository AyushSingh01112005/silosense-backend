"""Train one shelf-life model per crop dataset.

Expected files: dataset/mango.csv, dataset/potato.csv, dataset/tomato.csv,
and dataset/apple.csv.  Each CSV must contain temp, humidity, co2_ppm,
raw_gas, and rsl_hours columns.  dataset/shelf_life.csv is used as the
legacy mango dataset until dataset/mango.csv is supplied.
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_score


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MODELS_DIR = BASE_DIR / "models"
FEATURES = ["temp", "humidity", "co2_ppm", "raw_gas"]
TARGET = "rsl_hours"
CROPS = ("mango", "potato", "tomato", "apple")


def dataset_path(crop: str) -> Path | None:
    """Return a crop's dataset, supporting the existing mango filename."""
    preferred = DATASET_DIR / f"{crop}.csv"
    if preferred.is_file():
        return preferred
    if crop == "mango":
        legacy = DATASET_DIR / "shelf_life.csv"
        return legacy if legacy.is_file() else None
    return None


def train_crop(crop: str, path: Path) -> None:
    data = pd.read_csv(path)
    required_columns = set(FEATURES + [TARGET])
    missing_columns = required_columns - set(data.columns)
    if missing_columns:
        raise ValueError(f"{path.name} is missing columns: {', '.join(sorted(missing_columns))}")
    if data.empty:
        print(f"{crop}: skipped ({path.name} is a blank template; add measured rows first)")
        return
    if len(data) < 6:
        raise ValueError(f"{path.name} needs at least 6 rows; found {len(data)}.")

    X = data[FEATURES]
    y = data[TARGET]
    # These stable settings avoid overfitting as much as possible on a small
    # telemetry dataset. Cross-validation reports the expected error without
    # spending resources on unreliable large hyperparameter searches.
    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=1,
    )
    folds = min(5, len(data))
    cv_mae = -cross_val_score(
        model,
        X,
        y,
        scoring="neg_mean_absolute_error",
        cv=KFold(n_splits=folds, shuffle=True, random_state=42),
        n_jobs=1,
    ).mean()
    model.fit(X, y)

    MODELS_DIR.mkdir(exist_ok=True)
    output_path = MODELS_DIR / f"{crop}_shelf_life_model.pkl"
    joblib.dump(model, output_path)
    print(
        f"{crop}: saved {output_path.name} | rows={len(data)} | "
        f"cross-validated MAE={cv_mae:.2f} hours"
    )


if __name__ == "__main__":
    for crop_name in CROPS:
        source_path = dataset_path(crop_name)
        if source_path is None:
            print(f"{crop_name}: skipped (dataset/{crop_name}.csv not found)")
            continue
        train_crop(crop_name, source_path)
