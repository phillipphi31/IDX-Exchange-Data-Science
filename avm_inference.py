"""Load the trained AVM and score one property without retraining."""

from pathlib import Path

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd


FLAGS = (
    "ViewYN", "BasementYN", "PoolPrivateYN", "FireplaceYN",
    "AttachedGarageYN", "NewConstructionYN",
)
REQUIRED_NUMERIC = (
    "YearBuilt", "BedroomsTotal", "BathroomsTotalInteger",
    "LotSizeSquareFeet", "LivingArea", "Latitude", "Longitude",
)
OPTIONAL_NUMERIC = ("ParkingTotal", "GarageSpaces", "Stories", "AssociationFee")
FEE_FACTORS = {"Monthly": 12, "Quarterly": 4, "SemiAnnually": 2, "Annually": 1}
DISTRICT_PRIORITY = {"Unified": 0, "Elementary": 1, "High": 2}


def load_avm(folder=None):
    folder = Path(folder) if folder is not None else Path(__file__).resolve().parent
    prep = joblib.load(folder / "avm_preprocessing.joblib")
    models = joblib.load(folder / "avm_models.joblib")
    _check_schema(prep["feature_columns"], models)
    school = gpd.read_file(folder / "DistrictAreas2425" / "DistrictAreas2425.shp").rename(columns={
        "CDCode": "District_Code", "DistrictTy": "District_Type",
        "EnrollTota": "District_Enrollment", "ELpct": "District_ELpct",
        "HOMpct": "District_HOMpct", "MIGpct": "District_MIGpct", "SEDpct": "District_SEDpct",
    })
    school["geometry"] = school.geometry.make_valid()
    school["District_Code"] = school["District_Code"].astype("string").str.zfill(7)
    return prep, models, school


def _check_schema(columns, models):
    if list(columns) != list(models["xgboost"].feature_names_in_):
        raise ValueError("Feature names or order do not match the saved XGBoost model.")
    if [name.replace(" ", "_") for name in columns] != models["lightgbm"].feature_name_:
        raise ValueError("Feature names or order do not match the saved LightGBM model.")


def prepare_features(property_inputs, avm):
    """Build the model row from one mapping of raw property inputs."""
    prep, models, school = avm
    columns = prep["feature_columns"]
    _check_schema(columns, models)
    raw = pd.DataFrame([{
        name: property_inputs.get(name)
        for name in (*FLAGS, *REQUIRED_NUMERIC, *OPTIONAL_NUMERIC, "City",
                     "PostalCode", "AssociationFeeFrequency")
    }])
    numeric = raw[[*REQUIRED_NUMERIC, *OPTIONAL_NUMERIC]].apply(pd.to_numeric, errors="raise")
    if numeric[list(REQUIRED_NUMERIC)].isna().any(axis=None) or np.isinf(numeric).any(axis=None):
        raise ValueError("Enter all required numeric fields and use finite values.")
    if numeric.at[0, "LivingArea"] <= 0 or numeric.at[0, "BedroomsTotal"] <= 0:
        raise ValueError("Living area and bedroom count must be positive.")
    if numeric.at[0, "LotSizeSquareFeet"] <= 100:
        raise ValueError("Lot size must be greater than 100 square feet.")
    if not (32.5 < numeric.at[0, "Latitude"] < 42.1 and -124.6 < numeric.at[0, "Longitude"] < -114):
        raise ValueError("Coordinates are outside the model's California bounds.")

    flags = raw[list(FLAGS)].apply(lambda col: col.astype("string").str.strip().str.lower())
    if (flags.notna() & ~flags.isin(["true", "false", "1", "0", "1.0", "0.0"])).any(axis=None):
        raise ValueError("Amenity flags must be true or false.")
    features = numeric.drop(columns="AssociationFee")
    features[list(FLAGS)] = flags.isin(["true", "1", "1.0"]).astype(int)
    features["Stories"] = features["Stories"].fillna(1)
    features["ParkingTotal"] = features["ParkingTotal"].where(features["ParkingTotal"] >= 0)
    fee = numeric["AssociationFee"]
    features["AssociationFeeYearly"] = (
        fee * raw["AssociationFeeFrequency"].map(FEE_FACTORS)
    ).mask(fee.eq(0), 0)
    clip = prep["clip_lower"].index.intersection(features.columns)
    features[clip] = features[clip].clip(
        prep["clip_lower"].loc[clip], prep["clip_upper"].loc[clip], axis=1,
    )
    for field, median in [
        ("GarageSpaces", "garage_median"), ("ParkingTotal", "parking_median"),
        ("AssociationFeeYearly", "fee_median"),
    ]:
        features[f"Missing {field}"] = features[field].isna().astype(int)
        features[field] = features[field].fillna(prep[median])

    raw["City"] = raw["City"].fillna(np.nan)
    features["City_PriceEncoded"] = prep["city_encoder"].transform(raw[["City"]]).ravel()
    zip_code = raw["PostalCode"].astype("string").str.strip().str.extract(
        r"^([0-9]{5})(?:-[0-9]{4})?$", expand=False
    ).fillna("NA").to_frame("ZIP")
    features["ZIP_PriceEncoded"] = prep["zip_encoder"].transform(zip_code).ravel()
    features["area/bed"] = features["LivingArea"] / features["BedroomsTotal"]

    point = gpd.GeoDataFrame(
        geometry=gpd.points_from_xy(numeric["Longitude"], numeric["Latitude"]),
        crs="EPSG:4326",
    ).to_crs(school.crs)
    district = gpd.sjoin(point, school, how="left", predicate="within")
    district = district.loc[district["District_Code"].notna()].sort_values(
        "District_Type", key=lambda kind: kind.map(DISTRICT_PRIORITY), kind="stable",
    ).head(1).reindex(raw.index)
    codes = district[["District_Code"]].fillna("NO_DISTRICT")
    features["DistrictPriceEncoded"] = prep["district_encoder"].transform(codes).ravel()
    features[prep["district_stats"]] = district[prep["district_stats"]].fillna(0)
    for kind in (*DISTRICT_PRIORITY, "Unmatched"):
        features[f"DistrictType_{kind}"] = district["District_Type"].fillna("Unmatched").eq(kind).astype(int)

    if set(features.columns) != set(columns):
        raise ValueError("Preprocessing did not produce the expected feature set.")
    features = features[columns]
    if not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError("Preprocessing produced a missing or non-finite feature.")
    return features


def predict_features(features, avm):
    """Score an already-prepared row after verifying its ordered schema."""
    prep, models, _ = avm
    if list(features.columns) != prep["feature_columns"]:
        raise ValueError("Input feature names or order do not match saved preprocessing.")
    _check_schema(features.columns, models)
    light_weight, xgb_weight = models["weights"]
    light = np.exp(models["lightgbm"].predict(features)) * 1_000_000
    boost = models["xgboost"].predict(features)
    return light_weight * light + xgb_weight * boost


def predict_price(property_inputs, avm):
    """Return a dollar estimate from raw property inputs."""
    return float(predict_features(prepare_features(property_inputs, avm), avm)[0])
