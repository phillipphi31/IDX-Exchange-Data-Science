"""Local Streamlit form for the California home valuation model."""

import re

import requests
import streamlit as st

from avm_inference import load_avm, predict_price


@st.cache_resource
def load_saved_model():
    return load_avm()


def locate_address(street, city, zip_code):
    if not street or not city or not re.fullmatch(r"[0-9]{5}", zip_code):
        raise ValueError("Enter a street address, city, and five-digit ZIP code.")
    query = {
        "street": street, "city": city, "state": "CA", "zip": zip_code,
        "benchmark": "Public_AR_Current", "format": "json",
    }
    try:
        response = requests.get(
            "https://geocoding.geo.census.gov/geocoder/locations/address",
            params=query, timeout=8,
        )
        response.raise_for_status()
        matches = response.json()["result"]["addressMatches"]
        matches = [
            match for match in matches
            if match["addressComponents"]["state"] == "CA"
            and match["addressComponents"]["zip"] == zip_code
        ]
        if len(matches) == 1:
            match = matches[0]
            return match["coordinates"]["y"], match["coordinates"]["x"], match["matchedAddress"]
    except (requests.RequestException, ValueError, KeyError, TypeError):
        raise ValueError(
            "Address lookup is unavailable. Try again or switch to manual coordinates."
        ) from None
    raise ValueError(
        "No unique address match in that ZIP. Check the address or switch to manual coordinates."
    )


st.set_page_config(page_title="California Home Valuation")
st.title("California home valuation")
st.write("Estimate the sale price of a California single-family home.")
try:
    avm = load_saved_model()
except (OSError, ValueError) as error:
    st.error(f"Could not load the saved valuation model: {error}")
    st.stop()

known_cities = sorted(
    (name for name in avm[0]["city_encoder"].categories_[0] if isinstance(name, str) and name.strip()),
    key=str.casefold,
)
location_mode = st.radio("Location input", ["Street address", "Manual coordinates"], horizontal=True)

with st.form("property"):
    st.subheader("Location")
    use_address = location_mode == "Street address"
    if use_address:
        street = st.text_input("Street address", placeholder="123 Main St").strip()
        st.caption("Submitting an address sends it to the U.S. Census Geocoder for an approximate location.")
    city, postal = st.columns(2)
    city_name = city.selectbox(
        "City", known_cities, index=None, key="City", accept_new_options=True,
        placeholder="Search cities or type your own",
    )
    city_name = (city_name or "").strip()
    zip_code = postal.text_input("ZIP code", key="PostalCode")
    if not use_address:
        lat, lon = st.columns(2)
        latitude = lat.number_input("Latitude", value=None, format="%.6f", key="Latitude")
        longitude = lon.number_input("Longitude", value=None, format="%.6f", key="Longitude")

    st.subheader("Property details")
    left, right = st.columns(2)
    year = left.number_input("Year built", min_value=1, value=None, step=1, key="YearBuilt")
    bedrooms = right.number_input("Bedrooms", min_value=1, value=None, step=1, key="BedroomsTotal")
    bathrooms = left.number_input("Bathrooms", min_value=0, value=None, step=1, key="BathroomsTotalInteger")
    stories = right.number_input("Stories (optional)", min_value=1, value=None, step=1, key="Stories")
    living = left.number_input("Living area (sq ft)", min_value=1.0, value=None, key="LivingArea")
    lot = right.number_input("Lot size (sq ft)", min_value=101.0, value=None, key="LotSizeSquareFeet")
    parking = left.number_input("Parking spaces (optional)", min_value=0.0, value=None, key="ParkingTotal")
    garage = right.number_input("Garage spaces (optional)", min_value=0.0, value=None, key="GarageSpaces")
    fee = left.number_input("Association fee (optional)", min_value=0.0, value=None, key="AssociationFee")
    frequency = right.selectbox(
        "Association fee frequency",
        ["Unknown", "Monthly", "Quarterly", "SemiAnnually", "Annually"],
        key="AssociationFeeFrequency",
    )

    st.subheader("Amenities")
    left, right = st.columns(2)
    inputs = {
        "City": city_name.strip() or None, "PostalCode": zip_code.strip(),
        "YearBuilt": year,
        "BedroomsTotal": bedrooms, "BathroomsTotalInteger": bathrooms,
        "Stories": stories, "LivingArea": living, "LotSizeSquareFeet": lot,
        "ParkingTotal": parking, "GarageSpaces": garage, "AssociationFee": fee,
        "AssociationFeeFrequency": frequency,
        "ViewYN": left.checkbox("View"), "BasementYN": right.checkbox("Basement"),
        "PoolPrivateYN": left.checkbox("Private pool"), "FireplaceYN": right.checkbox("Fireplace"),
        "AttachedGarageYN": left.checkbox("Attached garage"),
        "NewConstructionYN": right.checkbox("New construction"),
    }
    submitted = st.form_submit_button("Estimate property value", type="primary")

if submitted:
    try:
        if any(value is None for value in (year, bedrooms, bathrooms, living, lot)):
            raise ValueError("Enter year built, bedrooms, bathrooms, living area, and lot size.")
        matched_address = None
        if use_address:
            latitude, longitude, matched_address = locate_address(
                street, city_name.strip(), zip_code.strip(),
            )
        inputs.update(Latitude=latitude, Longitude=longitude)
        estimate = predict_price(inputs, avm)
    except ValueError as error:
        st.error(str(error))
    except (FileNotFoundError, OSError):
        st.error("Could not load the saved model, preprocessing, or school district files.")
    else:
        st.metric("Estimated property value", f"${estimate:,.0f}")
        if matched_address:
            st.caption(f"Matched address: {matched_address}")
        st.caption("This is a point estimate, not an appraisal. Errors were larger for luxury homes.")
