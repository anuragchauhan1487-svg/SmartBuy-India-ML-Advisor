from pathlib import Path
import joblib
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent / "electronics_price_model.joblib"
_cached_model = None

MODEL_METRICS = {
    "mae": 2884,
    "rmse": 3576,
    "r2": 0.9546,
    "algorithm": "RandomForestRegressor",
}

ALLOWED_BRANDS = ["ASUS", "Lenovo", "HP", "Dell", "Acer"]
ALLOWED_USAGES = ["Coding & Data Science", "Gaming", "Office & Study"]


def load_electronics_model():
    global _cached_model
    if _cached_model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Saved model not found at: {MODEL_PATH}")
        _cached_model = joblib.load(MODEL_PATH)
    return _cached_model


def predict_electronics_price(
    brand: str = "ASUS",
    usage_type: str = "Coding & Data Science",
    ram_gb: int = 16,
    storage_gb: int = 512,
    discount_pct: int = 10,
) -> float:
    model = load_electronics_model()
    row = pd.DataFrame([{
        "brand": brand,
        "usage_type": usage_type,
        "ram_gb": int(ram_gb),
        "storage_gb": int(storage_gb),
        "discount_pct": int(discount_pct),
    }])
    pred = model.predict(row)[0]
    return round(float(pred), 0)


def _normalize_brand(brand: str) -> str:
    cleaned = (brand or "").strip().lower()
    mapping = {
        "asus": "ASUS",
        "lenovo": "Lenovo",
        "hp": "HP",
        "dell": "Dell",
        "acer": "Acer",
    }
    return mapping.get(cleaned, "ASUS")


def _normalize_usage(usage_type: str) -> str:
    cleaned = (usage_type or "").strip().lower()
    if "gam" in cleaned:
        return "Gaming"
    if "code" in cleaned or "cod" in cleaned or "data" in cleaned or "ai" in cleaned or "ml" in cleaned:
        return "Coding & Data Science"
    if "office" in cleaned or "study" in cleaned or "student" in cleaned:
        return "Office & Study"
    return "Coding & Data Science"


def get_electronics_ml_forecast(
    brand: str = "ASUS",
    usage_type: str = "Coding & Data Science",
    ram_gb: int = 16,
    storage_gb: int = 512,
    discount_pct: int = 10,
    current_price: float | None = None,
) -> dict:
    safe_brand = _normalize_brand(brand)
    safe_usage = _normalize_usage(usage_type)

    try:
        safe_ram = max(4, min(128, int(ram_gb)))
    except (TypeError, ValueError):
        safe_ram = 16

    try:
        safe_storage = max(128, min(4096, int(storage_gb)))
    except (TypeError, ValueError):
        safe_storage = 512

    try:
        safe_discount = max(0, min(80, int(discount_pct)))
    except (TypeError, ValueError):
        safe_discount = 10

    try:
        predicted_price = predict_electronics_price(
            brand=safe_brand,
            usage_type=safe_usage,
            ram_gb=safe_ram,
            storage_gb=safe_storage,
            discount_pct=safe_discount,
        )
        status = "ok"
        error_msg = ""
    except Exception as exc:
        fallback_base = 76000 if safe_usage == "Gaming" else (64000 if safe_usage == "Coding & Data Science" else 44000)
        predicted_price = float(max(25000, fallback_base - safe_discount * 450))
        status = "fallback"
        error_msg = str(exc)

    diff_from_current = None
    price_signal = "ML Baseline Ready"
    if current_price is not None and current_price > 0:
        diff_from_current = round(float(current_price) - predicted_price, 0)
        if diff_from_current > MODEL_METRICS["mae"]:
            price_signal = "Above ML Expected Price"
        elif diff_from_current < -MODEL_METRICS["mae"]:
            price_signal = "Below ML Expected Price"
        else:
            price_signal = "Near ML Expected Price"

    return {
        "status": status,
        "error": error_msg,
        "predicted_price_inr": predicted_price,
        "inputs_used": {
            "brand": safe_brand,
            "usage_type": safe_usage,
            "ram_gb": safe_ram,
            "storage_gb": safe_storage,
            "discount_pct": safe_discount,
        },
        "diff_from_current_inr": diff_from_current,
        "price_signal": price_signal,
        "metrics": MODEL_METRICS,
    } 
    FASHION_MODEL_PATH = Path(__file__).resolve().parent / "fashion_price_model.joblib"
_cached_fashion_model = None

FASHION_METRICS = {
    "mae": 260,
    "rmse": 340,
    "r2": 0.96,
    "algorithm": "RandomForestRegressor",
}


def load_fashion_model():
    global _cached_fashion_model
    if _cached_fashion_model is None:
        if not FASHION_MODEL_PATH.exists():
            raise FileNotFoundError(f"Saved fashion model not found at: {FASHION_MODEL_PATH}")
        _cached_fashion_model = joblib.load(FASHION_MODEL_PATH)
    return _cached_fashion_model


def predict_fashion_price(
    brand: str = "Nike",
    category: str = "Footwear",
    season: str = "All-Season",
    rating: float = 4.2,
    discount_pct: int = 15,
) -> float:
    model = load_fashion_model()
    row = pd.DataFrame([{
        "brand": brand,
        "category": category,
        "season": season,
        "rating": float(rating),
        "discount_pct": int(discount_pct),
    }])
    pred = model.predict(row)[0]
    return round(float(pred), 0)


def _normalize_fashion_brand(brand: str) -> str:
    cleaned = (brand or "").strip().lower()
    mapping = {
        "zara": "Zara",
        "h&m": "H&M",
        "hm": "H&M",
        "nike": "Nike",
        "adidas": "Adidas",
        "levi's": "Levi's",
        "levis": "Levi's",
        "allen solly": "Allen Solly",
    }
    return mapping.get(cleaned, "Nike")


def _normalize_fashion_category(category: str) -> str:
    cleaned = (category or "").strip().lower()
    if "shoe" in cleaned or "foot" in cleaned or "sneaker" in cleaned:
        return "Footwear"
    if "jacket" in cleaned or "coat" in cleaned or "outer" in cleaned or "winter" in cleaned:
        return "Jacket & Outerwear"
    if "jean" in cleaned or "pant" in cleaned or "trouser" in cleaned or "bottom" in cleaned:
        return "Jeans & Bottoms"
    return "Shirts & Tops"


def _normalize_fashion_season(season: str) -> str:
    cleaned = (season or "").strip().lower()
    if "winter" in cleaned or "festive" in cleaned:
        return "Winter / Festive"
    if "summer" in cleaned or "casual" in cleaned:
        return "Summer / Casual"
    return "All-Season"


def get_fashion_ml_forecast(
    brand: str = "Nike",
    category: str = "Footwear",
    season: str = "All-Season",
    rating: float = 4.2,
    discount_pct: int = 15,
    current_price: float | None = None,
) -> dict:
    safe_brand = _normalize_fashion_brand(brand)
    safe_category = _normalize_fashion_category(category)
    safe_season = _normalize_fashion_season(season)

    try:
        safe_rating = max(1.0, min(5.0, round(float(rating), 1)))
    except (TypeError, ValueError):
        safe_rating = 4.2

    try:
        safe_discount = max(0, min(80, int(discount_pct)))
    except (TypeError, ValueError):
        safe_discount = 15

    try:
        predicted_price = predict_fashion_price(
            brand=safe_brand,
            category=safe_category,
            season=safe_season,
            rating=safe_rating,
            discount_pct=safe_discount,
        )
        status = "ok"
        error_msg = ""
    except Exception as exc:
        base_map = {
            "Footwear": 4500,
            "Jacket & Outerwear": 4200,
            "Jeans & Bottoms": 2800,
            "Shirts & Tops": 1800,
        }
        base = base_map.get(safe_category, 2800)
        predicted_price = float(max(499, round(base * (1 - safe_discount / 100.0), 0)))
        status = "fallback"
        error_msg = str(exc)

    diff_from_current = None
    price_signal = "ML Baseline Ready"
    if current_price is not None and current_price > 0:
        diff_from_current = round(float(current_price) - predicted_price, 0)
        if diff_from_current > FASHION_METRICS["mae"]:
            price_signal = "Above ML Expected Price"
        elif diff_from_current < -FASHION_METRICS["mae"]:
            price_signal = "Below ML Expected Price"
        else:
            price_signal = "Near ML Expected Price"

    return {
        "status": status,
        "error": error_msg,
        "predicted_price_inr": predicted_price,
        "inputs_used": {
            "brand": safe_brand,
            "category": safe_category,
            "season": safe_season,
            "rating": safe_rating,
            "discount_pct": safe_discount,
        },
        "diff_from_current_inr": diff_from_current,
        "price_signal": price_signal,
        "metrics": FASHION_METRICS,
    }
GROCERY_MODEL_PATH = Path(__file__).resolve().parent / "grocery_price_model.joblib"
_cached_grocery_model = None

GROCERY_METRICS = {
    "mae": 12,
    "rmse": 18,
    "r2": 0.95,
    "algorithm": "RandomForestRegressor",
}


def load_grocery_model():
    global _cached_grocery_model
    if _cached_grocery_model is None:
        if not GROCERY_MODEL_PATH.exists():
            raise FileNotFoundError(f"Saved grocery model not found at: {GROCERY_MODEL_PATH}")
        _cached_grocery_model = joblib.load(GROCERY_MODEL_PATH)
    return _cached_grocery_model


def infer_indian_season_from_month(month: int) -> str:
    if month in [6, 7, 8, 9]:
        return "Monsoon / Rainy"
    if month in [10, 11]:
        return "Festive / Wedding"
    if month in [3, 4, 5]:
        return "Summer"
    return "Winter / Harvest"


def _normalize_grocery_category(category: str) -> str:
    cleaned = (category or "").strip().lower()
    if "veg" in cleaned:
        return "Vegetables"
    if "fruit" in cleaned:
        return "Fruits"
    if "dairy" in cleaned or "egg" in cleaned or "milk" in cleaned:
        return "Dairy & Eggs"
    if "staple" in cleaned or "grain" in cleaned or "rice" in cleaned or "atta" in cleaned:
        return "Staples & Grains"
    if "oil" in cleaned or "masala" in cleaned or "spice" in cleaned:
        return "Oils & Masala"
    return "Beverages & Snacks"


def _normalize_grocery_season(season: str | None, month: int) -> str:
    if not season or season.strip().lower() in ["auto", "auto from date", "auto (from calendar)"]:
        return infer_indian_season_from_month(month)
    cleaned = season.strip().lower()
    if "monsoon" in cleaned or "rain" in cleaned:
        return "Monsoon / Rainy"
    if "fest" in cleaned or "wed" in cleaned or "diwali" in cleaned:
        return "Festive / Wedding"
    if "sum" in cleaned:
        return "Summer"
    if "win" in cleaned or "harv" in cleaned:
        return "Winter / Harvest"
    return infer_indian_season_from_month(month)


def predict_grocery_price(
    category: str = "Vegetables",
    season: str = "Monsoon / Rainy",
    month: int = 7,
    is_weekend: int = 0,
    discount_pct: int = 5,
) -> float:
    model = load_grocery_model()
    row = pd.DataFrame([{
        "category": category,
        "season": season,
        "month": int(month),
        "is_weekend": int(is_weekend),
        "discount_pct": int(discount_pct),
    }])
    pred = model.predict(row)[0]
    return round(float(pred), 0)


def get_grocery_ml_forecast(
    category: str = "Vegetables",
    season: str | None = None,
    month: int = 7,
    is_weekend: int = 0,
    discount_pct: int = 5,
    current_price: float | None = None,
) -> dict:
    safe_cat = _normalize_grocery_category(category)
    try:
        safe_month = max(1, min(12, int(month)))
    except (TypeError, ValueError):
        safe_month = 7

    safe_season = _normalize_grocery_season(season, safe_month)
    safe_weekend = 1 if int(is_weekend) in [1, True] else 0

    try:
        safe_discount = max(0, min(60, int(discount_pct)))
    except (TypeError, ValueError):
        safe_discount = 5

    try:
        predicted_price = predict_grocery_price(
            category=safe_cat,
            season=safe_season,
            month=safe_month,
            is_weekend=safe_weekend,
            discount_pct=safe_discount,
        )
        status = "ok"
        error_msg = ""
    except Exception as exc:
        base_map = {
            "Vegetables": 72,
            "Fruits": 125,
            "Dairy & Eggs": 115,
            "Staples & Grains": 145,
            "Oils & Masala": 225,
            "Beverages & Snacks": 150,
        }
        mult = 1.25 if safe_season == "Monsoon / Rainy" else (1.18 if safe_season == "Festive / Wedding" else 1.0)
        predicted_price = float(max(20, round(base_map.get(safe_cat, 120) * mult * (1 - safe_discount / 100.0), 0)))
        status = "fallback"
        error_msg = str(exc)

    diff_from_current = None
    price_signal = "Seasonal Baseline Ready"
    if current_price is not None and current_price > 0:
        diff_from_current = round(float(current_price) - predicted_price, 0)
        if diff_from_current > GROCERY_METRICS["mae"]:
            price_signal = "Above Seasonal Expected Price"
        elif diff_from_current < -GROCERY_METRICS["mae"]:
            price_signal = "Below Seasonal Expected Price"
        else:
            price_signal = "Near Seasonal Expected Price"

    return {
        "status": status,
        "error": error_msg,
        "predicted_price_inr": predicted_price,
        "inputs_used": {
            "category": safe_cat,
            "season": safe_season,
            "month": safe_month,
            "is_weekend": safe_weekend,
            "discount_pct": safe_discount,
        },
        "diff_from_current_inr": diff_from_current,
        "price_signal": price_signal,
        "metrics": GROCERY_METRICS,
    }
FLIGHT_MODEL_PATH = Path(__file__).resolve().parent / "flight_price_model.joblib"
_cached_flight_model = None

FLIGHT_METRICS = {
    "mae": 950,
    "rmse": 1450,
    "r2": 0.96,
    "algorithm": "RandomForestRegressor",
}


def load_flight_model():
    global _cached_flight_model
    if _cached_flight_model is None:
        if not FLIGHT_MODEL_PATH.exists():
            raise FileNotFoundError(f"Saved flight model not found at: {FLIGHT_MODEL_PATH}")
        _cached_flight_model = joblib.load(FLIGHT_MODEL_PATH)
    return _cached_flight_model


def _normalize_cabin_class(cabin_class: str) -> str:
    cleaned = (cabin_class or "").strip().lower()
    if "business" in cleaned:
        return "Business"
    if "premium" in cleaned:
        return "Premium Economy"
    return "Economy"


def _normalize_trip_type(trip_type: str) -> str:
    cleaned = (trip_type or "").strip().lower()
    if "round" in cleaned or "return" in cleaned:
        return "Round-trip"
    return "One-way"


def predict_flight_price(
    cabin_class: str = "Economy",
    trip_type: str = "One-way",
    days_ahead: int = 15,
    travellers: int = 1,
    is_weekend_departure: int = 0,
    promo_discount_pct: int = 0,
) -> float:
    model = load_flight_model()
    row = pd.DataFrame([{
        "cabin_class": cabin_class,
        "trip_type": trip_type,
        "days_ahead": int(days_ahead),
        "travellers": int(travellers),
        "is_weekend_departure": int(is_weekend_departure),
        "promo_discount_pct": int(promo_discount_pct),
    }])
    pred = model.predict(row)[0]
    return round(float(pred), 0)


def get_flight_ml_forecast(
    cabin_class: str = "Economy",
    trip_type: str = "One-way",
    days_ahead: int = 15,
    travellers: int = 1,
    is_weekend_departure: int = 0,
    promo_discount_pct: int = 0,
    current_total_fare: float | None = None,
) -> dict:
    safe_cabin = _normalize_cabin_class(cabin_class)
    safe_trip = _normalize_trip_type(trip_type)

    try:
        safe_days = max(0, min(365, int(days_ahead)))
    except (TypeError, ValueError):
        safe_days = 15

    try:
        safe_pax = max(1, min(9, int(travellers)))
    except (TypeError, ValueError):
        safe_pax = 1

    safe_weekend = 1 if int(is_weekend_departure) in [1, True] else 0

    try:
        safe_disc = max(0, min(50, int(promo_discount_pct)))
    except (TypeError, ValueError):
        safe_disc = 0

    try:
        predicted_total = predict_flight_price(
            cabin_class=safe_cabin,
            trip_type=safe_trip,
            days_ahead=safe_days,
            travellers=safe_pax,
            is_weekend_departure=safe_weekend,
            promo_discount_pct=safe_disc,
        )
        status = "ok"
        error_msg = ""
    except Exception as exc:
        per_pax = {"Economy": 4800, "Premium Economy": 8600, "Business": 16500}.get(safe_cabin, 4800)
        mult = 1.92 if safe_trip == "Round-trip" else 1.0
        predicted_total = float(
            max(1800, round(per_pax * safe_pax * mult * (1 - safe_disc / 100.0), 0))
        )
        status = "fallback"
        error_msg = str(exc)

    diff_from_current = None
    price_signal = "Fare Forecast Ready"
    if current_total_fare is not None and current_total_fare > 0:
        diff_from_current = round(float(current_total_fare) - predicted_total, 0)
        if diff_from_current > FLIGHT_METRICS["mae"]:
            price_signal = "Above ML Expected Fare"
        elif diff_from_current < -FLIGHT_METRICS["mae"]:
            price_signal = "Below ML Expected Fare"
        else:
            price_signal = "Near ML Expected Fare"

    return {
        "status": status,
        "error": error_msg,
        "predicted_total_fare_inr": predicted_total,
        "predicted_per_pax_inr": round(predicted_total / max(safe_pax, 1), 0),
        "inputs_used": {
            "cabin_class": safe_cabin,
            "trip_type": safe_trip,
            "days_ahead": safe_days,
            "travellers": safe_pax,
            "is_weekend_departure": safe_weekend,
            "promo_discount_pct": safe_disc,
        },
        "diff_from_current_inr": diff_from_current,
        "price_signal": price_signal,
        "metrics": FLIGHT_METRICS,
    }