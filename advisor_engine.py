import json
import os
import re
import requests
from urllib.parse import urlparse
import streamlit as st
import numpy as np
import pandas as pd
from google import genai
from google.genai import types

CACHED_WORKING_MODEL = None


def load_all_datasets(data_folder="data"):
    datasets = {
        "electronics": pd.read_csv(os.path.join(data_folder, "master_electronics.csv")),
        "fashion": pd.read_csv(os.path.join(data_folder, "master_fashion.csv")),
        "groceries": pd.read_csv(os.path.join(data_folder, "master_groceries.csv")),
        "flights": pd.read_csv(os.path.join(data_folder, "master_flights.csv"))
    }
    return datasets


def safe_float(value, default=0.0):
    if value is None:
        return float(default)
    if isinstance(value, (int, float)):
        return float(value)
    cleaned = re.sub(r"[^0-9.]", "", str(value))
    try:
        return float(cleaned) if cleaned else float(default)
    except ValueError:
        return float(default)


def safe_int(value, default=0):
    return int(round(safe_float(value, default)))


def clean_url_to_product_hint(user_input):
    text = str(user_input).strip()
    if not text.lower().startswith("http"):
        return text
    parsed = urlparse(text)
    path_parts = [p for p in parsed.path.split("/") if p and p.lower() not in ["pn", "p", "dp", "itm", "buy", "product"]]
    readable_segments = []
    for part in path_parts:
        if re.fullmatch(r"[0-9a-f\-]{16,}", part.lower()):
            continue
        if part.lower().startswith("pvid") or part.lower().startswith("pid"):
            continue
        words = re.sub(r"[-_]+", " ", part).strip()
        if len(words) > 3:
            readable_segments.append(words)
    extracted_name = " ".join(readable_segments[:2]).strip()
    if extracted_name:
        return f"{extracted_name} (from {parsed.netloc})"
    return text


def extract_json_payload(response):
    raw_text = ""
    if getattr(response, "text", None):
        raw_text = response.text.strip()
    elif getattr(response, "candidates", None):
        parts = response.candidates[0].content.parts
        raw_text = "".join(getattr(p, "text", "") for p in parts).strip()

    cleaned = re.sub(r"```json|```", "", raw_text).strip()
    json_match = re.search(r"(\{.*\}|\[.*\])", cleaned, re.DOTALL)
    if not json_match:
        return None
    return json.loads(json_match.group(0))


def get_candidate_gemini_models(client):
    global CACHED_WORKING_MODEL
    if CACHED_WORKING_MODEL:
        return [CACHED_WORKING_MODEL]

    discovered = []
    try:
        for model_info in client.models.list():
            raw_name = str(getattr(model_info, "name", "")).strip()
            clean_name = raw_name.replace("models/", "")
            lower_name = clean_name.lower()
            actions = getattr(model_info, "supported_actions", None) or []

            if actions and "generateContent" not in actions:
                continue
            if "gemini" not in lower_name or "flash" not in lower_name:
                continue
            if lower_name == "gemini-2.5-flash":
                continue
            if any(skip in lower_name for skip in ["image", "audio", "tts", "live", "embedding", "vision"]):
                continue
            discovered.append(clean_name)
    except Exception:
        pass

    def model_priority(name):
        low = name.lower()
        if "gemini-3" in low and "lite" not in low:
            return 0
        if "gemini-3" in low:
            return 1
        if "flash-latest" in low:
            return 2
        if "2.5-flash-lite" in low:
            return 3
        if "gemini-2.0-flash" in low and "lite" not in low:
            return 4
        return 5

    discovered = sorted(list(dict.fromkeys(discovered)), key=model_priority)

    fallback_models = [
        "gemini-3-flash-preview",
        "gemini-3-flash",
        "gemini-flash-latest",
        "gemini-2.5-flash-lite",
        "gemini-2.0-flash"
    ]
    for fb in fallback_models:
        if fb not in discovered:
            discovered.append(fb)

    return discovered


@st.cache_data(ttl=1800, show_spinner=False)
def run_gemini_json_query(prompt, api_key):
    global CACHED_WORKING_MODEL
    clean_key = str(api_key).strip().strip('"').strip("'")
    if not clean_key:
        return None, "Missing GEMINI_API_KEY in secrets.toml"

    client = genai.Client(api_key=clean_key)
    candidate_models = get_candidate_gemini_models(client)
    last_error = ""

    for model_name in candidate_models:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    tools=[types.Tool(google_search=types.GoogleSearch())],
                    temperature=0.2
                )
            )
            parsed = extract_json_payload(response)
            if parsed is not None:
                CACHED_WORKING_MODEL = model_name
                return parsed, f"Live AI Web Extraction ({model_name})"
        except Exception as err:
            err_str = str(err)
            last_error = err_str
            if "404" in err_str or "NOT_FOUND" in err_str or "no longer available" in err_str:
                continue

        try:
            fallback_response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.2)
            )
            parsed = extract_json_payload(fallback_response)
            if parsed is not None:
                CACHED_WORKING_MODEL = model_name
                return parsed, f"Live AI Model Extraction ({model_name})"
        except Exception as err2:
            last_error = str(err2)
            continue

    return None, f"API Error: {last_error[:140]}"


def fetch_live_product_with_ai(user_input, domain, api_key):
    product_hint = clean_url_to_product_hint(user_input)

    if domain == "electronics":
        prompt = (
            f"Identify the exact product for this Indian shopping query or URL: '{product_hint}' (original input: '{user_input}'). "
            "Search live prices in INR across Amazon India, Flipkart, and Reliance Digital (or Croma). "
            "Summarize real buyer drawbacks or hidden flaws (heating, battery, display, build). "
            "Return ONLY valid JSON with these exact keys and numeric values (no currency symbols or commas): "
            '{"name": "Full Product Name", "device_type": "Laptop", '
            '"ratings": 4.3, "actual_price": 85000, "amazon_price": 72990, "flipkart_price": 71990, '
            '"reliance_price": 73500, "coding_analytics_score": 84.0, "gaming_media_score": 88.0, '
            '"office_study_score": 85.0, "travel_daily_score": 76.0, "value_for_money_score": 84.0, '
            '"hidden_flaws": "Concise 2-sentence summary of real buyer drawbacks"}'
        )
    else:
        prompt = (
            f"Identify the exact fashion or footwear product for this Indian shopping query or URL: '{product_hint}' (original input: '{user_input}'). "
            "Search live prices in INR across Amazon India, Flipkart, and Myntra. "
            "Summarize real buyer drawbacks or hidden flaws (sizing fit, fabric quality, sole durability). "
            "Return ONLY valid JSON with these exact keys and numeric values (no currency symbols or commas): "
            '{"name": "Full Product Name", "brand": "Brand Name", "fashion_type": "Footwear", '
            '"ratings": 4.2, "actual_price": 4999, "amazon_price": 2799, "flipkart_price": 2599, '
            '"myntra_price": 2699, "office_formal_score": 75.0, "sports_walking_score": 86.0, '
            '"casual_daily_score": 88.0, "party_occasion_score": 70.0, "value_for_money_score": 84.0, '
            '"hidden_flaws": "Concise 2-sentence summary of real sizing or material drawbacks"}'
        )

    parsed, source_label = run_gemini_json_query(prompt, api_key)
    if not isinstance(parsed, dict):
        return None, source_label

    if domain == "electronics":
        store_prices = {
            "Amazon": safe_float(parsed.get("amazon_price"), 0),
            "Flipkart": safe_float(parsed.get("flipkart_price"), 0),
            "Reliance Digital": safe_float(parsed.get("reliance_price"), 0)
        }
        valid_stores = {k: v for k, v in store_prices.items() if v > 0}
        best_store = min(valid_stores, key=valid_stores.get) if valid_stores else "Flipkart"
        lowest_val = valid_stores[best_store] if valid_stores else safe_float(parsed.get("actual_price"), 50000)

        parsed["lowest_price"] = lowest_val
        parsed["best_platform"] = best_store
        parsed["amazon_link"] = user_input
        parsed["flipkart_link"] = user_input
        parsed["reliance_link"] = user_input
    else:
        store_prices = {
            "Amazon": safe_float(parsed.get("amazon_price"), 0),
            "Flipkart": safe_float(parsed.get("flipkart_price"), 0),
            "Myntra": safe_float(parsed.get("myntra_price"), 0)
        }
        valid_stores = {k: v for k, v in store_prices.items() if v > 0}
        best_store = min(valid_stores, key=valid_stores.get) if valid_stores else "Myntra"
        lowest_val = valid_stores[best_store] if valid_stores else safe_float(parsed.get("actual_price"), 2000)

        parsed["lowest_price"] = lowest_val
        parsed["best_platform"] = best_store
        parsed["amazon_link"] = user_input
        parsed["flipkart_link"] = user_input
        parsed["myntra_link"] = user_input

    return pd.Series(parsed), source_label


def match_product_record(df, user_input, link_columns, domain="electronics", api_key=None):
    cleaned_input = str(user_input).strip()
    lower_input = cleaned_input.lower()

    for col in link_columns:
        if col in df.columns:
            exact_link_matches = df[df[col].astype(str).str.lower().str.strip() == lower_input]
            if not exact_link_matches.empty:
                return exact_link_matches.iloc[0], "Exact Catalog Link Match"

    if not lower_input.startswith("http"):
        name_matches = df[df["name"].astype(str).str.lower().str.contains(re.escape(lower_input), na=False)]
        if not name_matches.empty:
            return name_matches.iloc[0], "Catalog Name Match"

    ai_status = "No API Key"
    if api_key:
        ai_row, ai_status = fetch_live_product_with_ai(cleaned_input, domain, api_key)
        if ai_row is not None:
            return ai_row, ai_status

    tokens = [
        word for word in re.split(r"[^a-z0-9]+", lower_input)
        if len(word) > 2 and word not in [
            "https", "http", "www", "amazon", "flipkart", "myntra",
            "reliancedigital", "croma", "com", "buy", "itm"
        ]
    ]

    if tokens:
        def count_keyword_hits(product_name):
            name_lower = str(product_name).lower()
            return sum(1 for token in tokens if token in name_lower)

        hit_scores = df["name"].apply(count_keyword_hits)
        best_index = hit_scores.idxmax()
        if hit_scores.loc[best_index] > 0:
            return df.loc[best_index], f"Catalog Fallback ({ai_status})"

    top_rated_row = df.sort_values(by="value_for_money_score", ascending=False).iloc[0]
    return top_rated_row, f"Catalog Fallback ({ai_status})"


def generate_price_history_series(current_price, actual_mrp, seed_value=42):
    rng = np.random.default_rng(seed_value)
    days = pd.date_range(end=pd.Timestamp.today().normalize(), periods=30, freq="D")
    high_anchor = max(float(actual_mrp), float(current_price) * 1.12)
    mid_anchor = (high_anchor + float(current_price)) / 2.0

    simulated_prices = rng.uniform(float(current_price) * 0.98, high_anchor, size=29).round(0)
    simulated_prices[10:18] = rng.uniform(mid_anchor * 0.95, high_anchor, size=8).round(0)
    all_prices = np.append(simulated_prices, round(float(current_price), 0))

    history_df = pd.DataFrame({
        "Date": days,
        "Price (INR)": all_prices
    })
    return history_df


def compare_electronics_products(electronics_df, inputs_list, work_purpose, api_key=None):
    purpose_column_map = {
        "Coding & Data Science": "coding_analytics_score",
        "Gaming & Media": "gaming_media_score",
        "Office & Study": "office_study_score",
        "Travel & Daily Use": "travel_daily_score"
    }
    selected_score_col = purpose_column_map.get(work_purpose, "value_for_money_score")

    matched_items = []
    for idx, item_input in enumerate(inputs_list):
        if str(item_input).strip():
            row, match_status = match_product_record(
                electronics_df,
                item_input,
                ["amazon_link", "flipkart_link", "reliance_link", "link"],
                domain="electronics",
                api_key=api_key
            )
            matched_items.append({
                "slot": f"Option {idx + 1}",
                "match_status": match_status,
                "name": row["name"],
                "category": row["device_type"],
                "ratings": safe_float(row["ratings"], 4.0),
                "actual_price": safe_float(row["actual_price"], 0),
                "amazon_price": safe_float(row["amazon_price"], 0),
                "flipkart_price": safe_float(row["flipkart_price"], 0),
                "reliance_price": safe_float(row["reliance_price"], 0),
                "lowest_price": safe_float(row["lowest_price"], 0),
                "best_platform": row["best_platform"],
                "amazon_link": row["amazon_link"],
                "flipkart_link": row["flipkart_link"],
                "reliance_link": row["reliance_link"],
                "purpose_score": safe_float(row[selected_score_col], 75.0),
                "value_score": safe_float(row["value_for_money_score"], 75.0),
                "hidden_flaws": row["hidden_flaws"]
            })

    if not matched_items:
        return None

    comparison_df = pd.DataFrame(matched_items)
    best_purpose_item = comparison_df.sort_values(by="purpose_score", ascending=False).iloc[0].to_dict()
    best_price_item = comparison_df.sort_values(by="lowest_price", ascending=True).iloc[0].to_dict()
    price_history_df = generate_price_history_series(
        best_purpose_item["lowest_price"],
        best_purpose_item["actual_price"],
        seed_value=len(best_purpose_item["name"])
    )

    return {
        "comparison_df": comparison_df,
        "best_purpose_item": best_purpose_item,
        "best_price_item": best_price_item,
        "price_history_df": price_history_df
    }


def compare_fashion_products(fashion_df, inputs_list, usage_purpose, api_key=None):
    purpose_column_map = {
        "Office & Formal": "office_formal_score",
        "Sports & Walking": "sports_walking_score",
        "Casual Everyday": "casual_daily_score",
        "Party & Occasion": "party_occasion_score"
    }
    selected_score_col = purpose_column_map.get(usage_purpose, "value_for_money_score")

    matched_items = []
    for idx, item_input in enumerate(inputs_list):
        if str(item_input).strip():
            row, match_status = match_product_record(
                fashion_df,
                item_input,
                ["flipkart_link", "amazon_link", "myntra_link", "link"],
                domain="fashion",
                api_key=api_key
            )
            matched_items.append({
                "slot": f"Option {idx + 1}",
                "match_status": match_status,
                "name": row["name"],
                "brand": row["brand"],
                "category": row["fashion_type"],
                "ratings": safe_float(row["ratings"], 4.0),
                "actual_price": safe_float(row["actual_price"], 0),
                "amazon_price": safe_float(row["amazon_price"], 0),
                "flipkart_price": safe_float(row["flipkart_price"], 0),
                "myntra_price": safe_float(row["myntra_price"], 0),
                "lowest_price": safe_float(row["lowest_price"], 0),
                "best_platform": row["best_platform"],
                "amazon_link": row["amazon_link"],
                "flipkart_link": row["flipkart_link"],
                "myntra_link": row["myntra_link"],
                "purpose_score": safe_float(row[selected_score_col], 75.0),
                "value_score": safe_float(row["value_for_money_score"], 75.0),
                "hidden_flaws": row["hidden_flaws"]
            })

    if not matched_items:
        return None

    comparison_df = pd.DataFrame(matched_items)
    best_purpose_item = comparison_df.sort_values(by="purpose_score", ascending=False).iloc[0].to_dict()
    best_price_item = comparison_df.sort_values(by="lowest_price", ascending=True).iloc[0].to_dict()
    price_history_df = generate_price_history_series(
        best_purpose_item["lowest_price"],
        best_purpose_item["actual_price"],
        seed_value=len(best_purpose_item["name"]) + 7
    )

    return {
        "comparison_df": comparison_df,
        "best_purpose_item": best_purpose_item,
        "best_price_item": best_price_item,
        "price_history_df": price_history_df
    }


def fetch_live_grocery_with_ai(query_text, api_key, delivery_location="India"):
    product_hint = clean_url_to_product_hint(query_text)
    loc_text = str(delivery_location).strip() or "India"
    prompt = (
        f"Identify this exact Indian quick-commerce product or health/grocery item: '{product_hint}' (raw link/query: '{query_text}') "
        f"for delivery to '{loc_text}'. "
        "Search current Indian prices in INR across Blinkit, Zepto, and Swiggy Instamart (or Tata 1mg / Amazon India if a pharmacy supplement). "
        "Return ONLY valid JSON with these exact keys (numeric values without currency symbols): "
        '{"item_name": "Full Product Name & Pack Size", "category": "Health & Supplements/Dairy/Fruits & Vegetables/Staples/Daily Essentials", '
        '"unit_quantity": "60 Tablets or 500 g", "mrp_price": 695, "blinkit_price": 549, "zepto_price": 529, "instamart_price": 559, '
        '"delivery_time_mins": 14, "freshness_score": 90.0, "value_for_money_score": 87.0, '
        '"hidden_flaws": "Concise 2-sentence summary of platform handling fees, stock availability, or product usage trade-offs"}'
    )
    parsed, source_status = run_gemini_json_query(prompt, api_key)
    if not isinstance(parsed, dict):
        return None, source_status

    blinkit_p = safe_float(parsed.get("blinkit_price"), 0)
    zepto_p = safe_float(parsed.get("zepto_price"), 0)
    instamart_p = safe_float(parsed.get("instamart_price"), 0)
    platform_prices = {
        "Blinkit": blinkit_p,
        "Zepto": zepto_p,
        "Swiggy Instamart": instamart_p
    }
    valid_prices = {k: v for k, v in platform_prices.items() if v > 0}
    if not valid_prices:
        return None, "AI Missing Store Prices"

    best_platform = min(valid_prices, key=valid_prices.get)
    lowest_price = valid_prices[best_platform]
    highest_price = max(valid_prices.values())
    mrp_price = max(safe_float(parsed.get("mrp_price"), highest_price), highest_price)

    return {
        "item_name": parsed.get("item_name", product_hint),
        "category": parsed.get("category", "Daily Essentials"),
        "unit_quantity": parsed.get("unit_quantity", "1 Pack"),
        "mrp_price": mrp_price,
        "platform_prices": platform_prices,
        "lowest_price": lowest_price,
        "best_platform": best_platform,
        "savings_vs_highest": round(highest_price - lowest_price, 0),
        "delivery_time_mins": safe_int(parsed.get("delivery_time_mins"), 15),
        "freshness_score": safe_float(parsed.get("freshness_score"), 85.0),
        "value_score": safe_float(parsed.get("value_for_money_score"), 85.0),
        "hidden_flaws": parsed.get("hidden_flaws", "Check platform handling and small-cart fees at checkout."),
        "source_status": source_status
    }, source_status


def analyze_grocery_item(groceries_df, selected_item_name, custom_query="", api_key=None, delivery_location="India"):
    cleaned_custom = str(custom_query).strip()

    if cleaned_custom:
        if not cleaned_custom.lower().startswith("http"):
            catalog_hit = groceries_df[
                groceries_df["item_name"].astype(str).str.lower().str.contains(re.escape(cleaned_custom.lower()), na=False)
            ]
            if not catalog_hit.empty:
                row = catalog_hit.iloc[0]
                return {
                    "item_name": row["item_name"],
                    "category": row["category"],
                    "unit_quantity": row["unit_quantity"],
                    "mrp_price": safe_float(row["mrp_price"], 0),
                    "platform_prices": {
                        "Blinkit": safe_float(row["blinkit_price"], 0),
                        "Zepto": safe_float(row["zepto_price"], 0),
                        "Swiggy Instamart": safe_float(row["instamart_price"], 0)
                    },
                    "lowest_price": safe_float(row["lowest_price"], 0),
                    "best_platform": row["best_platform"],
                    "savings_vs_highest": safe_float(row["savings_vs_highest"], 0),
                    "delivery_time_mins": safe_int(row["delivery_time_mins"], 15),
                    "freshness_score": safe_float(row["freshness_score"], 85.0),
                    "value_score": safe_float(row["value_for_money_score"], 85.0),
                    "hidden_flaws": row["hidden_flaws"],
                    "source_status": "Catalog Name Match"
                }

        live_result, error_status = fetch_live_grocery_with_ai(
            cleaned_custom,
            api_key,
            delivery_location=delivery_location
        )
        if live_result is not None:
            return live_result
        return {"error": error_status}

    matched = groceries_df[groceries_df["item_name"] == selected_item_name]
    if matched.empty:
        return None
    row = matched.iloc[0]

    return {
        "item_name": row["item_name"],
        "category": row["category"],
        "unit_quantity": row["unit_quantity"],
        "mrp_price": safe_float(row["mrp_price"], 0),
        "platform_prices": {
            "Blinkit": safe_float(row["blinkit_price"], 0),
            "Zepto": safe_float(row["zepto_price"], 0),
            "Swiggy Instamart": safe_float(row["instamart_price"], 0)
        },
        "lowest_price": safe_float(row["lowest_price"], 0),
        "best_platform": row["best_platform"],
        "savings_vs_highest": safe_float(row["savings_vs_highest"], 0),
        "delivery_time_mins": safe_int(row["delivery_time_mins"], 15),
        "freshness_score": safe_float(row["freshness_score"], 85.0),
        "value_score": safe_float(row["value_for_money_score"], 85.0),
        "hidden_flaws": row["hidden_flaws"],
        "source_status": "Verified Catalog Data"
    }


CITY_TO_IATA = {
    "bengaluru": "BLR",
    "bangalore": "BLR",
    "delhi": "DEL",
    "new delhi": "DEL",
    "mumbai": "BOM",
    "jaipur": "JAI",
    "hyderabad": "HYD",
    "chennai": "MAA",
    "kolkata": "CCU",
    "goa": "GOI",
    "pune": "PNQ",
    "ahmedabad": "AMD",
    "kochi": "COK",
    "udaipur": "UDR",
    "lucknow": "LKO",
    "chandigarh": "IXC"
}

CABIN_TO_SERPAPI = {
    "Economy": "1",
    "Premium Economy": "2",
    "Business": "3",
    "First": "4"
}


def resolve_airport_code(city_text):
    cleaned_city = str(city_text).strip()
    if len(cleaned_city) == 3 and cleaned_city.isalpha():
        return cleaned_city.upper()
    return CITY_TO_IATA.get(cleaned_city.lower(), "")


def build_airline_flaw_note(airline_name, stops_text, cabin_class):
    airline_lower = str(airline_name).lower()
    if (
        "indigo" in airline_lower
        or "akasa" in airline_lower
        or "spicejet" in airline_lower
        or "express" in airline_lower
    ):
        flaw_note = (
            "Low-cost fare excludes complimentary meals and paid front/window seat selection; "
            "15 kg check-in limit strictly enforced."
        )
    elif "air india" in airline_lower or "vistara" in airline_lower:
        flaw_note = (
            "Full-service carrier includes standard meal, but Saver/Value tiers charge high fees "
            "for date changes."
        )
    else:
        flaw_note = "Verify check-in baggage allowance and cancellation penalty before checkout."

    if stops_text != "Non-Stop":
        flaw_note += f" ({stops_text} itinerary adds layover transfer risk.)"
    if cabin_class != "Economy":
        flaw_note += f" ({cabin_class} cabin availability varies by aircraft.)"
    return flaw_note


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_real_flights_serpapi(
    from_city,
    to_city,
    departure_date_str,
    travellers,
    cabin_class,
    trip_type,
    return_date_str,
    serpapi_key
):
    clean_serp_key = str(serpapi_key).strip().strip('"').strip("'")
    if not clean_serp_key:
        return None, "No SERPAPI_KEY configured"

    dep_iata = resolve_airport_code(from_city)
    arr_iata = resolve_airport_code(to_city)
    if not dep_iata or not arr_iata:
        return None, f"Airport IATA code not mapped for {from_city} -> {to_city}"

    query_params = {
        "engine": "google_flights",
        "departure_id": dep_iata,
        "arrival_id": arr_iata,
        "outbound_date": departure_date_str,
        "currency": "INR",
        "hl": "en",
        "gl": "in",
        "adults": int(travellers),
        "travel_class": CABIN_TO_SERPAPI.get(cabin_class, "1"),
        "type": "1" if trip_type == "Round-trip" and return_date_str else "2",
        "api_key": clean_serp_key
    }
    if query_params["type"] == "1":
        query_params["return_date"] = return_date_str

    try:
        response = requests.get("https://serpapi.com/search.json", params=query_params, timeout=20)
        payload = response.json()
    except Exception as network_error:
        return None, f"SerpApi network error: {str(network_error)[:100]}"

    if "error" in payload:
        return None, f"SerpApi error: {payload['error']}"

    raw_itineraries = (payload.get("best_flights") or []) + (payload.get("other_flights") or [])
    if not raw_itineraries:
        return None, "No live Google Flights itineraries returned for this date"

    parsed_rows = []
    for itinerary in raw_itineraries[:10]:
        total_price = safe_float(itinerary.get("price"), 0)
        if total_price <= 0:
            continue

        flight_legs = itinerary.get("flights") or []
        if not flight_legs:
            continue

        first_leg = flight_legs[0]
        airline_name = first_leg.get("airline", "Airline")
        flight_number = first_leg.get("flight_number", "N/A")
        departure_time = first_leg.get("departure_airport", {}).get("time", "Scheduled")
        if " " in str(departure_time):
            departure_time = str(departure_time).split(" ")[-1]

        stop_count = max(0, len(flight_legs) - 1)
        stops_label = "Non-Stop" if stop_count == 0 else f"{stop_count} Stop"

        total_minutes = safe_int(itinerary.get("total_duration"), 150)
        duration_label = f"{total_minutes // 60}h {total_minutes % 60}m"

        per_traveller = round(total_price / max(1, int(travellers)), 0)
        is_low_cost = any(
            carrier in airline_name.lower()
            for carrier in ["indigo", "akasa", "spicejet", "express"]
        )
        carrier_type = "Low-Cost" if is_low_cost else "Full-Service"
        on_time_score = 84 if is_low_cost else 82
        comfort_score = 75 if is_low_cost else 86
        stop_adjustment = 6 if stop_count == 0 else -4
        value_score = round(
            min(96.0, max(60.0, (comfort_score * 0.45) + (on_time_score * 0.45) + stop_adjustment)),
            1
        )

        parsed_rows.append({
            "airline": airline_name,
            "flight_number": flight_number,
            "carrier_type": carrier_type,
            "departure_time": departure_time,
            "stops": stops_label,
            "duration": duration_label,
            "baggage_allowance": (
                "15 kg Check-in + 7 kg Cabin" if cabin_class == "Economy" else "25 kg Check-in + 7 kg Cabin"
            ),
            "per_traveller_fare": per_traveller,
            "total_group_fare": round(total_price, 0),
            "on_time_score": on_time_score,
            "comfort_score": comfort_score,
            "value_for_money_score": value_score,
            "hidden_flaws": build_airline_flaw_note(airline_name, stops_label, cabin_class)
        })

    if not parsed_rows:
        return None, "Could not parse live fares from SerpApi response"

    live_flights_df = (
        pd.DataFrame(parsed_rows)
        .sort_values(by="total_group_fare", ascending=True)
        .reset_index(drop=True)
    )
    return live_flights_df, "Live Google Flights Engine (SerpApi Real-Time INR)"


def fetch_live_flights_with_ai(
    from_city,
    to_city,
    departure_date_str,
    days_until_departure,
    travellers,
    cabin_class,
    trip_type,
    return_date_str,
    api_key
):
    trip_summary = f"One-way on {departure_date_str}"
    if trip_type == "Round-trip" and return_date_str:
        trip_summary = f"Round-trip departing {departure_date_str} and returning {return_date_str}"

    prompt_text = (
        f"Search current Indian domestic flight fares in INR from {from_city} to {to_city} ({trip_summary}, "
        f"{days_until_departure} days ahead, Cabin Class: {cabin_class}). "
        "Provide realistic current market fares in INR per adult across 4 Indian airlines "
        "(IndiGo, Air India, Air India Express, Akasa Air). "
        "Return ONLY valid JSON with a top-level 'flights' list using these exact keys: "
        '{"flights": [{"airline": "IndiGo", "flight_number": "6E-6124", "carrier_type": "Low-Cost", '
        '"departure_time": "07:45 AM", "stops": "Non-Stop", "duration": "2h 40m", '
        '"baggage_allowance": "15 kg Check-in + 7 kg Cabin", "per_traveller_fare": 6899, '
        '"on_time_score": 84, "comfort_score": 76, "value_for_money_score": 85, '
        '"hidden_flaws": "Concise 1-sentence warning about paid seat selection, meal charges, or high date-change fees"}]}'
    )
    parsed_result, source_status = run_gemini_json_query(prompt_text, api_key)
    if isinstance(parsed_result, dict):
        flight_items = parsed_result.get("flights", [])
    elif isinstance(parsed_result, list):
        flight_items = parsed_result
    else:
        return None, source_status

    if not flight_items:
        return None, "AI Returned Empty Flight List"

    parsed_rows = []
    for flight_item in flight_items:
        per_traveller = safe_float(flight_item.get("per_traveller_fare"), 6500)
        if per_traveller <= 0:
            continue
        parsed_rows.append({
            "airline": flight_item.get("airline", "IndiGo"),
            "flight_number": flight_item.get("flight_number", "6E-101"),
            "carrier_type": flight_item.get("carrier_type", "Low-Cost"),
            "departure_time": flight_item.get("departure_time", "09:00 AM"),
            "stops": flight_item.get("stops", "Non-Stop"),
            "duration": flight_item.get("duration", "2h 35m"),
            "baggage_allowance": flight_item.get("baggage_allowance", "15 kg Check-in + 7 kg Cabin"),
            "per_traveller_fare": round(per_traveller, 0),
            "total_group_fare": round(per_traveller * int(travellers), 0),
            "on_time_score": safe_int(flight_item.get("on_time_score"), 80),
            "comfort_score": safe_int(flight_item.get("comfort_score"), 78),
            "value_for_money_score": safe_float(flight_item.get("value_for_money_score"), 82.0),
            "hidden_flaws": flight_item.get(
                "hidden_flaws", "Paid seat selection and standard cancellation fees apply."
            )
        })

    if not parsed_rows:
        return None, "AI Flight Fare Parse Failed"

    live_flights_df = (
        pd.DataFrame(parsed_rows)
        .sort_values(by="total_group_fare", ascending=True)
        .reset_index(drop=True)
    )
    return live_flights_df, source_status


def compare_flight_options(
    flights_df,
    from_city,
    to_city,
    days_until_departure,
    travellers,
    cabin_class,
    departure_date_str="",
    trip_type="One-way",
    return_date_str="",
    use_live_ai=True,
    api_key=None,
    serpapi_key=None
):
    if not str(from_city).strip() or not str(to_city).strip():
        return None
    if str(from_city).strip().lower() == str(to_city).strip().lower():
        return None

    if days_until_departure >= 25:
        fare_column = "fare_30_days_ahead"
        booking_window = "Early Bird (25+ Days Ahead)"
    elif days_until_departure >= 12:
        fare_column = "fare_15_days_ahead"
        booking_window = "Standard Advance (12-24 Days Ahead)"
    elif days_until_departure >= 5:
        fare_column = "fare_7_days_ahead"
        booking_window = "Short Notice (5-11 Days Ahead)"
    else:
        fare_column = "fare_last_minute"
        booking_window = "Last-Minute Surge (Under 5 Days)"

    ai_warning = ""
    if use_live_ai:
        if serpapi_key:
            serp_df, serp_status = fetch_real_flights_serpapi(
                str(from_city).strip(),
                str(to_city).strip(),
                departure_date_str,
                travellers,
                cabin_class,
                trip_type,
                return_date_str,
                serpapi_key
            )
            if serp_df is not None and not serp_df.empty:
                return {
                    "flights_table": serp_df,
                    "booking_window": booking_window,
                    "cheapest_flight": serp_df.iloc[0].to_dict(),
                    "best_value_flight": (
                        serp_df.sort_values(by="value_for_money_score", ascending=False).iloc[0].to_dict()
                    ),
                    "source_status": serp_status,
                    "ai_warning": ""
                }
            ai_warning = serp_status

        ai_df, source_status = fetch_live_flights_with_ai(
            str(from_city).strip(),
            str(to_city).strip(),
            departure_date_str,
            days_until_departure,
            travellers,
            cabin_class,
            trip_type,
            return_date_str,
            api_key
        )
        if ai_df is not None and not ai_df.empty:
            return {
                "flights_table": ai_df,
                "booking_window": booking_window,
                "cheapest_flight": ai_df.iloc[0].to_dict(),
                "best_value_flight": (
                    ai_df.sort_values(by="value_for_money_score", ascending=False).iloc[0].to_dict()
                ),
                "source_status": source_status,
                "ai_warning": ai_warning
            }
        ai_warning = f"{ai_warning} | {source_status}" if ai_warning else source_status

    filtered_flights = flights_df[
        (flights_df["from_city"].str.lower() == str(from_city).strip().lower())
        & (flights_df["to_city"].str.lower() == str(to_city).strip().lower())
        & (flights_df["cabin_class"] == cabin_class)
    ].copy()

    if filtered_flights.empty:
        return {"error": ai_warning or "No flights found for this route and cabin class."}

    round_trip_multiplier = 1.92 if trip_type == "Round-trip" else 1.0
    filtered_flights["per_traveller_fare"] = (filtered_flights[fare_column] * round_trip_multiplier).round(0)
    filtered_flights["total_group_fare"] = (
        filtered_flights["per_traveller_fare"] * int(travellers)
    ).round(0)
    filtered_flights = filtered_flights.sort_values(by="total_group_fare", ascending=True).reset_index(drop=True)

    return {
        "flights_table": filtered_flights,
        "booking_window": booking_window,
        "cheapest_flight": filtered_flights.iloc[0].to_dict(),
        "best_value_flight": (
            filtered_flights.sort_values(by="value_for_money_score", ascending=False).iloc[0].to_dict()
        ),
        "source_status": "Catalog Advance-Pricing Model",
        "ai_warning": ai_warning
    }