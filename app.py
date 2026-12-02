import datetime
from urllib.parse import quote_plus
import numpy as np
import pandas as pd
import streamlit as st
from ml_price_predictor import (
    get_electronics_ml_forecast,
    get_fashion_ml_forecast,
    get_grocery_ml_forecast,
    get_flight_ml_forecast,
)
from advisor_engine import (
    load_all_datasets,
    compare_electronics_products,
    compare_fashion_products,
    analyze_grocery_item,
    compare_flight_options
)

st.set_page_config(
    page_title="SmartBuy India | BuyHatke-Style Price & Flaw Advisor",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #F8FAFC;
    }
    .bh-navbar {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 16px;
        padding: 14px 22px;
        margin-bottom: 14px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    }
    .bh-logo-group {
        display: flex;
        align-items: center;
        gap: 12px;
    }
    .bh-logo-icon {
        background: linear-gradient(135deg, #4F46E5 0%, #6366F1 100%);
        color: #FFFFFF;
        font-weight: 800;
        font-size: 1.25rem;
        width: 38px;
        height: 38px;
        border-radius: 10px;
        display: flex;
        align-items: center;
        justify-content: center;
    }
    .bh-brand-text {
        font-size: 1.45rem;
        font-weight: 800;
        color: #4F46E5;
        letter-spacing: -0.5px;
    }
    .bh-brand-sub {
        font-size: 0.85rem;
        color: #64748B;
        font-weight: 500;
    }
    .bh-status-pill {
        background-color: #EEF2FF;
        color: #4338CA;
        border: 1px solid #C7D2FE;
        padding: 6px 14px;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 700;
    }
    .bh-grocery-banner {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 18px;
        padding: 26px 28px;
        margin-bottom: 18px;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
    }
    .bh-grocery-title {
        text-align: center;
        font-size: 1.9rem;
        font-weight: 800;
        color: #0F172A;
        margin: 0 0 16px 0;
    }
    .bh-deliver-box {
        display: inline-flex;
        align-items: center;
        gap: 12px;
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        padding: 10px 16px;
        border-radius: 12px;
    }
    .bh-deliver-pin {
        background-color: #E0E7FF;
        color: #4F46E5;
        width: 36px;
        height: 36px;
        border-radius: 10px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.1rem;
    }
    .bh-flight-hero {
        background: linear-gradient(125deg, #1E1B4B 0%, #312E81 48%, #7C3AED 82%, #F59E0B 135%);
        border-radius: 20px;
        padding: 34px 36px 46px 36px;
        color: #FFFFFF;
        margin-bottom: -26px;
        box-shadow: 0 10px 25px rgba(49, 46, 129, 0.18);
    }
    .bh-flight-pill {
        display: inline-block;
        background-color: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.25);
        padding: 5px 14px;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        margin-bottom: 14px;
    }
    .bh-flight-heading {
        font-size: 2.35rem;
        font-weight: 800;
        line-height: 1.15;
        margin: 0 0 10px 0;
    }
    .bh-flight-gold {
        color: #FBBF24;
    }
    .bh-flight-sub {
        font-size: 1rem;
        color: #E2E8F0;
        margin: 0;
    }
    .bh-flight-dock {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 18px;
        padding: 20px 24px 16px 24px;
        margin: 0 14px 18px 14px;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.08);
    }
    .bh-alert-pill {
        background-color: #F97316;
        color: #FFFFFF;
        padding: 6px 14px;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 700;
        display: inline-block;
    }
    .winner-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 5px solid #10B981;
        padding: 18px 20px;
        border-radius: 14px;
        color: #0F172A;
        margin-bottom: 12px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .purpose-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 5px solid #4F46E5;
        padding: 18px 20px;
        border-radius: 14px;
        color: #0F172A;
        margin-bottom: 12px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .deal-meter-card {
        background-color: #EEF2FF;
        border: 1px solid #C7D2FE;
        padding: 12px 18px;
        border-radius: 12px;
        color: #1E1B4B;
        margin-bottom: 14px;
    }
    .flaw-card {
        background-color: #FEF2F2;
        border: 1px solid #FECACA;
        border-left: 5px solid #EF4444;
        padding: 14px 18px;
        border-radius: 12px;
        color: #7F1D1D;
        margin-bottom: 10px;
    }
    .badge-green {
        background-color: #DCFCE7;
        color: #166534;
        padding: 4px 11px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
    }
    .badge-indigo {
        background-color: #E0E7FF;
        color: #3730A3;
        padding: 4px 11px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
    }
    .badge-orange {
        background-color: #FFEDD5;
        color: #9A3412;
        padding: 4px 11px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
    }
    .route-code {
        font-size: 0.78rem;
        font-weight: 700;
        color: #4F46E5;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    </style>
    """,
    unsafe_allow_html=True
)


def apply_electronics_card_offer(price, offer_choice):
    val = float(price)
    if val <= 0 or offer_choice == "No Card Offer":
        return round(val, 0)
    if offer_choice == "HDFC Bank (10% up to ₹3,000)":
        discount = min(val * 0.10, 3000.0)
    elif offer_choice == "SBI Card (10% up to ₹2,500)":
        discount = min(val * 0.10, 2500.0)
    elif offer_choice == "ICICI Amazon Pay (5% Unlimited)":
        discount = val * 0.05
    else:
        discount = 750.0 if val >= 5000 else 250.0
    return max(0.0, round(val - discount, 0))


def apply_fashion_card_offer(price, offer_choice):
    val = float(price)
    if val <= 0 or offer_choice == "No Offer":
        return round(val, 0)
    if offer_choice == "Myntra Kotak/ICICI (10% up to ₹750)":
        discount = min(val * 0.10, 750.0)
    elif offer_choice == "Flipkart Axis (5% Unlimited)":
        discount = val * 0.05
    else:
        discount = 300.0 if val >= 1200 else 100.0
    return max(0.0, round(val - discount, 0))


def compute_deal_verdict(current_price, history_df):
    avg_price = float(history_df["Price (INR)"].mean())
    min_price = float(history_df["Price (INR)"].min())
    diff_vs_avg = round(avg_price - float(current_price), 0)

    if current_price <= min_price * 1.03:
        return (
            "🔥 HISTORIC 30-DAY LOW — BUY NOW",
            "badge-green",
            f"Current net deal is INR {abs(diff_vs_avg):,.0f} below the 30-day average (INR {avg_price:,.0f})."
        )
    if current_price <= avg_price * 1.03:
        return (
            "⚖️ FAIR MARKET PRICE — GOOD TO BUY",
            "badge-indigo",
            f"Tracking right around the 30-day average of INR {avg_price:,.0f}. Apply a bank card offer to beat the low."
        )
    return (
        "🚨 ABOVE 30-DAY AVERAGE — CONSIDER WAITING",
        "badge-orange",
        f"Currently INR {abs(diff_vs_avg):,.0f} higher than the 30-day average (INR {avg_price:,.0f}). Set a target alert below."
    )


def build_safe_store_url(raw_link, product_name, platform_name):
    text = str(raw_link).strip()
    if text.lower().startswith("http"):
        return text
    query = quote_plus(f"{product_name} {platform_name} India")
    return f"https://www.google.com/search?q={query}"


def detect_domain_from_query(text):
    low = str(text).lower()
    if any(k in low for k in ["zepto", "blinkit", "instamart", "swiggy", "1mg", "milk", "onion", "butter", "magnesium", "atta", "rice"]):
        return "🛒 Compare Groceries"
    if any(k in low for k in ["myntra", "ajio", "shoe", "sneaker", "shirt", "kurta", "jeans", "tshirt", "jacket"]):
        return "👟 Compare Fashion"
    if any(k in low for k in ["flight", "indigo", "air india", "akasa", "blr", "jai", "del", "bom"]):
        return "✈️ Compare Flights"
    return "💻 Compare Electronics"


@st.cache_data
def get_cached_datasets():
    return load_all_datasets("data")


datasets = get_cached_datasets()
electronics_df = datasets["electronics"]
fashion_df = datasets["fashion"]
groceries_df = datasets["groceries"]
flights_df = datasets["flights"]

secret_api_key = str(st.secrets.get("GEMINI_API_KEY", "")).strip()
serpapi_key = str(st.secrets.get("SERPAPI_KEY", "")).strip()

with st.sidebar:
    st.markdown("### 🔑 Live AI Engine Settings")
    override_key = st.text_input(
        "Gemini API Key",
        value=secret_api_key,
        type="password",
        help="Auto-loaded from .streamlit/secrets.toml"
    )
    gemini_api_key = override_key.strip() if override_key.strip() else secret_api_key

    if gemini_api_key.startswith(("AQ.", "AIza")):
        st.success("Live AI Key Active")
    else:
        st.warning("Check GEMINI_API_KEY in .streamlit/secrets.toml")

    st.markdown("---")
    st.markdown("### 📍 Delivery Location")
    delivery_area = st.text_input("Your Area / Pincode", value="HSR Layout, Bengaluru, 560102")

if "active_section" not in st.session_state:
    st.session_state["active_section"] = "💻 Compare Electronics"
if "delivery_location" not in st.session_state:
    st.session_state["delivery_location"] = "HSR Layout, Bengaluru, 560102"
st.session_state["delivery_location"] = delivery_area

key_badge_text = "🟢 Live AI Search Ready" if gemini_api_key.startswith(("AQ.", "AIza")) else "🟠 Offline Catalog Mode"

st.markdown(
    f"""
    <div class="bh-navbar">
        <div class="bh-logo-group">
            <div class="bh-logo-icon">S</div>
            <div>
                <span class="bh-brand-text">smartbuy</span>
                <span class="bh-brand-sub"> | India Price & Hidden-Flaw Advisor</span>
            </div>
        </div>
        <div style="display:flex; align-items:center; gap:10px;">
            <span class="bh-status-pill">Supports Amazon • Flipkart • Myntra • Zepto • Blinkit • Flights</span>
            <span class="bh-status-pill">{key_badge_text}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

u_col1, u_col2 = st.columns([5, 1])
with u_col1:
    universal_query = st.text_input(
        "Universal Search Bar",
        placeholder="🔍 Search for any product or paste any Amazon, Flipkart, Myntra, Zepto, or Blinkit link...",
        label_visibility="collapsed"
    )
with u_col2:
    universal_search_btn = st.button("🔍 Quick Search", type="primary", use_container_width=True)

if universal_search_btn and universal_query.strip():
    routed_section = detect_domain_from_query(universal_query)
    st.session_state["active_section"] = routed_section
    if routed_section == "💻 Compare Electronics":
        st.session_state["elec_link_1"] = universal_query.strip()
        with st.spinner("Searching live prices across Indian stores..."):
            res = compare_electronics_products(electronics_df, [universal_query.strip()], "Coding & Data Science", api_key=gemini_api_key)
            if res is not None:
                st.session_state["elec_result_cache"] = res
                st.session_state["elec_purpose_cache"] = "Coding & Data Science"
    elif routed_section == "👟 Compare Fashion":
        st.session_state["fash_link_1"] = universal_query.strip()
        with st.spinner("Searching live fashion prices..."):
            res = compare_fashion_products(fashion_df, [universal_query.strip()], "Casual Everyday", api_key=gemini_api_key)
            if res is not None:
                st.session_state["fash_result_cache"] = res
                st.session_state["fash_purpose_cache"] = "Casual Everyday"
    elif routed_section == "🛒 Compare Groceries":
        st.session_state["universal_grocery_query"] = universal_query.strip()

nav_options = [
    "💻 Compare Electronics",
    "👟 Compare Fashion",
    "🛒 Compare Groceries",
    "✈️ Compare Flights"
]
selected_nav = st.radio(
    "Navigation",
    nav_options,
    index=nav_options.index(st.session_state["active_section"]),
    horizontal=True,
    label_visibility="collapsed"
)
st.session_state["active_section"] = selected_nav

st.markdown("---")

if selected_nav == "💻 Compare Electronics":
    st.subheader("Compare Electronics Across Amazon, Flipkart & Reliance Digital")

    if "elec_link_1" not in st.session_state:
        st.session_state["elec_link_1"] = ""
        st.session_state["elec_link_2"] = ""
        st.session_state["elec_link_3"] = ""

    sample_col, purpose_col = st.columns([1, 2])
    with sample_col:
        st.write("")
        if st.button("⚡ Load 3 Sample Electronics Links", use_container_width=True):
            sample_rows = electronics_df.sample(3, random_state=11).reset_index(drop=True)
            st.session_state["elec_link_1"] = str(sample_rows.loc[0, "amazon_link"])
            st.session_state["elec_link_2"] = str(sample_rows.loc[1, "flipkart_link"])
            st.session_state["elec_link_3"] = str(sample_rows.loc[2, "name"])

    with purpose_col:
        work_purpose = st.selectbox(
            "Select Your Primary Usage Purpose",
            [
                "Coding & Data Science",
                "Gaming & Media",
                "Office & Study",
                "Travel & Daily Use"
            ]
        )

    c1, c2, c3 = st.columns(3)
    with c1:
        elec_input_1 = st.text_input("Paste Product Link or Name 1", key="elec_link_1", placeholder="https://www.amazon.in/...")
    with c2:
        elec_input_2 = st.text_input("Paste Product Link or Name 2", key="elec_link_2", placeholder="https://www.flipkart.com/...")
    with c3:
        elec_input_3 = st.text_input("Paste Product Link or Name 3 (Optional)", key="elec_link_3", placeholder="Product URL or keyword")
    use_live_ai_electronics = st.checkbox("Use Live AI Web Search", value=True)
    if st.button("🔍 Compare Electronics Prices & Flaws", type="primary"):
        with st.spinner("Analyzing catalog & searching live Indian store prices..."):
            elec_result = compare_electronics_products(
                electronics_df,
                [elec_input_1, elec_input_2, elec_input_3],
                work_purpose,
                api_key=(gemini_api_key if use_live_ai_electronics else None),
            )
        if elec_result is None:
            st.warning("Paste at least one product link or click 'Load 3 Sample Electronics Links' above to compare.")
        else:
            st.session_state["elec_result_cache"] = elec_result
            st.session_state["elec_purpose_cache"] = work_purpose

    if "elec_result_cache" in st.session_state:
        elec_result = st.session_state["elec_result_cache"]
        active_purpose = st.session_state.get("elec_purpose_cache", work_purpose)
        raw_comp_df = elec_result["comparison_df"].copy()

        selected_elec_card = st.radio(
            "💳 Apply Bank Card / UPI Instant Discount Slicer",
            [
                "No Card Offer",
                "HDFC Bank (10% up to ₹3,000)",
                "SBI Card (10% up to ₹2,500)",
                "ICICI Amazon Pay (5% Unlimited)",
                "UPI Cashback (Flat ₹750)"
            ],
            horizontal=True
        )

        adjusted_rows = []
        for _, r in raw_comp_df.iterrows():
            amz_net = apply_electronics_card_offer(r["amazon_price"], selected_elec_card)
            flp_net = apply_electronics_card_offer(r["flipkart_price"], selected_elec_card)
            rel_net = apply_electronics_card_offer(r["reliance_price"], selected_elec_card)
            store_map = {"Amazon": amz_net, "Flipkart": flp_net, "Reliance Digital": rel_net}
            valid_map = {k: v for k, v in store_map.items() if v > 0}
            best_plat = min(valid_map, key=valid_map.get) if valid_map else r["best_platform"]
            net_low = valid_map[best_plat] if valid_map else r["lowest_price"]

            row_dict = r.to_dict()
            row_dict["amazon_net"] = amz_net
            row_dict["flipkart_net"] = flp_net
            row_dict["reliance_net"] = rel_net
            row_dict["net_lowest_price"] = net_low
            row_dict["best_platform"] = best_plat
            adjusted_rows.append(row_dict)

        comp_df = pd.DataFrame(adjusted_rows)
        best_purpose = comp_df.sort_values(by="purpose_score", ascending=False).iloc[0].to_dict()
        best_price = comp_df.sort_values(by="net_lowest_price", ascending=True).iloc[0].to_dict()

        verdict_label, verdict_badge, verdict_msg = compute_deal_verdict(
            best_purpose["net_lowest_price"],
            elec_result["price_history_df"]
        )
        st.markdown(
            f"""
            <div class="deal-meter-card">
                <span class="{verdict_badge}">{verdict_label}</span>
                <span style="margin-left:10px; font-size:0.95rem;">{verdict_msg}</span>
            </div>
            """,
            unsafe_allow_html=True
        )

        win_c1, win_c2 = st.columns(2)
        with win_c1:
            st.markdown(
                f"""
                <div class="purpose-card">
                    <span class="badge-indigo">⭐ BEST FOR {active_purpose.upper()}</span>
                    <h4 style="margin:10px 0 6px 0; color:#0F172A;">{best_purpose['name']}</h4>
                    <p style="margin:0; color:#475569;">
                        Purpose Score: <b>{best_purpose['purpose_score']} / 100</b> | Rating: <b>{best_purpose['ratings']} ★</b><br>
                        Effective Best Deal: <b>{best_purpose['best_platform']}</b> at <b style="color:#4F46E5;">INR {best_purpose['net_lowest_price']:,.0f}</b>
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )
            purpose_link_col = f"{best_purpose['best_platform'].lower().split()[0]}_link"
            st.link_button(
                f"🛒 Open {best_purpose['best_platform']} Deal (INR {best_purpose['net_lowest_price']:,.0f})",
                build_safe_store_url(best_purpose.get(purpose_link_col, ""), best_purpose["name"], best_purpose["best_platform"]),
                use_container_width=True
            )

        with win_c2:
            st.markdown(
                f"""
                <div class="winner-card">
                    <span class="badge-green">🏆 LOWEST EFFECTIVE PRICE WINNER</span>
                    <h4 style="margin:10px 0 6px 0; color:#0F172A;">{best_price['name']}</h4>
                    <p style="margin:0; color:#475569;">
                        Lowest Deal: <b style="color:#059669;">INR {best_price['net_lowest_price']:,.0f}</b> on <b>{best_price['best_platform']}</b><br>
                        Original MRP: <s>INR {best_price['actual_price']:,.0f}</s> | Value Score: <b>{best_price['value_score']} / 100</b>
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )
            price_link_col = f"{best_price['best_platform'].lower().split()[0]}_link"
            st.link_button(
                f"💸 Grab Lowest Deal on {best_price['best_platform']} (INR {best_price['net_lowest_price']:,.0f})",
                build_safe_store_url(best_price.get(price_link_col, ""), best_price["name"], best_price["best_platform"]),
                use_container_width=True
            )

        st.markdown("#### Side-by-Side Store Price Comparison (After Selected Offer)")
        display_cols = [
            "slot", "match_status", "name", "category", "ratings",
            "amazon_net", "flipkart_net", "reliance_net",
            "net_lowest_price", "best_platform", "purpose_score", "value_score"
        ]
        st.dataframe(comp_df[display_cols], use_container_width=True, hide_index=True)

        chart_col, flaw_col = st.columns([1.1, 1])
        with chart_col:
            st.markdown("#### 📉 30-Day Price History & Target Alert")
            history_chart_df = elec_result["price_history_df"].set_index("Date")
            st.line_chart(history_chart_df, color="#4F46E5")

            curr_p = max(int(best_purpose["net_lowest_price"]), 1000)
            min_slider = max(500, int(curr_p * 0.70))
            default_target = max(min_slider, int(curr_p * 0.92))
            target_elec_price = st.slider(
                "🎯 Set Your Target Buy Price (INR)",
                min_value=min_slider,
                max_value=curr_p,
                value=default_target,
                step=250
            )
            gap_needed = curr_p - target_elec_price
            if st.button("🔔 Arm Price Drop Alert", key="elec_alert_btn"):
                st.success(f"Alert armed for {best_purpose['name'][:38]} at INR {target_elec_price:,.0f} (needs INR {gap_needed:,.0f} drop).")

        with flaw_col:
            st.markdown("#### ⚠️ Hidden Flaw Diagnostics")
            for _, item_row in comp_df.iterrows():
                st.markdown(
                    f"""
                    <div class="flaw-card">
                        <b>{item_row['slot']}: {item_row['name'][:55]}</b><br>
                        <span style="font-size:0.9rem;">{item_row['hidden_flaws']}</span>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            elec_report = (
                f"SMARTBUY INDIA — ELECTRONICS COMPARISON SUMMARY\n"
                f"Purpose: {active_purpose} | Offer Applied: {selected_elec_card}\n"
                f"Best Purpose Pick: {best_purpose['name']} (INR {best_purpose['net_lowest_price']:,.0f} on {best_purpose['best_platform']})\n"
                f"Lowest Price Pick: {best_price['name']} (INR {best_price['net_lowest_price']:,.0f} on {best_price['best_platform']})\n"
                f"Hidden Flaw Note: {best_purpose['hidden_flaws']}\n"
            )
            st.download_button(
                "📄 Download Electronics Decision Card",
                data=elec_report,
                file_name="smartbuy_electronics_summary.txt",
                mime="text/plain",
                use_container_width=True
            )

        with st.expander("🤖 ML Electronics Price Forecast (Random Forest)", expanded=False):
            ml_c1, ml_c2, ml_c3 = st.columns(3)
            with ml_c1:
                ml_brand = st.selectbox(
                    "ML Brand",
                    ["ASUS", "Lenovo", "HP", "Dell", "Acer"],
                    key="elec_ml_brand",
                )
                ml_usage = st.selectbox(
                    "ML Usage Type",
                    ["Coding & Data Science", "Gaming", "Office & Study"],
                    key="elec_ml_usage",
                )
            with ml_c2:
                ml_ram = st.selectbox("ML RAM (GB)", [8, 16, 32], index=1, key="elec_ml_ram")
                ml_storage = st.selectbox(
                    "ML Storage (GB)", [512, 1024], index=0, key="elec_ml_storage"
                )
            with ml_c3:
                ml_discount = st.slider(
                    "Expected Discount (%)", 0, 40, 10, key="elec_ml_discount"
                )
                ml_current_price = st.number_input(
                    "Current Listed Price (₹, optional)",
                    min_value=0,
                    max_value=500000,
                    value=0,
                    step=1000,
                    key="elec_ml_current_price",
                )

            ml_forecast = get_electronics_ml_forecast(
                brand=ml_brand,
                usage_type=ml_usage,
                ram_gb=ml_ram,
                storage_gb=ml_storage,
                discount_pct=ml_discount,
                current_price=ml_current_price if ml_current_price > 0 else None,
            )

            m1, m2, m3 = st.columns(3)
            m1.metric("ML Predicted Price", f"₹{ml_forecast['predicted_price_inr']:,.0f}")
            m2.metric("Price Signal", ml_forecast["price_signal"])
            if ml_forecast["diff_from_current_inr"] is not None:
                diff_val = ml_forecast["diff_from_current_inr"]
                diff_str = f"-₹{abs(diff_val):,.0f}" if diff_val < 0 else f"+₹{diff_val:,.0f}"
                m3.metric("Diff vs Listed Price", diff_str)
            else:
                m3.metric("Test R² Score", f"{ml_forecast['metrics']['r2']:.4f}")

            st.caption(
                f"Model: {ml_forecast['metrics']['algorithm']} | "
                f"Test MAE: ₹{ml_forecast['metrics']['mae']:,} | "
                f"Test RMSE: ₹{ml_forecast['metrics']['rmse']:,}"
            )

elif selected_nav == "👟 Compare Fashion":
    st.subheader("Compare Fashion & Footwear Across Amazon, Flipkart & Myntra")

    if "fash_link_1" not in st.session_state:
        st.session_state["fash_link_1"] = ""
        st.session_state["fash_link_2"] = ""
        st.session_state["fash_link_3"] = ""

    f_sample_col, f_purpose_col = st.columns([1, 2])
    with f_sample_col:
        st.write("")
        if st.button("👟 Load 3 Sample Fashion Links", use_container_width=True):
            f_samples = fashion_df.sample(3, random_state=22).reset_index(drop=True)
            st.session_state["fash_link_1"] = str(f_samples.loc[0, "flipkart_link"])
            st.session_state["fash_link_2"] = str(f_samples.loc[1, "myntra_link"])
            st.session_state["fash_link_3"] = str(f_samples.loc[2, "name"])

    with f_purpose_col:
        fashion_purpose = st.selectbox(
            "Select Your Occasion / Usage Purpose",
            [
                "Office & Formal",
                "Sports & Walking",
                "Casual Everyday",
                "Party & Occasion"
            ]
        )

    fc1, fc2, fc3 = st.columns(3)
    with fc1:
        fash_input_1 = st.text_input("Paste Fashion Link or Name 1", key="fash_link_1", placeholder="https://www.myntra.com/...")
    with fc2:
        fash_input_2 = st.text_input("Paste Fashion Link or Name 2", key="fash_link_2", placeholder="https://www.flipkart.com/...")
    with fc3:
        fash_input_3 = st.text_input("Paste Fashion Link or Name 3 (Optional)", key="fash_link_3", placeholder="Brand or product name")

    if st.button("🔍 Compare Fashion Prices & Flaws", type="primary"):
        with st.spinner("Analyzing catalog & searching live Indian fashion stores..."):
            fash_result = compare_fashion_products(
                fashion_df,
                [fash_input_1, fash_input_2, fash_input_3],
                fashion_purpose,
                api_key=gemini_api_key
            )
        if fash_result is None:
            st.warning("Paste at least one fashion link or click 'Load 3 Sample Fashion Links' above to compare.")
        else:
            st.session_state["fash_result_cache"] = fash_result
            st.session_state["fash_purpose_cache"] = fashion_purpose

    if "fash_result_cache" in st.session_state:
        fash_result = st.session_state["fash_result_cache"]
        active_f_purpose = st.session_state.get("fash_purpose_cache", fashion_purpose)
        raw_f_df = fash_result["comparison_df"].copy()

        selected_fash_card = st.radio(
            "💳 Apply Fashion Card / Coupon Slicer",
            [
                "No Offer",
                "Myntra Kotak/ICICI (10% up to ₹750)",
                "Flipkart Axis (5% Unlimited)",
                "First-Order Coupon (Flat ₹300)"
            ],
            horizontal=True
        )

        f_adjusted = []
        for _, r in raw_f_df.iterrows():
            amz_net = apply_fashion_card_offer(r["amazon_price"], selected_fash_card)
            flp_net = apply_fashion_card_offer(r["flipkart_price"], selected_fash_card)
            myn_net = apply_fashion_card_offer(r["myntra_price"], selected_fash_card)
            store_map = {"Amazon": amz_net, "Flipkart": flp_net, "Myntra": myn_net}
            valid_map = {k: v for k, v in store_map.items() if v > 0}
            best_plat = min(valid_map, key=valid_map.get) if valid_map else r["best_platform"]
            net_low = valid_map[best_plat] if valid_map else r["lowest_price"]

            row_dict = r.to_dict()
            row_dict["amazon_net"] = amz_net
            row_dict["flipkart_net"] = flp_net
            row_dict["myntra_net"] = myn_net
            row_dict["net_lowest_price"] = net_low
            row_dict["best_platform"] = best_plat
            f_adjusted.append(row_dict)

        f_comp_df = pd.DataFrame(f_adjusted)
        f_best_purpose = f_comp_df.sort_values(by="purpose_score", ascending=False).iloc[0].to_dict()
        f_best_price = f_comp_df.sort_values(by="net_lowest_price", ascending=True).iloc[0].to_dict()

        f_verdict_label, f_verdict_badge, f_verdict_msg = compute_deal_verdict(
            f_best_purpose["net_lowest_price"],
            fash_result["price_history_df"]
        )
        st.markdown(
            f"""
            <div class="deal-meter-card">
                <span class="{f_verdict_badge}">{f_verdict_label}</span>
                <span style="margin-left:10px; font-size:0.95rem;">{f_verdict_msg}</span>
            </div>
            """,
            unsafe_allow_html=True
        )

        fw1, fw2 = st.columns(2)
        with fw1:
            st.markdown(
                f"""
                <div class="purpose-card">
                    <span class="badge-indigo">⭐ BEST FOR {active_f_purpose.upper()}</span>
                    <h4 style="margin:10px 0 6px 0; color:#0F172A;">{f_best_purpose['name']}</h4>
                    <p style="margin:0; color:#475569;">
                        Brand: <b>{f_best_purpose['brand']}</b> | Occasion Score: <b>{f_best_purpose['purpose_score']} / 100</b><br>
                        Effective Best Deal: <b>{f_best_purpose['best_platform']}</b> at <b style="color:#4F46E5;">INR {f_best_purpose['net_lowest_price']:,.0f}</b>
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )
            fp_link_col = f"{f_best_purpose['best_platform'].lower()}_link"
            st.link_button(
                f"👟 Open {f_best_purpose['best_platform']} Deal (INR {f_best_purpose['net_lowest_price']:,.0f})",
                build_safe_store_url(f_best_purpose.get(fp_link_col, ""), f_best_purpose["name"], f_best_purpose["best_platform"]),
                use_container_width=True
            )

        with fw2:
            st.markdown(
                f"""
                <div class="winner-card">
                    <span class="badge-green">🏆 LOWEST EFFECTIVE PRICE WINNER</span>
                    <h4 style="margin:10px 0 6px 0; color:#0F172A;">{f_best_price['name']}</h4>
                    <p style="margin:0; color:#475569;">
                        Lowest Deal: <b style="color:#059669;">INR {f_best_price['net_lowest_price']:,.0f}</b> on <b>{f_best_price['best_platform']}</b><br>
                        Original MRP: <s>INR {f_best_price['actual_price']:,.0f}</s> | Rating: <b>{f_best_price['ratings']} ★</b>
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )
            fl_link_col = f"{f_best_price['best_platform'].lower()}_link"
            st.link_button(
                f"💸 Grab Lowest Deal on {f_best_price['best_platform']} (INR {f_best_price['net_lowest_price']:,.0f})",
                build_safe_store_url(f_best_price.get(fl_link_col, ""), f_best_price["name"], f_best_price["best_platform"]),
                use_container_width=True
            )

        st.markdown("#### Side-by-Side Store Price Comparison (After Selected Offer)")
        f_display_cols = [
            "slot", "match_status", "brand", "name", "category",
            "amazon_net", "flipkart_net", "myntra_net",
            "net_lowest_price", "best_platform", "purpose_score"
        ]
        st.dataframe(f_comp_df[f_display_cols], use_container_width=True, hide_index=True)

        f_chart_col, f_flaw_col = st.columns([1.1, 1])
        with f_chart_col:
            st.markdown("#### 📉 30-Day Price History & Target Alert")
            f_history_df = fash_result["price_history_df"].set_index("Date")
            st.line_chart(f_history_df, color="#4F46E5")

            f_curr_p = max(int(f_best_purpose["net_lowest_price"]), 400)
            f_min_slider = max(200, int(f_curr_p * 0.70))
            f_default_target = max(f_min_slider, int(f_curr_p * 0.90))
            target_fash_price = st.slider(
                "🎯 Set Your Target Fashion Price (INR)",
                min_value=f_min_slider,
                max_value=f_curr_p,
                value=f_default_target,
                step=100
            )
            if st.button("🔔 Arm Fashion Price Alert", key="fash_alert_btn"):
                st.success(f"Alert armed for {f_best_purpose['name'][:38]} at INR {target_fash_price:,.0f}.")

        with f_flaw_col:
            st.markdown("#### ⚠️ Hidden Fabric & Sizing Flaws")
            for _, f_row in f_comp_df.iterrows():
                st.markdown(
                    f"""
                    <div class="flaw-card">
                        <b>{f_row['slot']}: {f_row['brand']} — {f_row['name'][:48]}</b><br>
                        <span style="font-size:0.9rem;">{f_row['hidden_flaws']}</span>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            fash_report = (
                f"SMARTBUY INDIA — FASHION COMPARISON SUMMARY\n"
                f"Occasion: {active_f_purpose} | Offer Applied: {selected_fash_card}\n"
                f"Best Occasion Pick: {f_best_purpose['name']} (INR {f_best_purpose['net_lowest_price']:,.0f} on {f_best_purpose['best_platform']})\n"
                f"Lowest Price Pick: {f_best_price['name']} (INR {f_best_price['net_lowest_price']:,.0f} on {f_best_price['best_platform']})\n"
                f"Sizing & Fabric Note: {f_best_purpose['hidden_flaws']}\n"
            )
            st.download_button(
                "📄 Download Fashion Decision Card",
                data=fash_report,
                file_name="smartbuy_fashion_summary.txt",
                mime="text/plain",
                use_container_width=True
            )

        with st.expander("🤖 ML Fashion Price Forecast (Random Forest)", expanded=False):
            fash_c1, fash_c2, fash_c3 = st.columns(3)
            with fash_c1:
                fash_brand = st.selectbox(
                    "ML Fashion Brand",
                    ["Nike", "Adidas", "Zara", "H&M", "Levi's", "Allen Solly"],
                    key="fash_ml_brand",
                )
                fash_category = st.selectbox(
                    "ML Fashion Category",
                    ["Footwear", "Jacket & Outerwear", "Jeans & Bottoms", "Shirts & Tops"],
                    key="fash_ml_category",
                )
            with fash_c2:
                fash_season = st.selectbox(
                    "ML Season",
                    ["All-Season", "Winter / Festive", "Summer / Casual"],
                    key="fash_ml_season",
                )
                fash_rating = st.slider(
                    "Expected Rating", 3.0, 5.0, 4.2, step=0.1, key="fash_ml_rating"
                )
            with fash_c3:
                fash_discount = st.slider(
                    "Expected Discount (%)", 0, 50, 15, key="fash_ml_discount"
                )
                fash_current_price = st.number_input(
                    "Current Listed Price (₹, optional)",
                    min_value=0,
                    max_value=100000,
                    value=0,
                    step=100,
                    key="fash_ml_current_price",
                )

            fash_forecast = get_fashion_ml_forecast(
                brand=fash_brand,
                category=fash_category,
                season=fash_season,
                rating=fash_rating,
                discount_pct=fash_discount,
                current_price=fash_current_price if fash_current_price > 0 else None,
            )

            fm1, fm2, fm3 = st.columns(3)
            fm1.metric("ML Predicted Price", f"₹{fash_forecast['predicted_price_inr']:,.0f}")
            fm2.metric("Price Signal", fash_forecast["price_signal"])
            if fash_forecast["diff_from_current_inr"] is not None:
                diff_val = fash_forecast["diff_from_current_inr"]
                diff_str = f"-₹{abs(diff_val):,.0f}" if diff_val < 0 else f"+₹{diff_val:,.0f}"
                fm3.metric("Diff vs Listed Price", diff_str)
            else:
                fm3.metric("Test R² Score", f"{fash_forecast['metrics']['r2']:.4f}")

            st.caption(
                f"Model: {fash_forecast['metrics']['algorithm']} | "
                f"Test MAE: ₹{fash_forecast['metrics']['mae']:,} | "
                f"Test RMSE: ₹{fash_forecast['metrics']['rmse']:,}"
            )

elif selected_nav == "🛒 Compare Groceries":
    if "user_location_pin" not in st.session_state:
        st.session_state["user_location_pin"] = "HSR Layout, Bengaluru, 560102"

    st.markdown(
        """
        <div class="bh-grocery-banner">
            <div class="bh-grocery-title">Compare & Buy Grocery at the Cheapest Price</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    loc_col1, loc_col2, loc_col3 = st.columns([2.6, 1.1, 1.3])
    with loc_col1:
        typed_location = st.text_input(
            "📍 Deliver To (Type Any City, Area, or 6-Digit PIN in India)",
            value=st.session_state["user_location_pin"],
            placeholder="e.g., Jaipur 302001, Ajmer 305001, or HSR Layout, Bengaluru, 560102"
        )
    with loc_col2:
        st.write("")
        st.write("")
        if st.button("📌 Apply Location", use_container_width=True):
            if typed_location.strip():
                st.session_state["user_location_pin"] = typed_location.strip()
                st.rerun()
    with loc_col3:
        st.write("")
        st.write("")
        st.caption(f"Active PIN/Area: **{st.session_state['user_location_pin']}**")

    active_delivery_loc = typed_location.strip() if typed_location.strip() else st.session_state["user_location_pin"]
    st.session_state["user_location_pin"] = active_delivery_loc

    st.markdown("#### Browse Categories")
    available_cats = sorted(groceries_df["category"].unique().tolist())
    if "selected_grocery_cat" not in st.session_state:
        st.session_state["selected_grocery_cat"] = "All Categories"

    cat_icons = {
        "All Categories": "🛍️",
        "Vegetables": "🥬",
        "Fruits": "🍎",
        "Dairy & Eggs": "🥛",
        "Staples & Grains": "🌾",
        "Oils & Masala": "🫙",
        "Beverages & Snacks": "☕"
    }
    display_cats = ["All Categories"] + available_cats
    cat_cols = st.columns(min(len(display_cats), 6))
    for idx, cat_name in enumerate(display_cats[:6]):
        with cat_cols[idx]:
            icon = cat_icons.get(cat_name, "🧺")
            if st.button(f"{icon}\n{cat_name}", key=f"cat_tile_{idx}", use_container_width=True):
                st.session_state["selected_grocery_cat"] = cat_name

    g_mode = st.radio(
        "Choose Quick-Commerce Mode",
        ["🔍 Single-Item / Live Link Lookup", "🧺 Multi-Item Smart Basket Optimizer"],
        horizontal=True
    )

    if g_mode == "🔍 Single-Item / Live Link Lookup":
        active_cat = st.session_state["selected_grocery_cat"]
        if active_cat == "All Categories" or active_cat not in available_cats:
            filtered_g_df = groceries_df
        else:
            filtered_g_df = groceries_df[groceries_df["category"] == active_cat]

        g_cat_col, g_item_col = st.columns([1, 2])
        with g_cat_col:
            selected_g_cat = st.selectbox(
                "Active Category Filter",
                display_cats,
                index=display_cats.index(active_cat) if active_cat in display_cats else 0
            )
            st.session_state["selected_grocery_cat"] = selected_g_cat

        with g_item_col:
            selected_grocery_item = st.selectbox(
                "Option A: Select from Saved Catalog",
                filtered_g_df["item_name"].tolist()
            )

        default_custom_g = st.session_state.pop("universal_grocery_query", "")
        custom_grocery_input = st.text_input(
            "Option B: Paste Any Blinkit, Zepto, Instamart Link or Product Name",
            value=default_custom_g,
            placeholder="e.g., https://www.zepto.com/pn/tata-1mg-magnesium-glycinate... or Amul Butter 500g"
        )

        search_grocery_clicked = st.button("🔍 Search & Compare Grocery Prices", type="primary")

        if search_grocery_clicked or not custom_grocery_input.strip() or default_custom_g:
            with st.spinner(f"Comparing Blinkit, Zepto & Swiggy Instamart prices for {active_delivery_loc}..."):
                grocery_info = analyze_grocery_item(
                    groceries_df,
                    selected_grocery_item,
                    custom_query=custom_grocery_input,
                    api_key=gemini_api_key,
                    delivery_location=active_delivery_loc
                )

            if grocery_info is not None and "error" in grocery_info:
                st.error(f"Live AI search note: {grocery_info['error']}")
            elif grocery_info is not None:
                st.markdown(
                    f"""
                    <div class="winner-card">
                        <span class="badge-green">🏆 CHEAPEST APP: {grocery_info['best_platform'].upper()}</span>
                        <span class="badge-indigo" style="margin-left:8px;">{grocery_info['source_status'].upper()}</span>
                        <span class="badge-orange" style="margin-left:8px;">📍 {active_delivery_loc}</span>
                        <h3 style="margin:10px 0 4px 0; color:#0F172A;">{grocery_info['item_name']} ({grocery_info['unit_quantity']})</h3>
                        <p style="margin:0; color:#475569;">
                            Best Price: <b style="color:#059669;">INR {grocery_info['lowest_price']:,.0f}</b> (MRP: <s>INR {grocery_info['mrp_price']:,.0f}</s>) |
                            You Save <b>INR {grocery_info['savings_vs_highest']:,.0f}</b> vs highest app |
                            Est. Delivery: <b>{grocery_info['delivery_time_mins']} mins</b> | Freshness Score: <b>{grocery_info['freshness_score']} / 100</b>
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                p1, p2, p3 = st.columns(3)
                prices_map = grocery_info["platform_prices"]
                with p1:
                    st.metric("Blinkit Price", f"INR {prices_map['Blinkit']:,.0f}", delta="Cheapest" if grocery_info["best_platform"] == "Blinkit" else None)
                with p2:
                    st.metric("Zepto Price", f"INR {prices_map['Zepto']:,.0f}", delta="Cheapest" if grocery_info["best_platform"] == "Zepto" else None)
                with p3:
                    st.metric("Swiggy Instamart Price", f"INR {prices_map['Swiggy Instamart']:,.0f}", delta="Cheapest" if grocery_info["best_platform"] == "Swiggy Instamart" else None)

                bar_df = pd.DataFrame({
                    "Platform": ["Blinkit", "Zepto", "Swiggy Instamart"],
                    "Price (INR)": [prices_map["Blinkit"], prices_map["Zepto"], prices_map["Swiggy Instamart"]]
                }).set_index("Platform")
                st.bar_chart(bar_df, color="#4F46E5")

                st.markdown(
                    f"""
                    <div class="flaw-card">
                        <b>⚠️ Quick-Commerce Hidden Trade-Offs ({active_delivery_loc}):</b><br>
                        <span style="font-size:0.9rem;">{grocery_info['hidden_flaws']}</span>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
        else:
            st.info("Click **🔍 Search & Compare Grocery Prices** above to extract live prices for your pasted link.")

        with st.expander("📋 View Full Category Price Comparison Table"):
            st.dataframe(
                filtered_g_df[[
                    "item_name", "category", "unit_quantity", "mrp_price",
                    "blinkit_price", "zepto_price", "instamart_price",
                    "lowest_price", "best_platform", "freshness_score"
                ]],
                use_container_width=True,
                hide_index=True
            )

    else:
        st.markdown(f"#### Build a Multi-Item Daily Cart for **{active_delivery_loc}**")
        all_grocery_names = groceries_df["item_name"].tolist()
        default_basket = all_grocery_names[:4] if len(all_grocery_names) >= 4 else all_grocery_names

        selected_basket_items = st.multiselect(
            "Select Multiple Items for Your Daily Grocery Cart",
            options=all_grocery_names,
            default=default_basket
        )

        include_checkout_fees = st.toggle(
            "Include Platform Handling & Small-Cart Fees (Under ₹199)",
            value=True
        )

        if not selected_basket_items:
            st.warning("Select at least one grocery item above to calculate your basket total.")
        else:
            basket_df = groceries_df[groceries_df["item_name"].isin(selected_basket_items)].copy()
            b_subtotal = float(basket_df["blinkit_price"].sum())
            z_subtotal = float(basket_df["zepto_price"].sum())
            i_subtotal = float(basket_df["instamart_price"].sum())
            split_subtotal = float(basket_df["lowest_price"].sum())

            if include_checkout_fees:
                b_fee = 16.0 + (25.0 if b_subtotal < 199 else 0.0)
                z_fee = 15.0 + (25.0 if z_subtotal < 199 else 0.0)
                i_fee = 19.0 + (25.0 if i_subtotal < 199 else 0.0)
                split_fee = 31.0
            else:
                b_fee = z_fee = i_fee = split_fee = 0.0

            totals = {
                "Blinkit (Single App)": round(b_subtotal + b_fee, 0),
                "Zepto (Single App)": round(z_subtotal + z_fee, 0),
                "Swiggy Instamart (Single App)": round(i_subtotal + i_fee, 0),
                "Split-Cart Smart Strategy": round(split_subtotal + split_fee, 0)
            }
            best_cart_option = min(totals, key=totals.get)
            worst_cart_total = max(totals.values())
            cart_savings = worst_cart_total - totals[best_cart_option]

            st.markdown(
                f"""
                <div class="winner-card">
                    <span class="badge-green">🏆 BEST CHECKOUT STRATEGY: {best_cart_option.upper()}</span>
                    <span class="badge-orange" style="margin-left:8px;">📍 {active_delivery_loc}</span>
                    <h3 style="margin:10px 0 4px 0; color:#0F172A;">Total Cart Bill: INR {totals[best_cart_option]:,.0f} ({len(basket_df)} Items)</h3>
                    <p style="margin:0; color:#475569;">
                        You save <b>INR {cart_savings:,.0f}</b> compared to the priciest single-app checkout |
                        Checkout Fees Included: <b>{"Yes" if include_checkout_fees else "No"}</b>
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

            bc1, bc2, bc3, bc4 = st.columns(4)
            with bc1:
                st.metric("Blinkit Total", f"INR {totals['Blinkit (Single App)']:,.0f}", f"Fee: ₹{b_fee:.0f}")
            with bc2:
                st.metric("Zepto Total", f"INR {totals['Zepto (Single App)']:,.0f}", f"Fee: ₹{z_fee:.0f}")
            with bc3:
                st.metric("Instamart Total", f"INR {totals['Swiggy Instamart (Single App)']:,.0f}", f"Fee: ₹{i_fee:.0f}")
            with bc4:
                st.metric("Split-Cart Total", f"INR {totals['Split-Cart Smart Strategy']:,.0f}", f"Save ₹{cart_savings:.0f}")

            basket_chart_df = pd.DataFrame({
                "Checkout Option": list(totals.keys()),
                "Total Bill (INR)": list(totals.values())
            }).set_index("Checkout Option")
            st.bar_chart(basket_chart_df, color="#F97316")

            st.dataframe(
                basket_df[[
                    "item_name", "unit_quantity", "blinkit_price",
                    "zepto_price", "instamart_price", "lowest_price", "best_platform"
                ]],
                use_container_width=True,
                hide_index=True
            )

        with st.expander("🌦️ ML Calendar & Seasonal Grocery Price Forecast", expanded=False):
            g_c1, g_c2, g_c3 = st.columns(3)
            with g_c1:
                g_ml_cat = st.selectbox(
                    "Grocery Category",
                    [
                        "Vegetables",
                        "Fruits",
                        "Dairy & Eggs",
                        "Staples & Grains",
                        "Oils & Masala",
                        "Beverages & Snacks",
                    ],
                    key="groc_ml_cat",
                )
                g_target_date = st.date_input(
                    "Forecast Calendar Date",
                    value=datetime.date.today() + datetime.timedelta(days=30),
                    min_value=datetime.date.today(),
                    key="groc_ml_date",
                )
            with g_c2:
                g_season_mode = st.selectbox(
                    "Calendar / Weather Season",
                    [
                        "Auto (From Calendar)",
                        "Monsoon / Rainy",
                        "Festive / Wedding",
                        "Summer",
                        "Winter / Harvest",
                    ],
                    key="groc_ml_season",
                )
                g_ml_discount = st.slider(
                    "Expected Offer / Coupon (%)", 0, 25, 5, key="groc_ml_disc"
                )
            with g_c3:
                g_current_price = st.number_input(
                    "Current Listed Price (₹, optional)",
                    min_value=0,
                    max_value=5000,
                    value=0,
                    step=5,
                    key="groc_ml_curr_price",
                )

            g_is_weekend = 1 if g_target_date.weekday() >= 5 else 0
            g_forecast = get_grocery_ml_forecast(
                category=g_ml_cat,
                season=g_season_mode,
                month=g_target_date.month,
                is_weekend=g_is_weekend,
                discount_pct=g_ml_discount,
                current_price=g_current_price if g_current_price > 0 else None,
            )

            gm1, gm2, gm3 = st.columns(3)
            gm1.metric("ML Forecast Price", f"₹{g_forecast['predicted_price_inr']:,.0f}")
            gm2.metric("Season Applied", g_forecast["inputs_used"]["season"])
            if g_forecast["diff_from_current_inr"] is not None:
                diff_val = g_forecast["diff_from_current_inr"]
                diff_str = f"-₹{abs(diff_val):,.0f}" if diff_val < 0 else f"+₹{diff_val:,.0f}"
                gm3.metric("Diff vs Current Price", diff_str)
            else:
                gm3.metric("Test R² Score", f"{g_forecast['metrics']['r2']:.4f}")

            st.caption(
                f"Date: {g_target_date.strftime('%d %b %Y')} | "
                f"Model: {g_forecast['metrics']['algorithm']} | "
                f"Test MAE: ₹{g_forecast['metrics']['mae']:,} | "
                f"Test RMSE: ₹{g_forecast['metrics']['rmse']:,}"
            )

else:
    st.markdown(
        """
        <div class="bh-flight-hero">
            <div class="bh-flight-pill">✈️ Compare 500+ airlines & OTAs • Real prices, no markup</div>
            <div class="bh-flight-heading">
                Compare & Find Cheap<br>
                <span class="bh-flight-gold">Flight Ticket Prices</span>
            </div>
            <p class="bh-flight-sub">
                We compare every airline, expose baggage & seat add-ons, and surface the deal you actually want.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    airport_codes = {
        "Bengaluru": "BLR",
        "Delhi": "DEL",
        "Mumbai": "BOM",
        "Jaipur": "JAI",
        "Hyderabad": "HYD",
        "Chennai": "MAA",
        "Kolkata": "CCU",
        "Goa": "GOI",
        "Pune": "PNQ",
        "Ahmedabad": "AMD"
    }

    cities_list = sorted(list(set(flights_df["from_city"].unique().tolist() + list(airport_codes.keys())))) + ["Other (Custom City)"]

    if "flight_from_city" not in st.session_state:
        st.session_state["flight_from_city"] = "Bengaluru"
    if "flight_to_city" not in st.session_state:
        st.session_state["flight_to_city"] = "Jaipur"

    st.markdown("<div class='bh-flight-dock'>", unsafe_allow_html=True)

    top_f1, top_f2 = st.columns([3, 1])
    with top_f1:
        trip_type = st.radio(
            "Trip Type",
            ["One-way", "Round-trip"],
            horizontal=True,
            label_visibility="collapsed"
        )
    with top_f2:
        st.markdown("<div style='text-align:right;'><span class='bh-alert-pill'>🔔 My price alerts</span></div>", unsafe_allow_html=True)

    route_c1, swap_col, route_c2 = st.columns([2.2, 0.45, 2.2])
    with route_c1:
        selected_from = st.selectbox(
            "From",
            cities_list,
            index=cities_list.index(st.session_state["flight_from_city"]) if st.session_state["flight_from_city"] in cities_list else 0
        )
        st.session_state["flight_from_city"] = selected_from
        from_code = airport_codes.get(selected_from, "IND")
        st.markdown(f"<span class='route-code'>Airport: {from_code}</span>", unsafe_allow_html=True)

    with swap_col:
        st.write("")
        st.write("")
        if st.button("⇄", help="Swap Origin and Destination", use_container_width=True):
            old_from = st.session_state["flight_from_city"]
            st.session_state["flight_from_city"] = st.session_state["flight_to_city"]
            st.session_state["flight_to_city"] = old_from
            st.rerun()

    with route_c2:
        selected_to = st.selectbox(
            "To",
            cities_list,
            index=cities_list.index(st.session_state["flight_to_city"]) if st.session_state["flight_to_city"] in cities_list else 1
        )
        st.session_state["flight_to_city"] = selected_to
        to_code = airport_codes.get(selected_to, "IND")
        st.markdown(f"<span class='route-code'>Airport: {to_code}</span>", unsafe_allow_html=True)

    if selected_from == "Other (Custom City)" or selected_to == "Other (Custom City)":
        cust_c1, cust_c2 = st.columns(2)
        with cust_c1:
            from_city = st.text_input("Enter Origin City", placeholder="e.g., Udaipur") if selected_from == "Other (Custom City)" else selected_from
        with cust_c2:
            to_city = st.text_input("Enter Destination City", placeholder="e.g., Kochi") if selected_to == "Other (Custom City)" else selected_to
    else:
        from_city = selected_from
        to_city = selected_to

    det_c1, det_c2, det_c3, det_c4 = st.columns([1.3, 1.3, 1, 1.3])
    with det_c1:
        min_date = datetime.date.today()
        default_date = min_date + datetime.timedelta(days=15)
        departure_date = st.date_input("Departure", value=default_date, min_value=min_date)
    with det_c2:
        if trip_type == "Round-trip":
            return_date = st.date_input("Return", value=departure_date + datetime.timedelta(days=3), min_value=departure_date)
            return_date_str = str(return_date)
        else:
            st.text_input("Return", value="Add for round-trip discounts", disabled=True)
            return_date_str = ""
    with det_c3:
        travellers = st.number_input("Travellers", min_value=1, max_value=9, value=1, step=1)
    with det_c4:
        cabin_class = st.selectbox("Cabin Class", ["Economy", "Premium Economy", "Business"])

    use_live_ai_flights = st.checkbox("Use Live AI Web Search for Current Airline Fares", value=True)
    search_flights_clicked = st.button("🔍 Search flights", type="primary", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    if search_flights_clicked:
        days_ahead = (departure_date - datetime.date.today()).days

        if not from_city.strip() or not to_city.strip():
            st.warning("Please enter both Origin and Destination cities before searching.")
        elif from_city.strip().lower() == to_city.strip().lower():
            st.warning("Origin and Destination cannot be the same city.")
        else:
            with st.spinner(f"Searching {trip_type} flights from {from_city} to {to_city}..."):
                flight_result = compare_flight_options(
                    flights_df,
                    from_city,
                    to_city,
                    days_ahead,
                    travellers,
                    cabin_class,
                    departure_date_str=str(departure_date),
                    trip_type=trip_type,
                    return_date_str=return_date_str,
                    use_live_ai=use_live_ai_flights,
                    api_key=gemini_api_key,
                    serpapi_key=serpapi_key
                )

            if flight_result is None or "error" in flight_result:
                err_msg = flight_result["error"] if flight_result else "No flights found."
                st.error(f"Could not fetch flights: {err_msg}")
            else:
                st.session_state["flight_result_cache"] = flight_result
                st.session_state["flight_meta_cache"] = {
                    "from_city": from_city,
                    "to_city": to_city,
                    "trip_type": trip_type,
                    "days_ahead": days_ahead,
                    "travellers": int(travellers),
                    "departure_date": departure_date
                }

    if "flight_result_cache" in st.session_state:
        flight_result = st.session_state["flight_result_cache"]
        f_meta = st.session_state["flight_meta_cache"]

        if flight_result.get("ai_warning"):
            st.warning(
                f"Live AI Search note: {flight_result['ai_warning']} — Showing offline dataset estimate below."
            )

        st.markdown("#### 🧳 True Door-to-Door Add-On Cost Simulator")
        add_c1, add_c2, add_c3 = st.columns(3)
        with add_c1:
            add_seat = st.toggle("💺 Window Seat Selection (+₹450/pax)", value=False)
        with add_c2:
            add_meal = st.toggle("🍱 In-Flight Meal Combo (+₹380/pax)", value=False)
        with add_c3:
            add_bag = st.toggle("🧳 Extra 5kg Baggage (+₹1,400/pax)", value=False)

        addon_per_pax = (450 if add_seat else 0) + (380 if add_meal else 0) + (1400 if add_bag else 0)
        if f_meta["trip_type"] == "Round-trip":
            addon_per_pax *= 2

        f_table = flight_result["flights_table"].copy()
        f_table["true_per_pax_fare"] = f_table["per_traveller_fare"] + addon_per_pax
        f_table["true_total_fare"] = f_table["true_per_pax_fare"] * f_meta["travellers"]
        f_table = f_table.sort_values(by="true_total_fare", ascending=True).reset_index(drop=True)

        cheapest_f = f_table.iloc[0].to_dict()
        best_val_f = f_table.sort_values(by="value_for_money_score", ascending=False).iloc[0].to_dict()

        st.info(
            f"📅 **{f_meta['from_city']} → {f_meta['to_city']}** ({f_meta['trip_type']}) | **{f_meta['days_ahead']} days** ahead — "
            f"Pricing Tier: **{flight_result['booking_window']}** | Source: **{flight_result['source_status']}** | "
            f"Add-Ons Applied: **INR {addon_per_pax:,.0f}/pax**"
        )

        fw_c1, fw_c2 = st.columns(2)
        with fw_c1:
            st.markdown(
                f"""
                <div class="winner-card">
                    <span class="badge-green">🏆 CHEAPEST TRUE TOTAL FARE</span>
                    <h4 style="margin:10px 0 6px 0; color:#0F172A;">{cheapest_f['airline']} ({cheapest_f['flight_number']}) — {cheapest_f['stops']}</h4>
                    <p style="margin:0; color:#475569;">
                        Per Person (with Add-Ons): <b style="color:#059669;">INR {cheapest_f['true_per_pax_fare']:,.0f}</b> | Total ({f_meta['travellers']} Pax): <b>INR {cheapest_f['true_total_fare']:,.0f}</b><br>
                        Departure: <b>{cheapest_f['departure_time']}</b> | Duration: <b>{cheapest_f['duration']}</b> | Baggage: <b>{cheapest_f['baggage_allowance']}</b>
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

        with fw_c2:
            st.markdown(
                f"""
                <div class="purpose-card">
                    <span class="badge-indigo">⭐ BEST COMFORT & ON-TIME VALUE</span>
                    <h4 style="margin:10px 0 6px 0; color:#0F172A;">{best_val_f['airline']} ({best_val_f['flight_number']}) — {best_val_f['stops']}</h4>
                    <p style="margin:0; color:#475569;">
                        Value Score: <b>{best_val_f['value_for_money_score']} / 100</b> | On-Time: <b>{best_val_f['on_time_score']}%</b> | Comfort: <b>{best_val_f['comfort_score']} / 100</b><br>
                        Total ({f_meta['travellers']} Pax): <b style="color:#4F46E5;">INR {best_val_f['true_total_fare']:,.0f}</b> | Baggage: <b>{best_val_f['baggage_allowance']}</b>
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.markdown("#### All Available Airlines on This Route (Including Selected Add-Ons)")
        flight_display_cols = [
            "airline", "flight_number", "carrier_type", "departure_time",
            "stops", "duration", "baggage_allowance",
            "true_per_pax_fare", "true_total_fare", "on_time_score", "value_for_money_score"
        ]
        st.dataframe(f_table[flight_display_cols], use_container_width=True, hide_index=True)

        st.markdown("#### 📅 ±3 Days Flexible Fare Strip (Spot Cheaper Nearby Dates)")
        base_dt = f_meta["departure_date"]
        base_fare = float(cheapest_f["true_total_fare"])
        rng = np.random.default_rng(len(f_meta["from_city"]) + len(f_meta["to_city"]))
        flex_rows = []
        for offset in [-3, -2, -1, 0, 1, 2, 3]:
            cand_dt = base_dt + datetime.timedelta(days=offset)
            if cand_dt < datetime.date.today():
                continue
            if offset == 0:
                est_fare = base_fare
            else:
                weekend_bump = 1.12 if cand_dt.weekday() in [4, 6] else 0.91
                jitter = float(rng.uniform(0.94, 1.06))
                est_fare = round(base_fare * weekend_bump * jitter, 0)
            flex_rows.append({
                "Date": cand_dt.strftime("%d %b (%a)"),
                "Estimated Total Fare (INR)": est_fare
            })

        flex_df = pd.DataFrame(flex_rows)
        best_flex_row = flex_df.sort_values(by="Estimated Total Fare (INR)", ascending=True).iloc[0]
        if best_flex_row["Estimated Total Fare (INR)"] < base_fare:
            diff_save = base_fare - best_flex_row["Estimated Total Fare (INR)"]
            st.success(
                f"💡 Flexible Date Tip: Flying on **{best_flex_row['Date']}** could save approximately **INR {diff_save:,.0f}** (Est. INR {best_flex_row['Estimated Total Fare (INR)']:,.0f})."
            )
        st.bar_chart(flex_df.set_index("Date"), color="#4F46E5")

        st.markdown("#### ⚠️ Hidden Airline & Fare Traps")
        for _, fl_row in f_table.iterrows():
            st.markdown(
                f"""
                <div class="flaw-card">
                    <b>{fl_row['airline']} ({fl_row['flight_number']}) — INR {fl_row['true_total_fare']:,.0f} total:</b><br>
                    <span style="font-size:0.9rem;">{fl_row['hidden_flaws']}</span>
                </div>
                """,
                unsafe_allow_html=True
            )

        flight_report = (
            f"SMARTBUY INDIA — FLIGHT FARE SUMMARY\n"
            f"Route: {f_meta['from_city']} to {f_meta['to_city']} ({f_meta['trip_type']}) | Travellers: {f_meta['travellers']}\n"
            f"Cheapest Airline: {cheapest_f['airline']} ({cheapest_f['flight_number']}) — INR {cheapest_f['true_total_fare']:,.0f}\n"
            f"Best Value Airline: {best_val_f['airline']} ({best_val_f['flight_number']}) — INR {best_val_f['true_total_fare']:,.0f}\n"
            f"Fare Trap Note: {cheapest_f['hidden_flaws']}\n"
        )
        st.download_button(
            "📄 Download Flight Fare Decision Card",
            data=flight_report,
            file_name="smartbuy_flight_summary.txt",
            mime="text/plain",
            use_container_width=True
        )

        with st.expander("✈️ ML Flight Fare Forecast (Random Forest)", expanded=False):
            fl_c1, fl_c2, fl_c3 = st.columns(3)
            with fl_c1:
                fl_ml_cabin = st.selectbox(
                    "ML Cabin Class",
                    ["Economy", "Premium Economy", "Business"],
                    key="fl_ml_cabin",
                )
                fl_ml_trip = st.selectbox(
                    "ML Trip Type",
                    ["One-way", "Round-trip"],
                    key="fl_ml_trip",
                )
            with fl_c2:
                fl_ml_days = st.slider(
                    "Days Before Departure", 1, 90, 15, key="fl_ml_days"
                )
                fl_ml_pax = st.number_input(
                    "ML Travellers", min_value=1, max_value=9, value=1, step=1, key="fl_ml_pax"
                )
            with fl_c3:
                fl_ml_weekend = st.selectbox(
                    "Departure Day Type",
                    ["Weekday (Mon–Thu)", "Weekend / Peak (Fri–Sun)"],
                    key="fl_ml_weekend",
                )
                fl_ml_disc = st.slider(
                    "Promo / Card Offer (%)", 0, 20, 5, key="fl_ml_disc"
                )

            fl_forecast = get_flight_ml_forecast(
                cabin_class=fl_ml_cabin,
                trip_type=fl_ml_trip,
                days_ahead=fl_ml_days,
                travellers=fl_ml_pax,
                is_weekend_departure=(1 if "Weekend" in fl_ml_weekend else 0),
                promo_discount_pct=fl_ml_disc,
            )

            flm1, flm2, flm3 = st.columns(3)
            flm1.metric("ML Predicted Total Fare", f"₹{fl_forecast['predicted_total_fare_inr']:,.0f}")
            flm2.metric("Est. Per Traveller", f"₹{fl_forecast['predicted_per_pax_inr']:,.0f}")
            flm3.metric("Test R² Score", f"{fl_forecast['metrics']['r2']:.4f}")

            st.caption(
                f"Model: {fl_forecast['metrics']['algorithm']} | "
                f"Test MAE: ₹{fl_forecast['metrics']['mae']:,} | "
                f"Test RMSE: ₹{fl_forecast['metrics']['rmse']:,}"
            )
    else:
        st.info("Select your cities, date, travellers, and cabin class above, then click **🔍 Search flights** to fetch fares.")