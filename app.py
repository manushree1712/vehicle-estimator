"""AutoValue: an Indian used-vehicle price estimation dashboard."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from utils.preprocessing import DatasetError, load_vehicle_data
from utils.prediction import classify_deal, estimate_price, load_model_artifact
from utils.visualization import (
    actual_vs_predicted,
    brand_average,
    correlation_heatmap,
    fuel_price,
    importance_chart,
    price_by_distance,
    price_by_year,
    price_distribution,
)


ROOT = Path(__file__).resolve().parent
DATASET_PATHS = {"Car": ROOT / "dataset" / "cars.csv", "Bike": ROOT / "dataset" / "bikes.csv"}
MODEL_PATHS = {
    "Car": ROOT / "models" / "car_model.joblib",
    "Bike": ROOT / "models" / "bike_model.joblib",
}

st.set_page_config(
    page_title="AutoValue | Used Vehicle Estimator",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="expanded",
)


def apply_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
          --av-navy:#102237; --av-navy-soft:#18334a; --av-teal:#16b8a6;
          --av-teal-dark:#087f78; --av-ink:#172b40; --av-muted:#64758a;
          --av-line:#e4ebf1; --av-surface:#ffffff; --av-canvas:#f3f6f9;
        }
        html, body, [class*="css"] { font-family:'Segoe UI',Arial,sans-serif; color:var(--av-ink); }
        .stApp { background:var(--av-canvas); }
        [data-testid="stHeader"] { background:rgba(243,246,249,.88); }
        [data-testid="stMainBlockContainer"] { max-width:1440px; padding-top:2rem; padding-bottom:3rem; }
        h1,h2,h3,h4 { color:var(--av-navy); letter-spacing:-.025em; font-weight:700; }
        h2 { margin-top:1.6rem; }
        p, label { line-height:1.6; }
        section[data-testid="stSidebar"] {
          background:linear-gradient(180deg,#0d1b2c 0%,#142b40 100%);
          border-right:1px solid rgba(255,255,255,.07);
        }
        section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
        section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] p { color:#d5e0e9 !important; }
        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3 { color:#fff !important; }
        section[data-testid="stSidebar"] [data-testid="stRadio"] label {
          border-radius:10px; padding:.45rem .55rem; transition:background .15s ease;
        }
        section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
          background:rgba(255,255,255,.08);
        }
        .brand-lockup { display:flex; align-items:center; gap:.7rem; margin:.2rem 0 .1rem; }
        .brand-mark {
          width:2.3rem; height:2.3rem; display:grid; place-items:center;
          background:linear-gradient(135deg,#15c7b2,#087f78); color:#062a32;
          border-radius:10px; font-weight:900; font-size:1.12rem;
        }
        .brand-name { color:#fff; font-size:1.18rem; font-weight:800; letter-spacing:-.03em; }
        .brand-tagline { color:#9fb0bf; font-size:.72rem; letter-spacing:.08em; text-transform:uppercase; }
        .hero {
          position:relative; overflow:hidden; padding:2.5rem 2.6rem; border-radius:24px;
          color:white; background:radial-gradient(circle at 90% 15%,rgba(22,184,166,.25),transparent 30%),
          linear-gradient(120deg,#0d1b2c 0%,#17364c 68%,#145b61 120%);
          margin:.15rem 0 1.5rem; box-shadow:0 18px 44px rgba(16,34,55,.14);
        }
        .hero:after {
          content:''; position:absolute; width:15rem; height:15rem; right:-4.6rem; bottom:-9rem;
          border:1px solid rgba(255,255,255,.12); border-radius:50%;
          box-shadow:0 0 0 2rem rgba(255,255,255,.025),0 0 0 4rem rgba(255,255,255,.02);
        }
        .hero-kicker { color:#67e1d2; font-size:.75rem; font-weight:800; letter-spacing:.14em; text-transform:uppercase; }
        .hero h1 { color:#fff; font-size:clamp(2rem,4vw,3rem); margin:.7rem 0 .5rem; line-height:1.12; }
        .hero p { color:#d5e1e9; font-size:1.02rem; max-width:760px; margin:0; }
        .surface-card {
          height:100%; background:var(--av-surface); border:1px solid var(--av-line);
          border-radius:18px; padding:1.35rem 1.45rem;
          box-shadow:0 8px 26px rgba(16,34,55,.055);
        }
        .surface-card h3 { margin:.4rem 0 .45rem; font-size:1.13rem; }
        .surface-card p { color:var(--av-muted); margin:0; font-size:.92rem; }
        .card-kicker { color:var(--av-teal-dark); font-size:.72rem; font-weight:800; letter-spacing:.1em; text-transform:uppercase; }
        .card-icon {
          display:grid; place-items:center; width:2.65rem; height:2.65rem;
          color:#087f78; background:#e4f7f4; border-radius:12px; font-size:1.2rem;
        }
        .result-card {
          background:linear-gradient(125deg,#0d1b2c 0%,#174151 78%,#087f78 135%);
          color:white; border-radius:20px; padding:1.55rem 1.7rem;
          box-shadow:0 14px 34px rgba(16,34,55,.14); margin:.8rem 0 1.1rem;
        }
        .result-card .result-label { color:#a7e9df; font-size:.78rem; font-weight:800;
          letter-spacing:.12em; text-transform:uppercase; }
        .result-card .result-price { color:#fff; font-size:clamp(1.8rem,4vw,2.7rem);
          line-height:1.15; font-weight:800; margin:.45rem 0; }
        .result-card .result-copy { color:#d5e1e9; font-size:.9rem; }
        div[data-testid="stMetric"] {
          background:var(--av-surface); border:1px solid var(--av-line); border-radius:15px;
          padding:1rem 1.15rem; box-shadow:0 6px 20px rgba(16,34,55,.045);
        }
        div[data-testid="stMetricLabel"] { color:var(--av-muted); }
        div[data-testid="stMetricValue"] { color:var(--av-navy); font-weight:750; }
        div[data-testid="stMetricDelta"] svg { display:none; }
        div[data-testid="stForm"] {
          border:1px solid var(--av-line); border-radius:18px; padding:1.35rem 1.45rem;
          background:#fff; box-shadow:0 8px 26px rgba(16,34,55,.04);
        }
        div[data-testid="stTextInput"] input,
        div[data-testid="stNumberInput"] input,
        div[data-testid="stSelectbox"] [data-baseweb="select"] > div {
          border-radius:10px; border-color:#d8e2e9; background:#fff;
        }
        div[data-testid="stTextInput"] input:focus,
        div[data-testid="stNumberInput"] input:focus {
          border-color:var(--av-teal-dark); box-shadow:0 0 0 2px rgba(22,184,166,.12);
        }
        div.stButton > button, div.stFormSubmitButton > button {
          border-radius:10px; font-weight:700; min-height:2.75rem;
          transition:transform .15s ease, box-shadow .15s ease;
        }
        div.stButton > button[kind="primary"], div.stFormSubmitButton > button[kind="primary"] {
          color:#062a32; background:linear-gradient(110deg,#56ddcc,#16b8a6);
          border:0; box-shadow:0 6px 16px rgba(8,127,120,.16);
        }
        div.stButton > button:hover, div.stFormSubmitButton > button:hover {
          transform:translateY(-1px); box-shadow:0 8px 20px rgba(16,34,55,.12);
        }
        [data-testid="stPlotlyChart"],[data-testid="stImage"],[data-testid="stDataFrame"] {
          border:1px solid var(--av-line); border-radius:16px; overflow:hidden;
          box-shadow:0 7px 22px rgba(16,34,55,.04);
        }
        [data-testid="stAlert"] { border-radius:13px; }
        .section-note { color:var(--av-muted); font-size:.88rem; margin-top:-.6rem; }
        @media (max-width:760px) {
          [data-testid="stMainBlockContainer"] { padding:.9rem 1rem 2rem; }
          .hero { padding:1.7rem 1.45rem; border-radius:18px; }
          .surface-card { padding:1.1rem; margin-bottom:.75rem; }
          div[data-testid="stForm"] { padding:1rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def get_dataset(path: str) -> pd.DataFrame:
    return load_vehicle_data(path)


@st.cache_resource(show_spinner=False)
def get_artifact(path: str):
    return load_model_artifact(path)


def money(value: float) -> str:
    return f"₹{value:,.0f}"


def show_hero(title: str, subtitle: str, kicker: str = "AUTOVALUE  /  INDIAN VEHICLE MARKET") -> None:
    st.markdown(
        f'<div class="hero"><div class="hero-kicker">{kicker}</div>'
        f'<h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def data_or_message(vehicle: str) -> pd.DataFrame | None:
    path = DATASET_PATHS[vehicle]
    if not path.is_file():
        st.info(
            f"No {vehicle.lower()} dataset is installed yet. Add a real dataset at "
            f"`dataset/{'cars.csv' if vehicle == 'Car' else 'bikes.csv'}`. "
            "See README.md for supported columns and download guidance."
        )
        return None
    try:
        return get_dataset(str(path))
    except (DatasetError, FileNotFoundError) as error:
        st.error(f"Could not use the {vehicle.lower()} dataset: {error}")
        return None


def artifact_or_message(vehicle: str):
    path = MODEL_PATHS[vehicle]
    if not path.is_file():
        st.warning(
            f"No trained {vehicle.lower()} model is available. Add a real dataset and run "
            "`python train.py --vehicle "
            f"{vehicle.lower()}` before estimating prices."
        )
        return None
    try:
        return get_artifact(str(path))
    except (ValueError, RuntimeError, FileNotFoundError) as error:
        st.error(f"Could not load the {vehicle.lower()} model: {error}")
        return None


def select_vehicle_and_page(vehicle: str) -> None:
    st.session_state["vehicle_selector"] = vehicle
    st.session_state["page_navigation"] = "Price Prediction"


def home_page(vehicle: str) -> None:
    show_hero(
        "Know the value. Drive the decision.",
        "Explore data-backed resale estimates for Indian cars and bikes, with transparent ranges "
        "to help you compare your next deal.",
        "AUTOVALUE  /  YOUR VEHICLE VALUE, MADE CLEAR",
    )

    st.markdown("### Choose a vehicle")
    car_column, bike_column = st.columns(2)
    with car_column:
        st.markdown(
            '<div class="surface-card"><div class="card-icon">CAR</div>'
            '<div class="card-kicker" style="margin-top:1rem">Car valuation</div>'
            '<h3>Estimate a used car</h3>'
            '<p>Compare a car with market listings using year, distance, make, fuel and other '
            'available details.</p></div>',
            unsafe_allow_html=True,
        )
        st.button(
            "Choose car",
            key="choose_car",
            type="primary" if vehicle == "Car" else "secondary",
            width="stretch",
            on_click=select_vehicle_and_page,
            args=("Car",),
        )
    with bike_column:
        st.markdown(
            '<div class="surface-card"><div class="card-icon">BIKE</div>'
            '<div class="card-kicker" style="margin-top:1rem">Bike valuation</div>'
            '<h3>Estimate a used bike</h3>'
            '<p>Use the fields supported by the bike dataset, including vehicle age, kilometres, '
            'engine power, brand and city.</p></div>',
            unsafe_allow_html=True,
        )
        st.button(
            "Choose bike",
            key="choose_bike",
            type="primary" if vehicle == "Bike" else "secondary",
            width="stretch",
            on_click=select_vehicle_and_page,
            args=("Bike",),
        )

    st.markdown("### Dataset snapshot")
    data = data_or_message(vehicle)
    if data is not None:
        stats = st.columns(4)
        stats[0].metric("Clean listings", f"{len(data):,}")
        stats[1].metric("Brands", f"{data['brand'].nunique():,}" if "brand" in data else "—")
        stats[2].metric("Median price", money(float(data["price_inr"].median())))
        stats[3].metric(
            "Price span",
            f"{money(float(data['price_inr'].min()))} – {money(float(data['price_inr'].max()))}",
        )

    st.markdown("### Built for a clearer comparison")
    feature_columns = st.columns(3)
    feature_cards = (
        ("01", "Grounded estimates", "Models are trained on the local car and bike datasets."),
        ("02", "Transparent range", "See an estimate alongside an error-based fair-price range."),
        ("03", "A smarter deal check", "Compare an asking price and remember to inspect the vehicle."),
    )
    for column, (number, heading, detail) in zip(feature_columns, feature_cards):
        column.markdown(
            f'<div class="surface-card"><div class="card-kicker">STEP {number}</div>'
            f'<h3>{heading}</h3><p>{detail}</p></div>',
            unsafe_allow_html=True,
        )
    st.caption(
        "AutoValue is an educational decision-support tool, not a professional valuation. "
        "Condition, documents, location and service history still matter."
    )


def _number_input(feature: str, artifact: dict, data: pd.DataFrame):
    bounds = artifact.get("feature_bounds", {}).get(feature, {})
    if feature == "year":
        current_year = pd.Timestamp.now().year
        minimum = max(1900, int(bounds.get("minimum", 1900)))
        maximum = max(current_year, int(bounds.get("maximum", current_year)))
        value = int(min(max(int(bounds.get("maximum", current_year)), minimum), maximum))
        return st.number_input(
            "Manufacturing year", min_value=minimum, max_value=maximum, value=value, step=1
        )
    if feature == "age":
        minimum = max(0, int(bounds.get("minimum", 0)))
        maximum = max(minimum + 1, int(bounds.get("maximum", 30)))
        return st.number_input(
            "Vehicle age (years)",
            min_value=minimum,
            max_value=maximum,
            value=min(maximum, max(minimum, int(bounds.get("minimum", 0)))),
            step=1,
        )
    if feature == "km_driven":
        lower = max(0, int(bounds.get("minimum", 0)))
        maximum = max(int(bounds.get("maximum", 300_000)), lower + 1)
        return st.number_input(
            "Kilometres driven",
            min_value=lower,
            max_value=max(maximum, lower + 1),
            value=max(lower, min(int(bounds.get("maximum", 30_000)), max(maximum, lower + 1))),
            step=1000,
        )
    if feature == "power":
        minimum = max(1, int(bounds.get("minimum", 1)))
        maximum = max(minimum + 1, int(bounds.get("maximum", 2000)))
        return st.number_input(
            "Engine power / displacement",
            min_value=minimum,
            max_value=maximum,
            value=min(maximum, max(minimum, int(bounds.get("minimum", 100)))),
            step=10,
        )
    lower = float(bounds.get("minimum", float(data[feature].min())))
    upper = float(bounds.get("maximum", float(data[feature].max())))
    return st.number_input(
        feature.replace("_", " ").title(),
        min_value=lower,
        max_value=max(lower, upper),
        value=lower,
    )


def prediction_page(vehicle: str) -> None:
    show_hero(
        f"{vehicle} price estimate",
        "Enter the details available for this vehicle and review the model's estimated resale range.",
        f"AUTOVALUE  /  {vehicle.upper()} ESTIMATOR",
    )
    artifact = artifact_or_message(vehicle)
    if artifact is None:
        return
    data = data_or_message(vehicle)
    if data is None:
        return

    st.caption(
        f"Selected model: **{artifact['model_name']}** · "
        f"Trained on {artifact['training_rows']:,} cleaned listings"
    )
    with st.form(f"prediction_form_{vehicle.lower()}"):
        st.markdown("#### Vehicle details")
        st.markdown(
            '<p class="section-note">The fields below come from the selected vehicle dataset.</p>',
            unsafe_allow_html=True,
        )
        columns = st.columns(2)
        values = {}
        for index, feature in enumerate(artifact["features"]):
            with columns[index % 2]:
                if feature in ("year", "age", "km_driven", "power"):
                    values[feature] = _number_input(feature, artifact, data)
                else:
                    options = artifact.get("feature_options", {}).get(feature, [])
                    if not options:
                        st.error(f"No valid values were recorded for {feature}. Retrain the model.")
                        return
                    labels = {
                        "brand": "Brand",
                        "fuel": "Fuel type",
                        "transmission": "Transmission",
                        "owner": "Ownership history",
                        "city": "City",
                    }
                    values[feature] = st.selectbox(labels.get(feature, feature.replace("_", " ").title()), options)
        submitted = st.form_submit_button(
            "Estimate resale price", type="primary", width="stretch"
        )

    state_key = f"estimate_{vehicle.lower()}"
    if submitted:
        try:
            st.session_state[state_key] = estimate_price(artifact, values)
        except ValueError as error:
            st.error(str(error))
            return

    estimate = st.session_state.get(state_key)
    if not estimate:
        st.info("Enter the vehicle details above to generate a data-backed estimate.")
        return

    st.markdown(
        f'<div class="result-card"><div class="result-label">Estimated fair price</div>'
        f'<div class="result-price">{money(estimate["predicted"])}</div>'
        f'<div class="result-copy">Model estimate for the vehicle details you supplied.</div></div>',
        unsafe_allow_html=True,
    )
    low, high = st.columns(2)
    low.metric("Estimated minimum", money(estimate["minimum"]))
    high.metric("Estimated maximum", money(estimate["maximum"]))
    st.info(
        f"This range uses the {artifact['model_name']} model's validation error. "
        "It is an estimate, not a guaranteed sale price."
    )
    render_deal_checker(vehicle, estimate, "prediction")


def render_deal_checker(vehicle: str, estimate: dict, location: str) -> None:
    st.markdown("### Compare an asking price")
    st.markdown(
        '<p class="section-note">Check how a seller’s price compares with this model estimate.</p>',
        unsafe_allow_html=True,
    )
    form_key = f"deal_form_{vehicle.lower()}_{location}"
    with st.form(form_key):
        asking = st.number_input(
            "Seller asking price (INR)",
            min_value=1,
            value=max(1, int(round(estimate["predicted"]))),
            step=10_000,
        )
        submitted = st.form_submit_button("Check this deal", width="stretch")
    deal_key = f"deal_result_{vehicle.lower()}"
    if submitted:
        try:
            result = classify_deal(float(asking), estimate)
        except ValueError as error:
            st.error(str(error))
        else:
            st.session_state[deal_key] = {
                **result,
                "asking_price": float(asking),
            }

    deal = st.session_state.get(deal_key)
    if not deal:
        return
    status_labels = {
        "FAIR DEAL": ("FAIR DEAL", "#087f78"),
        "HIGH PRICE": ("ABOVE FAIR PRICE", "#bd4545"),
        "LOW PRICE": ("BELOW FAIR PRICE", "#ad7412"),
    }
    label, color = status_labels[deal["status"]]
    st.markdown(
        f'<div class="surface-card"><div class="card-kicker">Deal check result</div>'
        f'<h3 style="color:{color};font-size:1.55rem;margin:.5rem 0">{label}</h3>'
        f'<p>{deal["explanation"]}</p></div>',
        unsafe_allow_html=True,
    )
    asking_column, fair_column, range_column = st.columns(3)
    asking_column.metric("Seller asking price", money(deal["asking_price"]))
    fair_column.metric("Predicted fair price", money(estimate["predicted"]))
    range_column.metric(
        "Difference from estimate",
        money(abs(float(deal["difference"]))),
        "Above" if deal["difference"] > 0 else "Below" if deal["difference"] < 0 else "At estimate",
    )
    st.caption(
        "A below-range price is not automatically a good deal. Inspect condition and verify "
        "documents, accident records and service history."
    )


def deal_checker_page(vehicle: str) -> None:
    show_hero(
        "Check the asking price",
        "Compare a seller's price with the estimate and its fair-price range.",
        f"AUTOVALUE  /  {vehicle.upper()} DEAL CHECK",
    )
    estimate = st.session_state.get(f"estimate_{vehicle.lower()}")
    if not estimate:
        st.info(f"Estimate a {vehicle.lower()} first to start the deal check.")
        st.button(
            "Go to price estimate",
            key="deal_to_prediction",
            type="primary",
            on_click=lambda: st.session_state.update({"page_navigation": "Price Prediction"}),
        )
        return

    minimum, fair, maximum = st.columns(3)
    minimum.metric("Fair range — low", money(estimate["minimum"]))
    fair.metric("Predicted fair price", money(estimate["predicted"]))
    maximum.metric("Fair range — high", money(estimate["maximum"]))
    render_deal_checker(vehicle, estimate, "dedicated")


def insights_page(vehicle: str) -> None:
    show_hero(
        "Understand the market data",
        f"Explore the cleaned {vehicle.lower()} records behind the AutoValue estimator.",
        f"AUTOVALUE  /  {vehicle.upper()} MARKET INSIGHTS",
    )
    data = data_or_message(vehicle)
    if data is None:
        sample_path = ROOT / "dataset" / "interface_sample.csv"
        if sample_path.is_file():
            st.caption(
                "The example below is synthetic and for interface testing only; it is never "
                "used for training, predictions, or market insights."
            )
            st.dataframe(pd.read_csv(sample_path), width="stretch", hide_index=True)
        return
    st.markdown(
        f'<div class="surface-card"><div class="card-kicker">Dataset overview</div>'
        f'<h3>{len(data):,} cleaned vehicle listings</h3>'
        f'<p>Prices are shown in Indian rupees. Charts describe associations in this dataset, '
        f'not guaranteed market behaviour.</p></div>',
        unsafe_allow_html=True,
    )
    st.markdown("### Price distribution")
    st.markdown(
        '<p class="section-note">See how listing prices are spread across the cleaned sample.</p>',
        unsafe_allow_html=True,
    )
    st.plotly_chart(price_distribution(data), width="stretch")

    st.markdown("### What affects the estimate?")
    st.markdown(
        '<p class="section-note">Compare prices by age or year, kilometres driven, and brand.</p>',
        unsafe_allow_html=True,
    )
    left, right = st.columns(2)
    if (
        ("year" in data and data["year"].notna().any())
        or ("age" in data and data["age"].notna().any())
    ):
        with left:
            st.plotly_chart(price_by_year(data), width="stretch")
    if "km_driven" in data and data["km_driven"].notna().any():
        with right:
            st.plotly_chart(price_by_distance(data), width="stretch")
    if "brand" in data and data["brand"].nunique() > 0:
        st.plotly_chart(brand_average(data), width="stretch")
    if "fuel" in data and data["fuel"].notna().any():
        st.markdown("### Fuel type comparison")
        st.plotly_chart(fuel_price(data), width="stretch")
    heatmap = correlation_heatmap(data)
    if heatmap is not None:
        st.markdown("### Numeric feature relationships")
        st.pyplot(heatmap, width="stretch")
    st.caption(
        "Charts describe the supplied dataset and do not establish that a feature causes a "
        "vehicle's price to change."
    )


def performance_page(vehicle: str) -> None:
    show_hero(
        "How the model performs",
        f"Review held-out test results for the {vehicle.lower()} estimator.",
        f"AUTOVALUE  /  {vehicle.upper()} MODEL REPORT",
    )
    artifact = artifact_or_message(vehicle)
    if artifact is None:
        return
    st.markdown(f"### Selected model: {artifact['model_name']}")
    st.caption(
        f"Validation MAE selected the model. The following metrics use a separate held-out "
        f"test split of {len(artifact['test_actual'])} records."
    )
    metrics = artifact["metrics"]
    first, second, third = st.columns(3)
    first.metric("MAE", money(metrics["mae"]))
    second.metric("RMSE", money(metrics["rmse"]))
    third.metric("R²", "Not available" if metrics["r2"] is None else f"{metrics['r2']:.3f}")
    explainers = st.columns(3)
    explainers[0].markdown(
        '<div class="surface-card"><div class="card-kicker">Typical error</div>'
        '<h3>MAE</h3><p>Average absolute difference between a test listing and its estimate. '
        'Lower is better; this value is in INR.</p></div>',
        unsafe_allow_html=True,
    )
    explainers[1].markdown(
        '<div class="surface-card"><div class="card-kicker">Large misses count more</div>'
        '<h3>RMSE</h3><p>Like MAE, but it penalizes larger errors more strongly. '
        'Lower is better; this value is in INR.</p></div>',
        unsafe_allow_html=True,
    )
    explainers[2].markdown(
        '<div class="surface-card"><div class="card-kicker">Fit on unseen records</div>'
        '<h3>R²</h3><p>Shows how much price variation the model explains. Closer to 1 is '
        'better; it can be negative or unavailable for small test samples.</p></div>',
        unsafe_allow_html=True,
    )

    st.markdown("### Validation model comparison")
    comparison = pd.DataFrame(artifact["validation_metrics"]).T
    comparison.index.name = "Model"
    st.dataframe(
        comparison.style.format(
            {"mae": "₹{:,.0f}", "rmse": "₹{:,.0f}", "r2": "{:.3f}"},
            na_rep="N/A",
        ),
        width="stretch",
    )
    st.plotly_chart(
        actual_vs_predicted(artifact["test_actual"], artifact["test_predicted"]),
        width="stretch",
    )
    st.markdown("### Feature importance")
    names = artifact.get("feature_importance_names", [])
    values = artifact.get("feature_importance_values", [])
    if names and values:
        st.plotly_chart(importance_chart(names, values), width="stretch")
        st.caption(
            "Importance indicates which encoded inputs influenced this fitted model most; "
            "it does not prove that a feature causes prices to change."
        )
    else:
        st.info("This model artifact does not provide a supported feature-importance measure.")
    st.caption(
        "These metrics are calculated from held-out test records, not invented or estimated "
        "from the training set."
    )


def main() -> None:
    apply_styles()
    with st.sidebar:
        st.markdown(
            '<div class="brand-lockup"><div class="brand-mark">A</div>'
            '<div><div class="brand-name">AutoValue</div>'
            '<div class="brand-tagline">Vehicle intelligence</div></div></div>',
            unsafe_allow_html=True,
        )
        st.markdown("---")
        vehicle = st.selectbox("Vehicle type", ("Car", "Bike"), key="vehicle_selector")
        st.markdown("#### Workspace")
        page = st.radio(
            "Navigate",
            ("Home", "Price Prediction", "Deal Checker", "Data Insights", "Model Performance"),
            label_visibility="collapsed",
            key="page_navigation",
        )
        st.divider()
        st.caption("Estimates are a starting point. Always inspect the vehicle and its documents.")

    if page == "Home":
        home_page(vehicle)
    elif page == "Price Prediction":
        prediction_page(vehicle)
    elif page == "Deal Checker":
        deal_checker_page(vehicle)
    elif page == "Data Insights":
        insights_page(vehicle)
    else:
        performance_page(vehicle)


if __name__ == "__main__":
    main()
