import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(page_title="Company Forecast", layout="wide")

st.title("📈 Company Sales Forecast")

company_dict = {
    1: "TechCorp",
    2: "FashionHub",
    3: "AgroPlus",
    4: "AutoTrade"
}

MODEL_PATH = "sales_model.pkl"

if not Path(MODEL_PATH).exists():
    st.error("model.pkl табылган жок ❌")
    st.stop()

model = joblib.load(MODEL_PATH)

FEATURES = [
    "company_id",
    "month",
    "marketing_budget",
    "inflation",
    "season_index",
    "competitor_index",
]

st.subheader("🔮 Single Prediction")

col1, col2 = st.columns(2)

with col1:
    company_id = st.number_input("company_id", 1, step=1)
    month = st.slider("month", 1, 12, 6)
    marketing_budget = st.number_input("marketing_budget", value=100000)

with col2:
    inflation = st.number_input("inflation", value=0.08)
    season_index = st.number_input("season_index", value=1.0)
    competitor_index = st.number_input("competitor_index", value=1.0)

if st.button("Predict"):
    input_df = pd.DataFrame([[
        company_id,
        month,
        marketing_budget,
        inflation,
        season_index,
        competitor_index
    ]], columns=FEATURES)

    pred = model.predict(input_df)[0]

    company_name = company_dict.get(company_id, f"Компания {company_id}")

    st.success(f"{company_name} - Predicted sales: {pred:,.0f}")

st.subheader("🏆 Ranking from CSV")

file = st.file_uploader("Upload CSV", type=["csv"])

if file:
    df = pd.read_csv(file)

    if not all(col in df.columns for col in FEATURES):
        st.error("CSV ичинде керектүү колонкалар жок ❌")
        st.stop()

    if st.button("Generate Ranking"):
        preds = model.predict(df[FEATURES])
        df["predicted_sales"] = preds

        ranking = (
            df.groupby("company_id")["predicted_sales"]
            .sum()
            .reset_index()
        )

        ranking["company_name"] = ranking["company_id"].map(lambda x: company_dict.get(x, f"Компания {x}"))
        ranking = ranking.sort_values("predicted_sales", ascending=False)

        st.dataframe(ranking[["company_name", "predicted_sales"]], use_container_width=True)
        st.bar_chart(ranking.set_index("company_name"))