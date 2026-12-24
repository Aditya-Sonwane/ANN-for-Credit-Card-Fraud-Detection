import io
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src import config
from src.features import REQUIRED_COLUMNS, hour_of_day
from src.predict import load_model, load_threshold, score_transactions

MAX_ROWS_SHOWN = 100

st.set_page_config(page_title="Fraud Checker", page_icon="💳", layout="centered")


@st.cache_resource
def get_model():
    return load_model(), load_threshold()


@st.cache_data
def sample_csv():
    return pd.read_csv(config.SAMPLE_PATH).drop(columns="Class").to_csv(index=False)


@st.cache_data(show_spinner="Checking your transactions...")
def run_check(file_bytes):
    model, threshold = get_model()
    try:
        data = pd.read_csv(io.BytesIO(file_bytes))
    except Exception:
        return {"error": "This file could not be read. Please upload a valid CSV file."}

    missing = [c for c in REQUIRED_COLUMNS if c not in data.columns]
    if missing:
        shown = ", ".join(missing[:5]) + (" ..." if len(missing) > 5 else "")
        return {"error": f"Your file is missing these columns: {shown}"}

    values = data[REQUIRED_COLUMNS].apply(pd.to_numeric, errors="coerce")
    valid = values.notna().all(axis=1)
    if not valid.any():
        return {"error": "No usable rows were found. Please check that the values are numbers."}

    data[REQUIRED_COLUMNS] = values                      # from here on every column the app uses is numeric
    risk = score_transactions(model, data[valid])
    return {"data": data[valid], "risk": risk, "suspicious": risk >= threshold, "skipped": int((~valid).sum())}


def clock(seconds):
    hours = hour_of_day(seconds)
    return f"{int(hours):02d}:{int((hours % 1) * 60):02d}"


st.title("💳 Fraud Checker")
st.write("Upload your credit card transactions and find the ones that look suspicious.")

try:
    get_model()
except (FileNotFoundError, OSError):
    st.error("The fraud model is not trained yet. Run `python -m src.train` first.")
    st.stop()

uploaded = st.file_uploader("Upload a CSV file", type="csv")
st.caption("The file needs the columns Time, V1 to V28 and Amount.")
st.download_button("Download a sample file to try", sample_csv(), file_name="sample_transactions.csv", mime="text/csv")

if uploaded is None:
    st.stop()

result = run_check(uploaded.getvalue())
if "error" in result:
    st.error(result["error"])
    st.stop()

data, risk, flagged = result["data"], result["risk"], result["suspicious"]
if result["skipped"]:
    skipped = result["skipped"]
    st.warning(f"{skipped:,} {'row' if skipped == 1 else 'rows'} with missing or invalid values {'was' if skipped == 1 else 'were'} skipped.")

st.divider()
checked, suspicious, at_risk = st.columns(3)
checked.metric("Transactions checked", f"{len(data):,}")
suspicious.metric("Suspicious", f"{int(flagged.sum()):,}")
at_risk.metric("Amount at risk", f"${data.loc[flagged, 'Amount'].sum():,.0f}")

if not flagged.any():
    st.success("No suspicious transactions found.")
else:
    st.subheader("Suspicious transactions")
    table = pd.DataFrame({
        "Row": data.index[flagged] + 1,
        "Amount ($)": data.loc[flagged, "Amount"].values,
        "Time of day": [clock(t) for t in data.loc[flagged, "Time"]],
        "Fraud risk": risk[flagged] * 100,
    }).sort_values("Fraud risk", ascending=False)
    st.dataframe(
        table.head(MAX_ROWS_SHOWN), hide_index=True,
        column_config={
            "Amount ($)": st.column_config.NumberColumn(format="%.2f"),
            "Fraud risk": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f%%"),
        },
    )
    if len(table) > MAX_ROWS_SHOWN:
        st.caption(f"Showing the {MAX_ROWS_SHOWN} highest-risk transactions. Download the results to see all {len(table):,}.")

full = data.copy()
full["fraud_risk_percent"] = (risk * 100).round(1)
full["suspicious"] = ["yes" if f else "no" for f in flagged]
st.download_button("Download results (CSV)", full.to_csv(index=False), file_name="fraud_check_results.csv", mime="text/csv")
