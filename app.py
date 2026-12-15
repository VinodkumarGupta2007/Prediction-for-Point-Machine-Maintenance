# =============================================================================
# Point Machine Failure Predictor: Streamlit app
# An engineer enters point machine readings and gets:
#   predicted Y (failure within 7 days: Yes/No), failure probability, risk band.
#
# Needs in the same folder: point_machine_model.joblib (saved by the test script)
# Run:  streamlit run app.py
# =============================================================================
import datetime as dt

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Point Machine Failure Predictor", page_icon="🚦", layout="wide")


# ---------- 1. Load the trained model once (cached) ----------
@st.cache_resource
def load_model():
    saved = joblib.load("point_machine_model.joblib")
    return saved["model"], saved["threshold"], saved["features"]


model, THRESHOLD, FEATURES = load_model()
HIGH = 0.60  # probability above which the risk is HIGH


# ---------- 2. Same cleaning as in training ----------
def prepare(df):
    df = df.copy()
    glitch = (df["Peak_Current_A"] == 0) | (df["Peak_Current_A"] > 20)
    df.loc[glitch, "Peak_Current_A"] = np.nan
    df["Month"] = pd.to_datetime(df["Date_Time"]).dt.month
    return df[FEATURES]


def season_of(month):
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5, 6):
        return "Summer"
    if month in (7, 8, 9):
        return "Monsoon"
    return "Post-Monsoon"


def risk_band(p):
    if p >= HIGH:
        return "HIGH", "Inspect within 24 hours; consider taking a block."
    if p >= THRESHOLD:
        return "MEDIUM", "Inspect at the next available maintenance block."
    return "LOW", "No extra action; continue routine maintenance."


def warning_signs(r):
    """Plain-language reasons an engineer can check on site."""
    signs = []
    if r["Peak_Current_A"] > 5.0:
        signs.append(f"High peak motor current ({r['Peak_Current_A']} A; typical about 4 A)")
    if r["Operation_Time_s"] > 4.0:
        signs.append(f"Slow throw ({r['Operation_Time_s']} s; typical about 3.5 s)")
    if r["Detection_Contact_Resistance_mOhm"] > 65:
        signs.append(f"High detection contact resistance ({r['Detection_Contact_Resistance_mOhm']} mΩ)")
    if r["Lubrication_Status"] == "Dry":
        signs.append("Slide chairs reported dry: lubricate")
    if r["Obstruction_Detected"] == "Yes":
        signs.append("Obstruction reported at the switch: clear ballast or debris")
    if r["Days_Since_Maintenance"] > 90:
        signs.append(f"{r['Days_Since_Maintenance']} days since last maintenance")
    if r["Supply_Voltage_V"] < 102:
        signs.append(f"Low supply voltage ({r['Supply_Voltage_V']} V; nominal 110 V)")
    return signs


# ---------- 3. Page header and sidebar ----------
st.title("🚦 Point Machine Failure Predictor")
st.caption("Predicts whether a point machine will fail within the next 7 days. "
           "Model: Random Forest trained on synthetic point machine data (course project).")

with st.sidebar:
    st.header("About the model")
    st.write(f"**Target (Y):** failure within 7 days")
    st.write(f"**Decision threshold:** {THRESHOLD:.2f}  \n(chosen so that a missed failure "
             f"costs 10× a false alarm)")
    st.write(f"**Risk bands:**  \nHIGH ≥ {HIGH:.0%}  \nMEDIUM {THRESHOLD:.0%}–{HIGH:.0%}  \n"
             f"LOW < {THRESHOLD:.0%}")
    st.warning("Decision support only. The engineer makes the final call.")

tab1, tab2 = st.tabs(["Single machine", "Batch (upload Excel)"])

# ---------- 4. Single machine form ----------
with tab1:
    with st.form("readings"):
        c1, c2, c3, c4 = st.columns(4)

        with c1:
            st.subheader("Machine")
            station = st.selectbox("Station code", ["NDLS", "GZB", "ALJN", "TDL", "CNB", "PRYJ", "DDU", "MGS"])
            mtype = st.selectbox("Machine type", ["Electric (IRS 143 mm)", "Electro-Hydraulic Clamp Lock"])
            age = st.slider("Machine age (years)", 1, 25, 10)
            direction = st.radio("Throw direction", ["Normal to Reverse", "Reverse to Normal"])

        with c2:
            st.subheader("Conditions")
            op_date = st.date_input("Date of operation", dt.date.today())
            temp = st.number_input("Ambient temperature (°C)", -5.0, 55.0, 28.0, 0.5)
            hum = st.number_input("Humidity (%)", 0.0, 100.0, 60.0, 1.0)
            rain = st.radio("Rainfall now?", ["No", "Yes"], horizontal=True)
            traffic = st.number_input("Train movements per day", 0, 400, 150, 5)

        with c3:
            st.subheader("Maintenance")
            dsm = st.number_input("Days since last maintenance", 0, 365, 45, 1)
            ops = st.number_input("Operations since maintenance", 0, 100000, 7000, 100)
            lub = st.radio("Lubrication status", ["Good", "Dry"], horizontal=True)
            obst = st.radio("Obstruction detected?", ["No", "Yes"], horizontal=True)

        with c4:
            st.subheader("Sensor readings")
            volt = st.number_input("Supply voltage (V)", 80.0, 130.0, 110.0, 0.5)
            peak = st.number_input("Peak motor current (A)", 0.0, 40.0, 4.0, 0.1)
            avg = st.number_input("Average motor current (A)", 0.0, 20.0, 2.5, 0.1)
            optime = st.number_input("Throw (operation) time (s)", 0.0, 15.0, 3.5, 0.05)
            cres = st.number_input("Detection contact resistance (mΩ)", 0.0, 200.0, 55.0, 0.5)

        submitted = st.form_submit_button("Predict failure risk", type="primary")

    if submitted:
        row = {
            "Date_Time": pd.Timestamp(op_date), "Station_Code": station, "Machine_Type": mtype,
            "Machine_Age_Years": age, "Throw_Direction": direction, "Season": season_of(op_date.month),
            "Ambient_Temp_C": temp, "Humidity_Pct": hum, "Rainfall": rain,
            "Train_Movements_Per_Day": traffic, "Days_Since_Maintenance": dsm,
            "Operations_Since_Maintenance": ops, "Lubrication_Status": lub,
            "Obstruction_Detected": obst, "Supply_Voltage_V": volt, "Peak_Current_A": peak,
            "Avg_Current_A": avg, "Operation_Time_s": optime,
            "Detection_Contact_Resistance_mOhm": cres,
        }
        X_one = prepare(pd.DataFrame([row]))
        prob = float(model.predict_proba(X_one)[0, 1])
        y_pred = "Yes" if prob >= THRESHOLD else "No"
        band, action = risk_band(prob)

        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted Y: failure within 7 days?", y_pred)
        m2.metric("Failure probability", f"{prob:.0%}")
        m3.metric("Risk band", band)
        st.progress(min(prob, 1.0))

        msg = f"**{band} risk.** {action}"
        if band == "HIGH":
            st.error(msg)
        elif band == "MEDIUM":
            st.warning(msg)
        else:
            st.success(msg)

        if peak == 0 or peak > 20:
            st.info("Peak current looks like a sensor glitch (0 A or above 20 A). "
                    "The model ignored it and used a typical value instead. Check the sensor.")

        signs = warning_signs(row)
        st.subheader("Warning signs to check on site")
        if signs:
            for s in signs:
                st.write("• " + s)
        else:
            st.write("No readings outside normal range.")

# ---------- 5. Batch prediction from an Excel file ----------
with tab2:
    st.write("Upload an Excel file with the same columns as the training data "
             "(e.g. New_Point_Machine_Operations.xlsx). Y is not needed.")
    up = st.file_uploader("Excel file", type=["xlsx"])
    if up is not None:
        data = pd.read_excel(up)
        missing = [c for c in FEATURES if c not in data.columns and c != "Month"]
        if missing or "Date_Time" not in data.columns:
            st.error(f"Missing columns: {missing or ['Date_Time']}")
        else:
            prob = model.predict_proba(prepare(data))[:, 1]
            data["Failure_Probability"] = prob.round(3)
            data["Predicted_Y_Failure_7_Days"] = np.where(prob >= THRESHOLD, "Yes", "No")
            data["Risk_Band"] = [risk_band(p)[0] for p in prob]
            data = data.sort_values("Failure_Probability", ascending=False)

            k1, k2, k3 = st.columns(3)
            k1.metric("Operations scored", len(data))
            k2.metric("Predicted failures (Y = Yes)", int((data["Predicted_Y_Failure_7_Days"] == "Yes").sum()))
            k3.metric("HIGH risk", int((data["Risk_Band"] == "HIGH").sum()))

            cols = ["Operation_ID", "Station_Code", "Point_Machine_ID", "Failure_Probability",
                    "Predicted_Y_Failure_7_Days", "Risk_Band"]
            st.dataframe(data[[c for c in cols if c in data.columns]], use_container_width=True)
            st.download_button("Download predictions (CSV)", data.to_csv(index=False).encode("utf-8"),
                               "point_machine_predictions.csv", "text/csv")
