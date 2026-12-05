import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split


def add_features(data):
    data = data.copy()
    data["Temp difference"] = data["Process temperature [K]"] - data["Air temperature [K]"]
    data["Power"] = data["Torque [Nm]"] * data["Rotational speed [rpm]"] * 2 * 3.14159 / 60
    data["Strain"] = data["Tool wear [min]"] * data["Torque [Nm]"]
    return data


st.set_page_config(page_title="Predictive Maintenance", page_icon="⚙️", layout="wide")


@st.cache_resource
def train_model():
    df = pd.read_csv("ai4i2020.csv")
    X = df.drop(columns=["UDI", "Product ID", "Machine failure",
                         "TWF", "HDF", "PWF", "OSF", "RNF"])
    X["Type"] = X["Type"].map({"L": 0, "M": 1, "H": 2})
    y = df["Machine failure"]
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    model = GradientBoostingClassifier(random_state=42)
    model.fit(add_features(X_train), y_train)
    return model, shap.TreeExplainer(model)


model, explainer = train_model()

st.title("⚙️ Predictive Maintenance Dashboard")
st.caption("Failure prediction with Explainable AI | Synthetic AI4I 2020 data | Demonstration only")

# Inputs in the sidebar
st.sidebar.header("Machine readings")
machine_type = st.sidebar.selectbox("Machine type", ["L", "M", "H"])
air = st.sidebar.slider("Air temperature [K]", 295.0, 305.0, 300.0, 0.1)
process = st.sidebar.slider("Process temperature [K]", 305.0, 314.0, 310.0, 0.1)
speed = st.sidebar.slider("Rotational speed [rpm]", 1150, 2900, 1500)
torque = st.sidebar.slider("Torque [Nm]", 3.0, 77.0, 40.0, 0.1)
wear = st.sidebar.slider("Tool wear [min]", 0, 255, 100)
st.sidebar.header("Alert settings")
level = st.sidebar.slider("Alert level (%)", 10, 90, 50,
                          help="Lower catches more failures but may raise more false alarms") / 100
sound_on = st.sidebar.checkbox("Alarm sound", value=True)

row = add_features(pd.DataFrame([{
    "Type": {"L": 0, "M": 1, "H": 2}[machine_type],
    "Air temperature [K]": air,
    "Process temperature [K]": process,
    "Rotational speed [rpm]": speed,
    "Torque [Nm]": torque,
    "Tool wear [min]": wear,
}]))

risk = model.predict_proba(row)[0, 1]
shap_row = explainer(row)[0]

hints = {
    "Tool wear [min]": "Tool condition",
    "Rotational speed [rpm]": "Speed setting",
    "Torque [Nm]": "Load on the machine",
    "Temp difference": "Cooling and heat removal",
    "Power": "Power (speed and load together)",
    "Strain": "Load on a worn tool",
}
reasons = sorted(zip(row.columns, shap_row.values), key=lambda x: x[1], reverse=True)
top = [hints[name] for name, value in reasons if value > 0.5 and name in hints][:3]
number_cols = ["Air temperature [K]", "Process temperature [K]",
               "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]


@st.cache_data
def load_records():
    return pd.read_csv("ai4i2020.csv")


@st.cache_resource
def train_detector():
    from sklearn.ensemble import IsolationForest
    data = load_records()
    normal = data[data["Machine failure"] == 0][number_cols]
    return IsolationForest(contamination=0.02, random_state=42).fit(normal)


unusual = train_detector().predict(row[number_cols])[0] == -1
priority = "HIGH" if risk >= level else "MEDIUM" if unusual or wear >= 200 else "LOW"

# Summary shown above all tabs
c1, c2, c3, c4 = st.columns(4)
c1.metric("Failure score", f"{risk * 100:.1f}%")
c2.metric("Health score", f"{(1 - risk) * 100:.0f} / 100")
c3.metric("Priority", priority)
c4.metric("Readings", "Unusual" if unusual else "Typical")
if risk >= level:
    st.error("Failure predicted. Inspect this machine.")
else:
    st.success("No failure predicted.")

# Alarm beep; the player itself is hidden
if risk >= level and sound_on:
    rate = 22050
    t = np.linspace(0, 0.25, int(rate * 0.25), False)
    beep = 0.5 * np.sin(2 * np.pi * 880 * t)
    silence = np.zeros(int(rate * 0.15))
    st.audio(np.concatenate([beep, silence, beep, silence, beep]),
             sample_rate=rate, autoplay=True)
st.markdown('<style>[data-testid="stAudio"] {display: none;}</style>',
            unsafe_allow_html=True)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["🔍 Prediction", "🧪 What-if", "🛠️ Maintenance",
                                            "📄 Reports", "📡 Live monitor", "💰 Planner"])

with tab1:
    st.subheader("Why? (red raises the score, blue lowers it)")
    shap.plots.waterfall(shap_row, show=False)
    st.pyplot(plt.gcf())
    plt.close()

    records = load_records()
    gap = (records[number_cols] - row[number_cols].iloc[0]) / records[number_cols].std()
    distance = (gap ** 2).sum(axis=1)
    distance = distance[records["Type"] == machine_type]
    similar = records.loc[distance.nsmallest(10).index]
    st.write(f"{int(similar['Machine failure'].sum())} of the 10 most similar records failed.")
    st.dataframe(similar[["Product ID"] + number_cols + ["Machine failure"]])

with tab2:
    st.subheader("What if we change something?")
    new_speed = st.slider("New speed [rpm]", 1150, 2900, speed)
    new_torque = st.slider("New torque [Nm]", 3.0, 77.0, torque, 0.1)
    new_wear = st.slider("New tool wear [min] (0 = new tool)", 0, 255, wear)
    changed = row.copy()
    changed["Rotational speed [rpm]"] = new_speed
    changed["Torque [Nm]"] = new_torque
    changed["Tool wear [min]"] = new_wear
    new_risk = model.predict_proba(add_features(changed))[0, 1]
    st.metric("New failure score", f"{new_risk * 100:.1f}%",
              f"{(new_risk - risk) * 100:+.1f} points", delta_color="inverse")
    st.subheader("How could the score go below the alert level?")
    if risk < level:
        st.write("The score is already below the alert level.")
    else:
        options = {
            "Rotational speed [rpm]": (range(1150, 2901, 10), 1750),
            "Torque [Nm]": ([x / 2 for x in range(6, 155)], 74),
            "Tool wear [min]": (range(0, 256, 5), 255),
        }
        found = False
        for name, (values, span) in options.items():
            current = float(row[name].iloc[0])
            for value in sorted(values, key=lambda v: abs(v - current)):
                trial = row.copy()
                trial[name] = value
                score = model.predict_proba(add_features(trial))[0, 1]
                if score < level:
                    st.write(f"- Change {name} from {current:g} to {value:g}: score {score * 100:.1f}%")
                    found = True
                    break
        if not found:
            st.write("No single change was enough.")
        st.caption("Model simulation only, not an instruction for a real machine.")

with tab3:
    st.subheader("Maintenance advisor")
    if priority == "HIGH":
        st.error("Priority: HIGH. Inspect before further use.")
        for item in top:
            st.write("- Check: " + item)
        st.caption("Suggestions based on model explanations, not a confirmed diagnosis.")
    elif priority == "MEDIUM":
        st.warning("Priority: MEDIUM. Plan an inspection.")
        if wear >= 200:
            st.write("- Tool wear is high. Consider replacing the tool.")
        if unusual:
            st.write("- Verify the sensor readings and operating settings.")
    else:
        st.success("Priority: LOW. Continue routine monitoring.")
    st.subheader("Remaining tool life (estimate)")
    limit = None
    for value in range(wear, 256):
        trial = row.copy()
        trial["Tool wear [min]"] = value
        if value >= 200 or model.predict_proba(add_features(trial))[0, 1] >= level:
            limit = value
            break
    st.metric("Tool-wear minutes left", max(limit - wear, 0) if limit is not None else 0)
    st.caption("Minutes until tool wear reaches 200 or the model raises an alert, "
               "with other readings unchanged. Not a trained RUL model.")

with tab4:
    st.subheader("Which machine to check first?")
    upload = st.file_uploader("Upload a CSV with the same columns as the dataset", type="csv")
    if upload is not None:
        cols = ["Type", "Air temperature [K]", "Process temperature [K]",
                "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
        try:
            data = pd.read_csv(upload)
            inputs = data[cols].copy()
            inputs["Type"] = inputs["Type"].map({"L": 0, "M": 1, "H": 2})
            data["Failure score %"] = (model.predict_proba(add_features(inputs))[:, 1] * 100).round(1)
            shown = [c for c in ["Product ID"] if c in data.columns] + cols + ["Failure score %"]
            st.dataframe(data.sort_values("Failure score %", ascending=False)[shown].head(20))
        except (KeyError, ValueError, TypeError):
            st.error("The file needs these columns with valid values: " + ", ".join(cols))

    st.subheader("Report for the current machine")
    report = "\n".join([
        "MACHINE CHECK REPORT (demo, synthetic training data)",
        f"Type: {machine_type}",
        f"Air temperature [K]: {air:.1f}",
        f"Process temperature [K]: {process:.1f}",
        f"Rotational speed [rpm]: {speed}",
        f"Torque [Nm]: {torque:.1f}",
        f"Tool wear [min]: {wear}",
        f"Model failure score: {risk * 100:.1f}%",
        f"Alert level: {level * 100:.0f}%",
        "Result: " + ("Failure predicted" if risk >= level else "No failure predicted"),
        "Suggested checks: " + (", ".join(top) if risk >= level and top else "none"),
    ])
    st.download_button("Download report", report, file_name="machine_report.txt")

with tab5:
    st.subheader("Live monitor (simulated readings)")
    st.caption("Starts from the sidebar readings, then slowly raises torque and tool wear "
               "and lowers speed. These are not real sensor values.")
    if st.button("Start simulation"):
        status, chart, sound = st.empty(), st.empty(), st.empty()
        rng = np.random.default_rng()
        history, alarmed = [], False
        for step in range(30):
            live = row.copy()
            live["Torque [Nm]"] = min(torque + step * 0.9 + rng.normal(0, 0.8), 77.0)
            live["Rotational speed [rpm]"] = max(speed - step * 7 + rng.normal(0, 10), 1150)
            live["Tool wear [min]"] = min(wear + step * 3, 255)
            live = add_features(live)
            score = float(model.predict_proba(live)[0, 1])
            history.append(score * 100)
            message = (f"Step {step + 1}/30 | Torque {live['Torque [Nm]'].iloc[0]:.1f} Nm | "
                       f"Speed {live['Rotational speed [rpm]'].iloc[0]:.0f} rpm | "
                       f"Tool wear {live['Tool wear [min]'].iloc[0]:.0f} min | "
                       f"Failure score {score * 100:.1f}%")
            if score >= level:
                status.error(message)
                if sound_on and not alarmed:
                    wave = 0.5 * np.sin(2 * np.pi * 988 * np.linspace(0, 0.8, 17640, False))
                    sound.audio(wave, sample_rate=22050, autoplay=True)
                    alarmed = True
            else:
                status.success(message)
            chart.line_chart(pd.DataFrame({"Failure score %": history}))
            time.sleep(0.5)

with tab6:
    st.subheader("Maintenance planner: which machine first?")
    st.caption("10 sample machines taken from test records the model did not train on. "
               "Costs are assumed values that you can change.")
    failure_cost = st.number_input("Assumed cost of one failure (Rs)", 1000, 1000000, 50000, 1000)
    check_cost = st.number_input("Assumed cost of one inspection (Rs)", 100, 100000, 2000, 100)
    records = load_records()
    _, test_part = train_test_split(records, test_size=0.2,
                                    stratify=records["Machine failure"], random_state=42)
    failed = test_part[test_part["Machine failure"] == 1].sample(3, random_state=1)
    normal = test_part[test_part["Machine failure"] == 0].sample(7, random_state=1)
    plan = pd.concat([failed, normal])
    inputs = plan[["Type"] + number_cols].copy()
    inputs["Type"] = inputs["Type"].map({"L": 0, "M": 1, "H": 2})
    chance = model.predict_proba(add_features(inputs))[:, 1]
    table = pd.DataFrame({
        "Product ID": plan["Product ID"].values,
        "Failure score %": (chance * 100).round(1),
        "Expected failure cost (Rs)": (chance * failure_cost).round(0),
    }).sort_values("Expected failure cost (Rs)", ascending=False)
    table["Action"] = np.where(table["Expected failure cost (Rs)"] > check_cost,
                               "Inspect", "Keep monitoring")
    table.insert(0, "Order", range(1, len(table) + 1))
    st.dataframe(table, hide_index=True)
    st.write(f"Machines to inspect: {int((table['Action'] == 'Inspect').sum())} of {len(table)}")
    st.caption("Simple rule: inspect if failure score x failure cost is more than inspection cost. "
               "The model score is not a calibrated probability. The sample deliberately "
               "includes 3 failed records for the demo.")

# Help assistant (rule-based)
st.divider()
st.subheader("💬 Help Assistant")
question = st.text_input("Ask about: why, solution, shap, health, unusual, priority, "
                         "tool, model, dataset, accuracy, limitations")

if question:
    words = question.lower().replace("?", " ").split()
    checks = ", ".join(top) if risk >= level and top else "no specific item"
    answers = {
        "shap": "SHAP shows how much each reading pushed the prediction up or down.",
        "health": f"Health score is {(1 - risk) * 100:.0f}/100 (100 minus failure score).",
        "unusual": "These readings are unusual." if unusual else "These readings look typical.",
        "why": f"Failure score is {risk * 100:.1f}%. Areas pointed to: {checks}.",
        "solution": (f"Ask a technician to inspect. Check: {checks}."
                     if risk >= level else "Continue routine monitoring."),
        "priority": f"Priority is {priority}.",
        "tool": f"Current tool wear is {wear} minutes.",
        "model": "The failure model is Gradient Boosting.",
        "dataset": "AI4I 2020, a synthetic dataset with 10,000 records.",
        "accuracy": "On 2,000 test records: precision 100%, recall 79.4%, F1 88.5%.",
        "limitations": "Synthetic data, no live sensors, and no trained RUL model.",
    }
    found = [text for key, text in answers.items() if key in words]
    if found:
        for text in found:
            st.info(text)
    else:
        st.info("Please type one of the topic words shown above.")
