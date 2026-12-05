import matplotlib.pyplot as plt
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

st.title("Predictive Maintenance with Explainable AI")
st.caption("Trained on the synthetic AI4I 2020 dataset. For demonstration only.")

machine_type = st.selectbox("Machine type", ["L", "M", "H"])
air = st.slider("Air temperature [K]", 295.0, 305.0, 300.0, 0.1)
process = st.slider("Process temperature [K]", 305.0, 314.0, 310.0, 0.1)
speed = st.slider("Rotational speed [rpm]", 1150, 2900, 1500)
torque = st.slider("Torque [Nm]", 3.0, 77.0, 40.0, 0.1)
wear = st.slider("Tool wear [min]", 0, 255, 100)

row = add_features(pd.DataFrame([{
    "Type": {"L": 0, "M": 1, "H": 2}[machine_type],
    "Air temperature [K]": air,
    "Process temperature [K]": process,
    "Rotational speed [rpm]": speed,
    "Torque [Nm]": torque,
    "Tool wear [min]": wear,
}]))

level = st.sidebar.slider("Alert level (%)", 10, 90, 50,
                          help="Lower catches more failures but may raise more false alarms") / 100
risk = model.predict_proba(row)[0, 1]
st.metric("Model failure score", f"{risk * 100:.1f}%")
if risk >= level:
    st.error("Failure predicted. Inspect this machine.")
else:
    st.success("No failure predicted.")

st.subheader("Why? (red raises the score, blue lowers it)")
shap.plots.waterfall(explainer(row)[0], show=False)
st.pyplot(plt.gcf())
plt.close()

shap_row = explainer(row)[0]

# Extra 1: what to check
st.subheader("What to check")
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
if risk >= level and top:
    for item in top:
        st.write("- " + item)
    st.caption("Suggestions based on model explanations, not a confirmed diagnosis.")
else:
    st.write("No specific check suggested.")

# Extra 2: what-if testing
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

# Extra 3: priority list for many machines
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

# Extra 4: download a report for the machine entered at the top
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

# Extra 5: smallest single change that brings the score below the alert level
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

# Extra 6: most similar records in the dataset
st.subheader("Similar records in the dataset")


@st.cache_data
def load_records():
    return pd.read_csv("ai4i2020.csv")


records = load_records()
number_cols = ["Air temperature [K]", "Process temperature [K]",
               "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
gap = (records[number_cols] - row[number_cols].iloc[0]) / records[number_cols].std()
distance = (gap ** 2).sum(axis=1)
distance = distance[records["Type"] == machine_type]
similar = records.loc[distance.nsmallest(10).index]
st.write(f"{int(similar['Machine failure'].sum())} of the 10 most similar records failed.")
st.dataframe(similar[["Product ID"] + number_cols + ["Machine failure"]])

# Extra 7: machine health score
st.header("Machine health score")
health = (1 - risk) * 100
st.metric("Health score (100 - failure score)", f"{health:.0f} / 100")
st.progress(int(round(health)))


# Extra 8: anomaly detector, trained only on normal records
@st.cache_resource
def train_detector():
    from sklearn.ensemble import IsolationForest
    data = load_records()
    normal = data[data["Machine failure"] == 0][number_cols]
    return IsolationForest(contamination=0.02, random_state=42).fit(normal)


st.header("Anomaly detector")
unusual = train_detector().predict(row[number_cols])[0] == -1
if unusual:
    st.warning("These readings are unusual compared with normal records.")
else:
    st.success("These readings look similar to normal records.")

# Extra 9: rule-based maintenance advisor
st.header("Maintenance advisor")
if risk >= level:
    st.error("Priority: HIGH. Inspect before further use.")
    for item in top:
        st.write("- Check: " + item)
elif unusual or wear >= 200:
    st.warning("Priority: MEDIUM. Plan an inspection.")
    if wear >= 200:
        st.write("- Tool wear is high. Consider replacing the tool.")
    if unusual:
        st.write("- Verify the sensor readings and operating settings.")
else:
    st.success("Priority: LOW. Continue routine monitoring.")

# Extra 10: tool life estimate (not a true RUL model)
st.header("Remaining tool life (estimate)")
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

# Alarm beep when failure is predicted
import numpy as np

sound_on = st.sidebar.checkbox("Alarm sound", value=True)
if risk >= level and sound_on:
    rate = 22050
    t = np.linspace(0, 0.25, int(rate * 0.25), False)
    beep = 0.5 * np.sin(2 * np.pi * 880 * t)
    silence = np.zeros(int(rate * 0.15))
    alarm = np.concatenate([beep, silence, beep, silence, beep])
    st.sidebar.audio(alarm, sample_rate=rate, autoplay=True)

# Hide the audio player (the sound still plays)
st.markdown('<style>[data-testid="stAudio"] {display: none;}</style>',
            unsafe_allow_html=True)
