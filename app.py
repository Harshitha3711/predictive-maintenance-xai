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

risk = model.predict_proba(row)[0, 1]
st.metric("Model failure score", f"{risk * 100:.1f}%")
if risk >= 0.5:
    st.error("Failure predicted. Inspect this machine.")
else:
    st.success("No failure predicted.")

st.subheader("Why? (red raises the score, blue lowers it)")
shap.plots.waterfall(explainer(row)[0], show=False)
st.pyplot(plt.gcf())
plt.close()
