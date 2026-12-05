import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from pathlib import Path

# ------------------------------------------------------------
# Hydroponic Green Roofs for Public Transportation
# Educational prototype using a clearly labelled synthetic dataset.
# It is NOT validated field evidence or an engineering safety assessment.
# ------------------------------------------------------------

st.set_page_config(
    page_title="Green Roof AI Prototype",
    page_icon="🌱",
    layout="wide",
)

DATA_PATH = Path(__file__).parent / "data" / "environment_data_demo.csv"

@st.cache_data
def load_demo_data():
    return pd.read_csv(DATA_PATH)

@st.cache_resource
def train_demo_models(data):
    """Fit simple linear-regression models using NumPy (no sklearn required)."""
    feature_cols = [
        "ambient_temp_c",
        "solar_radiation_w_m2",
        "relative_humidity_pct",
        "wind_speed_m_s",
        "vegetation_coverage_pct",
        "water_level_pct",
    ]
    X = data[feature_cols].to_numpy(dtype=float)
    X_design = np.column_stack([np.ones(len(X)), X])

    def fit(y):
        # Least-squares linear regression.
        coeffs, *_ = np.linalg.lstsq(X_design, y.to_numpy(dtype=float), rcond=None)
        return coeffs

    bare_coeffs = fit(data["bare_roof_temp_c_demo"])
    green_coeffs = fit(data["green_roof_temp_c_demo"])
    return feature_cols, bare_coeffs, green_coeffs

def predict(features, coeffs):
    vector = np.array([1.0] + [float(features[k]) for k in [
        "ambient_temp_c",
        "solar_radiation_w_m2",
        "relative_humidity_pct",
        "wind_speed_m_s",
        "vegetation_coverage_pct",
        "water_level_pct",
    ]])
    return float(vector @ coeffs)

data = load_demo_data()
feature_cols, bare_model, green_model = train_demo_models(data)

st.title("🌱 AI-Optimised Hydroponic Green Roofs")
st.subheader("A data-driven concept for managing heat on public transportation")
st.info(
    "Prototype notice: this app uses a synthetic demonstration dataset created for learning. "
    "Its estimates illustrate how a model could work; they are not measured temperatures, "
    "proven cooling results, or a validated prediction for a real bus."
)

with st.sidebar:
    st.header("Scenario inputs")
    st.caption("Adjust the environmental and roof-design conditions.")
    ambient = st.slider("Ambient air temperature (°C)", 25.0, 42.0, 34.0, 0.5)
    solar = st.slider("Solar radiation (W/m²)", 150, 1000, 650, 10)
    humidity = st.slider("Relative humidity (%)", 25, 85, 55, 1)
    wind = st.slider("Wind speed (m/s)", 0.2, 5.5, 2.0, 0.1)
    coverage = st.slider("Vegetation coverage (%)", 0, 100, 80, 5)
    water = st.slider("Hydroponic water availability (%)", 10, 100, 75, 5)

scenario = {
    "ambient_temp_c": ambient,
    "solar_radiation_w_m2": solar,
    "relative_humidity_pct": humidity,
    "wind_speed_m_s": wind,
    "vegetation_coverage_pct": coverage,
    "water_level_pct": water,
}

bare_prediction = predict(scenario, bare_model)
green_prediction = predict(scenario, green_model)
difference = bare_prediction - green_prediction

st.markdown("### Model demonstration")
c1, c2, c3 = st.columns(3)
c1.metric("Estimated bare-roof temperature", f"{bare_prediction:.1f} °C")
c2.metric("Estimated green-roof temperature", f"{green_prediction:.1f} °C")
c3.metric("Illustrative difference", f"{difference:.1f} °C")

st.caption(
    "The difference above is generated from assumptions embedded in synthetic training data. "
    "Do not report it as a real-world temperature reduction."
)

comparison = pd.DataFrame({
    "Roof scenario": ["Conventional roof", "Hydroponic green-roof concept"],
    "Model estimate (°C)": [bare_prediction, green_prediction],
})
fig = px.bar(
    comparison,
    x="Roof scenario",
    y="Model estimate (°C)",
    color="Roof scenario",
    title="Illustrative model comparison",
    text_auto=".1f",
)
fig.update_layout(showlegend=False, yaxis_title="Estimated temperature (°C)")
st.plotly_chart(fig, use_container_width=True)

st.markdown("### Explore the demonstration dataset")
st.write(
    "The dataset contains 600 generated rows. It is included so the prototype can run "
    "without sensors or an external API. Replace it with properly collected, documented "
    "measurements before making real-world claims."
)
with st.expander("View sample rows"):
    st.dataframe(data.head(20), use_container_width=True)

# Dataset overview chart
chart_data = data.sample(min(120, len(data)), random_state=7)
scatter = px.scatter(
    chart_data,
    x="solar_radiation_w_m2",
    y="green_roof_temp_c_demo",
    color="vegetation_coverage_pct",
    labels={
        "solar_radiation_w_m2": "Solar radiation (W/m²)",
        "green_roof_temp_c_demo": "Synthetic green-roof temperature (°C)",
        "vegetation_coverage_pct": "Vegetation coverage (%)",
    },
    title="Synthetic dataset: solar radiation vs. generated roof temperature",
)
st.plotly_chart(scatter, use_container_width=True)

st.markdown("### How the AI workflow works")
st.markdown(
    """
    1. **Input:** ambient temperature, solar radiation, humidity, wind, vegetation coverage and water availability.
    2. **Data:** a clearly labelled synthetic dataset is loaded from the `data` folder.
    3. **Model:** two simple linear-regression models are fitted using NumPy least squares.
    4. **Output:** the dashboard compares illustrative conventional-roof and green-roof estimates.
    5. **Next validation step:** collect paired, time-stamped roof and weather measurements from a safe, stationary test setup, document the method, then retrain and evaluate the model on held-out real observations.
    """
)

st.warning(
    "Real-world design constraints are outside this software prototype: vehicle load limits, "
    "water containment, drainage, electrical safety, maintenance, wind exposure, visibility, "
    "and transport regulations require qualified engineering review. This dashboard does not "
    "recommend installing a roof system on an operating vehicle."
)

st.markdown("### Project limitations")
st.write(
    "- The training data is simulated, not collected from buses or a physical green-roof experiment.\n"
    "- Model outputs demonstrate a workflow and are not scientifically validated predictions.\n"
    "- No actual cooling performance, energy savings, or passenger-comfort improvement is claimed.\n"
    "- A real study would need a safe test rig, calibrated sensors, repeated observations, and independent validation."
)

st.download_button(
    "Download the demonstration dataset (CSV)",
    data=data.to_csv(index=False).encode("utf-8"),
    file_name="environment_data_demo.csv",
    mime="text/csv",
)
st.caption("Educational prototype • Python + Streamlit + NumPy + Pandas + Plotly")
