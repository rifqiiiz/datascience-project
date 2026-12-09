from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F

st.set_page_config(
    page_title="Prediksi Kepadatan Lalu Lintas Perkotaan",
    page_icon="🚦",
    layout="centered",
)

# Mendukung posisi file baik di dalam subfolder (mis. app/streamlit_app.py) maupun di root repo
CURRENT_DIR = Path(__file__).resolve().parent
ROOT_DIR = CURRENT_DIR.parent if (CURRENT_DIR.parent / "models").exists() else CURRENT_DIR
PREPROCESSOR_PATH = ROOT_DIR / "models" / "preprocessor.joblib"
MODEL_PATH = ROOT_DIR / "models" / "dl_mlp_best.pt"


class MLPModel(nn.Module):
    def __init__(self, dims=[33, 64, 32, 3], dropout_rate=0.0):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Linear(dims[i], dims[i + 1])
            for i in range(len(dims) - 1)
        ])
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = F.relu(x)
                x = self.dropout(x)
        return x


@st.cache_resource
def load_artifacts():
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    checkpoint = torch.load(MODEL_PATH, map_location=torch.device("cpu"))

    dims = checkpoint.get("dims", [33, 64, 32, 3])
    dropout_rate = checkpoint.get("dropout_rate", 0.0)

    model = MLPModel(dims=dims, dropout_rate=dropout_rate)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return preprocessor, model


def buat_fitur_input(
    hour: int,
    day_of_week: int,
    month: int,
    holiday: str,
    temp_celsius: float,
    rain_1h: float,
    snow_1h: float,
    clouds_all: int,
    weather_main: str,
) -> pd.DataFrame:
    temp_kelvin = round(temp_celsius + 273.15, 2)
    hour_sin = float(np.sin(2 * np.pi * hour / 24.0))
    hour_cos = float(np.cos(2 * np.pi * hour / 24.0))
    is_weekend = 1 if day_of_week >= 5 else 0
    is_rush_hour = 1 if (day_of_week < 5 and ((7 <= hour <= 9) or (16 <= hour <= 18))) else 0

    return pd.DataFrame([{
        "temp": temp_kelvin,
        "rain_1h": rain_1h,
        "snow_1h": snow_1h,
        "clouds_all": clouds_all,
        "hour_sin": hour_sin,
        "hour_cos": hour_cos,
        "day_of_week": day_of_week,
        "month": month,
        "is_weekend": is_weekend,
        "is_rush_hour": is_rush_hour,
        "holiday": holiday,
        "weather_main": weather_main,
    }])


st.title("Prediksi Tingkat Kepadatan Lalu Lintas")
st.caption(
    "Model Deep Learning: **Multilayer Perceptron (PyTorch)** | "
    "Test Accuracy: `89.47%` • Macro F1-Score: `0.8919` • Test Loss: `0.3798`"
)

try:
    preprocessor, model = load_artifacts()
except FileNotFoundError as e:
    st.error(f"File model atau preprocessor tidak ditemukan: {e}")
    st.stop()

skenario_contoh = {
    "— Atur parameter manual —": {
        "hour": 8, "day": 0, "month": 10, "holiday": "None",
        "temp": 15.0, "rain": 0.0, "snow": 0.0, "clouds": 40, "weather": "Clear"
    },
    "Jam Sibuk Pagi Hari Kerja (Potensi Macet)": {
        "hour": 8, "day": 1, "month": 9, "holiday": "None",
        "temp": 16.0, "rain": 0.0, "snow": 0.0, "clouds": 20, "weather": "Clear"
    },
    "Jam Pulang Kerja Hujan Ringan (Potensi Macet)": {
        "hour": 17, "day": 4, "month": 11, "holiday": "None",
        "temp": 12.0, "rain": 2.5, "snow": 0.0, "clouds": 90, "weather": "Rain"
    },
    "Siang Hari Akhir Pekan (Potensi Padat)": {
        "hour": 13, "day": 5, "month": 7, "holiday": "None",
        "temp": 24.0, "rain": 0.0, "snow": 0.0, "clouds": 40, "weather": "Clouds"
    },
    "Dini Hari / Larut Malam (Potensi Lancar)": {
        "hour": 2, "day": 2, "month": 5, "holiday": "None",
        "temp": 10.0, "rain": 0.0, "snow": 0.0, "clouds": 10, "weather": "Clear"
    },
}

pilihan_skenario = st.selectbox("Uji cepat dengan skenario lalu lintas:", list(skenario_contoh.keys()))
preset = skenario_contoh[pilihan_skenario]

hari_labels = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
holiday_options = [
    "None", "Labor Day", "Thanksgiving Day", "Christmas Day",
    "New Years Day", "Veterans Day", "Independence Day",
    "Memorial Day", "Columbus Day", "Washingtons Birthday",
    "Martin Luther King Jr Day", "State Fair"
]
weather_options = [
    "Clear", "Clouds", "Rain", "Mist", "Drizzle",
    "Snow", "Fog", "Haze", "Thunderstorm", "Smoke", "Squall"
]

col1, col2 = st.columns(2)
with col1:
    hour = st.slider("Jam (0 - 23)", min_value=0, max_value=23, value=preset["hour"])
    day_of_week = st.selectbox(
        "Hari",
        options=list(range(7)),
        index=preset["day"],
        format_func=lambda x: hari_labels[x],
    )
    month = st.slider("Bulan (1 - 12)", min_value=1, max_value=12, value=preset["month"])
    holiday = st.selectbox(
        "Status Hari Libur",
        options=holiday_options,
        index=holiday_options.index(preset["holiday"]),
    )

with col2:
    temp_celsius = st.number_input("Suhu Udara (°C)", min_value=-30.0, max_value=45.0, value=preset["temp"], step=0.5)
    rain_1h = st.number_input("Curah Hujan 1 Jam (mm)", min_value=0.0, max_value=100.0, value=preset["rain"], step=0.5)
    snow_1h = st.number_input("Curah Salju 1 Jam (mm)", min_value=0.0, max_value=50.0, value=preset["snow"], step=0.1)
    clouds_all = st.slider("Tutupan Awan (%)", min_value=0, max_value=100, value=preset["clouds"])
    weather_main = st.selectbox(
        "Kondisi Cuaca Utama",
        options=weather_options,
        index=weather_options.index(preset["weather"]),
    )

if st.button("Prediksi Kepadatan Lalu Lintas", type="primary", use_container_width=True):
    df_input = buat_fitur_input(
        hour=hour,
        day_of_week=day_of_week,
        month=month,
        holiday=holiday,
        temp_celsius=temp_celsius,
        rain_1h=rain_1h,
        snow_1h=snow_1h,
        clouds_all=clouds_all,
        weather_main=weather_main,
    )

    X_processed = preprocessor.transform(df_input)
    X_tensor = torch.tensor(X_processed, dtype=torch.float32)

    with torch.no_grad():
        logits = model(X_tensor)
        probs = torch.softmax(logits, dim=1).numpy()[0]
        prediksi = int(np.argmax(probs))

    # Urutan LabelEncoder pada proyek: 0 = Lancar, 1 = Macet, 2 = Padat
    prob_lancar = float(probs[0])
    prob_macet = float(probs[1])
    prob_padat = float(probs[2])

    st.divider()
    if prediksi == 0:
        st.success(f"**Terdeteksi: LANCAR (< 2.500 kendaraan/jam)** (Keyakinan: **{prob_lancar:.2%}**)")
    elif prediksi == 2:
        st.warning(f"**Terdeteksi: PADAT (2.500 - 4.999 kendaraan/jam)** (Keyakinan: **{prob_padat:.2%}**)")
    else:
        st.error(f"**Terdeteksi: MACET (≥ 5.000 kendaraan/jam)** (Keyakinan: **{prob_macet:.2%}**)")

    m1, m2, m3 = st.columns(3)
    m1.metric("Probabilitas Lancar (0)", f"{prob_lancar:.2%}")
    m2.metric("Probabilitas Padat (2)", f"{prob_padat:.2%}")
    m3.metric("Probabilitas Macet (1)", f"{prob_macet:.2%}")

    with st.expander("Lihat fitur hasil preprocessing"):
        st.dataframe(df_input, use_container_width=True)
        st.caption(f"Dimensi vektor input setelah ColumnTransformer (StandardScaler + OneHotEncoder): {X_processed.shape}")
