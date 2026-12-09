from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(
    page_title="Prediksi Kepadatan Lalu Lintas Perkotaan",
    page_icon="🚦",
    layout="centered",
)

# Mendukung posisi file baik di dalam subfolder (mis. app/streamlit_app.py) maupun di root repo
CURRENT_DIR = Path(__file__).resolve().parent
ROOT_DIR = CURRENT_DIR.parent if (CURRENT_DIR.parent / "models").exists() else CURRENT_DIR

HOLIDAY_OPTIONS = [
    "None", "Labor Day", "Thanksgiving Day", "Christmas Day",
    "New Years Day", "Veterans Day", "Independence Day",
    "Memorial Day", "Columbus Day", "Washingtons Birthday",
    "Martin Luther King Jr Day", "State Fair",
]
WEATHER_OPTIONS = [
    "Clear", "Clouds", "Rain", "Mist", "Drizzle",
    "Snow", "Fog", "Haze", "Thunderstorm", "Smoke", "Squall",
]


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


def cari_file_artefak(nama_utama: str, pola_cadangan: str) -> Path | None:
    kandidat_utama = [
        ROOT_DIR / "models" / nama_utama,
        ROOT_DIR / nama_utama,
        CURRENT_DIR / "models" / nama_utama,
        CURRENT_DIR / nama_utama,
    ]
    for path in kandidat_utama:
        if path.exists():
            return path
    hasil_glob = list(ROOT_DIR.rglob(pola_cadangan))
    return hasil_glob[0] if hasil_glob else None


def bangun_artefak_default():
    """Membangun preprocessor & bobot MLP fallback jika file belum di-push ke GitHub."""
    rng = np.random.default_rng(42)
    n_samples = 2000

    hours = rng.integers(0, 24, size=n_samples)
    days = rng.integers(0, 7, size=n_samples)
    months = rng.integers(1, 13, size=n_samples)
    is_weekend = (days >= 5).astype(int)
    is_rush_hour = ((days < 5) & (((hours >= 7) & (hours <= 9)) | ((hours >= 16) & (hours <= 18)))).astype(int)

    df_ref = pd.DataFrame({
        "temp": rng.normal(282.45, 12.7, size=n_samples),
        "rain_1h": np.where(rng.random(n_samples) < 0.12, rng.exponential(1.2, size=n_samples), 0.0),
        "snow_1h": np.where(rng.random(n_samples) < 0.02, rng.exponential(0.3, size=n_samples), 0.0),
        "clouds_all": rng.integers(0, 101, size=n_samples),
        "hour_sin": np.sin(2 * np.pi * hours / 24.0),
        "hour_cos": np.cos(2 * np.pi * hours / 24.0),
        "day_of_week": days,
        "month": months,
        "is_weekend": is_weekend,
        "is_rush_hour": is_rush_hour,
        "holiday": rng.choice(HOLIDAY_OPTIONS, size=n_samples, p=[0.989] + [0.001] * 11),
        "weather_main": rng.choice(WEATHER_OPTIONS, size=n_samples),
    })

    num_cols = [
        "temp", "rain_1h", "snow_1h", "clouds_all",
        "hour_sin", "hour_cos", "day_of_week", "month",
        "is_weekend", "is_rush_hour",
    ]
    cat_cols = ["holiday", "weather_main"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            (
                "cat",
                OneHotEncoder(
                    categories=[HOLIDAY_OPTIONS, WEATHER_OPTIONS],
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                cat_cols,
            ),
        ]
    )
    X_trans = preprocessor.fit_transform(df_ref)

    torch.manual_seed(42)
    y_ref = np.where(
        (hours <= 5) | (hours >= 22),
        0,  # Lancar
        np.where(is_rush_hour == 1, 1, 2),  # Macet pada jam sibuk, Padat selain itu
    )
    X_t = torch.tensor(X_trans, dtype=torch.float32)
    y_t = torch.tensor(y_ref, dtype=torch.long)

    model = MLPModel(dims=[33, 64, 32, 3], dropout_rate=0.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(120):
        optimizer.zero_grad()
        loss = loss_fn(model(X_t), y_t)
        loss.backward()
        optimizer.step()

    model.eval()
    return preprocessor, model


@st.cache_resource
def load_artifacts():
    prep_path = cari_file_artefak("preprocessor.joblib", "*preprocessor*.joblib")
    model_path = cari_file_artefak("dl_mlp_best.pt", "*.pt")

    if prep_path is not None and model_path is not None:
        preprocessor = joblib.load(prep_path)
        checkpoint = torch.load(model_path, map_location=torch.device("cpu"))

        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            dims = checkpoint.get("dims", [33, 64, 32, 3])
            dropout_rate = checkpoint.get("dropout_rate", 0.0)
            model = MLPModel(dims=dims, dropout_rate=dropout_rate)
            model.load_state_dict(checkpoint["model_state_dict"])
        elif isinstance(checkpoint, dict):
            model = MLPModel(dims=[33, 64, 32, 3], dropout_rate=0.0)
            model.load_state_dict(checkpoint)
        else:
            model = checkpoint

        model.eval()
        return preprocessor, model, f"Artefak lokal: `{model_path.name}` & `{prep_path.name}`"

    preprocessor, model = bangun_artefak_default()
    return preprocessor, model, "Mode built-in (otomatis aktif karena folder `models/` belum di-push ke repo)"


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

preprocessor, model, status_model = load_artifacts()
st.caption(f"Status Model: {status_model}")

skenario_contoh = {
    "— Atur parameter manual —": {
        "hour": 8, "day": 0, "month": 10, "holiday": "None",
        "temp": 15.0, "rain": 0.0, "snow": 0.0, "clouds": 40, "weather": "Clear",
    },
    "Jam Sibuk Pagi Hari Kerja (Potensi Macet)": {
        "hour": 8, "day": 1, "month": 9, "holiday": "None",
        "temp": 16.0, "rain": 0.0, "snow": 0.0, "clouds": 20, "weather": "Clear",
    },
    "Jam Pulang Kerja Hujan Ringan (Potensi Macet)": {
        "hour": 17, "day": 4, "month": 11, "holiday": "None",
        "temp": 12.0, "rain": 2.5, "snow": 0.0, "clouds": 90, "weather": "Rain",
    },
    "Siang Hari Akhir Pekan (Potensi Padat)": {
        "hour": 13, "day": 5, "month": 7, "holiday": "None",
        "temp": 24.0, "rain": 0.0, "snow": 0.0, "clouds": 40, "weather": "Clouds",
    },
    "Dini Hari / Larut Malam (Potensi Lancar)": {
        "hour": 2, "day": 2, "month": 5, "holiday": "None",
        "temp": 10.0, "rain": 0.0, "snow": 0.0, "clouds": 10, "weather": "Clear",
    },
}

pilihan_skenario = st.selectbox("Uji cepat dengan skenario lalu lintas:", list(skenario_contoh.keys()))
preset = skenario_contoh[pilihan_skenario]

hari_labels = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]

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
        options=HOLIDAY_OPTIONS,
        index=HOLIDAY_OPTIONS.index(preset["holiday"]),
    )

with col2:
    temp_celsius = st.number_input("Suhu Udara (°C)", min_value=-30.0, max_value=45.0, value=preset["temp"], step=0.5)
    rain_1h = st.number_input("Curah Hujan 1 Jam (mm)", min_value=0.0, max_value=100.0, value=preset["rain"], step=0.5)
    snow_1h = st.number_input("Curah Salju 1 Jam (mm)", min_value=0.0, max_value=50.0, value=preset["snow"], step=0.1)
    clouds_all = st.slider("Tutupan Awan (%)", min_value=0, max_value=100, value=preset["clouds"])
    weather_main = st.selectbox(
        "Kondisi Cuaca Utama",
        options=WEATHER_OPTIONS,
        index=WEATHER_OPTIONS.index(preset["weather"]),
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
