import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Monitoreo Aire - Los Olivos", layout="wide")
st.title("Monitoreo de Calidad del Aire - Los Olivos")

# 1. Datos desde Excel
df = pd.read_excel("datos_powerbi.xlsx")

if "fecha" in df.columns:
    df["fecha_dt"] = pd.to_datetime(df["fecha"], errors="coerce")
elif "fecha_hora" in df.columns:
    df["fecha_dt"] = pd.to_datetime(df["fecha_hora"], errors="coerce")

if "fecha_dt" in df.columns and "hora" not in df.columns:
    df["hora"] = df["fecha_dt"].dt.strftime("%H:%M")

# 2. Filtros de fecha, sector y hora
col1, col2, col3 = st.columns(3)

with col1:
    fechas_validas = df["fecha_dt"].dropna() if "fecha_dt" in df.columns else pd.Series(dtype="datetime64[ns]")
    if not fechas_validas.empty:
        rango_fecha = st.date_input(
            "Rango de fechas",
            value=(fechas_validas.min().date(), fechas_validas.max().date()),
        )
    else:
        rango_fecha = None

with col2:
    if "sector" in df.columns:
        sectores = sorted(df["sector"].dropna().astype(str).unique())
        sectores_sel = st.multiselect("Filtrar por sector", options=sectores, default=sectores)
    else:
        sectores_sel = []

with col3:
    if "hora" in df.columns:
        horas = sorted(df["hora"].dropna().astype(str).unique())
        horas_sel = st.multiselect("Filtrar por hora", options=horas, default=horas)
    else:
        horas_sel = []

filtrado = df.copy()
if rango_fecha and len(rango_fecha) == 2 and "fecha_dt" in filtrado.columns:
    inicio, fin = rango_fecha
    filtrado = filtrado[
        (filtrado["fecha_dt"].dt.date >= inicio) & (filtrado["fecha_dt"].dt.date <= fin)
    ]
if sectores_sel and "sector" in filtrado.columns:
    filtrado = filtrado[filtrado["sector"].astype(str).isin(sectores_sel)]
if horas_sel and "hora" in filtrado.columns:
    filtrado = filtrado[filtrado["hora"].astype(str).isin(horas_sel)]

# 3. Métricas, gráfico y tabla
m1, m2, m3 = st.columns(3)
m1.metric("PM2.5 promedio", round(filtrado["pm25_val"].mean(), 2) if not filtrado.empty and "pm25_val" in filtrado else 0)
m2.metric("AQI calculado promedio", round(filtrado["aqi_calculado"].mean(), 2) if not filtrado.empty and "aqi_calculado" in filtrado else 0)
m3.metric("Prob. riesgo ML promedio", round(filtrado["prob_riesgo_ml"].mean(), 3) if not filtrado.empty and "prob_riesgo_ml" in filtrado else 0)

cols_grafico = [c for c in ["pm25_val", "aqi_calculado"] if c in filtrado.columns]
if not filtrado.empty and "fecha_dt" in filtrado.columns and cols_grafico:
    serie = filtrado.sort_values("fecha_dt").set_index("fecha_dt")[cols_grafico]
    st.line_chart(serie)

st.dataframe(filtrado.drop(columns=["fecha_dt"], errors="ignore"), use_container_width=True)

# 4. Simulador con el modelo AirQualityPredictor
st.divider()
st.subheader("Simulador de Riesgo (Modelo AirQualityPredictor)")

@st.cache_resource
def entrenar_modelo():
    rng = np.random.default_rng(42)
    samples = 300
    pm10 = rng.uniform(10, 120, samples)
    co2 = rng.uniform(350, 850, samples)
    temp = rng.uniform(14, 30, samples)
    flujo = rng.integers(100, 3500, samples)

    z = 0.2 + (flujo * 0.0002) + (co2 * 0.0005) + (pm10 * 0.003) - (temp * 0.01)
    prob = 1 / (1 + np.exp(-z))
    y = rng.binomial(1, prob)

    X = pd.DataFrame({"pm10": pm10, "co2": co2, "temperatura": temp, "flujo_vehicular": flujo})
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    model = LogisticRegression()
    model.fit(X_scaled, y)
    return scaler, model

scaler, model = entrenar_modelo()

c1, c2, c3, c4 = st.columns(4)
pm10_in = c1.number_input("PM10", min_value=0.0, max_value=300.0, value=85.0)
co2_in = c2.number_input("CO2", min_value=200.0, max_value=2000.0, value=720.0)
temp_in = c3.number_input("Temperatura (°C)", min_value=0.0, max_value=50.0, value=22.0)
flujo_in = c4.number_input("Flujo vehicular", min_value=0, max_value=10000, value=2800)

muestra_escalada = scaler.transform(np.array([[pm10_in, co2_in, temp_in, flujo_in]]))
probs = model.predict_proba(muestra_escalada)[0]

r1, r2 = st.columns(2)
r1.metric("Probabilidad Seguro", f"{probs[0]:.4f}")
r2.metric("Probabilidad Alto Riesgo", f"{probs[1]:.4f}")

