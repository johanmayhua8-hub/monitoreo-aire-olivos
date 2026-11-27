import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Monitoreo de Calidad del Aire - Los Olivos", layout="wide")

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.2rem;
            padding-bottom: 1.5rem;
        }
        h1 {
            font-size: 1.5rem !important;
            margin-bottom: 0.4rem !important;
        }
        h2, h3, .stSubheader {
            font-size: 1.05rem !important;
            margin-top: 0.4rem !important;
            margin-bottom: 0.3rem !important;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.35rem !important;
        }
        [data-testid="stMetricLabel"] {
            font-size: 0.78rem !important;
        }
        .stAlert {
            padding: 0.4rem 0.75rem !important;
            font-size: 0.85rem !important;
        }
        hr {
            margin: 0.8rem 0 !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("MONITOREO DE CALIDAD DEL AIRE LOS OLIVOS")

# 1. Cargar datos desde Excel
df = pd.read_excel("datos_powerbi.xlsx")

if "fecha" in df.columns:
    df["fecha_dt"] = pd.to_datetime(df["fecha"], errors="coerce")
elif "fecha_hora" in df.columns:
    df["fecha_dt"] = pd.to_datetime(df["fecha_hora"], errors="coerce")

if "fecha_dt" in df.columns and "hora" not in df.columns:
    df["hora"] = df["fecha_dt"].dt.strftime("%H:%M")

# 2. Filtros de fecha y hora
f1, f2 = st.columns(2)
with f1:
    fechas_validas = df["fecha_dt"].dropna() if "fecha_dt" in df.columns else pd.Series(dtype="datetime64[ns]")
    if not fechas_validas.empty:
        rango_fecha = st.date_input(
            "Rango de fechas",
            value=(fechas_validas.min().date(), fechas_validas.max().date()),
        )
    else:
        rango_fecha = None

with f2:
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
if horas_sel and "hora" in filtrado.columns:
    filtrado = filtrado[filtrado["hora"].astype(str).isin(horas_sel)]

# 3. Cuatro tarjetas superiores de promedio
k1, k2, k3, k4 = st.columns(4)
k1.metric(
    "Promedio de aqi_calculado",
    f"{filtrado['aqi_calculado'].mean():.2f}" if not filtrado.empty and "aqi_calculado" in filtrado else "0.00",
)
k2.metric(
    "Promedio de pm10_val",
    f"{filtrado['pm10_val'].mean():.2f}" if not filtrado.empty and "pm10_val" in filtrado else "0.00",
)
k3.metric(
    "Promedio de pm25_val",
    f"{filtrado['pm25_val'].mean():.2f}" if not filtrado.empty and "pm25_val" in filtrado else "0.00",
)
k4.metric(
    "Promedio de co2_ppm",
    f"{filtrado['co2_ppm'].mean():.2f}" if not filtrado.empty and "co2_ppm" in filtrado else "0.00",
)

# 4. Fila media: tabla por sector, dispersión y barras por sector
c_izq, c_centro, c_der = st.columns([1.1, 1.2, 1.2])

with c_izq:
    st.subheader("Resumen por sector")
    if not filtrado.empty and "sector" in filtrado.columns:
        aggs = {}
        if "flujo_vehicular" in filtrado.columns:
            aggs["flujo_vehicular"] = "sum"
        if "prob_riesgo_ml" in filtrado.columns:
            aggs["prob_riesgo_ml"] = "mean"

        if aggs:
            resumen_sector = filtrado.groupby("sector", as_index=False).agg(aggs)
            if "flujo_vehicular" in resumen_sector.columns:
                resumen_sector["flujo_vehicular"] = resumen_sector["flujo_vehicular"].round(2)
            if "prob_riesgo_ml" in resumen_sector.columns:
                resumen_sector["prob_riesgo_ml"] = resumen_sector["prob_riesgo_ml"].round(2)
            resumen_sector = resumen_sector.rename(
                columns={
                    "sector": "Sector",
                    "flujo_vehicular": "Suma flujo vehicular",
                    "prob_riesgo_ml": "Prom. prob. riesgo ML",
                }
            )
            st.dataframe(resumen_sector, use_container_width=True, hide_index=True, height=210)

with c_centro:
    st.subheader("Flujo vehicular vs. PM2.5 por sector")
    if not filtrado.empty and {"flujo_vehicular", "pm25_val"}.issubset(filtrado.columns):
        color_col = "sector" if "sector" in filtrado.columns else None
        st.scatter_chart(
            filtrado,
            x="flujo_vehicular",
            y="pm25_val",
            color=color_col,
            height=210,
        )

with c_der:
    st.subheader("Promedio de AQI por sector")
    if not filtrado.empty and {"sector", "aqi_calculado"}.issubset(filtrado.columns):
        barras_sector = (
            filtrado.groupby("sector")["aqi_calculado"]
            .mean()
            .sort_values(ascending=True)
        )
        st.bar_chart(barras_sector, horizontal=True, height=210)

# 5. Fila inferior: tendencia de PM2.5 por fecha y cuadro de alertas
g_col, a_col = st.columns([2, 1])

with g_col:
    st.subheader("Promedio de pm25_val por fecha")
    if not filtrado.empty and {"fecha_dt", "pm25_val"}.issubset(filtrado.columns):
        linea_pm25 = (
            filtrado.dropna(subset=["fecha_dt"])
            .assign(dia=lambda d: d["fecha_dt"].dt.date)
            .groupby("dia")["pm25_val"]
            .mean()
        )
        st.line_chart(linea_pm25, height=190)

with a_col:
    st.subheader("Alertas")
    st.warning("⚠️ **ALERTA ACTIVA:** Restricción vehicular recomendada en Av. Universitaria.")
    st.info("ℹ️ **PREVENCIÓN:** Suspender actividades al aire libre en colegios - Sector Norte.")

# 6. Simulador con el modelo AirQualityPredictor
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

s1, s2, s3, s4 = st.columns(4)
pm10_in = s1.number_input("PM10", min_value=0.0, max_value=300.0, value=85.0)
co2_in = s2.number_input("CO2", min_value=200.0, max_value=2000.0, value=720.0)
temp_in = s3.number_input("Temperatura (°C)", min_value=0.0, max_value=50.0, value=22.0)
flujo_in = s4.number_input("Flujo vehicular", min_value=0, max_value=10000, value=2800)

muestra_escalada = scaler.transform(np.array([[pm10_in, co2_in, temp_in, flujo_in]]))
probs = model.predict_proba(muestra_escalada)[0]

r1, r2 = st.columns(2)
r1.metric("Probabilidad Seguro", f"{probs[0]:.4f}")
r2.metric("Probabilidad Alto Riesgo", f"{probs[1]:.4f}")
