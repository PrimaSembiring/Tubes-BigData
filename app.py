import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import requests
import time
import random
import os
import warnings
from datetime import datetime
warnings.filterwarnings("ignore")

# ── CONFIG ───────────────────────────────────────────────────
st.set_page_config(
    page_title="Smart Farming",
    page_icon="🌾",
    layout="wide"
)

# ── BASE PATH ─────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

print(f"BASE_DIR: {BASE_DIR}")  # untuk debug, bisa dihapus nanti


# ── LOAD DATA & MODEL ─────────────────────────────────────────
@st.cache_data
def load_data():
    df_final    = pd.read_parquet(
        os.path.join(BASE_DIR, "data/processed/dataset_final.parquet"))
    df_provinsi = pd.read_parquet(
        os.path.join(BASE_DIR, "data/processed/batch_view_provinsi.parquet"))
    df_tren     = pd.read_parquet(
        os.path.join(BASE_DIR, "data/processed/batch_view_tren.parquet"))
    df_serving  = pd.read_csv(
        os.path.join(BASE_DIR, "data/processed/serving_result.csv"))
    return df_final, df_provinsi, df_tren, df_serving

@st.cache_resource
def load_model():
    # Ganti "models" → "model" (tanpa s)
    return joblib.load(os.path.join(BASE_DIR, "model/ensemble_model.pkl"))

df_final, df_provinsi, df_tren, df_serving = load_data()

bundle          = load_model()
xgb             = bundle["xgb"]
rf              = bundle["rf"]
ridge           = bundle["ridge"]
scaler          = bundle["scaler"]
fitur           = bundle["fitur"]
hasil_evaluasi  = bundle["hasil_evaluasi"]

# Rata-rata luas panen dari data historis
LUAS_PANEN = df_final.groupby("Provinsi")["Luas_Panen"]\
                     .mean().round(0).astype(int).to_dict()

# Koordinat provinsi untuk API cuaca
KOORDINAT = {
    "Aceh":             (-5.55,  95.32),
    "Sumatera Utara":   ( 2.07,  99.26),
    "Sumatera Barat":   (-0.74, 100.22),
    "Riau":             ( 0.29, 101.70),
    "Jambi":            (-1.61, 103.61),
    "Sumatera Selatan": (-3.32, 103.92),
    "Bengkulu":         (-3.79, 102.26),
    "Lampung":          (-5.45, 105.26),
}

# Parameter IoT per provinsi
PARAM_IOT = {
    "Aceh":             {"ph": 6.2, "kel": 65, "suhu": 27, "debit": 2.5},
    "Sumatera Utara":   {"ph": 6.0, "kel": 67, "suhu": 26, "debit": 2.8},
    "Sumatera Barat":   {"ph": 6.3, "kel": 68, "suhu": 25, "debit": 3.0},
    "Riau":             {"ph": 5.8, "kel": 70, "suhu": 28, "debit": 2.2},
    "Jambi":            {"ph": 5.9, "kel": 66, "suhu": 27, "debit": 2.0},
    "Sumatera Selatan": {"ph": 6.1, "kel": 65, "suhu": 28, "debit": 2.3},
    "Bengkulu":         {"ph": 6.0, "kel": 69, "suhu": 26, "debit": 2.6},
    "Lampung":          {"ph": 6.4, "kel": 64, "suhu": 27, "debit": 2.1},
}


# ── HELPER FUNCTIONS ─────────────────────────────────────────
def prediksi_model(input_dict):
    """Prediksi produksi dari input dict, tanpa inverse_transform"""
    X = np.array([[input_dict[f] for f in fitur]])
    X_scaled = scaler.transform(X)
    X_meta = np.column_stack([
        xgb.predict(X_scaled),
        rf.predict(X_scaled)
    ])
    return round(ridge.predict(X_meta)[0], 0)


def fetch_cuaca(provinsi):
    """Fetch cuaca real-time dari Open-Meteo API"""
    try:
        lat, lon = KOORDINAT[provinsi]
        resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude":  lat,
                "longitude": lon,
                "current":   "temperature_2m,relativehumidity_2m,precipitation"
            },
            timeout=5
        )
        cur = resp.json()["current"]
        return {
            "Curah_Hujan":    round(cur["precipitation"] * 12, 2),
            "Kelembapan":     round(cur["relativehumidity_2m"], 2),
            "Suhu_Rata_Rata": round(cur["temperature_2m"], 2)
        }
    except:
        return {
            "Curah_Hujan":    round(random.uniform(1400, 2500), 2),
            "Kelembapan":     round(random.uniform(70, 85), 2),
            "Suhu_Rata_Rata": round(random.uniform(24, 28), 2)
        }
# ──────────────────────────────────

def generate_iot(provinsi):
    """Generate event IoT synthetic real-time"""
    p = PARAM_IOT[provinsi]
    return {
        "Avg_pH":               round(np.clip(np.random.normal(p["ph"],    0.2), 5.0,  7.5), 2),
        "Avg_Kelembaban_Tanah": round(np.clip(np.random.normal(p["kel"],   3.0), 40.0, 90.0), 2),
        "Avg_Suhu_Tanah":       round(np.clip(np.random.normal(p["suhu"],  1.0), 22.0, 35.0), 2),
        "Avg_Debit_Air":        round(np.clip(np.random.normal(p["debit"], 0.3),  0.5,  5.0), 2),
    }


# ── SIDEBAR ───────────────────────────────────────────────────
with st.sidebar:
    st.title("Smart Farming")
    st.caption("Big Data Sumatera — ITERA 2026")
    st.divider()
    menu = st.radio("Navigasi", [
        "Overview",
        "Data Explorer",
        "Batch Results",
        "Prediksi Panen",
        "Live Streaming",
        "Evaluasi Model"
    ])
    st.divider()
    st.caption("Lambda Architecture")
    st.caption("XGBoost + RF + Ridge")


# ══════════════════════════════════════════════════════════════
# HALAMAN 1: OVERVIEW
# ══════════════════════════════════════════════════════════════
if menu == "Overview":
    st.title("Big Data Smart Farming Sumatera")
    st.caption("Sistem prediksi panen padi berbasis Lambda Architecture — ITERA 2026")
    st.divider()

    # Metric cards
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Data Diproses", "1.9 Juta+", "record IoT + cuaca")
    c2.metric("Provinsi", "8", "Pulau Sumatera")
    c3.metric("Periode Data", "1993–2020", "28 tahun historis")
    r2_val = hasil_evaluasi["Ensemble Stacking"]["R2"]
    c4.metric("Akurasi Model", f"{r2_val*100:.1f}%", "R² Score")

    st.divider()

    # Arsitektur Lambda
    st.subheader("Arsitektur Lambda")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.info(
            "**Batch Layer**\n\n"
            "PySpark memproses 1.9 juta+ record "
            "historis 1993–2020\n\n"
            "*Apache Spark + Parquet*"
        )
    with col2:
        st.warning(
            "**Speed Layer**\n\n"
            "Streaming IoT real-time + "
            "Open-Meteo API cuaca terkini\n\n"
            "*Kafka Simulation + Threading*"
        )
    with col3:
        st.success(
            "**Serving Layer**\n\n"
            "Merge Batch + Speed → "
            "Prediksi final ke dashboard\n\n"
            "*Ensemble: XGBoost + RF + Ridge*"
        )

    st.divider()

    # Tren produksi Sumatera
    st.subheader("Tren Produksi Padi Sumatera 1993–2020")
    fig = px.line(
        df_tren, x="Tahun", y="Total_Produksi",
        markers=True,
        labels={"Total_Produksi": "Total Produksi (ton)", "Tahun": "Tahun"},
        color_discrete_sequence=["#1D9E75"]
    )
    fig.update_layout(hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)

    # Serving result
    st.divider()
    st.subheader("Prediksi Final per Provinsi (Serving Layer)")
    fig2 = px.bar(
        df_serving.sort_values("Final_Pred", ascending=True),
        x="Final_Pred", y="Provinsi",
        orientation="h",
        color="Produktivitas",
        color_continuous_scale="Greens",
        labels={
            "Final_Pred": "Prediksi Produksi (ton)",
            "Produktivitas": "ton/ha"
        }
    )
    st.plotly_chart(fig2, use_container_width=True)


# ══════════════════════════════════════════════════════════════
# HALAMAN 2: DATA EXPLORER
# ══════════════════════════════════════════════════════════════
elif menu == "Data Explorer":
    st.title("Data Explorer")
    st.divider()

    tab1, tab2, tab3 = st.tabs([
        "BPS Panen",
        "BMKG Cuaca",
        "IoT Synthetic"
    ])

    with tab1:
        st.subheader("Data BPS — Produksi Padi per Provinsi")
        col1, col2 = st.columns(2)
        with col1:
            prov_filter = st.multiselect(
                "Filter Provinsi",
                df_final["Provinsi"].unique(),
                default=list(df_final["Provinsi"].unique())
            )
        with col2:
            tahun_filter = st.slider(
                "Filter Tahun",
                int(df_final["Tahun"].min()),
                int(df_final["Tahun"].max()),
                (1993, 2020)
            )

        df_show = df_final[
            (df_final["Provinsi"].isin(prov_filter)) &
            (df_final["Tahun"].between(*tahun_filter))
        ]
        st.dataframe(
            df_show[["Provinsi","Tahun","Produksi","Luas_Panen","Produktivitas"]],
            use_container_width=True
        )
        st.caption(f"Menampilkan {len(df_show)} record")

    with tab2:
        st.subheader("Data BMKG — Cuaca Historis")
        st.dataframe(
            df_final[["Provinsi","Tahun","Curah_Hujan","Kelembapan","Suhu_Rata_Rata"]],
            use_container_width=True
        )

    with tab3:
        st.subheader("Sample IoT Synthetic")
        st.info(
            "Data IoT 1.9 juta+ record (per jam 1993-2020). "
            "Menampilkan 100 baris sample."
        )
        try:
            df_iot_sample = pd.read_parquet(
                "data/raw/iot_synthetic.parquet"
            ).sample(100, random_state=42)
            st.dataframe(df_iot_sample, use_container_width=True)
        except:
            st.warning("File IoT synthetic tidak ditemukan.")


# ══════════════════════════════════════════════════════════════
# HALAMAN 3: BATCH RESULTS
# ══════════════════════════════════════════════════════════════
elif menu == "Batch Results":
    st.title("Batch Layer Results")
    st.caption("Hasil analisis data historis 1993–2020 menggunakan Apache Spark")
    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Produktivitas Rata-rata per Provinsi")
        fig = px.bar(
            df_provinsi.sort_values("Avg_Produktivitas"),
            x="Avg_Produktivitas", y="Provinsi",
            orientation="h",
            color="Avg_Produktivitas",
            color_continuous_scale="Greens",
            labels={"Avg_Produktivitas": "Rata-rata (ton/ha)"}
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Proporsi Total Produksi per Provinsi")
        fig = px.pie(
            df_provinsi,
            values="Total_Produksi",
            names="Provinsi",
            color_discrete_sequence=px.colors.sequential.Greens_r
        )
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("Tren Produktivitas per Provinsi (ton/ha)")
    prov_sel = st.multiselect(
        "Pilih Provinsi",
        df_final["Provinsi"].unique(),
        default=["Lampung", "Sumatera Utara", "Sumatera Selatan"]
    )
    if prov_sel:
        df_plot = df_final[df_final["Provinsi"].isin(prov_sel)]
        fig = px.line(
            df_plot, x="Tahun", y="Produktivitas",
            color="Provinsi", markers=True,
            color_discrete_sequence=px.colors.qualitative.Set2
        )
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("Korelasi Fitur terhadap Produksi")
    kolom_korelasi = [
        "Produksi", "Luas_Panen", "Curah_Hujan",
        "Kelembapan", "Suhu_Rata_Rata",
        "Avg_pH", "Avg_Kelembaban_Tanah",
        "Avg_Suhu_Tanah", "Avg_Debit_Air"
    ]
    df_corr = df_final[kolom_korelasi].corr()
    fig = px.imshow(
        df_corr, text_auto=True,
        color_continuous_scale="RdYlGn",
        aspect="auto"
    )
    st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════
# HALAMAN 4: PREDIKSI PANEN
# ══════════════════════════════════════════════════════════════
elif menu == "Prediksi Panen":
    st.title("Prediksi Panen")
    st.caption("Masukkan kondisi lahan untuk mendapatkan estimasi produksi")
    st.divider()

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Input Parameter")
        provinsi = st.selectbox("Provinsi", list(KOORDINAT.keys()))
        luas = st.number_input(
            "Luas Panen (ha)",
            min_value=50000, max_value=1000000,
            value=int(LUAS_PANEN[provinsi]),
            step=10000
        )
        st.divider()
        st.caption("Data Cuaca")
        hujan  = st.slider("Curah Hujan (mm/tahun)", 800,  3500, 1800)
        lembab = st.slider("Kelembapan Udara (%)",    60,    95,   78)
        suhu   = st.slider("Suhu Rata-rata (°C)",    22.0, 32.0, 27.0, 0.1)
        st.divider()
        st.caption("Data IoT Tanah")
        ph       = st.slider("pH Tanah",               5.0,  7.5,  6.3, 0.1)
        kel_tnh  = st.slider("Kelembaban Tanah (%)",    40,    90,   65)
        suhu_tnh = st.slider("Suhu Tanah (°C)",        22.0, 35.0, 28.0, 0.1)
        debit    = st.slider("Debit Air Irigasi (m³/s)", 0.5,  5.0,  2.5, 0.1)

        tombol = st.button("Prediksi Sekarang", use_container_width=True)

    with col2:
        st.subheader("Hasil Prediksi")
        if tombol:
            input_dict = {
                "Luas_Panen":           luas,
                "Curah_Hujan":          hujan,
                "Kelembapan":           lembab,
                "Suhu_Rata_Rata":       suhu,
                "Avg_pH":               ph,
                "Avg_Kelembaban_Tanah": kel_tnh,
                "Avg_Suhu_Tanah":       suhu_tnh,
                "Avg_Debit_Air":        debit,
            }
            pred         = prediksi_model(input_dict)
            produktivitas = round(pred / luas, 2)

            st.success("Prediksi Berhasil!")

            m1, m2 = st.columns(2)
            m1.metric("Estimasi Produksi", f"{pred:,.0f} ton")
            m2.metric("Produktivitas",     f"{produktivitas:.2f} ton/ha")

            # Gauge chart produktivitas
            fig = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=produktivitas,
                title={"text": "Produktivitas (ton/ha)"},
                delta={"reference": df_final["Produktivitas"].mean()},
                gauge={
                    "axis": {"range": [0, 8]},
                    "bar":  {"color": "#1D9E75"},
                    "steps": [
                        {"range": [0, 3], "color": "#ffcccc"},
                        {"range": [3, 5], "color": "#fff3cc"},
                        {"range": [5, 8], "color": "#ccffcc"},
                    ],
                    "threshold": {
                        "line":  {"color": "red", "width": 4},
                        "thickness": 0.75,
                        "value": df_final["Produktivitas"].mean()
                    }
                }
            ))
            st.plotly_chart(fig, use_container_width=True)

            # Bandingkan dengan historis provinsi
            st.divider()
            st.caption(f"Perbandingan dengan historis {provinsi}")
            hist_prov = df_final[
                df_final["Provinsi"] == provinsi
            ]["Produktivitas"]
            col_a, col_b, col_c = st.columns(3)
            col_a.metric("Historis Min",  f"{hist_prov.min():.2f} ton/ha")
            col_b.metric("Historis Rata²", f"{hist_prov.mean():.2f} ton/ha")
            col_c.metric("Historis Max",  f"{hist_prov.max():.2f} ton/ha")
        else:
            st.info("Atur parameter di kiri, lalu klik Prediksi Sekarang")


# ══════════════════════════════════════════════════════════════
# HALAMAN 5: LIVE STREAMING
# ══════════════════════════════════════════════════════════════
elif menu == "Live Streaming":
    st.title("Speed Layer — Live Streaming")
    st.caption("Simulasi Kafka IoT + Open-Meteo API real-time")
    st.divider()

    col1, col2 = st.columns([1, 2])
    with col1:
        provinsi_stream = st.selectbox(
            "Pilih Provinsi", list(KOORDINAT.keys())
        )
        n_event = st.slider("Jumlah Event", 5, 30, 15)
        interval = st.slider("Interval (detik)", 0.3, 2.0, 0.5, 0.1)
        mulai = st.button("Mulai Streaming", use_container_width=True)

    with col2:
        if mulai:
            placeholder_metric = st.empty()
            placeholder_chart  = st.empty()
            placeholder_table  = st.empty()
            progress = st.progress(0)

            riwayat = []

            for i in range(n_event):

                # Generate IoT event
                iot = generate_iot(provinsi_stream)

                # Fetch cuaca real-time
                cuaca = fetch_cuaca(provinsi_stream)

                # Prediksi
                input_dict = {
                    "Luas_Panen":           LUAS_PANEN[provinsi_stream],
                    "Curah_Hujan":          cuaca["Curah_Hujan"],
                    "Kelembapan":           cuaca["Kelembapan"],
                    "Suhu_Rata_Rata":       cuaca["Suhu_Rata_Rata"],
                    "Avg_pH":               iot["Avg_pH"],
                    "Avg_Kelembaban_Tanah": iot["Avg_Kelembaban_Tanah"],
                    "Avg_Suhu_Tanah":       iot["Avg_Suhu_Tanah"],
                    "Avg_Debit_Air":        iot["Avg_Debit_Air"],
                }
                pred = prediksi_model(input_dict)

                riwayat.append({
                    "Event":            i + 1,
                    "Timestamp":        datetime.now().strftime("%H:%M:%S"),
                    "Suhu (°C)":        cuaca["Suhu_Rata_Rata"],
                    "Kelembapan (%)":   cuaca["Kelembapan"],
                    "pH Tanah":         iot["Avg_pH"],
                    "Kel. Tanah (%)":   iot["Avg_Kelembaban_Tanah"],
                    "Prediksi (ton)":   int(pred)
                })

                df_riwayat = pd.DataFrame(riwayat)

                # Update metric
                with placeholder_metric.container():
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Event",            f"{i+1}/{n_event}")
                    m2.metric("Prediksi Terkini", f"{int(pred):,} ton")
                    m3.metric("Suhu Sekarang",    f"{cuaca['Suhu_Rata_Rata']}°C")
                    m4.metric("Kelembapan",       f"{cuaca['Kelembapan']}%")

                # Update chart
                with placeholder_chart.container():
                    fig = px.line(
                        df_riwayat, x="Event", y="Prediksi (ton)",
                        markers=True,
                        title=f"Prediksi Real-time — {provinsi_stream}",
                        color_discrete_sequence=["#1D9E75"]
                    )
                    fig.update_layout(hovermode="x unified")
                    st.plotly_chart(fig, use_container_width=True)

                # Update tabel
                placeholder_table.dataframe(
                    df_riwayat, use_container_width=True
                )

                progress.progress((i + 1) / n_event)
                time.sleep(interval)

            st.success(f"Streaming selesai! {n_event} event diproses.")
        else:
            st.info("Pilih provinsi dan klik Mulai Streaming")


# ══════════════════════════════════════════════════════════════
# HALAMAN 6: EVALUASI MODEL
# ══════════════════════════════════════════════════════════════
elif menu == "Evaluasi Model":
    st.title("Evaluasi Model")
    st.caption("Perbandingan performa XGBoost, Random Forest, dan Ensemble Stacking")
    st.divider()

    # Tabel perbandingan
    st.subheader("Tabel Perbandingan Model")
    df_eval = pd.DataFrame([
        {
            "Model":       k,
            "RMSE (ton)":  f"{v['RMSE']:,.0f}",
            "MAE (ton)":   f"{v['MAE']:,.0f}",
            "R² Score":    f"{v['R2']:.4f}",
            "Akurasi (%)": f"{v['R2']*100:.1f}%"
        }
        for k, v in hasil_evaluasi.items()
    ])
    st.dataframe(df_eval, use_container_width=True, hide_index=True)

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("R² Score per Model")
        fig = px.bar(
            x=list(hasil_evaluasi.keys()),
            y=[v["R2"] for v in hasil_evaluasi.values()],
            color=[v["R2"] for v in hasil_evaluasi.values()],
            color_continuous_scale="Greens",
            labels={"x": "Model", "y": "R² Score"}
        )
        fig.add_hline(
            y=0.85,
            line_dash="dash",
            line_color="red",
            annotation_text="Target R² = 0.85"
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("RMSE per Model")
        fig = px.bar(
            x=list(hasil_evaluasi.keys()),
            y=[v["RMSE"] for v in hasil_evaluasi.values()],
            color=[v["RMSE"] for v in hasil_evaluasi.values()],
            color_continuous_scale="Reds_r",
            labels={"x": "Model", "y": "RMSE (ton)"}
        )
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("Serving Layer Result")
    st.caption("Prediksi final per provinsi (70% Batch + 30% Speed)")

    col1, col2 = st.columns(2)
    with col1:
        st.dataframe(df_serving, use_container_width=True, hide_index=True)
    with col2:
        fig = px.bar(
            df_serving.sort_values("Produktivitas"),
            x="Produktivitas", y="Provinsi",
            orientation="h",
            color="Produktivitas",
            color_continuous_scale="Greens",
            labels={"Produktivitas": "ton/ha"}
        )
        st.plotly_chart(fig, use_container_width=True)