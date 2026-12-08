import streamlit as st
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
import plotly.graph_objects as go
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ==========================================
# 1. KONFIGURASI HALAMAN
# ==========================================
st.set_page_config(
    page_title="Prediksi Harga Beras Jawa Timur",
    page_icon="🌾",
    layout="wide"
)

st.title("🌾 Dashboard Prediksi Harga Beras Jawa Timur")
st.markdown(
    "Aplikasi demonstrasi model **Stacked LSTM (Deep Learning)** dengan *window size* **7 hari** "
    "dan **13 fitur eksogen** untuk peramalan harga rata-rata beras di Jawa Timur."
)

FEATURE_COLS = [
    "harga_beras_medium1",
    "lag_1",
    "lag_3",
    "lag_7",
    "lag_14",
    "lag_30",
    "lag_1_med1",
    "rolling_mean_7",
    "rolling_std_7",
    "rolling_mean_30",
    "bulan",
    "hari_dalam_minggu",
    "hari_dalam_bulan",
]
TARGET_COL = "harga_beras"
WINDOW_SIZE = 7


# ==========================================
# 2. LOAD MODEL, SCALER & DATASET
# ==========================================
@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model("models/lstm_final_beras_jatim.keras", compile=False)
    scaler_X = joblib.load("models/scaler_X.pkl")
    scaler_y = joblib.load("models/scaler_y.pkl")
    return model, scaler_X, scaler_y


@st.cache_data
def load_data():
    df = pd.read_csv("data/test-2.csv")
    df["tanggal"] = pd.to_datetime(df["tanggal"])
    df = df.sort_values("tanggal").reset_index(drop=True)
    return df


try:
    model, scaler_X, scaler_y = load_artifacts()
    df_test = load_data()
except Exception as e:
    st.error(f"Gagal memuat model atau dataset. Detail: {e}")
    st.stop()


def create_sequences(X_scaled, y_scaled, window_size=7):
    Xs, ys = [], []
    for i in range(len(X_scaled) - window_size):
        Xs.append(X_scaled[i : i + window_size])
        ys.append(y_scaled[i + window_size])
    return np.array(Xs), np.array(ys)


def forecast_future(df_hist, horizon_days):
    """Recursive multi-step forecasting di luar rentang dataset."""
    history = df_hist.copy().sort_values("tanggal").reset_index(drop=True)
    last_date = history["tanggal"].iloc[-1]

    # Generate tanggal hari kerja (Senin-Jumat) di luar dataset
    future_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=horizon_days)
    future_rows = []

    for next_date in future_dates:
        # Ambil 7 baris terakhir sebagai window input LSTM
        win_df = history.iloc[-WINDOW_SIZE:][FEATURE_COLS]
        win_scaled = scaler_X.transform(win_df)
        win_input = np.expand_dims(win_scaled, axis=0)  # (1, 7, 13)

        pred_scaled = model.predict(win_input, verbose=0)
        pred_price = float(scaler_y.inverse_transform(pred_scaled)[0][0])

        # Susun fitur baris baru secara rekursif untuk langkah berikutnya
        prices_series = history[TARGET_COL].tolist()
        med1_series = history["harga_beras_medium1"].tolist()

        new_row = {
            "tanggal": next_date,
            "harga_beras": pred_price,
            "harga_beras_medium1": pred_price,
            "lag_1": prices_series[-1],
            "lag_3": prices_series[-3] if len(prices_series) >= 3 else prices_series[-1],
            "lag_7": prices_series[-7] if len(prices_series) >= 7 else prices_series[-1],
            "lag_14": prices_series[-14] if len(prices_series) >= 14 else prices_series[-1],
            "lag_30": prices_series[-30] if len(prices_series) >= 30 else prices_series[-1],
            "lag_1_med1": med1_series[-1],
            "rolling_mean_7": float(np.mean(prices_series[-7:])),
            "rolling_std_7": float(np.std(prices_series[-7:], ddof=1)),
            "rolling_mean_30": float(np.mean(prices_series[-30:])),
            "bulan": next_date.month,
            "hari_dalam_minggu": next_date.dayofweek,
            "hari_dalam_bulan": next_date.day,
        }

        history = pd.concat([history, pd.DataFrame([new_row])], ignore_index=True)
        future_rows.append(new_row)

    return pd.DataFrame(future_rows)


# ==========================================
# 3. EVALUASI TEST SET (VALIDASI MODEL)
# ==========================================
X_scaled = scaler_X.transform(df_test[FEATURE_COLS])
y_scaled = scaler_y.transform(df_test[[TARGET_COL]])

X_seq, y_seq = create_sequences(X_scaled, y_scaled, WINDOW_SIZE)
y_pred_scaled = model.predict(X_seq, verbose=0)

y_actual_rp = scaler_y.inverse_transform(y_seq).flatten()
y_pred_rp = scaler_y.inverse_transform(y_pred_scaled).flatten()
dates_seq = df_test["tanggal"].iloc[WINDOW_SIZE:].reset_index(drop=True)

mae_test = mean_absolute_error(y_actual_rp, y_pred_rp)
rmse_test = np.sqrt(mean_squared_error(y_actual_rp, y_pred_rp))
mape_test = np.mean(np.abs((y_actual_rp - y_pred_rp) / y_actual_rp)) * 100

st.subheader("Ringkasan Akurasi Model (Test Set)")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Model Aktif", "Stacked LSTM")
col2.metric("Test MAE", f"Rp {mae_test:,.2f}")
col3.metric("Test RMSE", f"Rp {rmse_test:,.2f}")
col4.metric("Test MAPE", f"{mape_test:.2f}%")

st.divider()

# ==========================================
# 4. TAB DEMO: PREDIKSI MASA DEPAN & EVALUASI
# ==========================================
tab_future, tab_eval = st.tabs([
    "Prediksi Masa Depan (Di Luar Dataset)",
    "Validasi Akurasi pada Test Set"
])

with tab_future:
    last_dataset_date = df_test["tanggal"].max().strftime("%Y-%m-%d")
    st.markdown(f"### Peramalan Harga Beras Setelah `{last_dataset_date}`")
    st.info(
        f"Data historis terakhir berakhir pada **{last_dataset_date}**. "
        "Pilih jumlah hari kerja ke depan untuk memproyeksikan harga beras di luar dataset secara rekursif."
    )

    col_ctrl1, col_ctrl2 = st.columns([1, 2])
    with col_ctrl1:
        horizon = st.slider(
            "Jumlah Hari Kerja ke Depan (Horizon Prediksi):",
            min_value=1,
            max_value=60,
            value=20,
            help="Menggunakan hari kerja Senin–Jumat mengikuti pola pencatatan harga pasar."
        )

        future_df = forecast_future(df_test, horizon)
        last_actual_price = df_test[TARGET_COL].iloc[-1]
        end_pred_price = future_df[TARGET_COL].iloc[-1]
        end_pred_date = future_df["tanggal"].iloc[-1].strftime("%Y-%m-%d")

        st.metric(
            label=f"Proyeksi Harga pada {end_pred_date}",
            value=f"Rp {end_pred_price:,.2f} / kg",
            delta=f"{end_pred_price - last_actual_price:+,.2f} Rp vs {last_dataset_date}"
        )

        # Pilih tanggal spesifik di luar dataset untuk dicek detailnya
        selected_future_date = st.selectbox(
            "Cek Detail Tanggal Target:",
            options=future_df["tanggal"].dt.strftime("%Y-%m-%d").tolist(),
            index=len(future_df) - 1
        )
        detail_row = future_df[future_df["tanggal"].dt.strftime("%Y-%m-%d") == selected_future_date].iloc[0]
        st.success(f"Estimasi harga pada **{selected_future_date}**: **Rp {detail_row[TARGET_COL]:,.2f} / kg**")

    with col_ctrl2:
        # Gabungkan 30 hari terakhir historis + hasil forecast masa depan
        recent_hist = df_test.tail(30)
        fig_fut = go.Figure()
        fig_fut.add_trace(
            go.Scatter(
                x=recent_hist["tanggal"],
                y=recent_hist[TARGET_COL],
                mode="lines+markers",
                name="Data Historis Terakhir (Aktual)",
                line=dict(color="#1f77b4", width=2.5),
            )
        )
        fig_fut.add_trace(
            go.Scatter(
                x=future_df["tanggal"],
                y=future_df[TARGET_COL],
                mode="lines+markers",
                name="Prediksi Masa Depan (Out-of-Sample)",
                line=dict(color="#2ca02c", width=2.5, dash="dot"),
            )
        )
        fig_fut.update_layout(
            title=f"Proyeksi Harga Beras Jawa Timur ({horizon} Hari Kerja ke Depan)",
            xaxis_title="Tanggal",
            yaxis_title="Harga Beras (Rp/kg)",
            hovermode="x unified",
            height=420,
        )
        st.plotly_chart(fig_fut, use_container_width=True)

    st.markdown("#### Tabel Rincian Proyeksi Harga di Luar Dataset")
    tampil_future = pd.DataFrame({
        "Tanggal Prediksi": future_df["tanggal"].dt.strftime("%Y-%m-%d"),
        "Hari": future_df["tanggal"].dt.day_name(),
        "Estimasi Harga Beras (Rp/kg)": np.round(future_df[TARGET_COL], 2),
        "Rolling Mean 7 Hari (Rp)": np.round(future_df["rolling_mean_7"], 2),
        "Perubahan Harian (Rp)": np.round(future_df[TARGET_COL] - future_df["lag_1"], 2),
    })
    st.dataframe(tampil_future, use_container_width=True)

with tab_eval:
    st.markdown("### Validasi Performa Model pada Data Uji (`test-2.csv`)")
    fig_eval = go.Figure()
    fig_eval.add_trace(
        go.Scatter(
            x=dates_seq,
            y=y_actual_rp,
            mode="lines",
            name="Harga Aktual (Rp)",
            line=dict(color="#1f77b4", width=2.5),
        )
    )
    fig_eval.add_trace(
        go.Scatter(
            x=dates_seq,
            y=y_pred_rp,
            mode="lines",
            name="Prediksi Stacked LSTM (Rp)",
            line=dict(color="#ff7f0e", width=2, dash="dash"),
        )
    )
    fig_eval.update_layout(
        title="Perbandingan Harga Beras Aktual vs. Prediksi Model (Test Set)",
        xaxis_title="Tanggal",
        yaxis_title="Harga Beras (Rp/kg)",
        hovermode="x unified",
        height=420,
    )
    st.plotly_chart(fig_eval, use_container_width=True)