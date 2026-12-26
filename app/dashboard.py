import sys
from pathlib import Path

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# src klasöründeki modülleri sorunsuz içe aktarabilmek için
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "src"))

from model import build_features_and_target
from optimizer import EconomicConfig, simulate_expected_cycle_costs
from physics import HeatExchangerConfig

st.set_page_config(
    page_title="Isı Değiştirici Kirlenme & Bakım Optimizasyonu",
    page_icon="🔥",
    layout="wide",
)


@st.cache_data
def load_data():
    df_raw = pd.read_csv(ROOT_DIR / "data" / "heat_exchanger_data.csv")
    df_feat = build_features_and_target(df_raw, horizon_days=14)
    return df_raw, df_feat


@st.cache_resource
def load_model_bundle():
    return joblib.load(ROOT_DIR / "models" / "fouling_xgb.joblib")


df_raw, df_feat = load_data()
bundle = load_model_bundle()
xgb_model = bundle["model"]
feature_cols = bundle["features"]
hx_cfg = HeatExchangerConfig()

# --- BAŞLIK ---
st.title("Counterflow Isı Değiştirici: Kirlenme (Fouling) Tahmini & Bakım Optimizasyonu")
st.markdown(
    "Rafineri ham petrol ön ısıtma eşanjörü için **fizik tabanlı ($\\varepsilon$-NTU / Kern-Seaton)** "
    "performans takibi, **XGBoost** ile 14 günlük kirlenme tahmini ve **ekonomik bakım optimizasyonu**."
)

# --- YAN PANEL (PARAMETRELER) ---
st.sidebar.header("Ekonomik Parametreler")
fuel_price = st.sidebar.slider("Doğalgaz / Yakıt Fiyatı ($/MWh)", 15.0, 90.0, 35.0, step=1.0)
furnace_eff = st.sidebar.slider("Fırın Termal Verimi (%)", 70, 95, 85, step=1) / 100.0
cleaning_cost = st.sidebar.slider("Temizlik + Duruş Maliyeti ($)", 5000, 40000, 18000, step=1000)
downtime_days = st.sidebar.slider("Temizlik Duruş Süresi (Gün)", 1.0, 5.0, 2.0, step=0.5)

st.sidebar.divider()
st.sidebar.header("Canlı Operasyon Simülasyonu")
test_df = df_feat[df_feat["cycle_id"] > 12].reset_index(drop=True)
selected_idx = st.sidebar.slider(
    "Test Setinden Operasyon Günü Seç",
    0,
    len(test_df) - 1,
    value=min(40, len(test_df) - 1),
)
current_row = test_df.iloc[selected_idx]

# --- OPTİMİZASYON HESABI ---
eco_cfg = EconomicConfig(
    fuel_price_usd_per_mwh=fuel_price,
    furnace_efficiency=furnace_eff,
    cleaning_cost_usd=float(cleaning_cost),
    downtime_days=downtime_days,
)
cost_df = simulate_expected_cycle_costs(df_raw, hx_cfg, eco_cfg, max_days=110)

opt_row = cost_df.loc[cost_df["total_cost_per_day"].idxmin()]
opt_day = int(opt_row["cleaning_interval_days"])
opt_cost = float(opt_row["total_cost_per_day"])
opt_rf_threshold = float(opt_row["Rf_at_cleaning"])

hist_cycle_len = int(round(df_raw.groupby("cycle_id")["days_since_cleaning"].max().mean()))
hist_cost = float(cost_df.loc[cost_df["cleaning_interval_days"] == hist_cycle_len, "total_cost_per_day"].iloc[0])
annual_savings = (hist_cost - opt_cost) * 365.0

# --- ML TAHMİNİ ---
pred_rf_14d = float(xgb_model.predict(current_row[feature_cols].to_frame().T)[0])
curr_rf = float(current_row["Rf_meas"])
curr_day = int(current_row["day"])
curr_cycle = int(current_row["cycle_id"])
days_in_cycle = int(current_row["days_since_cleaning"])

# --- KPI KARTLARI ---
c1, c2, c3, c4 = st.columns(4)
c1.metric("Optimal Temizlik Periyodu", f"{opt_day} Gün", f"Eşik Rf: {opt_rf_threshold*1e3:.2f} ×10⁻³")
c2.metric("Optimal Günlük Maliyet", f"${opt_cost:,.2f}", f"Mevcut ({hist_cycle_len}g): ${hist_cost:,.2f}")
c3.metric("Yıllık Tasarruf (vs Mevcut)", f"${annual_savings:,.0f} / yıl")
c4.metric(
    f"ML Tahmini (Gün {curr_day} → +14g)",
    f"{pred_rf_14d*1e3:.2f} ×10⁻³",
    f"+{(pred_rf_14d - curr_rf)*1e3:.2f} ×10⁻³ artış",
)

# Operasyonel Karar Uyarısı
if pred_rf_14d >= opt_rf_threshold:
    st.warning(
        f"**Bakım Önerisi (Döngü {curr_cycle}, {days_in_cycle}. gün):** 14 gün sonraki tahmini kirlenme "
        f"({pred_rf_14d*1e3:.2f} ×10⁻³ m²K/W), ekonomik temizlik eşiğini ({opt_rf_threshold*1e3:.2f} ×10⁻³) "
        f"aşıyor. Önümüzdeki 2 hafta içinde temizlik planlanması önerilir."
    )
else:
    st.success(
        f"**Normal Operasyon (Döngü {curr_cycle}, {days_in_cycle}. gün):** 14 gün sonraki tahmini kirlenme "
        f"({pred_rf_14d*1e3:.2f} ×10⁻³ m²K/W), ekonomik eşiğin ({opt_rf_threshold*1e3:.2f} ×10⁻³) altında."
    )

# --- GRAFİKLER ---
col_left, col_right = st.columns(2)

with col_left:
    fig_cost = go.Figure()
    fig_cost.add_trace(go.Scatter(
        x=cost_df["cleaning_interval_days"],
        y=cost_df["avg_cleaning_cost_per_day"],
        name="Temizlik Maliyeti",
        line=dict(color="#457B9D", dash="dash"),
    ))
    fig_cost.add_trace(go.Scatter(
        x=cost_df["cleaning_interval_days"],
        y=cost_df["avg_energy_loss_cost_per_day"],
        name="Enerji Kaybı (Yakıt)",
        line=dict(color="#E76F51", dash="dash"),
    ))
    fig_cost.add_trace(go.Scatter(
        x=cost_df["cleaning_interval_days"],
        y=cost_df["total_cost_per_day"],
        name="Toplam Günlük Maliyet",
        line=dict(color="#1D3557", width=3),
    ))
    fig_cost.add_trace(go.Scatter(
        x=[opt_day],
        y=[opt_cost],
        mode="markers",
        name=f"Optimum ({opt_day}. Gün)",
        marker=dict(color="#2A9D8F", size=12),
    ))
    fig_cost.update_layout(
        title="Ekonomik Bakım Periyodu Optimizasyonu",
        xaxis_title="Temizlik Periyodu [Gün]",
        yaxis_title="Ortalama Günlük Maliyet [$/gün]",
        height=430,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_cost, use_container_width=True)

with col_right:
    cyc_df = df_raw[df_raw["cycle_id"] == curr_cycle]
    past_df = cyc_df[cyc_df["day"] <= curr_day]

    fig_rf = go.Figure()
    fig_rf.add_trace(go.Scatter(
        x=past_df["days_since_cleaning"],
        y=past_df["Rf_meas"] * 1e3,
        name="Ölçülen Rf (Geçmiş)",
        line=dict(color="#1D3557", width=2.5),
    ))
    fig_rf.add_trace(go.Scatter(
        x=[days_in_cycle, days_in_cycle + 14],
        y=[curr_rf * 1e3, pred_rf_14d * 1e3],
        name="XGBoost 14 Günlük Tahmin",
        mode="lines+markers",
        line=dict(color="#E76F51", width=3, dash="dot"),
        marker=dict(size=9),
    ))
    fig_rf.add_hline(
        y=opt_rf_threshold * 1e3,
        line_dash="dash",
        line_color="#2A9D8F",
        annotation_text=f"Ekonomik Temizlik Eşiği ({opt_rf_threshold*1e3:.2f})",
    )
    fig_rf.update_layout(
        title=f"Döngü {curr_cycle}: Canlı Kirlenme Takibi & 14 Günlük ML Tahmini",
        xaxis_title="Son Temizlikten Beri Geçen Gün",
        yaxis_title="Rf × 10³ [m²·K/W]",
        height=430,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_rf, use_container_width=True)