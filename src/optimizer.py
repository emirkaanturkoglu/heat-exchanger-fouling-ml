from dataclasses import dataclass
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from physics import HeatExchangerConfig, solve_counterflow_ntu


@dataclass
class EconomicConfig:
    """Rafineri ön ısıtma eşanjörü için tipik bakım ve enerji maliyet parametreleri."""
    fuel_price_usd_per_mwh: float = 35.0   # Doğalgaz maliyeti [$/MWh] (~$10/MMBtu)
    furnace_efficiency: float = 0.85       # Fırın termal verimi
    cleaning_cost_usd: float = 18000.0     # Mekanik/CIP temizlik + işçilik + üretim kaybı [$]
    downtime_days: float = 2.0             # Temizlik için duruş süresi [gün]


def simulate_expected_cycle_costs(
    df: pd.DataFrame,
    hx_cfg: HeatExchangerConfig,
    eco_cfg: EconomicConfig,
    max_days: int = 110,
) -> pd.DataFrame:
    """
    Tarihsel döngülerdeki ortalama kirlenme profilini kullanarak
    1'den max_days'e kadar her olası temizlik periyodu için günlük maliyetleri hesaplar.
    """
    # Nominal temiz çalışma durumunda ısı yükü (Q_clean)
    _, _, q_clean_w = solve_counterflow_ntu(
        hx_cfg.t_hot_in_nom,
        hx_cfg.t_cold_in_nom,
        hx_cfg.m_hot_nom,
        hx_cfg.m_cold_nom,
        hx_cfg.u_clean,
        hx_cfg,
    )
    q_clean_mw = q_clean_w / 1e6

    # Tarihsel veriden gün bazlı ortalama Rf profili çıkar; eksik uzun günleri lineer uzat
    rf_by_day = df.groupby("days_since_cleaning")["Rf_meas"].mean()
    days = np.arange(0, max_days + 1)

    # Son 15 günün ortalama artış hızıyla (slope) yüksek günleri ekstrapole et
    valid_days = rf_by_day.index.values
    valid_rf = rf_by_day.values
    slope = np.polyfit(valid_days[-15:], valid_rf[-15:], 1)[0]

    rf_profile = []
    for d in days:
        if d in rf_by_day.index:
            rf_profile.append(max(0.0, float(rf_by_day.loc[d])))
        else:
            last_d = valid_days[-1]
            rf_profile.append(max(0.0, float(valid_rf[-1] + slope * (d - last_d))))

    # Her gün için ısı kaybı ve ekstra yakıt maliyeti
    daily_energy_cost = []
    for rf in rf_profile:
        u_curr = 1.0 / ((1.0 / hx_cfg.u_clean) + rf)
        _, _, q_curr_w = solve_counterflow_ntu(
            hx_cfg.t_hot_in_nom,
            hx_cfg.t_cold_in_nom,
            hx_cfg.m_hot_nom,
            hx_cfg.m_cold_nom,
            u_curr,
            hx_cfg,
        )
        dq_mw = max(0.0, q_clean_mw - (q_curr_w / 1e6))
        fuel_mwh_day = (dq_mw * 24.0) / eco_cfg.furnace_efficiency
        daily_energy_cost.append(fuel_mwh_day * eco_cfg.fuel_price_usd_per_mwh)

    daily_energy_cost = np.array(daily_energy_cost)
    cum_energy_cost = np.cumsum(daily_energy_cost)

    # Her N günlük temizlik periyodu için ortalama günlük maliyetler
    rows = []
    for n in range(15, max_days + 1):
        cycle_total_days = n + eco_cfg.downtime_days
        avg_clean_cost = eco_cfg.cleaning_cost_usd / cycle_total_days
        avg_energy_cost = cum_energy_cost[n - 1] / cycle_total_days
        total_daily_cost = avg_clean_cost + avg_energy_cost

        rows.append({
            "cleaning_interval_days": n,
            "Rf_at_cleaning": rf_profile[n - 1],
            "avg_cleaning_cost_per_day": avg_clean_cost,
            "avg_energy_loss_cost_per_day": avg_energy_cost,
            "total_cost_per_day": total_daily_cost,
        })

    return pd.DataFrame(rows)


def run_optimization_and_plot(df: pd.DataFrame) -> None:
    hx_cfg = HeatExchangerConfig()
    eco_cfg = EconomicConfig()

    cost_df = simulate_expected_cycle_costs(df, hx_cfg, eco_cfg, max_days=110)

    # Optimal temizlik günü (minimum toplam günlük maliyet)
    opt_idx = cost_df["total_cost_per_day"].idxmin()
    opt_row = cost_df.loc[opt_idx]
    opt_day = int(opt_row["cleaning_interval_days"])
    opt_cost = float(opt_row["total_cost_per_day"])

    # Mevcut tesis ortalaması (tarihsel ortalama döngü süresi)
    hist_cycle_len = int(round(df.groupby("cycle_id")["days_since_cleaning"].max().mean()))
    hist_row = cost_df.loc[cost_df["cleaning_interval_days"] == hist_cycle_len].iloc[0]
    hist_cost = float(hist_row["total_cost_per_day"])

    # Sabit 90 günlük "ezbere" takvim kıyaslaması
    fixed90_row = cost_df.loc[cost_df["cleaning_interval_days"] == 90].iloc[0]
    fixed90_cost = float(fixed90_row["total_cost_per_day"])

    annual_savings_vs_hist = (hist_cost - opt_cost) * 365
    annual_savings_vs_90d = (fixed90_cost - opt_cost) * 365

    print("=== Bakım ve Enerji Maliyeti Optimizasyon Sonuçları ===")
    print(f"Optimal Temizlik Periyodu    : {opt_day} gün (Rf ≈ {opt_row['Rf_at_cleaning']*1e3:.2f} x 10^-3 m²K/W)")
    print(f"Optimal Günlük Toplam Maliyet: ${opt_cost:,.2f} / gün")
    print(f"Mevcut Ortalama ({hist_cycle_len} gün)     : ${hist_cost:,.2f} / gün  --> Yıllık Tasarruf: ${annual_savings_vs_hist:,.0f}")
    print(f"Sabit 90 Günlük Takvim       : ${fixed90_cost:,.2f} / gün  --> Yıllık Tasarruf: ${annual_savings_vs_90d:,.0f}")

    # Grafik çizimi
    fig_dir = Path("reports/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    # Sol: Klasik Maliyet Dengesi (Cost Trade-off U-Eğrisi)
    axes[0].plot(cost_df["cleaning_interval_days"], cost_df["avg_cleaning_cost_per_day"],
                 color="#457B9D", linestyle="--", lw=1.8, label="Ort. Temizlik Maliyeti")
    axes[0].plot(cost_df["cleaning_interval_days"], cost_df["avg_energy_loss_cost_per_day"],
                 color="#E76F51", linestyle="--", lw=1.8, label="Ort. Enerji Kaybı (Yakıt) Maliyeti")
    axes[0].plot(cost_df["cleaning_interval_days"], cost_df["total_cost_per_day"],
                 color="#1D3557", lw=2.5, label="Toplam Günlük Maliyet")

    axes[0].scatter([opt_day], [opt_cost], color="#2A9D8F", s=110, zorder=5,
                    label=f"Optimum: {opt_day}. Gün (${opt_cost:.0f}/gün)")
    axes[0].axvline(hist_cycle_len, color="gray", linestyle=":", lw=1.5,
                    label=f"Mevcut Ort. ({hist_cycle_len} gün)")

    axes[0].set_title("Bakım Periyodu Optimizasyonu (Enerji vs. Temizlik)")
    axes[0].set_xlabel("Temizlik Periyodu [Gün]")
    axes[0].set_ylabel("Ortalama Günlük Maliyet [$/gün]")
    axes[0].legend(frameon=True, fontsize=9)
    axes[0].grid(True, alpha=0.35, linestyle="--")

    # Sağ: Yakıt Fiyatı Duyarlılık Analizi (Sensitivity Analysis)
    fuel_prices = [25.0, 35.0, 50.0, 65.0]
    colors = ["#2A9D8F", "#1D3557", "#F4A261", "#D62828"]

    for price, col in zip(fuel_prices, colors):
        sim_eco = EconomicConfig(
            fuel_price_usd_per_mwh=price,
            furnace_efficiency=eco_cfg.furnace_efficiency,
            cleaning_cost_usd=eco_cfg.cleaning_cost_usd,
            downtime_days=eco_cfg.downtime_days,
        )
        sim_df = simulate_expected_cycle_costs(df, hx_cfg, sim_eco, max_days=110)
        best = sim_df.loc[sim_df["total_cost_per_day"].idxmin()]
        axes[1].plot(sim_df["cleaning_interval_days"], sim_df["total_cost_per_day"],
                     color=col, lw=2.0, label=f"Yakıt ${price:.0f}/MWh (Opt: {int(best['cleaning_interval_days'])} gün)")
        axes[1].scatter([best["cleaning_interval_days"]], [best["total_cost_per_day"]],
                        color=col, s=55, zorder=5)

    axes[1].set_title("Yakıt Fiyatı Duyarlılık Analizi (Optimal Gün Nasıl Kayar?)")
    axes[1].set_xlabel("Temizlik Periyodu [Gün]")
    axes[1].set_ylabel("Toplam Günlük Maliyet [$/gün]")
    axes[1].legend(frameon=True, fontsize=9)
    axes[1].grid(True, alpha=0.35, linestyle="--")

    plt.tight_layout()
    save_path = fig_dir / "maintenance_optimization.png"
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Grafik kaydedildi: {save_path}")


if __name__ == "__main__":
    df_raw = pd.read_csv("data/heat_exchanger_data.csv")
    run_optimization_and_plot(df_raw)