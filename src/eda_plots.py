from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

# Grafiklerin temiz ve profesyonel görünmesi için genel stil
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#FAFAFA",
    "axes.grid": True,
    "grid.alpha": 0.35,
    "grid.linestyle": "--",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
})


def plot_timeseries_overview(df: pd.DataFrame, out_dir: Path, max_days: int = 400) -> None:
    """İlk max_days için Rf, U ve Q değişimini temizlik olaylarıyla birlikte çizer."""
    sub = df[df["day"] <= max_days]
    clean_days = sub.loc[sub["cleaned_today"] == 1, "day"]

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

    # 1. Kirlenme Direnci (Rf)
    axes[0].plot(sub["day"], sub["Rf_meas"] * 1e3, color="#5C9EAD", alpha=0.65, lw=1.0, label="Ölçülen $R_f$ (Sensör)")
    axes[0].plot(sub["day"], sub["Rf_true"] * 1e3, color="#1D3557", lw=2.0, label="Gerçek $R_f$")
    axes[0].set_ylabel(r"$R_f \times 10^3$ [$\mathrm{m^2\cdot K/W}$]")
    axes[0].set_title(f"Counterflow Isı Değiştirici Performans ve Kirlenme Profili (İlk {max_days} Gün)")
    axes[0].legend(loc="upper right", frameon=True)

    # 2. Isı Transfer Katsayısı (U)
    axes[1].plot(sub["day"], sub["U_meas"], color="#E9C46A", alpha=0.75, lw=1.0, label="Ölçülen $U$")
    axes[1].plot(sub["day"], sub["U_true"], color="#E76F51", lw=2.0, label="Gerçek $U$")
    axes[1].axhline(450.0, color="gray", linestyle=":", lw=1.2, label="$U_{clean}$ (450)")
    axes[1].set_ylabel(r"$U$ [$\mathrm{W/(m^2\cdot K)}$]")
    axes[1].legend(loc="upper right", frameon=True)

    # 3. Isı Yükü (Q)
    axes[2].plot(sub["day"], sub["Q_meas_MW"], color="#2A9D8F", alpha=0.6, lw=1.0, label="Ölçülen $Q$")
    axes[2].plot(sub["day"], sub["Q_true_MW"], color="#264653", lw=1.8, label="Gerçek $Q$")
    axes[2].set_ylabel("Isı Yükü $Q$ [MW]")
    axes[2].set_xlabel("Operasyon Günü")
    axes[2].legend(loc="upper right", frameon=True)

    # Temizlik günlerini dikey çizgilerle işaretle
    for ax in axes:
        for i, c_day in enumerate(clean_days):
            lbl = "Temizlik (CIP/Mekanik)" if i == 0 and ax is axes[0] else None
            ax.axvline(c_day, color="#D62828", linestyle="--", alpha=0.6, lw=1.1, label=lbl)
    axes[0].legend(loc="upper right", frameon=True)

    plt.tight_layout()
    save_path = out_dir / "fouling_timeseries.png"
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Kaydedildi: {save_path}")


def plot_engineering_diagnostics(df: pd.DataFrame, out_dir: Path) -> None:
    """Enerji dengesi hata dağılımı ve döngüler arası kirlenme hızı farkını çizer."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Sol Grafik: Enerji Dengesi Hatası Dağılımı
    err = df["energy_balance_err_pct"]
    threshold = 5.0
    outliers_pct = (err > threshold).mean() * 100

    axes[0].hist(err, bins=35, color="#457B9D", edgecolor="white", alpha=0.85)
    axes[0].axvline(threshold, color="#D62828", linestyle="--", lw=1.8,
                    label=f"%5 Eşik (Aşan günler: %{outliers_pct:.1f})")
    axes[0].set_title("Sensör Kalitesi: Enerji Dengesi Hatası Dağılımı")
    axes[0].set_xlabel(r"$|Q_{hot} - Q_{cold}| / Q_{avg}$ [%]")
    axes[0].set_ylabel("Gün Sayısı")
    axes[0].legend(frameon=True)

    # Sağ Grafik: Farklı Temizlik Döngülerinin Kirlenme Hızı Karşılaştırması
    sample_cycles = [1, 4, 8, 12, 15]
    colors = ["#1D3557", "#2A9D8F", "#E9C46A", "#F4A261", "#E76F51"]

    for cyc, col in zip(sample_cycles, colors):
        c_df = df[df["cycle_id"] == cyc]
        if not c_df.empty:
            avg_t_hot = c_df["T_hot_in_meas"].mean()
            axes[1].plot(
                c_df["days_since_cleaning"],
                c_df["Rf_true"] * 1e3,
                lw=2.0,
                color=col,
                label=f"Döngü {cyc} (Ort. $T_{{h,in}}$: {avg_t_hot:.1f}°C)"
            )

    axes[1].set_title("Döngüler Arası Kirlenme Kinetiği Farkı")
    axes[1].set_xlabel("Son Temizlikten Beri Geçen Gün")
    axes[1].set_ylabel(r"Gerçek $R_f \times 10^3$ [$\mathrm{m^2\cdot K/W}$]")
    axes[1].legend(frameon=True, fontsize=9)

    plt.tight_layout()
    save_path = out_dir / "engineering_diagnostics.png"
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Kaydedildi: {save_path}")


if __name__ == "__main__":
    data_path = Path("data/heat_exchanger_data.csv")
    figures_dir = Path("reports/figures")
    figures_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    plot_timeseries_overview(df, figures_dir, max_days=400)
    plot_engineering_diagnostics(df, figures_dir)