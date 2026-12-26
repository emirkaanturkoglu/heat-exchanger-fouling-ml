from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor


def build_features_and_target(df: pd.DataFrame, horizon_days: int = 14) -> pd.DataFrame:
    """
    Sadece ölçülebilir sensör verilerinden fizik ve zaman serisi özellikleri üretir,
    horizon_days sonraki Rf değerini hedef (target) olarak tanımlar.
    """
    df = df.copy().sort_values("day").reset_index(drop=True)

    # 1. Sensör kalitesi filtresi: enerji dengesi hatası %5 üstündeki günleri işaretle/yumuşat
    bad_sensor = df["energy_balance_err_pct"] > 5.0
    df.loc[bad_sensor, ["Rf_meas", "U_meas"]] = np.nan
    df["Rf_meas"] = df.groupby("cycle_id")["Rf_meas"].transform(lambda s: s.interpolate().bfill().ffill())
    df["U_meas"] = df.groupby("cycle_id")["U_meas"].transform(lambda s: s.interpolate().bfill().ffill())

    # 2. Fiziksel mühendislik özellikleri (Feature Engineering)
    # Film sıcaklığı (Arrhenius kirlenme hızının ana sürücüsü)
    df["T_film_meas"] = 0.5 * (df["T_hot_in_meas"] + df["T_cold_out_meas"])
    # Sıcaklık farkları (yaklaşım sıcaklıkları)
    df["dT_hot"] = df["T_hot_in_meas"] - df["T_hot_out_meas"]
    df["dT_cold"] = df["T_cold_out_meas"] - df["T_cold_in_meas"]
    # Debi oranı
    df["flow_ratio"] = df["m_cold_meas"] / df["m_hot_meas"]

    # 3. Döngü içi zaman serisi özellikleri (hareketli ortalamalar, gecikmeler ve eğim)
    grp = df.groupby("cycle_id")
    df["Rf_roll_3d"] = grp["Rf_meas"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    df["Rf_roll_7d"] = grp["Rf_meas"].transform(lambda s: s.rolling(7, min_periods=1).mean())
    df["Rf_lag_7d"] = grp["Rf_meas"].shift(7)
    df["Rf_slope_7d"] = (df["Rf_roll_3d"] - df["Rf_lag_7d"]) / 7.0

    df["T_film_roll_7d"] = grp["T_film_meas"].transform(lambda s: s.rolling(7, min_periods=1).mean())
    df["m_cold_roll_7d"] = grp["m_cold_meas"].transform(lambda s: s.rolling(7, min_periods=1).mean())

    # Kümülatif termal maruziyet (döngü başından beri sıcaklık birikimi)
    df["cum_T_film"] = grp["T_film_meas"].cumsum() / 1000.0

    # 4. Hedef değişken: aynı temizlik döngüsü içinde horizon_days sonraki Rf
    df["target_Rf_future"] = grp["Rf_meas"].shift(-horizon_days)
    df["target_Rf_true_future"] = grp["Rf_true"].shift(-horizon_days)

    # Lag ve hedef sebebiyle NaN oluşan satırları temizle
    df_model = df.dropna(subset=["Rf_lag_7d", "Rf_slope_7d", "target_Rf_future"]).reset_index(drop=True)
    return df_model


def train_and_evaluate(df_model: pd.DataFrame, horizon_days: int = 14) -> None:
    feature_cols = [
        "days_since_cleaning",
        "T_hot_in_meas",
        "T_cold_in_meas",
        "m_hot_meas",
        "m_cold_meas",
        "LMTD_meas",
        "Q_meas_MW",
        "U_meas",
        "Rf_meas",
        "T_film_meas",
        "dT_hot",
        "dT_cold",
        "flow_ratio",
        "Rf_roll_3d",
        "Rf_roll_7d",
        "Rf_slope_7d",
        "T_film_roll_7d",
        "m_cold_roll_7d",
        "cum_T_film",
    ]

    # Kronolojik bölme: İlk 12 döngü Eğitim, Sonraki döngüler Test
    split_cycle = 12
    train_df = df_model[df_model["cycle_id"] <= split_cycle]
    test_df = df_model[df_model["cycle_id"] > split_cycle]

    X_train, y_train = train_df[feature_cols], train_df["target_Rf_future"]
    X_test, y_test = test_df[feature_cols], test_df["target_Rf_future"]
    y_test_true = test_df["target_Rf_true_future"]

    model = XGBRegressor(
        n_estimators=400,
        learning_rate=0.03,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    # Değerlendirme (hem ölçülen hem de gürültüsüz gerçek Rf'ye karşı)
    mae_meas = mean_absolute_error(y_test, preds)
    rmse_meas = np.sqrt(mean_squared_error(y_test, preds))
    r2_meas = r2_score(y_test, preds)
    r2_true = r2_score(y_test_true, preds)

    # Naif baz model (Naive Baseline): "14 gün sonra da bugünle aynı kalır" varsayımı
    naive_mae = mean_absolute_error(y_test, test_df["Rf_meas"])

    print(f"=== {horizon_days} Gün Sonraki Kirlenme (Rf) Tahmin Sonuçları (Test: Döngü {split_cycle+1}+) ===")
    print(f"Eğitim satırı: {len(train_df)} | Test satırı: {len(test_df)}")
    print(f"XGBoost MAE  (vs Ölçülen Rf): {mae_meas * 1e3:.4f} x 10^-3 m²K/W")
    print(f"XGBoost RMSE (vs Ölçülen Rf): {rmse_meas * 1e3:.4f} x 10^-3 m²K/W")
    print(f"XGBoost R²   (vs Ölçülen Rf): {r2_meas:.4f}")
    print(f"XGBoost R²   (vs Gerçek Rf) : {r2_true:.4f}")
    print(f"Naif Baz Model MAE          : {naive_mae * 1e3:.4f} x 10^-3 m²K/W")
    print(f"Baz Modele Göre İyileşme    : %{(1 - mae_meas / naive_mae) * 100:.1f}")

    # Modeli kaydet
    model_dir = Path("models")
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": feature_cols, "horizon": horizon_days}, model_dir / "fouling_xgb.joblib")
    print(f"\nModel kaydedildi: {model_dir / 'fouling_xgb.joblib'}")

    # Tahmin vs Gerçek + Feature Importance Grafiği
    plot_model_results(test_df, preds, model, feature_cols, horizon_days)


def plot_model_results(test_df, preds, model, feature_cols, horizon_days: int) -> None:
    fig_dir = Path("reports/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    # Sol: Test setinde zaman serisi tahmini
    axes[0].plot(test_df["day"], test_df["target_Rf_true_future"] * 1e3, color="#1D3557", lw=2.0, label="Gerçek $R_f$ (t+14)")
    axes[0].plot(test_df["day"], preds * 1e3, color="#E76F51", lw=1.8, linestyle="--", label="XGBoost Tahmini (t+14)")
    axes[0].set_title(f"Test Seti: {horizon_days} Gün Sonrası $R_f$ Tahmini (Görülmemiş Döngüler)")
    axes[0].set_xlabel("Operasyon Günü")
    axes[0].set_ylabel(r"$R_f \times 10^3$ [$\mathrm{m^2\cdot K/W}$]")
    axes[0].legend(frameon=True)
    axes[0].grid(True, alpha=0.35, linestyle="--")

    # Sağ: En önemli 10 özellik
    importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=True).tail(10)
    importances.plot(kind="barh", ax=axes[1], color="#2A9D8F", edgecolor="white")
    axes[1].set_title("Modelin En Çok Kullandığı 10 Özellik (Feature Importance)")
    axes[1].set_xlabel("Önem Skoru")
    axes[1].grid(True, axis="x", alpha=0.35, linestyle="--")

    plt.tight_layout()
    save_path = fig_dir / "model_evaluation.png"
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Grafik kaydedildi: {save_path}")


if __name__ == "__main__":
    df_raw = pd.read_csv("data/heat_exchanger_data.csv")
    df_model = build_features_and_target(df_raw, horizon_days=14)
    train_and_evaluate(df_model, horizon_days=14)