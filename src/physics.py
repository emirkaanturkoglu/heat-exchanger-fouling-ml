import numpy as np
import pandas as pd
from dataclasses import dataclass
from pathlib import Path


@dataclass
class HeatExchangerConfig:
    """Counterflow Shell & Tube Isı Değiştirici (Ham Petrol Ön Isıtma) tasarım parametreleri."""
    area: float = 120.0          # Isı transfer alanı A [m^2]
    u_clean: float = 450.0       # Temiz ısı transfer katsayısı U_clean [W/(m^2*K)]
    cp_hot: float = 2400.0       # Sıcak akışkan (Ağır gaz yağı / rezidü) cp [J/(kg*K)]
    cp_cold: float = 2200.0      # Soğuk akışkan (Ham petrol) cp [J/(kg*K)]
    
    # Nominal çalışma noktaları
    t_hot_in_nom: float = 240.0  # [°C]
    t_cold_in_nom: float = 110.0 # [°C]
    m_hot_nom: float = 25.0      # [kg/s]
    m_cold_nom: float = 30.0     # [kg/s]
    
    # Kern-Seaton / Arrhenius kirlenme kinetiği sabitleri
    k_dep: float = 1.8e-5        # Birikme hız sabiti [m^2*K/(W*gün)]
    k_rem: float = 0.004         # Sökülme (shear) hız sabiti [1/gün]
    ea_over_r: float = 5400.0    # Aktivasyon enerjisi / R (Ea/R) [K]


def solve_counterflow_ntu(
    t_h_in: float,
    t_c_in: float,
    m_h: float,
    m_c: float,
    u_overall: float,
    cfg: HeatExchangerConfig
) -> tuple[float, float, float]:
    """
    Epsilon-NTU yöntemi ile counterflow ısı değiştirici çıkış sıcaklıklarını
    ve ısı yükünü (Q) analitik olarak hesaplar.
    """
    c_h = m_h * cfg.cp_hot
    c_c = m_c * cfg.cp_cold
    c_min = min(c_h, c_c)
    c_max = max(c_h, c_c)
    c_r = c_min / c_max

    ntu = (u_overall * cfg.area) / c_min

    # Counterflow etkenlik (effectiveness) denklemi
    if np.isclose(c_r, 1.0, atol=1e-6):
        eps = ntu / (1.0 + ntu)
    else:
        exp_term = np.exp(-ntu * (1.0 - c_r))
        eps = (1.0 - exp_term) / (1.0 - c_r * exp_term)

    q_duty = eps * c_min * (t_h_in - t_c_in)  # [Watt]
    t_h_out = t_h_in - (q_duty / c_h)
    t_c_out = t_c_in + (q_duty / c_c)

    return t_h_out, t_c_out, q_duty


def calculate_inverse_physics(
    df: pd.DataFrame,
    cfg: HeatExchangerConfig
) -> pd.DataFrame:
    """
    Gerçek bir tesisteki gibi SADECE gürültülü sensör verilerini kullanarak
    Q, LMTD, anlık U ve ölçülen kirlenme direnci (Rf_measured) değerlerini türetir.
    """
    df = df.copy()

    # Sıcak ve soğuk taraftan ısı yükleri [W]
    q_hot = df["m_hot_meas"] * cfg.cp_hot * (df["T_hot_in_meas"] - df["T_hot_out_meas"])
    q_cold = df["m_cold_meas"] * cfg.cp_cold * (df["T_cold_out_meas"] - df["T_cold_in_meas"])
    
    # Enerji dengesi ortalaması ve tutarsızlık oranı (sensör arızası kontrolü için)
    df["Q_meas_MW"] = 0.5 * (q_hot + q_cold) / 1e6
    df["energy_balance_err_pct"] = (np.abs(q_hot - q_cold) / ((q_hot + q_cold) / 2.0)) * 100.0

    # Counterflow LMTD
    dt1 = df["T_hot_in_meas"] - df["T_cold_out_meas"]
    dt2 = df["T_hot_out_meas"] - df["T_cold_in_meas"]
    
    # Sayısal kararlılık için dt1 ≈ dt2 durumu kontrolü
    lmtd = np.where(
        np.isclose(dt1, dt2, atol=1e-4),
        0.5 * (dt1 + dt2),
        (dt1 - dt2) / np.log(dt1 / dt2)
    )
    df["LMTD_meas"] = lmtd

    # Anlık U ve ölçülen kirlenme direnci Rf
    df["U_meas"] = (df["Q_meas_MW"] * 1e6) / (cfg.area * df["LMTD_meas"])
    df["Rf_meas"] = (1.0 / df["U_meas"]) - (1.0 / cfg.u_clean)

    return df


def generate_synthetic_dataset(
    n_days: int = 1200,
    seed: int = 42,
    cfg: HeatExchangerConfig | None = None
) -> pd.DataFrame:
    """
    Çoklu temizlik döngüleri içeren günlük counterflow ısı değiştirici
    operasyon ve kirlenme veri seti üretir.
    """
    if cfg is None:
        cfg = HeatExchangerConfig()

    rng = np.random.default_rng(seed)
    t_ref_k = 0.5 * (cfg.t_hot_in_nom + cfg.t_cold_in_nom) + 273.15

    records = []
    rf_true = 0.0
    days_since_cleaning = 0
    cycle_id = 1
    
    # Tesiste mühendislerin düzensiz takvimle temizlik yaptığı gerçekçi eşik (Rf limiti)
    next_clean_threshold = rng.uniform(0.0018, 0.0026)

    # Proses değişkenlerinde gerçekçi otokorelasyon (AR1) için başlangıç sapmaları
    drift_th, drift_tc, drift_mh, drift_mc = 0.0, 0.0, 0.0, 0.0

    for day in range(n_days):
        # Mevsimsel etki + AR(1) proses dalgalanması
        season = np.sin(2.0 * np.pi * day / 365.0)
        drift_th = 0.85 * drift_th + rng.normal(0, 1.5)
        drift_tc = 0.85 * drift_tc + rng.normal(0, 1.2)
        drift_mh = 0.80 * drift_mh + rng.normal(0, 0.6)
        drift_mc = 0.80 * drift_mc + rng.normal(0, 0.8)

        t_h_in = np.clip(cfg.t_hot_in_nom + 4.0 * season + drift_th, 220.0, 265.0)
        t_c_in = np.clip(cfg.t_cold_in_nom + 6.0 * season + drift_tc, 95.0, 128.0)
        m_h = np.clip(cfg.m_hot_nom + drift_mh, 18.0, 32.0)
        m_c = np.clip(cfg.m_cold_nom + drift_mc, 22.0, 38.0)

        # Anlık gerçek U(t) ve çıkış sıcaklıkları
        u_true = 1.0 / ((1.0 / cfg.u_clean) + rf_true)
        t_h_out, t_c_out, q_true = solve_counterflow_ntu(t_h_in, t_c_in, m_h, m_c, u_true, cfg)

        # Sensör ölçüm gürültüleri (sıcaklık ±0.3°C, debi ±%1)
        t_h_in_meas = t_h_in + rng.normal(0, 0.3)
        t_c_in_meas = t_c_in + rng.normal(0, 0.3)
        t_h_out_meas = t_h_out + rng.normal(0, 0.3)
        t_c_out_meas = t_c_out + rng.normal(0, 0.3)
        m_h_meas = m_h * (1.0 + rng.normal(0, 0.01))
        m_c_meas = m_c * (1.0 + rng.normal(0, 0.01))

        # Temizlik olayı kontrolü
        cleaned_today = 0
        if rf_true >= next_clean_threshold:
            cleaned_today = 1

        records.append({
            "day": day,
            "cycle_id": cycle_id,
            "days_since_cleaning": days_since_cleaning,
            "T_hot_in_meas": t_h_in_meas,
            "T_hot_out_meas": t_h_out_meas,
            "T_cold_in_meas": t_c_in_meas,
            "T_cold_out_meas": t_c_out_meas,
            "m_hot_meas": m_h_meas,
            "m_cold_meas": m_c_meas,
            "U_true": u_true,
            "Rf_true": rf_true,
            "Q_true_MW": q_true / 1e6,
            "cleaned_today": cleaned_today,
        })

        # Bir sonraki gün için kirlenme güncellemesi
        if cleaned_today:
            # Gerçekçi temizlik: tamamen sıfırlanmaz, %3-%8 kalıntı kalabilir
            rf_true = rng.uniform(0.00005, 0.00018)
            days_since_cleaning = 0
            cycle_id += 1
            next_clean_threshold = rng.uniform(0.0018, 0.0026)
        else:
            t_film_k = 0.5 * (t_h_in + t_c_out) + 273.15
            arrhenius_factor = np.exp(-cfg.ea_over_r * (1.0 / t_film_k - 1.0 / t_ref_k))
            vel_ratio = m_c / cfg.m_cold_nom

            deposition = cfg.k_dep * arrhenius_factor * (vel_ratio ** -0.8)
            removal = cfg.k_rem * (vel_ratio ** 1.2) * rf_true
            
            # Küçük stokastik proses dalgalanması ile Euler adımı (dt = 1 gün)
            drf = (deposition - removal) * rng.uniform(0.85, 1.15)
            rf_true = max(0.0, rf_true + drf)
            days_since_cleaning += 1

    df = pd.DataFrame(records)
    df = calculate_inverse_physics(df, cfg)
    return df


if __name__ == "__main__":
    output_path = Path("data/heat_exchanger_data.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    config = HeatExchangerConfig()
    dataset = generate_synthetic_dataset(n_days=1200, seed=42, cfg=config)
    dataset.to_csv(output_path, index=False)

    print(f"Veri seti oluşturuldu: {output_path} ({len(dataset)} gün, {dataset['cycle_id'].max()} temizlik döngüsü)")
    print("\nÖzet İstatistikler:")
    print(dataset[["U_true", "U_meas", "Rf_true", "Rf_meas", "Q_meas_MW", "energy_balance_err_pct"]].describe().round(5))
    