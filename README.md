# Counterflow Isı Değiştiricilerde Kirlenme (Fouling) Tahmini ve Bakım Optimizasyonu
🔗 **Canlı Demo:** [Streamlit Uygulamasını Aç](https://heat-exchanger-fouling-ml-xtr8qzn9xdnwqzganknvd8.streamlit.app/)

Rafineri ham petrol ön ısıtma (Crude Oil Preheat) ünitesindeki ters akışlı (counterflow) bir ısı değiştirici için **fizik tabanlı simülasyon ($\varepsilon$-NTU & Kern-Seaton)**, **XGBoost ile 14 günlük kirlenme tahmini** ve **enerji kaybı–temizlik maliyeti optimizasyonu** sunan uçtan uca makine öğrenmesi projesi.

![Dashboard Önizleme](reports/figures/dashboard_preview.png)

## Problem Tanımı
Endüstriyel ısı değiştiricilerde zamanla oluşan kirlenme (fouling), toplam ısı transfer katsayısını ($U$) düşürerek ciddi enerji kaybına yol açar. Bakım periyotlarının sabit takvimlerle planlanması iki maliyetli hataya neden olur:
* **Erken temizlik:** Gereksiz tesis duruşu ve bakım maliyeti.
* **Geç temizlik:** Isı yükü kaybını telafi etmek için fırında artan doğalgaz/yakıt faturası.

Bu proje, yalnızca gürültülü saha sensörlerinden (sıcaklık ve debi) anlık kirlenme direncini ($R_f$) türetir, 14 gün sonraki kirlenme seviyesini tahmin eder ve günlük toplam maliyeti minimize eden en kârlı bakım gününü belirler.

## Mühendislik ve Metodoloji

1. **Fizik Motoru (`src/physics.py`):**
   * İleri simülasyon için analitik **$\varepsilon$-NTU** counterflow çözümü.
   * Film sıcaklığına (Arrhenius) ve akış hızına (kayma gerilmesi / shear stress) bağlı **Kern-Seaton** kirlenme kinetiği.
   * Gerçekçi sensör gürültüsü (termokupl $\pm 0.3^\circ\text{C}$, debimetre $\pm \%1$), mevsimsel dalgalanma ve kısmi temizlik kalıntısı ile 1200 günlük (16 döngü) veri üretimi.
   * Ters hesaplama ile enerji dengesi ($Q$), counterflow LMTD, $U(t)$ ve $R_f(t) = \frac{1}{U(t)} - \frac{1}{U_{clean}}$ türetimi.

2. **Makine Öğrenmesi Modeli (`src/model.py`):**
   * Veri sızıntısını (data leakage) önlemek amacıyla yalnızca ölçülebilir sensör verileri ve bunlardan türetilen mühendislik özellikleri (film sıcaklığı, hareketli ortalamalar, 7 günlük $R_f$ eğimi, kümülatif termal maruziyet) kullanıldı.
   * Kronolojik bölme: İlk 12 döngü eğitim, son 4 görülmemiş döngü test.

3. **Ekonomik Bakım Optimizasyonu (`src/optimizer.py`):**
   * Kaybedilen ısı yükü ($\Delta Q$) fırın verimi ($\eta = 0.85$) üzerinden ekstra doğalgaz maliyetine çevrilerek temizlik + duruş maliyetiyle dengelendi.

## Temel Sonuçlar

| Metrik | Değer |
| :--- | :--- |
| **XGBoost $R^2$ (vs. Gerçek $R_f$, t+14 gün)** | `0.9849` |
| **XGBoost $R^2$ (vs. Ölçülen $R_f$, t+14 gün)** | `0.9779` |
| **XGBoost MAE** | `0.0500 × 10⁻³ m²·K/W` |
| **Naif Baz Modele Göre Hata Azaltımı** | `%85.9` |
| **Optimal Temizlik Periyodu** | `44 gün` ($R_f \approx 1.44 \times 10^{-3}$) |
| **Yıllık Net Tasarruf (vs. 74 gün mevcut ort.)** | `$23,308 / yıl` |
| **Yıllık Net Tasarruf (vs. 90 gün sabit takvim)** | `$41,031 / yıl` |

### Performans ve Optimizasyon Grafikleri
![Kirlenme Zaman Serisi](reports/figures/fouling_timeseries.png)
![Model Değerlendirme](reports/figures/model_evaluation.png)
![Bakım Optimizasyonu](reports/figures/maintenance_optimization.png)

## Proje Yapısı

```text
heat-exchanger-fouling-ml/
├── app/
│   └── dashboard.py        # İnteraktif Streamlit + Plotly arayüzü
├── data/                   # Üretilen sentetik sensör ve proses verisi
├── models/                 # Eğitilmiş XGBoost modeli (.joblib)
├── reports/figures/        # EDA, model ve optimizasyon grafikleri
├── src/
│   ├── physics.py          # Counterflow ε-NTU & Kern-Seaton fizik motoru
│   ├── eda_plots.py        # Keşifsel veri analizi grafikleri
│   ├── model.py            # Feature engineering & XGBoost eğitimi
│   └── optimizer.py        # Enerji kaybı vs. temizlik maliyeti optimizasyonu
└── requirements.txt
