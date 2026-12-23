# Pneumonia AI — Türkçe

[English](README.md) · [Makale durumu](#araştırma-güncellemesi) · [Araştırma](docs/RESEARCH.md) · [Mimari](docs/ARCHITECTURE.md) · [Model kurulumu](docs/MODEL_SETUP.md) · [Sınırlamalar](docs/LIMITATIONS.md)

Pneumonia AI, pediatrik akciğer radyografilerinin NORMAL, BACTERIAL ve VIRAL veri kümesi etiketlerine göre sınıflandırılmasını ve akciğer segmentasyonunu inceleyen bir akademik araştırma prototipidir. Akciğer segmentasyonu ve maskelemenin sınıflandırma performansına etkisini araştırır ve eğitilmiş modelleri bir Streamlit arayüzünde birleştirir.

> Yalnızca araştırma ve eğitim amaçlıdır; tanı, tedavi, triyaj veya hasta yönetimi için kullanılmamalıdır.

## Bulgular

| Ölçüm | Sonuç |
|---|---:|
| Sınıflandırma veri kümesi | 5.856 görüntü |
| Fine-tuned MobileNetV2 test doğruluğu | %81,98 |
| Makro F1 | 0,8003 |
| U-Net V3 Montgomery / Shenzhen Dice | 0,9719 / 0,9500 |
| Original + B3 ensemble test doğruluğu | %80,83 |

Sınıflandırma test kümesi 960, ablasyon doğrulama kümesi 875 görüntü içerir. Farklı deney protokolleri doğrudan üstünlük sıralaması oluşturmaz. Test kümesi önceden incelenmiştir; hasta düzeyinde bağımsızlık doğrulanmamıştır.

**Temel bulgu:** Ortak ablasyon doğrulama protokolünde sert maskeleme doğruluğu orijinal görüntüdeki %79,89'dan B2 için %63,31'e düşürmüştür. Eşit ağırlıklı Original + B3 topluluk modeli %80,34 doğrulama doğruluğuna ulaşmıştır. Sabit topluluk modeli test protokolünde ensemble %80,83, orijinal kol ise %80,21 doğruluk elde etmiştir; istatistiksel üstünlük gösterilmemiştir. Akciğer maskelerindeki daha yüksek örtüşme, sınıflandırmayı her zaman iyileştirmez. [Ayrıntılı deney sonuçları](docs/RESEARCH.md).

## Uygulama

Streamlit arayüzü görüntü yükleme, nihai tahmin, segmentasyon, diğer modeller ve ablasyon deneyleri sekmelerini içerir. Nihai yöntem orijinal görüntü ile B3 alpha=0,50 yumuşak maskeli görüntünün MobileNetV2 skorlarını eşit ağırlıkla birleştirir. Araştırma kapsamında Grad-CAM, kalibrasyon ve istatistiksel karşılaştırmalar da incelenmiştir.

## Araştırma ve mühendislik özellikleri

- CNN, transfer öğrenme ve MobileNetV2 ince ayarı.
- U-Net ile segmentasyon, maske görselleştirme ve PNG dışa aktarma.
- Sert/yumuşak maskeleme ablasyonları ve eşit ağırlıklı skor birleştirme.
- Model karşılaştırmaları, toplu hata analizi ve kalibrasyon raporları.
- Keşif amaçlı Grad-CAM, bootstrap güven aralıkları ve McNemar testleri.
- Oturum yönetimli Streamlit arayüzü, görüntü özet (hash) kontrolleri ve CSV dışa aktarma.

## Arayüz ön izlemesi

![Hata analizi arayüzü](assets/screenshots/06_error_analysis.png)

1 Kasım 2026 tarihli arayüz görüntüsü; toplu doğrulama sonuçlarını gösterir, klinik performans veya güncel arayüz kabul testi değildir.

## Teknoloji altyapısı

Python 3.12 · TensorFlow 2.21 / Keras · Streamlit 1.65 · NumPy · pandas · Pillow · SciPy · scikit-learn · Matplotlib · Altair · OpenCV.

## Çıkarım akışı

```mermaid
flowchart TD
 A[Yüklenen radyografi] --> B[Orijinal RGB 224x224]
 A --> C[U-Net V3 gri ton 256x256]
 C --> D[İyileştirilmiş akciğer maskesi]
 D --> E[B3 yumuşak maskeleme alpha 0.50]
 E --> F[MobileNetV2 B3]
 B --> G[MobileNetV2 orijinal]
 F --> H[Eşit ağırlıklı skor ortalaması]
 G --> H
 H --> I[Araştırma sınıf skorları ve çıktılar]
```

Nihai arayüz 50/50 topluluk modelini kullanır; deneysel bias ayarlı veya iki aşamalı modelleri kullanmaz.

## Kurulum

Windows CPU ve Python 3.12 referans ortamı için:

```powershell
git clone https://github.com/ozgurkzlkaya/PneumoniaAI-ChestXRay-Classification-Segmentation.git
Set-Location PneumoniaAI-ChestXRay-Classification-Segmentation
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

[Model kurulum rehberindeki](docs/MODEL_SETUP.md) sekiz ağırlığı yerleştirdikten sonra:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Tarayıcıda http://localhost:8501 adresini açın. Model ağırlıkları iki mevcut Release üzerinden sağlanır; veri kümeleri kaynak ağacına dahil değildir. Örnek düzeyindeki raporlar mevcut ağaçtan çıkarılmıştır ancak eski Git geçmişinde bulunur. Paylaşım izinleri ayrıca doğrulanmalıdır. Ayrıntılı deney tabloları ve sınırlamalar yukarıdaki dokümantasyon bağlantılarındadır.

## Proje yapısı

| Yol | Amaç |
|---|---|
| `app.py` | Görüntü analizi ve çıkarım |
| `pages/` | Hata analizi ve platform rehberi |
| `scripts/` | Eğitim, değerlendirme ve araştırma araçları |
| `experiments/` | Seçilmiş deney çıktıları |
| `docs/` | Araştırma ve kurulum dokümantasyonu |
| `requirements.txt` | Referans bağımlılıklar |

## Araştırma güncellemesi

Fırat Üniversitesi, Bilgisayar Mühendisliği, 2026 — ortak araştırma projesi.

**Makale başlığı:** *Pediatrik Akciğer Radyografilerinde Çok Sınıflı Pnömoni Sınıflandırması: Segmentasyon ve Maskelemenin Etkisi.*

23 Aralık 2026 tarihinde araştırma makalesi revize edilmiş, Türkçe ve İngilizce sürümleri hazırlanmıştır. [Araştırma sonuçları](docs/RESEARCH.md) revize makaleyle karşılaştırılmıştır. Makalenin tam metni bu depoda paylaşılmamaktadır. Yayımlama ve yeniden dağıtım izinleri ayrıca doğrulanmalıdır; dergi kabulü veya yayını iddia edilmemektedir.

## Uygulama Ana Ekranı

Görüntü yükleme, navigasyon ve akademik kullanım uyarısı.

![Pneumonia AI Ana Ekran](assets/screenshots/01_dashboard.png)

## Teknik Doğrulama

Sekiz modelin tamamında temiz ortam kurulumu, indirme,
SHA-256 ve sentetik girdi ile çalıştırma testleri başarılı oldu.

[Teknik doğrulama raporu](docs/VALIDATION.md)
