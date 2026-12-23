# Pneumonia AI — Türkçe

[English](README.md) · [Araştırma](docs/RESEARCH.md) · [Mimari](docs/ARCHITECTURE.md) · [Model kurulumu](docs/MODEL_SETUP.md) · [Sınırlamalar](docs/LIMITATIONS.md)

Fırat Üniversitesi bilgisayar mühendisliği kapsamında geliştirilen akademik proje; pediatrik akciğer radyografilerini NORMAL, BACTERIAL ve VIRAL sınıflarında incelemekte, akciğer segmentasyonu ve maskelemenin sınıflandırmaya etkisini araştırmaktadır.

> Yalnızca araştırma ve eğitim amaçlıdır; tanı, tedavi, triyaj veya hasta yönetimi için kullanılmamalıdır.

## Bulgular

| Ölçüm | Sonuç |
|---|---:|
| Sınıflandırma veri kümesi | 5.856 görüntü |
| Fine-tuned MobileNetV2 test doğruluğu | %81,98 |
| Makro F1 | 0,8003 |
| U-Net V3 Montgomery / Shenzhen Dice | 0,9719 / 0,9500 |
| Original + B3 ensemble test doğruluğu | %80,83 |

Farklı deney protokolleri doğrudan üstünlük sıralaması oluşturmaz. Test kümesi önceden incelenmiştir; hasta düzeyinde bağımsızlık doğrulanmamıştır.

## Uygulama

Streamlit arayüzü görüntü yükleme, nihai tahmin, segmentasyon, diğer modeller ve ablasyon deneyleri sekmelerini içerir. Nihai yöntem orijinal görüntü ile B3 alpha=0,50 yumuşak maskeli görüntünün MobileNetV2 skorlarını eşit ağırlıkla birleştirir. Araştırma kapsamında Grad-CAM, kalibrasyon ve istatistiksel karşılaştırmalar da incelenmiştir.

## Arayüz ön izlemesi

![Hata analizi arayüzü](assets/screenshots/06_error_analysis.png)

1 Kasım 2026 tarihli arayüz görüntüsü; toplu doğrulama sonuçlarını gösterir, klinik performans veya güncel arayüz kabul testi değildir.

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

## Araştırma güncellemesi

23 Aralık 2026 tarihinde araştırma makalesi revize edilmiş, Türkçe ve İngilizce sürümleri hazırlanmıştır. [Araştırma sonuçları](docs/RESEARCH.md) revize makaleyle karşılaştırılmıştır. Makalenin tam metni bu depoda paylaşılmamaktadır. Yayımlama ve yeniden dağıtım izinleri ayrıca doğrulanmalıdır; dergi kabulü veya yayını iddia edilmemektedir.

## Uygulama Ana Ekranı

Görüntü yükleme, navigasyon ve akademik kullanım uyarısı.

![Pneumonia AI Ana Ekran](assets/screenshots/01_dashboard.png)

## Teknik Doğrulama

Sekiz modelin tamaminda temiz ortam kurulumu, indirme,
SHA-256 ve sentetik girdi ile çalıştırma testleri başarılı oldu.

[Teknik doğrulama raporu](docs/VALIDATION.md)
