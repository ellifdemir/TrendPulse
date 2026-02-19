# Trend-Pulse 📊

**Trend-Pulse**, haber başlıkları ve YouTube yorumlarını bir araya getirerek bir konunun toplumsal nabzını ölçen, yapay zeka destekli bir duygu analizi ve kriz erken uyarı panelidir.

Kullanıcı, tek bir arama kutusuna konu başlığını yazar (ör. `enflasyon`, `seçim`, `climate change`), Trend-Pulse ise NewsAPI ve YouTube API üzerinden ilgili verileri toplar, metinleri analiz eder ve yöneticilere uygun bir özet üretir.

---

## Özellikler

- 🔍 **Çift Kaynaklı Veri Toplama**
  - Haber verileri: **NewsAPI**
  - Kullanıcı tepkileri: **YouTube yorumları**
  - Aynı konu için hem “resmi söylem”i hem de “halkın yorumlarını” yan yana okur.

- 🧠 **Hibrit Duygu Analizi**
  - Klasik sentiment modelleri (VADER, TextBlob) ile sayısal duygu skoru
  - YouTube ve haber duygu skorları ayrı ayrı ve toplamda hesaplanır
  - Kriz skorunu hesaplayan basit ama açıklanabilir bir metrik

- 🤖 **Gemini Destekli Stratejik Rapor**
  - Google Gemini ile:
    - Yönetici özeti
    - 24 saatlik risk / fırsat öngörüsü
    - Kriz skoru ve kriz uyarısı (alert)
    - Konu kümeleri ve her küme için kısa açıklama
  - Gemini kullanılamazsa, fallback mantığı ile veri temelli, daha uzun Türkçe özet üretir.

- 🌐 **Dil Duyarlı Akış**
  - Arama dilini **otomatik algılar** (Türkçe / İngilizce)
  - Haber ve YouTube metinlerini satır satır dil tespiti ile süzer:
    - Türkçe aramada sadece Türkçe başlıklar ve yorumlar
    - İngilizce aramada sadece İngilizce başlıklar ve yorumlar
  - Farklı diller karışmaz, rapor arama diline göre üretilir.

- 📈 **Görselleştirme ve Metrikler**
  - Haber / YouTube duygu dağılım grafikleri (Plotly)
  - Toplam, haber ve YouTube için ayrı duygu skorları
  - Ham veri tablosu: kaynak, yayıncı, içerik özeti, duygu skoru, emoji ile zenginleştirilmiş etiket (Pozitif / Negatif / Nötr)

- 💻 **Modern Tek Sayfa Arayüz**
  - Streamlit ile **tek sayfalık** (SPA hissiyatında) dashboard
  - Üstte onboarding / açıklama bölümü
  - Ortada “AI Analizi” kartı altında **Hemen Başla** butonu
  - Sayfanın altında her zaman görünen, merkezlenmiş analiz alanı (Trend-Pulse başlığı, arama çubuğu ve sonuçlar)
  - Hemen Başla butonuna tıklayınca sayfa yumuşak bir animasyonla analiz bölümüne kayar.

- 🔎 **Akıllı Arama Önerileri**
  - Arama kutusuna yazdığın kelimeye göre:
    - Türkçe ise Türkçe konu önerileri (`ekonomi`, `enflasyon`, `iklim krizi`, `yapay zeka`…)
    - İngilizce ise İngilizce konu önerileri (`economy`, `inflation`, `climate change`, `artificial intelligence`…)
  - Öneri butonlarına tıklayarak hızlıca hazır konularla analize başlayabilirsin.

---

## Kullanılan Teknolojiler

**Backend / Analiz:**
- Python 3.8+
- [pandas](https://pandas.pydata.org/)
- [TextBlob](https://textblob.readthedocs.io/)
- [vaderSentiment](https://github.com/cjhutto/vaderSentiment)
- [emoji](https://github.com/carpedm20/emoji)
- [langdetect](https://pypi.org/project/langdetect/)
- [google-generativeai](https://ai.google.dev/) (Gemini)

**Veri Kaynakları:**
- [NewsAPI](https://newsapi.org/) – haber başlıkları
- [YouTube Data API v3](https://developers.google.com/youtube/v3) – yorumlar

**Arayüz ve Görselleştirme:**
- [Streamlit](https://streamlit.io/)
- [Plotly](https://plotly.com/python/)
- [streamlit-antd-components](https://pypi.org/project/streamlit-antd-components/) (UI bileşenleri için hazır altyapı)

**Yapılandırma:**
- [python-dotenv](https://github.com/theskumar/python-dotenv) (.env üzerinden API anahtarları)

---

## Mimari Genel Bakış

- `app.py`
  - Streamlit arayüzü
  - Onboarding (tanıtım) bölümü
  - Arama alanı, öneriler, Hemen Başla butonu ve smooth scroll
  - Duygu metrikleri, grafikler, Gemini rapor kartı ve ham veri tablosu
- `data_fetcher.py`
  - `fetch_news_headlines(query, language)`  
    - NewsAPI’den ilgili başlıkları çeker
    - NewsAPI’nin desteklemediği diller için `language` parametresini göndermeyip hata almayı engeller
  - `fetch_youtube_comments(query, language)`
    - Aramayla ilişkili en uygun videoyu bulur
    - Yorumlar kapalıysa düzgün hata mesajı döner
- `analyzer.py`
  - Metinler için VADER tabanlı duygu analizi
  - Her belge için `polarity` ve kategorik `duygu` etiketi (Pozitif / Negatif / Nötr)
- `ai_engine.py`
  - Analiz edilen veriden Gemini için payload üretimi
  - `build_ai_analysis(df, topic, language)`:
    - Gemini varsa: JSON şemalı stratejik rapor üretir
    - Yoksa: metriklere göre açıklayıcı Türkçe fallback rapor üretir
- `requirements.txt`
  - Projede kullanılan tüm Python bağımlılıkları

---

## Kurulum

### 1. Depoyu Klonla

```bash
git clone https://github.com/<kullanici-adi>/TrendPulse.git
cd TrendPulse
```

### 2. Sanal Ortam Oluştur ve Aktifleştir

**Windows:**

```bash
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Bağımlılıkları Yükle

```bash
pip install -r requirements.txt
```

### 4. .env Dosyasını Hazırla

Proje kök dizinine `.env` dosyası oluştur:

```env
NEWS_API_KEY=your_newsapi_key_here
YOUTUBE_API_KEY=your_youtube_api_key_here
GEMINI_API_KEY=your_gemini_api_key_here
```

- `NEWS_API_KEY`: NewsAPI panelinden alabileceğin API anahtarı
- `YOUTUBE_API_KEY`: Google Cloud Console → YouTube Data API v3 anahtarı
- `GEMINI_API_KEY`: Google AI Studio / Gemini API anahtarı  
  - Eğer eklemezsen, AI raporu **fallback** modunda çalışır (veri temelli, ama LLM olmayan uzun rapor)

---

## Çalıştırma

```bash
 python -m streamlit run app.py
```

Komut çalıştıktan sonra tarayıcıda genelde şu adres açılır:

- http://localhost:8501/

---

## Kullanım

1. Sayfanın üst kısmında “Toplumsal Nabzı Yapay Zeka ile Ölçün” başlığı altında ürünün ne yaptığını anlatan rehber alanı görürsün.
2. “🧠 AI Analizi” kartının altındaki **Hemen Başla** butonuna tıkladığında sayfa yumuşak bir geçişle analiz bölümüne kayar.
3. Analiz bölümünde:
   - Ortada büyük **Trend-Pulse** başlığı
   - Hemen altında açıklama metni
   - Altında arama çubuğu + **Analizi Çalıştır** butonu yan yana yer alır.
4. Arama çubuğuna konu yazdığında, altında otomatik olarak o dile uygun **önerilen aramalar** listelenir.
5. **Analizi Çalıştır** dediğinde:
   - Haber başlıkları ve YouTube yorumları toplanır
   - Duygu analizi yapılır
   - Metrikler, grafikler, AI stratejik raporu ve ham veri tablosu ekranda görünür.

---

## Yol Haritası (Örnek)

- [ ] Daha fazla dil desteği (ör. Almanca, İspanyolca)
- [ ] Tarih filtresi ve zaman serisi analizi
- [ ] Farklı veri kaynakları (Twitter/X, Reddit vb.)
- [ ] Paneli çok kullanıcılı / proje bazlı hale getirme
- [ ] Hazır “senaryo” raporları (kriz simülasyonu, kampanya takibi vb.)

---

## Lisans

Bu proje için uygun bir lisans seçebilir, örneğin MIT veya Apache 2.0 lisans metnini buraya ekleyebilirsin.

## Görsel

![](image.png)

![](image-1.png)

![](image-2.png)

![](image-3.png)

![](image-4.png)