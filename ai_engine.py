import json
import os
from typing import Any, Dict, List, Optional

import pandas as pd
from dotenv import load_dotenv

try:
    import google.generativeai as genai
except Exception:
    genai = None


load_dotenv()


GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
_gemini_model: Optional[Any] = None


def _get_gemini_model() -> Optional[Any]:
    global _gemini_model

    if genai is None:
        return None

    if _gemini_model is not None:
        return _gemini_model

    if not GEMINI_API_KEY:
        return None

    try:
        genai.configure(api_key=GEMINI_API_KEY)
        _gemini_model = genai.GenerativeModel("gemini-1.5-flash")
    except Exception:
        _gemini_model = None

    return _gemini_model


def _compute_crisis_score(df: pd.DataFrame) -> Dict[str, Any]:
    if df.empty or "polarity" not in df.columns:
        return {"score": 0.0, "alert": False}

    values = df["polarity"].tolist()
    n = len(values)
    if n < 3:
        mean_val = float(df["polarity"].mean())
        return {
            "score": float(abs(mean_val) * 50.0),
            "alert": False,
        }

    split = max(n // 3, 1)
    early_mean = float(sum(values[:split]) / split)
    recent_mean = float(sum(values[-split:]) / split)
    diff = early_mean - recent_mean

    raw_score = (diff + 1.0) / 2.0 * 100.0
    if raw_score < 0.0:
        raw_score = 0.0
    if raw_score > 100.0:
        raw_score = 100.0

    alert = diff > 0.3 and recent_mean < 0.0

    return {"score": raw_score, "alert": alert}


def _build_analysis_payload(df: pd.DataFrame, topic: str, language: str) -> Dict[str, Any]:
    overall_mean = float(df["polarity"].mean()) if not df.empty else 0.0

    news_df = df[df["kaynak_tipi"] == "news"]
    yt_df = df[df["kaynak_tipi"] == "youtube"]

    news_mean = float(news_df["polarity"].mean()) if not news_df.empty else 0.0
    yt_mean = float(yt_df["polarity"].mean()) if not yt_df.empty else 0.0

    news_counts = news_df["duygu"].value_counts().to_dict() if not news_df.empty else {}
    yt_counts = yt_df["duygu"].value_counts().to_dict() if not yt_df.empty else {}

    news_texts = news_df["metin"].head(30).tolist()
    yt_texts = yt_df["metin"].head(30).tolist()

    yt_total = float(len(yt_df)) if not yt_df.empty else 0.0
    yt_neg = float((yt_df["polarity"] < -0.1).sum()) if not yt_df.empty else 0.0
    yt_neg_ratio = yt_neg / yt_total if yt_total > 0.0 else 0.0

    news_total = float(len(news_df)) if not news_df.empty else 0.0
    news_panic = float((news_df["polarity"] < -0.2).sum()) if not news_df.empty else 0.0
    news_panic_ratio = news_panic / news_total if news_total > 0.0 else 0.0

    payload: Dict[str, Any] = {
        "topic": topic,
        "language": language,
        "overall_mean_polarity": overall_mean,
        "news_mean_polarity": news_mean,
        "youtube_mean_polarity": yt_mean,
        "news_sentiment_counts": news_counts,
        "youtube_sentiment_counts": yt_counts,
        "news_texts": news_texts,
        "youtube_texts": yt_texts,
        "youtube_negative_ratio": yt_neg_ratio,
        "news_panic_ratio": news_panic_ratio,
    }

    return payload


def _call_gemini_for_analysis(payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    model = _get_gemini_model()
    if model is None:
        return None

    try:
        topic = str(payload.get("topic", ""))
        language = str(payload.get("language", "tr"))
        news_texts = payload.get("news_texts") or []
        youtube_texts = payload.get("youtube_texts") or []

        if not isinstance(news_texts, list):
            news_texts = []
        if not isinstance(youtube_texts, list):
            youtube_texts = []

        news_preview = news_texts[:10]
        youtube_preview = youtube_texts[:10]

        if language == "en":
            prompt = (
                "You are an AI strategy analyst. Use the news headlines and YouTube "
                "comments below to produce a deep, topic-specific analysis.\n\n"
                f"Search Topic: {topic}.\n"
                f"News: {news_preview}.\n"
                f"Comments: {youtube_preview}.\n"
                "Please analyse these data points and write an original executive "
                "summary and risk/opportunity assessment in English.\n\n"
                "Explicitly answer: What divergence or alignment exists between the "
                "official news headlines and the real YouTube comments of the public?\n\n"
                "Make your 24-hour forecast as concrete as possible, based on key "
                "terms in the text (for example 'inflation', 'new update', 'crisis', "
                "'election', 'currency').\n\n"
                "Compute a crisis score between 0 and 100. Use in particular the "
                "negative ratio in YouTube comments and the panic/crisis emphasis in "
                "news headlines. Do not return random or constant values.\n\n"
                "Below you also receive the same data in JSON format. You may use the "
                "'youtube_negative_ratio' and 'news_panic_ratio' fields when computing "
                "the crisis score.\n\n"
                "Return exactly one valid JSON object and no extra text.\n\n"
                "Required JSON schema:\n"
                "{\n"
                '  "strategic_summary": "Executive summary (including sentiment divergence)",\n'
                '  "trend_forecast": "Concrete 24h risk/opportunity analysis",\n'
                '  "crisis_score": numeric crisis score between 0 and 100,\n'
                '  "crisis_alert": true or false,\n'
                '  "clusters": [\n'
                '    {\n'
                '      "name": "Cluster name (e.g. Inflation, FX, Politics)",\n'
                '      "description": "Short English summary of this cluster",\n'
                '      "sentiment_score": numeric sentiment score between -1.0 and 1.0\n'
                "    }\n"
                "  ]\n"
                "}\n\n"
                "JSON data:\n"
                f"{json.dumps(payload, ensure_ascii=False)}"
            )
        else:
            prompt = (
                "Sen bir strateji analisti yapay zekasısın. Aşağıdaki haber başlıkları ve "
                "YouTube yorumlarını kullanarak konuya özel, derinlikli bir analiz üret.\n\n"
                f"Arama Konusu: {topic}.\n"
                f"Haberler: {news_preview}.\n"
                f"Yorumlar: {youtube_preview}.\n"
                "Lütfen bu verileri analiz ederek konuya özel, özgün bir yönetici özeti ve "
                "risk/fırsat tahmini yaz.\n\n"
                "Özellikle şu soruyu yanıtla: Resmi haber başlıkları ile halkın YouTube'daki "
                "gerçek yorumları arasında nasıl bir zıtlık veya uyum var?\n\n"
                "24 saatlik öngörünü mümkün olduğunca somut yap; metindeki anahtar kelimelere "
                "dayan (örneğin 'enflasyon', 'yeni güncelleme', 'kriz', 'seçim', 'döviz').\n\n"
                "Kriz skorunu 0 ile 100 arasında bir değer olarak hesapla. Bunu yaparken "
                "özellikle YouTube yorumlarındaki negatiflik oranını ve haberlerdeki panik/"
                "kriz vurgusunu dikkate al. Rastgele veya sabit değer verme.\n\n"
                "Aşağıda sana aynı veriler JSON formatında da sağlanıyor. Buradaki "
                "'youtube_negative_ratio' ve 'news_panic_ratio' alanlarını kriz skorunu "
                "hesaplarken kullanabilirsin.\n\n"
                "Sadece tek bir geçerli JSON nesnesi döndür; ekstra açıklama veya metin ekleme.\n\n"
                "Zorunlu JSON şeması:\n"
                "{\n"
                '  "strategic_summary": "Türkçe yönetsel özet (sentiment divergence dahil)",\n'
                '  "trend_forecast": "Önümüzdeki 24 saate dair somut risk/fırsat analizi",\n'
                '  "crisis_score": 0 ile 100 arasında sayısal kriz skoru,\n'
                '  "crisis_alert": true veya false,\n'
                '  "clusters": [\n'
                '    {\n'
                '      "name": "Küme adı (ör: Enflasyon, Döviz, Politika)",\n'
                '      "description": "Kümedeki içeriklerin kısa Türkçe özeti",\n'
                '      "sentiment_score": -1.0 ile 1.0 arasında sayısal duygu skoru\n'
                "    }\n"
                "  ]\n"
                "}\n\n"
                "JSON verisi:\n"
                f"{json.dumps(payload, ensure_ascii=False)}"
            )

        response = model.generate_content(prompt)
        text = response.text or ""
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        return None

    return None


def build_ai_analysis(df: pd.DataFrame, topic: str, language: str) -> Dict[str, Any]:
    if df.empty:
        return {
            "strategic_summary": "Henüz yeterli veri olmadığı için stratejik analiz üretilemedi.",
            "trend_forecast": "",
            "crisis_score": 0.0,
            "crisis_alert": False,
            "clusters": [],
        }

    payload = _build_analysis_payload(df, topic, language)
    crisis_fallback = _compute_crisis_score(df)

    gemini_result = _call_gemini_for_analysis(payload)

    if gemini_result is None:
        overall = float(payload.get("overall_mean_polarity", 0.0))
        news_mean = float(payload.get("news_mean_polarity", 0.0))
        yt_mean = float(payload.get("youtube_mean_polarity", 0.0))
        news_counts = payload.get("news_sentiment_counts") or {}
        yt_counts = payload.get("youtube_sentiment_counts") or {}
        topic_text = topic.strip() or "bu konu"

        news_total = int(sum(news_counts.values())) if isinstance(news_counts, dict) else 0
        yt_total = int(sum(yt_counts.values())) if isinstance(yt_counts, dict) else 0

        def _pct(count: int, total: int) -> int:
            if not total:
                return 0
            return int(round(100.0 * float(count) / float(total)))

        n_pos = int(news_counts.get("Pozitif", 0)) if isinstance(news_counts, dict) else 0
        n_neg = int(news_counts.get("Negatif", 0)) if isinstance(news_counts, dict) else 0
        n_neu = int(news_counts.get("Nötr", 0)) if isinstance(news_counts, dict) else 0

        y_pos = int(yt_counts.get("Pozitif", 0)) if isinstance(yt_counts, dict) else 0
        y_neg = int(yt_counts.get("Negatif", 0)) if isinstance(yt_counts, dict) else 0
        y_neu = int(yt_counts.get("Nötr", 0)) if isinstance(yt_counts, dict) else 0

        news_pos_pct = _pct(n_pos, news_total)
        news_neg_pct = _pct(n_neg, news_total)
        news_neu_pct = _pct(n_neu, news_total)

        yt_pos_pct = _pct(y_pos, yt_total)
        yt_neg_pct = _pct(y_neg, yt_total)
        yt_neu_pct = _pct(y_neu, yt_total)

        if overall > 0.15:
            overall_label = "Genel duygu daha çok pozitif tarafta."
        elif overall < -0.15:
            overall_label = "Genel duygu belirgin şekilde negatif ve temkinli."
        else:
            overall_label = "Genel duygu dengeli fakat kırılgan bir bantta."

        divergence = ""
        if news_pos_pct - yt_pos_pct >= 15 and yt_neg_pct - news_neg_pct >= 15:
            divergence = (
                "Haber başlıkları nispeten daha iyimser bir ton taşırken, "
                "YouTube yorumları daha eleştirel ve negatif bir algıya işaret ediyor."
            )
        elif yt_pos_pct - news_pos_pct >= 15 and news_neg_pct - yt_neg_pct >= 15:
            divergence = (
                "YouTube yorumları haber başlıklarına kıyasla daha iyimser; "
                "resmi söylemdeki olumsuzluk halkta aynı şiddette karşılık bulmuyor."
            )
        else:
            divergence = (
                "Haberler ile YouTube yorumları arasında belirgin bir ton farkı yok; "
                "iki kanal da benzer duygu dengesini yansıtıyor."
            )

        summary = (
            f"'{topic_text}' aramasında toplanan içeriklere göre {overall_label} "
            f"Yaklaşık {news_total} haber başlığı ve {yt_total} YouTube yorumu analiz edildi. "
            f"Haber tarafında duygu dağılımı yaklaşık olarak % {news_pos_pct} pozitif, "
            f"% {news_neg_pct} negatif ve % {news_neu_pct} nötr. "
            f"YouTube yorumlarında ise % {yt_pos_pct} pozitif, % {yt_neg_pct} negatif "
            f"ve % {yt_neu_pct} nötr bir yapı görülüyor. {divergence}"
        )

        if overall > 0.2 and yt_mean >= news_mean:
            forecast = (
                "Önümüzdeki 24 saatte tartışmanın pozitif tonda kalması ve "
                "özellikle sosyal medya tarafında iyimserliğin korunması beklenebilir. "
                "Yeni haber akışında ani bir kriz dili oluşmadıkça kriz dinamikleri sınırlı kalır."
            )
        elif overall < -0.2 and (yt_neg_pct > 40 or crisis_fallback["alert"]):
            forecast = (
                "Önümüzdeki 24 saatte negatif tonun derinleşmesi ve yeni olumsuz haberlerle "
                "duygunun daha da sertleşmesi olası görünüyor. Özellikle YouTube tarafındaki "
                "yüksek negatiflik, konu etrafında kriz anlatısının güçlenebileceğine işaret ediyor."
            )
        else:
            forecast = (
                "Önümüzdeki 24 saatte duygu seviyesinin dalgalı ama genel olarak benzer bantta "
                "seyretmesi beklenebilir. Haber akışında sıra dışı bir gelişme olmadığı sürece "
                "mevcut algı düzeyi korunur."
            )

        return {
            "strategic_summary": summary,
            "trend_forecast": forecast,
            "crisis_score": crisis_fallback["score"],
            "crisis_alert": crisis_fallback["alert"],
            "clusters": [],
        }

    clusters = gemini_result.get("clusters") or []
    if not isinstance(clusters, list):
        clusters = []

    normalized_clusters: List[Dict[str, Any]] = []
    for c in clusters:
        if not isinstance(c, dict):
            continue
        name = str(c.get("name") or "Küme")
        description = str(c.get("description") or "")
        try:
            score = float(c.get("sentiment_score"))
        except Exception:
            score = 0.0
        if score > 1.0:
            score = 1.0
        if score < -1.0:
            score = -1.0
        normalized_clusters.append(
            {
                "name": name,
                "description": description,
                "sentiment_score": score,
            }
        )

    try:
        crisis_score_val = float(gemini_result.get("crisis_score"))
    except Exception:
        crisis_score_val = crisis_fallback["score"]

    crisis_alert_val = gemini_result.get("crisis_alert")
    if not isinstance(crisis_alert_val, bool):
        crisis_alert_val = crisis_fallback["alert"]

    return {
        "strategic_summary": gemini_result.get(
            "strategic_summary",
            "Stratejik özet üretilemedi.",
        ),
        "trend_forecast": gemini_result.get(
            "trend_forecast",
            "",
        ),
        "crisis_score": crisis_score_val,
        "crisis_alert": crisis_alert_val,
        "clusters": normalized_clusters,
    }
