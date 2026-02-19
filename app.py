import streamlit as st
import pandas as pd
import plotly.express as px
from typing import Tuple, List, Dict

from data_fetcher import fetch_news_headlines, fetch_youtube_comments
from analyzer import analyze_documents
from ai_engine import build_ai_analysis
from langdetect import detect, LangDetectException


st.set_page_config(
    page_title="Trend-Pulse",
    page_icon="📊",
    layout="wide",
)

st.markdown(
    """
    <style>
    html {
        scroll-behavior: smooth;
    }
    .tp-navbar {
        display: flex;
        align-items: center;
        justify-content: flex-end;
        padding: 0.1rem 0.75rem 0.2rem 0.75rem;
    }
    div.stButton > button {
        background-color: #2ecc71 !important;
        color: #ffffff !important;
        border: none !important;
        padding: 0.5rem 1rem !important;
        border-radius: 999px !important;
        cursor: pointer !important;
        font-weight: 600 !important;
    }
    div.stButton > button:hover {
        background-color: #27ae60 !important;
        color: #ffffff !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


SUGGESTION_TOPICS_TR: List[str] = [
    "ekonomi",
    "enflasyon",
    "döviz kuru",
    "faiz kararı",
    "seçim",
    "deprem",
    "iklim krizi",
    "enerji krizi",
    "yapay zeka",
    "teknoloji",
    "kripto para",
    "borsa",
    "sağlık sistemi",
    "eğitim politikası",
    "göç politikası",
]


SUGGESTION_TOPICS_EN: List[str] = [
    "economy",
    "inflation",
    "exchange rate",
    "interest rates",
    "elections",
    "earthquake",
    "climate change",
    "energy crisis",
    "artificial intelligence",
    "technology",
    "cryptocurrency",
    "stock market",
    "healthcare system",
    "education policy",
    "immigration policy",
]


def _sentiment_distribution(df: pd.DataFrame, source: str) -> pd.DataFrame:
    subset = df[df["kaynak_tipi"] == source]
    if subset.empty:
        return pd.DataFrame({"duygu": [], "adet": []})
    counts = subset["duygu"].value_counts().reset_index()
    counts.columns = ["duygu", "adet"]
    return counts


def _detect_language(query: str) -> str:
    text = (query or "").strip()
    if not text:
        return "tr"

    lowered = text.lower()
    for ch in "çğıöşü":
        if ch in lowered:
            return "tr"

    if len(text) <= 3:
        return "tr"

    try:
        code = detect(text)
    except LangDetectException:
        return "tr"
    if code == "tr":
        return "tr"
    if code == "en":
        return "en"
    return "tr"


def _filter_docs_by_language(
    docs: List[Dict[str, str]], language: str
) -> List[Dict[str, str]]:
    if language not in ("tr", "en"):
        return docs

    filtered: list[dict] = []
    for doc in docs:
        text = str(doc.get("text") or "").strip()
        if not text:
            continue
        try:
            code = detect(text)
        except LangDetectException:
            code = None
        if language == "tr" and code == "tr":
            filtered.append(doc)
        elif language == "en" and code == "en":
            filtered.append(doc)

    return filtered or docs


def _render_top_cta() -> None:
    st.markdown("<div class='tp-navbar'>", unsafe_allow_html=True)
    col_spacer, col_right = st.columns([8, 2])
    with col_spacer:
        st.markdown("", unsafe_allow_html=True)
    with col_right:
        if st.button(
            "Hemen Başla",
            key="top_start_button",
            use_container_width=True,
        ):
            st.session_state["scroll_to_analysis"] = True
    st.markdown("</div>", unsafe_allow_html=True)


def _render_metrics(df: pd.DataFrame) -> None:
    if df.empty:
        return

    overall_score = float(df["polarity"].mean())
    news_df = df[df["kaynak_tipi"] == "news"]
    yt_df = df[df["kaynak_tipi"] == "youtube"]

    news_score = float(news_df["polarity"].mean()) if not news_df.empty else 0.0
    yt_score = float(yt_df["polarity"].mean()) if not yt_df.empty else 0.0

    def _label_from_score(score: float) -> str:
        if score > 0.1:
            return "Genel Duygu: Pozitif"
        if score < -0.1:
            return "Genel Duygu: Negatif"
        return "Genel Duygu: Nötr"

    label = _label_from_score(overall_score)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            label="🧠 Toplam Duygu Skoru",
            value=f"{overall_score:.2f}",
            delta=label,
        )
    with col2:
        st.metric(
            label="📰 Haber Duygu Skoru",
            value=f"{news_score:.2f}",
        )
    with col3:
        st.metric(
            label="🎥 YouTube Duygu Skoru",
            value=f"{yt_score:.2f}",
        )


def _render_charts(df: pd.DataFrame) -> None:
    col1, col2 = st.columns(2)

    with col1:
        news_dist = _sentiment_distribution(df, "news")
        st.subheader("📰 Haber Başlıkları Duygu Dağılımı")
        if news_dist.empty:
            st.info("Gösterilecek haber verisi bulunamadı.")
        else:
            fig_news = px.bar(
                news_dist,
                x="duygu",
                y="adet",
                color="duygu",
                color_discrete_map={
                    "Pozitif": "#2ecc71",
                    "Negatif": "#e74c3c",
                    "Nötr": "#95a5a6",
                },
            )
            fig_news.update_layout(
                margin=dict(l=10, r=10, t=40, b=10),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_news, use_container_width=True)

    with col2:
        yt_dist = _sentiment_distribution(df, "youtube")
        st.subheader("🎥 YouTube Yorumları Duygu Dağılımı")
        if yt_dist.empty:
            st.info("Gösterilecek YouTube yorumu bulunamadı.")
        else:
            fig_yt = px.bar(
                yt_dist,
                x="duygu",
                y="adet",
                color="duygu",
                color_discrete_map={
                    "Pozitif": "#2ecc71",
                    "Negatif": "#e74c3c",
                    "Nötr": "#95a5a6",
                },
            )
            fig_yt.update_layout(
                margin=dict(l=10, r=10, t=40, b=10),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_yt, use_container_width=True)


def _render_ai_report(df: pd.DataFrame, topic: str) -> None:
    if df.empty:
        return

    language = _detect_language(topic)
    ai_result = build_ai_analysis(df, topic, language)

    strategic_summary = ai_result.get("strategic_summary", "")
    trend_forecast = ai_result.get("trend_forecast", "")
    crisis_score = float(ai_result.get("crisis_score", 0.0))
    crisis_alert = bool(ai_result.get("crisis_alert", False))
    clusters = ai_result.get("clusters") or []

    with st.expander("AI Stratejik Raporu 🧠", expanded=True):
        if strategic_summary:
            st.markdown(f"**Yönetici Özeti:** {strategic_summary}")
        if trend_forecast:
            st.markdown(f"**24 Saatlik Öngörü:** {trend_forecast}")

        if crisis_alert:
            st.warning(f"Kriz Uyarısı (🚨) - Kriz Skoru: {crisis_score:.0f}/100")
        else:
            st.info(f"Kriz Skoru: {crisis_score:.0f}/100")

        if clusters:
            st.markdown("**Konu Kümeleri ve Duygu Puanları:**")
            cols = st.columns(min(len(clusters), 3))
            for idx, cluster in enumerate(clusters[:3]):
                col = cols[idx]
                with col:
                    name = cluster.get("name", "Küme")
                    score = float(cluster.get("sentiment_score", 0.0))
                    desc = cluster.get("description", "")
                    status = "⚪ Nötr"
                    if score > 0.1:
                        status = "🟢 Pozitif"
                    elif score < -0.1:
                        status = "🔴 Negatif"
                    st.metric(
                        label=f"{name} ({status})",
                        value=f"{score:.2f}",
                    )
                    if desc:
                        st.caption(desc)


def _render_onboarding() -> None:
    st.markdown(
        "<h2 style='text-align: center; margin-bottom: 0.5rem;'>Toplumsal Nabzı Yapay Zeka ile Ölçün</h2>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<p style='text-align: center; color: gray; max-width: 720px; margin: 0 auto 2rem auto;'>"
        "Trend-Pulse, NewsAPI haber başlıkları ile YouTube yorumlarını birleştirerek "
        "toplumun gerçek zamanlı duygu dalgalanmalarını yapay zeka destekli olarak analiz eder."
        "</p>",
        unsafe_allow_html=True,
    )

    st.markdown(
        "<h3 style='text-align: center;'>Nasıl Çalışır?</h3>",
        unsafe_allow_html=True,
    )
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            "<h4 style='text-align: center;'>🔍 Veri Toplama</h4>",
            unsafe_allow_html=True,
        )
        st.markdown(
            "<p style='text-align: center;'>NewsAPI ve YouTube üzerinden seçtiğiniz "
            "konuyla ilgili güncel haberler ve yorumlar otomatik olarak toplanır.</p>",
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            "<h4 style='text-align: center;'>🧠 AI Analizi</h4>",
            unsafe_allow_html=True,
        )
        st.markdown(
            "<p style='text-align: center;'>VADER ve Gemini tabanlı hibrit analiz "
            "motoru, metinleri duygu, ton ve risk sinyalleri açısından değerlendirir.</p>",
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div style='text-align: center; margin-top: 0.75rem;'>
                <a href='#analiz-bolumu' style='text-decoration: none;'>
                    <button
                        style='background-color: #2ecc71; color: #ffffff; border: none;
                               padding: 0.5rem 1rem; border-radius: 999px;
                               cursor: pointer; font-weight: 600;'>
                        Hemen Başla
                    </button>
                </a>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            "<h4 style='text-align: center;'>📈 Stratejik Rapor</h4>",
            unsafe_allow_html=True,
        )
        st.markdown(
            "<p style='text-align: center;'>Ortaya çıkan sonuçlar, kriz skoru ve "
            "yönetici özeti ile birlikte stratejik kararlar için sade bir şekilde "
            "sunulur.</p>",
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.subheader("Öne Çıkan Özellikler")
    f1, f2, f3 = st.columns(3)
    with f1:
        st.markdown("#### ⚡ Gerçek Zamanlı Takip")
        st.markdown(
            "Haber akışı ve kullanıcı yorumlarını aynı anda takip ederek "
            "konunun nabzını anlık olarak görselleştirir."
        )
    with f2:
        st.markdown("#### 😀 Emoji Hassasiyeti")
        st.markdown(
            "Emojileri anlamlarına çevirerek duygu analizine dahil eder; "
            "sadece kelimeleri değil tonu da yakalar."
        )
    with f3:
        st.markdown("#### 🧠 AI Stratejist")
        st.markdown(
            "Gemini tabanlı strateji motoru, haberler ile halkın tepkisini "
            "karşılaştırarak yönetici seviyesinde içgörüler üretir."
        )

    st.markdown("---")
    st.subheader("Görsel Bakış")
    donut_fig = px.pie(
        names=["Pozitif", "Nötr", "Negatif"],
        values=[45, 35, 20],
        hole=0.65,
        color=["Pozitif", "Nötr", "Negatif"],
        color_discrete_map={
            "Pozitif": "#2ecc71",
            "Negatif": "#e74c3c",
            "Nötr": "#95a5a6",
        },
    )
    donut_fig.update_layout(
        showlegend=True,
        margin=dict(l=40, r=40, t=40, b=40),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(donut_fig, use_container_width=True)
    st.caption(
        "Örnek görsel: Trend-Pulse arka planda benzer dağılımları gerçek veriler "
        "üzerinden dinamik olarak hesaplar."
    )

    st.markdown("---")


def _render_search_row() -> Tuple[str, bool]:
    col1, col2 = st.columns([5, 1])
    with col1:
        query = st.text_input(
            label="Arama konusu",
            value="ekonomi",
            placeholder="Aramak istediğiniz konu...",
            label_visibility="collapsed",
            key="query_input",
        )

        text = (query or "").strip()
        if text:
            lang = _detect_language(text)
            base_list = SUGGESTION_TOPICS_TR if lang == "tr" else SUGGESTION_TOPICS_EN
            lowered = text.lower()
            suggestions = [
                topic
                for topic in base_list
                if lowered in topic.lower() and topic.lower() != lowered
            ][:5]

            if suggestions:
                st.markdown(
                    "<p style='font-size: 0.85rem; color: gray; margin-top: 0.25rem;'>"
                    "Önerilen aramalar:</p>",
                    unsafe_allow_html=True,
                )
                cols = st.columns(len(suggestions))
                for idx, topic in enumerate(suggestions):
                    with cols[idx]:
                        if st.button(
                            topic,
                            key=f"suggest_{idx}",
                            use_container_width=True,
                        ):
                            st.session_state["query_input"] = topic
                            st.experimental_rerun()

    with col2:
        search_button = st.button(
            "Analizi Çalıştır",
            use_container_width=True,
            key="run_analysis_button",
        )
    return query, search_button
def _render_raw_table(df: pd.DataFrame) -> None:
    st.markdown("---")
    st.subheader("📊 Ham Veri Görünümü")
    if df.empty:
        st.info("Henüz veri yok. Yukarıdaki arama ile başlayabilirsin.")
        return

    display_df = df.copy()
    display_df["Kaynak"] = display_df["kaynak_tipi"].map(
        {"news": "Haber", "youtube": "YouTube"}
    )
    display_df["Yayıncı/Yazar"] = display_df["sağlayıcı"]
    display_df["İçerik Özeti"] = display_df["metin"]
    display_df["Duygu Skoru"] = display_df["polarity"].round(2)
    def _icon_label(value: str) -> str:
        if value == "Pozitif":
            return "🟢 Pozitif"
        if value == "Negatif":
            return "🔴 Negatif"
        if value == "Nötr":
            return "⚪ Nötr"
        return value

    display_df["Analiz Sonucu"] = display_df["duygu"].map(_icon_label)

    display_df = display_df[
        ["Kaynak", "Yayıncı/Yazar", "İçerik Özeti", "Duygu Skoru", "Analiz Sonucu"]
    ]

    def _sentiment_style(val: str) -> str:
        if "Pozitif" in val:
            return "color: #2ecc71; font-weight: 600"
        if "Negatif" in val:
            return "color: #e74c3c; font-weight: 600"
        if "Nötr" in val:
            return "color: #95a5a6; font-weight: 600"
        return ""

    styled_df = display_df.style.applymap(
        _sentiment_style, subset=["Analiz Sonucu"]
    )

    st.dataframe(
        styled_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Kaynak": st.column_config.TextColumn(
                "Kaynak", width="small"
            ),
            "Yayıncı/Yazar": st.column_config.TextColumn(
                "Yayıncı/Yazar", width="medium"
            ),
            "İçerik Özeti": st.column_config.TextColumn(
                "İçerik Özeti", width="large"
            ),
            "Duygu Skoru": st.column_config.NumberColumn(
                "Duygu Skoru",
                format="%.2f",
                width="small",
            ),
            "Analiz Sonucu": st.column_config.TextColumn(
                "Analiz Sonucu", width="small"
            ),
        },
    )


def main() -> None:
    _render_onboarding()

    st.markdown(
        "<div id='analiz-bolumu'></div>",
        unsafe_allow_html=True,
    )
    col_left, col_center, col_right = st.columns([1, 4, 1])
    with col_center:
        st.markdown(
            "<h1 style='text-align: center; margin-bottom: 0.25rem; font-size: 2.8rem;'>Trend-Pulse</h1>",
            unsafe_allow_html=True,
        )
        st.markdown(
            "<p style='color: gray; margin-bottom: 1.0rem; text-align: center;'>"
            "Haber başlıkları ve YouTube yorumları üzerinden toplumsal duygu analizi"
            "</p>",
            unsafe_allow_html=True,
        )
        query, search_button = _render_search_row()

    if not query:
        return

    language = _detect_language(query)

    df = pd.DataFrame()

    if search_button:
        with st.spinner("Veriler getiriliyor ve analiz ediliyor..."):
            try:
                news_docs = fetch_news_headlines(query, language=language)
            except Exception as exc:
                st.error(f"Haberler alınırken hata oluştu: {exc}")
                news_docs = []

            try:
                yt_docs, video_id, yt_error = fetch_youtube_comments(
                    query, language=language
                )
            except Exception as exc:
                yt_docs = []
                video_id = None
                yt_error = f"YouTube verisi alınırken beklenmeyen bir hata oluştu: {exc}"

            if yt_error:
                st.warning(yt_error)
            if video_id:
                st.caption(f"Analiz edilen YouTube video ID: {video_id}")

            all_docs = news_docs + yt_docs
            all_docs = _filter_docs_by_language(all_docs, language)
            if not all_docs:
                st.warning("Seçilen konu için analiz edilecek veri bulunamadı.")
            else:
                df = analyze_documents(all_docs)

    if not df.empty:
        _render_metrics(df)
        _render_charts(df)
        _render_ai_report(df, query)
        _render_raw_table(df)

if __name__ == "__main__":
    main()
