import os
from typing import List, Dict, Tuple, Optional

from dotenv import load_dotenv
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from newsapi import NewsApiClient


load_dotenv()


NEWS_API_KEY = os.getenv("NEWS_API_KEY")
YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY")


def _validate_api_keys() -> None:
    if not NEWS_API_KEY:
        raise RuntimeError("NEWS_API_KEY .env dosyasında bulunamadı")
    if not YOUTUBE_API_KEY:
        raise RuntimeError("YOUTUBE_API_KEY .env dosyasında bulunamadı")


def fetch_news_headlines(
    query: str, limit: int = 10, language: str = "en"
) -> List[Dict[str, str]]:
    _validate_api_keys()
    client = NewsApiClient(api_key=NEWS_API_KEY)

    supported_languages = {
        "ar",
        "de",
        "en",
        "es",
        "fr",
        "he",
        "it",
        "nl",
        "no",
        "pt",
        "ru",
        "se",
        "ud",
        "zh",
    }

    kwargs = {
        "q": query,
        "sort_by": "relevancy",
        "page_size": limit,
    }
    if language in supported_languages:
        kwargs["language"] = language

    response = client.get_everything(**kwargs)

    articles = response.get("articles", []) or []
    results: List[Dict[str, str]] = []

    for article in articles[:limit]:
        title = article.get("title") or ""
        if not title:
            continue
        source_name = (article.get("source") or {}).get("name") or "NewsAPI"
        results.append(
            {
                "source": "news",
                "provider": source_name,
                "text": title,
            }
        )

    return results


def _search_top_youtube_video(query: str, language: str) -> Optional[str]:
    youtube = build("youtube", "v3", developerKey=YOUTUBE_API_KEY)

    search_kwargs = {
        "q": query,
        "part": "snippet",
        "type": "video",
        "order": "relevance",
        "maxResults": 1,
    }
    if language in ("tr", "en"):
        search_kwargs["relevanceLanguage"] = language

    request = youtube.search().list(**search_kwargs)
    response = request.execute()

    items = response.get("items", []) or []
    if not items:
        return None

    return items[0]["id"]["videoId"]


def fetch_youtube_comments(
    query: str, limit: int = 15, language: str = "en"
) -> Tuple[List[Dict[str, str]], Optional[str], Optional[str]]:
    _validate_api_keys()

    try:
        video_id = _search_top_youtube_video(query, language)
    except HttpError:
        return [], None, "YouTube arama isteği sırasında hata oluştu"

    if not video_id:
        return [], None, "Sorgu için uygun YouTube videosu bulunamadı"

    youtube = build("youtube", "v3", developerKey=YOUTUBE_API_KEY)

    try:
        request = youtube.commentThreads().list(
            part="snippet",
            videoId=video_id,
            maxResults=limit,
            order="relevance",
            textFormat="plainText",
        )
        response = request.execute()
    except HttpError as exc:
        error_message = str(exc)
        if "commentsDisabled" in error_message or "disabled comments" in error_message:
            return [], video_id, "Bu video için yorumlar devre dışı bırakılmış"
        return [], video_id, "YouTube yorumları alınırken hata oluştu"

    items = response.get("items", []) or []
    results: List[Dict[str, str]] = []

    for item in items[:limit]:
        snippet = (
            (item.get("snippet") or {})
            .get("topLevelComment", {})
            .get("snippet", {})
        )
        text = snippet.get("textDisplay") or snippet.get("textOriginal") or ""
        if not text:
            continue
        author = snippet.get("authorDisplayName") or "YouTube Kullanıcısı"
        results.append(
            {
                "source": "youtube",
                "provider": author,
                "text": text,
            }
        )

    return results, video_id, None
