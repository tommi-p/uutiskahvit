import asyncio
import datetime
from email.utils import format_datetime
import html
import io
import json
import os
import re
import time
import urllib.request
from xml.sax.saxutils import escape as xml_escape
import feedparser
import edge_tts
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

SITE_URL = "https://tommi-p.github.io/uutiskahvit"

RSS_FEEDS = [
    ("Yle Luetuimmat", "https://feeds.yle.fi/uutiset/v1/mostRead/YLE_UUTISET.rss"),
    ("Yle Pääuutiset", "https://feeds.yle.fi/uutiset/v1/majorHeadlines/YLE_UUTISET.rss"),
    ("Iltalehti Luetuimmat", "https://www.iltalehti.fi/rss/luetuimmat.xml"),
    ("Ilta-Sanomat", "https://www.is.fi/rss/tuoreimmat.xml"),
    ("Helsingin Sanomat", "https://www.hs.fi/rss/tuoreimmat.xml"),
]

HOURS_LIMIT = 14
NEWS_COUNT = 7
OUTPUT_DIR = "data"
VOICE_NOORA = "fi-FI-NooraNeural"
VOICE_HARRI = "fi-FI-HarriNeural"


class DialogueTurn(BaseModel):
    speaker: str = Field(description="Joko 'Noora' tai 'Harri'")
    text: str = Field(
        description=(
            "Luonnollinen, syventävä suomenkielinen repliikki (3–5 virkettä). "
            "Kaikki numerot, prosentit ja lyhenteet sanoiksi kirjoitettuna, ei erikoismerkkejä."
        )
    )


class NewsItem(BaseModel):
    title: str = Field(description="Lyhyt otsikko")
    source: str = Field(description="Uutislähde")
    summary: str = Field(description="3–4 lauseen kattava tiivistelmä")
    url: str = Field(description="Alkuperäinen linkki")


class EpisodeScript(BaseModel):
    episode_title: str = Field(description="Jakson otsikko")
    dialogue: list[DialogueTurn] = Field(
        description="Vähintään 18–24 vuoropuhelukierrosta, yhteensä 750–950 sanaa."
    )
    items: list[NewsItem] = Field(description="Valitut uutiset")


def extract_article_context(url: str, max_chars: int = 1600) -> str:
    if not url:
        return ""
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (compatible; UutiskahvitReader/1.0)"},
        )
        with urllib.request.urlopen(req, timeout=6) as resp:
            raw_html = resp.read().decode("utf-8", errors="ignore")

        clean_html = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw_html, flags=re.S | re.I)
        paragraphs = re.findall(r"<p[^>]*>(.*?)</p>", clean_html, flags=re.S | re.I)

        useful_texts = []
        for p in paragraphs:
            text = re.sub(r"<[^>]+>", " ", p)
            text = html.unescape(re.sub(r"\s+", " ", text)).strip()
            if len(text) > 70 and "eväste" not in text.lower() and "tilaa" not in text.lower():
                useful_texts.append(text)
            if sum(len(t) for t in useful_texts) >= max_chars:
                break

        return " ".join(useful_texts)[:max_chars]
    except Exception:
        return ""


def fetch_news() -> list[dict]:
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    cutoff = now_utc - datetime.timedelta(hours=HOURS_LIMIT)
    articles = []
    seen_titles = set()

    for source_name, url in RSS_FEEDS:
        feed = feedparser.parse(url)
        for entry in feed.entries[:10]:
            title = entry.get("title", "").strip()
            if not title or title.lower() in seen_titles:
                continue

            published_struct = entry.get("published_parsed") or entry.get("updated_parsed")
            if published_struct:
                pub_dt = datetime.datetime.fromtimestamp(
                    time.mktime(published_struct), tz=datetime.timezone.utc
                )
                if pub_dt < cutoff:
                    continue

            seen_titles.add(title.lower())
            link = entry.get("link", "").strip()
            rss_summary = re.sub(r"<[^>]+>", " ", entry.get("summary", "")).strip()

            articles.append(
                {
                    "source": source_name,
                    "title": title,
                    "rss_summary": rss_summary,
                    "link": link,
                }
            )

    for art in articles[:18]:
        extra = extract_article_context(art["link"])
        art["article_details"] = extra if extra else art["rss_summary"]

    return articles[:18]


def generate_script(articles: list[dict]) -> EpisodeScript:
    client = genai.Client()
    today_str = datetime.date.today().strftime("%d.%m.%Y")

    prompt = f"""
    Tänään on {today_str}.
    Alla on lista Suomen tuoreimmista ja luetuimmista uutisista taustatietoineen.

    Tehtäväsi on kirjoittaa täysimittainen, noin 5–6 minuutin pituinen (vähintään 800 sanaa) aamun uutispodcast "Uutiskahvit", jossa juontajat Noora ja Harri keskustelevat päivän {NEWS_COUNT} tärkeimmästä uutisesta.

    RAKENNE JA PITUUS (TÄRKEÄÄ):
    - Aloita lämpimällä noin 40 sanan johdannolla, jossa esitellään päivän pääaiheet.
    - Käsittele JOKAINEN {NEWS_COUNT} uutista syvällisesti 2–3 vuoropuhelukierroksena (noin 100–120 sanaa per uutinen):
      1. Ensimmäinen juontaja kertoo, mitä on tapahtunut ja missä (mainitse uutislähde).
      2. Toinen juontaja avaa taustatietoja, lukuja, syitä tai mitä asiasta seuraa seuraavaksi.
      3. Tarvittaessa lyhyt jatkokommentti ennen siirtymistä seuraavaan aiheeseen.
    - Lopeta lämminhenkiseen lopetukseen.

    PUHESYNTEESIN SÄÄNNÖT:
    - Kirjoita KAIKKI numerot, vuosiluvut, prosentit ja lyhenteet sanoiksi (esim. "kaksikymmentäviisi prosenttia", "Helsingin Sanomat").
    - Älä käytä sulkeita, tähtimerkkejä, vinoviivoja tai luettelomerkkejä.
    - Referoi tiedot omin sanoin äläkä kopioi lähdetekstiä sanasta sanaan.

    Uutiset taustatietoineen:
    {json.dumps(articles, ensure_ascii=False, indent=2)}
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=EpisodeScript,
            temperature=0.5,
            max_output_tokens=8192,
        ),
    )
    return EpisodeScript.model_validate_json(response.text)


async def generate_mp3(dialogue: list[DialogueTurn], output_path: str) -> None:
    audio_buffer = io.BytesIO()
    for turn in dialogue:
        is_noora = turn.speaker.strip().lower().startswith("noora")
        voice = VOICE_NOORA if is_noora else VOICE_HARRI
        rate = "+0%" if is_noora else "-2%"
        pitch = "+0Hz" if is_noora else "-2Hz"

        communicate = edge_tts.Communicate(turn.text, voice, rate=rate, pitch=pitch)
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_buffer.write(chunk["data"])

    with open(output_path, "wb") as f:
        f.write(audio_buffer.getvalue())


def generate_podcast_rss(
    episode: EpisodeScript,
    mp3_path: str,
    now_utc: datetime.datetime,
    word_count: int,
) -> str:
    base_url = SITE_URL.rstrip("/")
    mp3_size = os.path.getsize(mp3_path)
    duration_sec = max(60, int((word_count / 145) * 60))

    date_iso = now_utc.strftime("%Y-%m-%d")
    date_fi = now_utc.strftime("%d.%m.%Y")
    pub_date_rfc = format_datetime(now_utc)

    audio_url = f"{base_url}/data/jakso.mp3?v={date_iso}"
    guid = f"uutiskahvit-{date_iso}-{int(now_utc.timestamp())}"

    ep_title = xml_escape(f"{date_fi}: {episode.episode_title}")
    notes_lines = [f"Päivän {len(episode.items)} tärkeintä uutista:\n"]
    for i, item in enumerate(episode.items, start=1):
        notes_lines.append(f"{i}. {item.title} ({item.source}) – {item.summary}")
    description = xml_escape("\n".join(notes_lines))

    return f"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"
     xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd"
     xmlns:atom="http://www.w3.org/2005/Atom">
  <channel>
    <title>Uutiskahvit</title>
    <link>{xml_escape(base_url)}/</link>
    <atom:link href="{xml_escape(base_url)}/feed.xml" rel="self" type="application/rss+xml" />
    <language>fi</language>
    <description>Automaattinen aamun uutiskatsaus päivän tärkeimmistä puheenaiheista Nooran ja Harrin juontamana.</description>
    <itunes:author>Uutiskahvit</itunes:author>
    <itunes:explicit>false</itunes:explicit>
    <itunes:category text="News">
      <itunes:category text="Daily News" />
    </itunes:category>
    <item>
      <title>{ep_title}</title>
      <description>{description}</description>
      <pubDate>{pub_date_rfc}</pubDate>
      <guid isPermaLink="false">{guid}</guid>
      <enclosure url="{xml_escape(audio_url)}" length="{mp3_size}" type="audio/mpeg" />
      <itunes:duration>{duration_sec}</itunes:duration>
      <itunes:explicit>false</itunes:explicit>
    </item>
  </channel>
</rss>
"""


async def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    now_utc = datetime.datetime.now(datetime.timezone.utc)

    articles = fetch_news()
    if not articles:
        raise RuntimeError("Yhtään tuoretta uutista ei löytynyt.")

    episode = generate_script(articles)
    word_count = sum(len(t.text.split()) for t in episode.dialogue)
    print(f"Käsikirjoitus valmis: {len(episode.dialogue)} repliikkiä, {word_count} sanaa.")

    mp3_path = os.path.join(OUTPUT_DIR, "jakso.mp3")
    await generate_mp3(episode.dialogue, mp3_path)

    output_data = {
        "updated_at": now_utc.isoformat(),
        "date_label": now_utc.strftime("%d.%m.%Y"),
        "voice": "Noora & Harri (Neural)",
        "word_count": word_count,
        "episode_title": episode.episode_title,
        "script": "\n\n".join(f"{t.speaker}: {t.text}" for t in episode.dialogue),
        "items": [item.model_dump() for item in episode.items],
    }
    with open(os.path.join(OUTPUT_DIR, "jakso.json"), "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    rss_xml = generate_podcast_rss(episode, mp3_path, now_utc, word_count)
    with open("feed.xml", "w", encoding="utf-8") as f:
        f.write(rss_xml)

    print("Valmis!")


if __name__ == "__main__":
    asyncio.run(main())
