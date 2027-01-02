# ==============================================================================
# Daily Paywall-Free News Briefing Builder (GitHub Actions -> GitHub Pages)
# ==============================================================================
# Scrapes all 10 UK & international paywall-free topics in parallel, groups
# matching stories with TF-IDF (no AI hallucinations), and builds a fast,
# self-contained interactive webpage at site/index.html.
# ==============================================================================

import calendar
import concurrent.futures
import html
import json
import math
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qsl, quote_plus, urlencode, urlparse, urlunparse
from zoneinfo import ZoneInfo

import feedparser
import requests
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ==============================================================================
# 1. CONFIGURATION & YOUR 10 DEFAULT TOPICS
# ==============================================================================

UK_TZ = ZoneInfo("Europe/London")
DEFAULT_LOOKBACK_HOURS = 48
FETCH_TIMEOUT_SEC = 12
MAX_ITEMS_PER_FEED = 50
MAX_WORKERS = 14
USER_AGENT = "DailyNewsBriefingBot/1.0 (Personal UK RSS Reader)"
OUTPUT_DIR = Path("site")

# Editor-curated front-page feeds checked purely for ranking signals (top 15
# entries each). Stories that already appear in your 10 topics get a boost and
# a subtle "Front page" badge without pulling unrelated TV/sport into the feed.
FRONTPAGE_FEEDS = [
    {"name": "BBC News", "url": "https://feeds.bbci.co.uk/news/rss.xml"},
    {"name": "The Guardian", "url": "https://www.theguardian.com/uk/rss"},
]
FRONTPAGE_TOP_N = 15

# Gentle topic weight used only in the default "Top stories first" sort so
# global crises aren't automatically buried beneath copy-paste domestic gossip.
TOPIC_PRIORITY_BOOST = {
    "World Events": 2.0,
    "World Defence": 2.0,
    "UK Defence": 1.6,
    "UK": 0.6,
    "Science & Tech": 0.4,
    "Education": 0.4,
}

# Generic newsroom words excluded during clustering so phrases like "live
# updates" or "latest report" don't merge unrelated headlines together.
NEWSROOM_STOP_WORDS = {
    "analysis", "breaking", "exclusive", "explained", "follow", "latest",
    "live", "news", "read", "report", "reported", "reportedly", "reports",
    "said", "say", "says", "story", "today", "update", "updated", "updates",
    "video", "watch", "world",
}

# Topics kept isolated during TF-IDF headline clustering so a national headline
# (e.g. "New Year Honours", "GCSE results", "Storm...") cannot merge with and
# take over a local, positive, or specialist sports card.
ISOLATED_TOPICS = {
    "Westmorland & Furness",
    "Positive News",
    "F1",
    "League Two",
}

# Paywall-free UK & international outlets queried in parallel during a live
# on-demand topic search (split into 3 compact batches for reliable RSS results).
CUSTOM_SEARCH_BATCHES = [
    (
        "UK & Wire Free Search",
        1,
        ["bbc.co.uk", "theguardian.com", "apnews.com", "news.sky.com", "channel4.com"],
    ),
    (
        "World Free Search",
        2,
        ["aljazeera.com", "france24.com", "dw.com", "npr.org", "pbs.org"],
    ),
    (
        "Defence & Local Free Search",
        2,
        [
            "ukdefencejournal.org.uk",
            "breakingdefense.com",
            "defenseone.com",
            "cumbriacrack.com",
            "schoolsweek.co.uk",
        ],
    ),
]

# Lower priority number = calmer straight-news outlet preferred for card titles.
# min_lookback_hours keeps lower-frequency topics (local, positive, education,
# League Two, defence) richly populated every morning.
DEFAULT_TOPICS = {
    "UK": [
        {"name": "BBC News", "priority": 1, "url": "https://feeds.bbci.co.uk/news/uk/rss.xml"},
        {"name": "The Guardian", "priority": 2, "url": "https://www.theguardian.com/uk-news/rss"},
        {"name": "Sky News", "priority": 3, "url": "https://feeds.skynews.com/feeds/rss/uk.xml"},
        {"name": "Channel 4 News", "priority": 2, "url": "https://www.channel4.com/news/feed"},
    ],
    "Westmorland & Furness": [
        {
            "name": "BBC Cumbria",
            "priority": 1,
            "min_lookback_hours": 168,
            "url": "https://feeds.bbci.co.uk/news/england/cumbria/rss.xml",
        },
        {
            "name": "Cumbria Crack",
            "priority": 2,
            "min_lookback_hours": 168,
            "url": "https://cumbriacrack.com/feed/",
        },
        {
            "name": "Local Free Search",
            "priority": 3,
            "min_lookback_hours": 168,
            "is_gnews": True,
            "url": (
                "https://news.google.com/rss/search?"
                "q=(%22Westmorland+and+Furness%22+OR+Kendal+OR+%22Barrow-in-Furness%22+"
                "OR+Ulverston+OR+Penrith+OR+Windermere+OR+Ambleside+OR+%22Grange-over-Sands%22+"
                "OR+Appleby)+when:7d+"
                "(site:bbc.co.uk/news+OR+site:cumbriacrack.com+OR+site:itv.com/news/border+"
                "OR+site:westmorlandandfurness.gov.uk)+"
                "-site:bbc.co.uk/sport"
                "&hl=en-GB&gl=GB&ceid=GB:en"
            ),
        },
    ],
    "Positive News": [
        {
            "name": "Positive News",
            "priority": 1,
            "min_lookback_hours": 240,
            "url": "https://www.positive.news/feed/",
        },
        {
            "name": "Reasons to be Cheerful",
            "priority": 1,
            "min_lookback_hours": 240,
            "url": "https://reasonstobecheerful.world/feed/",
        },
        {
            "name": "Good News Network",
            "priority": 2,
            "min_lookback_hours": 168,
            "url": "https://www.goodnewsnetwork.org/feed/",
        },
        {
            "name": "Good Good Good",
            "priority": 2,
            "min_lookback_hours": 168,
            "url": "https://www.goodgoodgood.co/articles/rss.xml",
        },
        {
            "name": "The Optimist Daily",
            "priority": 3,
            "min_lookback_hours": 168,
            "url": "https://www.optimistdaily.com/feed/",
        },
        {
            "name": "GoodNews.eu",
            "priority": 3,
            "min_lookback_hours": 168,
            "url": "https://goodnews.eu/en/feed/",
        },
    ],
    "F1": [
        {
            "name": "BBC Sport F1",
            "priority": 1,
            "min_lookback_hours": 120,
            "url": "https://feeds.bbci.co.uk/sport/formula1/rss.xml",
        },
        {
            "name": "The Guardian F1",
            "priority": 2,
            "min_lookback_hours": 120,
            "url": "https://www.theguardian.com/sport/formulaone/rss",
        },
        {
            "name": "Formula1.com",
            "priority": 2,
            "min_lookback_hours": 120,
            "url": "https://www.formula1.com/en/latest/all.xml",
        },
        {
            "name": "UK Free F1 Search",
            "priority": 3,
            "min_lookback_hours": 120,
            "is_gnews": True,
            "url": (
                "https://news.google.com/rss/search?"
                "q=(%22Formula+1%22+OR+F1)+when:4d+"
                "(site:bbc.co.uk/sport+OR+site:theguardian.com+OR+site:skysports.com+OR+site:formula1.com)"
                "&hl=en-GB&gl=GB&ceid=GB:en"
            ),
        },
    ],
    "League Two": [
        {
            "name": "BBC Sport League Two",
            "priority": 1,
            "min_lookback_hours": 168,
            "url": "https://feeds.bbci.co.uk/sport/football/league-two/rss.xml",
        },
        {
            "name": "The Guardian League Two",
            "priority": 2,
            "min_lookback_hours": 168,
            "url": "https://www.theguardian.com/football/leaguetwofootball/rss",
        },
        {
            "name": "UK Free League Two Search",
            "priority": 3,
            "min_lookback_hours": 168,
            "is_gnews": True,
            "url": (
                "https://news.google.com/rss/search?"
                "q=(%22League+Two%22+OR+%22EFL+League+Two%22)+football+when:7d+"
                "(site:bbc.co.uk/sport+OR+site:theguardian.com+OR+site:skysports.com+OR+site:efl.com)"
                "&hl=en-GB&gl=GB&ceid=GB:en"
            ),
        },
    ],
    "Science & Tech": [
        {"name": "BBC Tech", "priority": 1, "url": "https://feeds.bbci.co.uk/news/technology/rss.xml"},
        {"name": "BBC Science", "priority": 1, "url": "https://feeds.bbci.co.uk/news/science_and_environment/rss.xml"},
        {"name": "The Guardian Tech", "priority": 2, "url": "https://www.theguardian.com/uk/technology/rss"},
        {"name": "The Guardian Science", "priority": 2, "url": "https://www.theguardian.com/science/rss"},
        {"name": "Ars Technica", "priority": 2, "url": "https://feeds.arstechnica.com/arstechnica/index"},
    ],
    "Education": [
        {
            "name": "BBC Education",
            "priority": 1,
            "min_lookback_hours": 120,
            "url": "https://feeds.bbci.co.uk/news/education/rss.xml",
        },
        {
            "name": "Schools Week",
            "priority": 1,
            "min_lookback_hours": 168,
            "url": "https://schoolsweek.co.uk/feed/",
        },
        {
            "name": "The Guardian Education",
            "priority": 2,
            "min_lookback_hours": 120,
            "url": "https://www.theguardian.com/education/rss",
        },
        {
            "name": "GOV.UK Education",
            "priority": 2,
            "min_lookback_hours": 168,
            "url": "https://www.gov.uk/government/organisations/department-for-education.atom",
        },
    ],
    "World Events": [
        {"name": "BBC World", "priority": 1, "url": "https://feeds.bbci.co.uk/news/world/rss.xml"},
        {"name": "BBC Middle East", "priority": 1, "url": "https://feeds.bbci.co.uk/news/world/middle_east/rss.xml"},
        {
            "name": "AP World Wire",
            "priority": 1,
            "is_gnews": True,
            "url": (
                "https://news.google.com/rss/search?"
                "q=site:apnews.com+(world+OR+war+OR+military+OR+conflict+OR+strikes+OR+missile+"
                "OR+sanctions+OR+summit+OR+election+OR+crisis+OR+talks+OR+NATO+OR+UN+"
                "OR+Iran+OR+Israel+OR+Gaza+OR+Ukraine+OR+Russia+OR+China)+when:2d"
                "&hl=en-GB&gl=GB&ceid=GB:en"
            ),
        },
        {"name": "Sky News World", "priority": 2, "url": "https://feeds.skynews.com/feeds/rss/world.xml"},
        {"name": "The Guardian World", "priority": 2, "url": "https://www.theguardian.com/world/rss"},
        {"name": "The Guardian Middle East", "priority": 2, "url": "https://www.theguardian.com/world/middleeast/rss"},
        {"name": "France 24", "priority": 3, "url": "https://www.france24.com/en/rss"},
        {"name": "Al Jazeera", "priority": 3, "url": "https://www.aljazeera.com/xml/rss/all.xml"},
        {"name": "DW English", "priority": 3, "url": "https://rss.dw.com/xml/rss-en-all"},
    ],
    "UK Defence": [
        {
            "name": "UK Defence Journal",
            "priority": 1,
            "min_lookback_hours": 120,
            "reroute_non_uk_to": "World Defence",
            "url": "https://ukdefencejournal.org.uk/feed/",
        },
        {
            "name": "Navy Lookout",
            "priority": 1,
            "min_lookback_hours": 168,
            "url": "https://www.navylookout.com/feed/",
        },
        {
            "name": "GOV.UK MoD",
            "priority": 2,
            "min_lookback_hours": 168,
            "url": "https://www.gov.uk/government/organisations/ministry-of-defence.atom",
        },
        {
            "name": "UK Defence Free Search",
            "priority": 2,
            "min_lookback_hours": 120,
            "is_gnews": True,
            "url": (
                "https://news.google.com/rss/search?"
                "q=(%22Royal+Navy%22+OR+%22British+Army%22+OR+%22Royal+Air+Force%22+"
                "OR+%22Ministry+of+Defence%22+OR+%22UK+defence%22)+when:5d+"
                "(site:bbc.co.uk+OR+site:theguardian.com+OR+site:news.sky.com+OR+site:ukdefencejournal.org.uk)"
                "&hl=en-GB&gl=GB&ceid=GB:en"
            ),
        },
    ],
    "World Defence": [
        {
            "name": "Breaking Defense",
            "priority": 1,
            "min_lookback_hours": 120,
            "url": "https://breakingdefense.com/feed/",
        },
        {
            "name": "Defense One",
            "priority": 2,
            "min_lookback_hours": 120,
            "url": "https://www.defenseone.com/rss/all/",
        },
        {
            "name": "Defence Blog",
            "priority": 3,
            "min_lookback_hours": 120,
            "url": "https://defence-blog.com/feed/",
        },
        {
            "name": "The Guardian Defence",
            "priority": 2,
            "min_lookback_hours": 120,
            "url": "https://www.theguardian.com/uk/defence/rss",
        },
        {
            "name": "World Defence Free Search",
            "priority": 2,
            "min_lookback_hours": 120,
            "is_gnews": True,
            "url": (
                "https://news.google.com/rss/search?"
                "q=(NATO+OR+military+OR+defence+OR+defense)+when:4d+"
                "(site:apnews.com+OR+site:bbc.co.uk+OR+site:theguardian.com+OR+"
                "site:aljazeera.com+OR+site:france24.com)"
                "&hl=en-GB&gl=GB&ceid=GB:en"
            ),
        },
    ],
}

# Match HTML comments and real tags without eating literal comparisons like "5 < 10 and 20 > 15"
TAG_RE = re.compile(r"<!--.*?-->|</?[a-zA-Z][^>]*>", re.S)
WS_RE = re.compile(r"\s+")
CAPS_RE = re.compile(r"\b[A-Z]{4,}\b")

# Strips WordPress RSS footers ("The post ... appeared first on ...")
WP_FOOTER_RE = re.compile(
    r"\bthe\s+post\s+(?:(?!\bthe\s+post\s+).){1,220}?\bappeared\s+first\s+on\b.*$",
    re.I | re.S,
)

# Acronyms kept out of the ALL-CAPS clickbait penalty
ALLOWED_ACRONYMS = {
    "NATO", "OPEC", "NASA", "UEFA", "FIFA", "OFCOM", "FTSE", "NHS", "BBC",
    "ITV", "GDPR", "EFL", "MOD", "RAF", "AWE", "STEM", "GCSE", "OFSTED",
    "AUKUS", "UNHCR", "WHO", "COP", "AI", "UK", "US", "EU", "UN", "F1",
}

# High-precision signals for major geopolitical/crisis events (no AI guessing)
MAJOR_EVENT_RE = re.compile(
    r"\b(?:"
    r"airstrikes?|air\s+strikes?|missile\s+strikes?|drone\s+strikes?|"
    r"ballistic\s+missiles?|missiles?|bombing|bombed|shelling|warplanes?|fighter\s+jets?|"
    r"invasion|invades?|invaded|ceasefire|nuclear|warhead|retaliation|retaliatory|"
    r"assassination|assassinated|coup|hostages?|casualties|sanctions|blockade|embargo|"
    r"state\s+of\s+emergency|martial\s+law|mass\s+evacuation|evacuat(?:e|es|ed|ing|ion)|"
    r"supreme\s+leader|strait\s+of\s+hormuz|red\s+sea|article\s+5|terror(?:ist)?\s+attack|"
    r"military\s+operation|earthquake|tsunami|volcanic\s+eruption|hurricane|typhoon|famine|pandemic|"
    r"at\s+war|full[-\s]scale\s+war|war\s+(?:in|with|against|between|escalat\w*|reignit\w*|breaks?\s+out)|"
    r"reignit\w*\s+(?:[a-z]+\s+)?war|"
    r"(?:iran|iranian|tehran|israel|israeli|gaza|ukraine|ukrainian|russia|russian|taiwan|korea|nato|syria|lebanon|yemen|sudan)"
    r"(?:\s+\w+){0,5}\s+(?:strikes?|attack\w*|missile\w*|bomb\w*|war|troops|military|kill\w*|target\w*|deploy\w*|sanctions?|crisis)"
    r")\b",
    re.I,
)

# Light/personal/entertainment headlines gently nudged lower in the default sort
# (never applied to major events or isolated specialist/positive/local topics)
LIGHT_NEWS_RE = re.compile(
    r"\b(?:"
    r"marries|married|marriage|wedding|engaged\s+to|engagement|"
    r"baby\s+(?:boy|girl|bump)|pregnant|pregnancy|divorces?|splits?\s+from|dating|"
    r"strictly|traitors|love\s+island|bake\s+off|eastenders|coronation\s+street|emmerdale|"
    r"crossword|horoscope|celebrity|red\s+carpet|reality\s+tv"
    r")\b",
    re.I,
)


def clean_html_text(raw: str) -> str:
    if not raw:
        return ""
    # Unescape before stripping so double-escaped tags (&lt;p&gt;) are cleaned too
    text = html.unescape(str(raw))
    text = TAG_RE.sub(" ", text)
    text = html.unescape(text)
    return WS_RE.sub(" ", text).strip()


def clean_summary(raw: str, title: str = "") -> str:
    text = clean_html_text(raw)
    text = WP_FOOTER_RE.sub("", text).strip()
    text = re.sub(r"\s*(Continue reading|Read more)\.{0,3}\s*$", "", text, flags=re.I).strip()
    if not text or (title and text.lower() == title.lower()):
        return ""
    if len(text) > 300:
        cut = text[:300]
        last_space = cut.rfind(" ")
        text = cut[: last_space if last_space > 220 else 300].rstrip(" ,;:-") + "…"
    return text


def safe_url(raw: str) -> str:
    if not raw:
        return ""
    try:
        parsed = urlparse(str(raw).strip())
        if parsed.scheme in ("http", "https") and parsed.netloc:
            return parsed.geturl()
    except Exception:
        pass
    return ""


def canonicalize_url(raw: str) -> str:
    try:
        parsed = urlparse(raw)
        kept = [
            (k, v)
            for k, v in parse_qsl(parsed.query, keep_blank_values=False)
            if not k.lower().startswith(("utm_", "at_", "fbclid", "gclid", "ocid", "ref"))
        ]
        host = parsed.netloc.lower().removeprefix("www.")
        path = parsed.path.rstrip("/")
        return urlunparse(("", host, path, "", urlencode(kept), ""))
    except Exception:
        return raw


def clickbait_penalty(title: str) -> int:
    low = title.lower().strip()
    score = 0
    # Avoid penalising calm BBC/Guardian explainers like "What we know about..."
    if re.match(
        r"^(here'?s\s+(?:why|how|what)|this is (?:why|how)|watch:|revealed:|look:|shock:)",
        low,
    ):
        score += 2
    if re.search(
        r"(you need to know|won'?t believe|\bslams\b|\bblasts\b|\berupts\b|"
        r"\bmeltdown\b|\bdestroys\b|\bfury\b|\bshocks?\b)",
        low,
    ):
        score += 2
    if low.endswith("?"):
        score += 1
    if "!" in low:
        score += 2
    caps = [w for w in CAPS_RE.findall(title) if w not in ALLOWED_ACRONYMS]
    if len(caps) >= 2:
        score += 2
    return score


def make_story_id(lead_url: str, title: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:64]
    canon = canonicalize_url(lead_url)
    return f"{slug}::{canon}" if slug else canon


def lookup_url_key(raw: str) -> str:
    """Normalise bbc.co.uk/bbc.com and CMP tracking strictly for front-page matching."""
    canon = canonicalize_url(raw)
    try:
        parsed = urlparse(canon)
        kept = [
            (k, v)
            for k, v in parse_qsl(parsed.query, keep_blank_values=False)
            if k.lower() != "cmp"
        ]
        host = parsed.netloc
        if host == "bbc.co.uk":
            host = "bbc.com"
        return urlunparse(("", host, parsed.path, "", urlencode(kept), ""))
    except Exception:
        return canon


# Strips outlet self-references and foreign possessives like "Indonesia's Ministry
# of Defence" / "Ukraine's MoD" so UK Defence Journal's British spelling does not
# keep global defence stories pinned inside UK Defence.
UKDJ_SELF_REF_RE = re.compile(r"\b(?:uk\s+defence\s+journal|ukdj)\b", re.I)
FOREIGN_MOD_RE = re.compile(
    r"\b(?!uk['’]s\b|britain['’]s\b|england['’]s\b|scotland['’]s\b|wales['’]?s?\b)"
    r"[a-z]+['’]s\s+(?:ministry\s+of\s+defence|mod)\b",
    re.I,
)

# Case-insensitive UK forces, geography, bases, and programmes
# (fixed-width lookbehinds exclude "New England" and "New South Wales").
UK_DEFENCE_TEXT_RE = re.compile(
    r"\b(?:"
    r"united\s+kingdom|britain(?:['’]s)?|british|"
    r"royal\s+navy|royal\s+air\s+force|royal\s+marines|royal\s+fleet\s+auxiliary|"
    r"ministry\s+of\s+defence|whitehall|downing\s+street|"
    r"(?<!new )england|scotland|scottish|(?<!new south )wales|welsh|northern\s+ireland|"
    r"falklands?|gibraltar|chagos|diego\s+garcia|akrotiri|"
    r"faslane|devonport\s+dockyard|rosyth|barrow-in-furness|"
    r"lossiemouth|coningsby|brize\s+norton|marham|waddington|yeovilton|culdrose|"
    r"type\s+(?:26|31|32|45|83)|(?:astute|dreadnought|vanguard)[-\s]class|aukus|gcap"
    r")\b",
    re.I,
)

# Case-sensitive UK acronyms and warship prefixes (avoids matching "mod", etc.)
UK_DEFENCE_ACRONYM_RE = re.compile(
    r"\b(?:UK|MoD|MOD|RAF|RFA|HMNB|DSTL)\b|\bU\.K\.(?!\w)|\bHMS(?=\s+[A-Z])"
)


def is_uk_defence_article(title: str, description: str = "") -> bool:
    """Return True when a defence article's headline or blurb references the UK."""
    cleaned_desc = WP_FOOTER_RE.sub(" ", description or "")
    combined = UKDJ_SELF_REF_RE.sub(" ", f"{title or ''} {cleaned_desc}")
    combined = FOREIGN_MOD_RE.sub(" ", combined)
    return bool(
        UK_DEFENCE_TEXT_RE.search(combined) or UK_DEFENCE_ACRONYM_RE.search(combined)
    )


def compute_importance_score(
    title: str,
    summary: str,
    topics: list[str],
    source_count: int,
    latest_ts: float | None,
    lead_penalty: int,
    frontpage_hits: int,
    frontpage_best_rank: int | None,
    now_ts: float,
    isolated_topics: set[str],
) -> tuple[float, bool]:
    """Return (importance_score, is_major_event) using transparent, deterministic rules."""
    # Diminishing returns on outlet count so 4 identical UK copy-paste stories
    # don't automatically dwarf a major global event with varied headlines.
    score = 2.0 + 3.2 * math.log(max(1, source_count))

    # Editor-curated front-page placement from BBC News / The Guardian
    if frontpage_hits >= 1:
        score += 3.0 + (1.5 if frontpage_hits >= 2 else 0.0)
        if frontpage_best_rank is not None:
            score += max(0.0, (11 - frontpage_best_rank) * 0.18)

    # Gentle baseline lift for world & defence topics
    topic_set = set(topics)
    score += max((TOPIC_PRIORITY_BOOST.get(t, 0.0) for t in topics), default=0.0)

    # Major-event & light-news adjustments (skip isolated local/sport/positive tabs)
    is_isolated_only = bool(topic_set) and topic_set.issubset(isolated_topics)
    is_major = False
    if not is_isolated_only:
        hits = {m.lower() for m in MAJOR_EVENT_RE.findall(f"{title} {summary}")}
        if len(hits) >= 2:
            score += 4.5
            is_major = True
        elif len(hits) == 1:
            score += 3.0
            is_major = True
        elif LIGHT_NEWS_RE.search(title):
            score -= 3.5

    # Recency balance so fresh overnight breaking news overtakes older stories
    if latest_ts:
        age_hours = max(0.0, (now_ts - latest_ts) / 3600.0)
        if age_hours <= 6:
            score += 2.5
        elif age_hours <= 12:
            score += 1.5
        elif age_hours <= 24:
            score += 0.6
        elif age_hours > 96:
            score -= 3.0
        elif age_hours > 48:
            score -= 1.5

    score -= 0.6 * lead_penalty
    return round(score, 2), is_major


# ==============================================================================
# 3. PARALLEL FEED FETCHING & TF-IDF CLUSTERING
# ==============================================================================


def fetch_frontpage_ranks(feed_cfg: dict) -> dict[str, tuple[int, str]]:
    """Grab editor-ordered top stories from a front-page RSS feed for ranking."""
    name = feed_cfg["name"]
    url = feed_cfg["url"]
    ranks: dict[str, tuple[int, str]] = {}
    try:
        resp = requests.get(
            url,
            timeout=FETCH_TIMEOUT_SEC,
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "application/rss+xml, application/atom+xml, application/xml, text/xml;q=0.9",
            },
        )
        resp.raise_for_status()
        parsed = feedparser.parse(resp.content)
        for pos, entry in enumerate((parsed.entries or [])[:FRONTPAGE_TOP_N], start=1):
            link = safe_url(entry.get("link", ""))
            if not link:
                continue
            key = lookup_url_key(link)
            if key not in ranks:
                ranks[key] = (pos, name)
    except Exception:
        pass
    return ranks


def fetch_single_feed(feed_cfg: dict) -> tuple[list[dict], dict]:
    topic = feed_cfg["topic"]
    name = feed_cfg["name"]
    url = feed_cfg["url"]
    is_gnews = bool(feed_cfg.get("is_gnews")) or ("news.google.com" in url)
    reroute_non_uk_to = feed_cfg.get("reroute_non_uk_to")
    effective_hours = max(DEFAULT_LOOKBACK_HOURS, int(feed_cfg.get("min_lookback_hours", 0)))
    now_ts = time.time()
    cutoff_ts = now_ts - effective_hours * 3600

    try:
        resp = requests.get(
            url,
            timeout=FETCH_TIMEOUT_SEC,
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "application/rss+xml, application/atom+xml, application/xml, text/xml;q=0.9",
            },
        )
        resp.raise_for_status()
        parsed = feedparser.parse(resp.content)
        entries = parsed.entries or []

        articles = []
        for entry in entries:
            raw_title = clean_html_text(entry.get("title", ""))
            if not raw_title:
                continue

            source_name = name
            title = raw_title
            if is_gnews and " - " in raw_title:
                left, right = raw_title.rsplit(" - ", 1)
                if 2 <= len(right) <= 45:
                    title = left.strip()
                    source_name = right.strip()

            link = safe_url(entry.get("link", ""))
            if not link:
                continue

            ts = None
            t_struct = entry.get("published_parsed") or entry.get("updated_parsed")
            if t_struct:
                try:
                    ts = float(calendar.timegm(t_struct))
                except Exception:
                    ts = None

            if ts is not None:
                if ts < cutoff_ts:
                    continue
                if ts > now_ts + 7200:
                    ts = now_ts

            summary = ""
            raw_summary_text = ""
            if not is_gnews:
                raw_desc = (
                    entry.get("summary")
                    or entry.get("description")
                    or (
                        entry.get("content", [{}])[0].get("value", "")
                        if entry.get("content")
                        else ""
                    )
                )
                raw_summary_text = clean_html_text(raw_desc)
                summary = clean_summary(raw_desc, title=title)

            article_topic = topic
            if reroute_non_uk_to and not is_uk_defence_article(title, raw_summary_text):
                article_topic = reroute_non_uk_to

            articles.append(
                {
                    "title": title,
                    "url": link,
                    "canon_url": canonicalize_url(link),
                    "summary": summary,
                    "source": source_name,
                    "topic": article_topic,
                    "priority": int(feed_cfg.get("priority", 2)),
                    "penalty": clickbait_penalty(title),
                    "published_ts": ts,
                }
            )

        articles.sort(key=lambda a: a["published_ts"] or 0, reverse=True)
        articles = articles[:MAX_ITEMS_PER_FEED]
        return articles, {"name": name, "topic": topic, "ok": True, "count": len(articles)}

    except Exception as exc:
        return [], {
            "name": name,
            "topic": topic,
            "ok": False,
            "count": 0,
            "error": str(exc)[:100],
        }


def build_custom_search_feeds(
    custom_query: str, custom_days: int
) -> tuple[str, list[dict]]:
    """Build parallel paywall-free Google News RSS feeds for an on-demand search."""
    q_clean = WS_RE.sub(" ", str(custom_query or "")).strip()[:120]
    if not q_clean:
        return "", []

    days = max(1, min(14, int(custom_days or 7)))
    topic_label = f"Search: {q_clean}"
    lookback_hours = days * 24
    feeds = []
    for batch_name, priority, domains in CUSTOM_SEARCH_BATCHES:
        site_clause = " OR ".join(f"site:{d}" for d in domains)
        full_q = f"({q_clean}) when:{days}d ({site_clause})"
        url = (
            "https://news.google.com/rss/search?"
            f"q={quote_plus(full_q)}&hl=en-GB&gl=GB&ceid=GB:en"
        )
        feeds.append(
            {
                "name": batch_name,
                "topic": topic_label,
                "priority": priority,
                "min_lookback_hours": lookback_hours,
                "is_gnews": True,
                "url": url,
            }
        )
    return topic_label, feeds


def cluster_articles_tfidf(
    articles: list[dict],
    same_topic_threshold: float = 0.34,
    cross_topic_threshold: float = 0.48,
    extra_isolated: set[str] | None = None,
    frontpage_map: dict[str, tuple[int, set[str]]] | None = None,
) -> list[dict]:
    if not articles:
        return []

    deduped = {}
    for art in articles:
        key = art["canon_url"]
        if key not in deduped:
            item = dict(art)
            item["topics"] = [art["topic"]]
            deduped[key] = item
        else:
            prev = deduped[key]
            if art["topic"] not in prev["topics"]:
                prev["topics"].append(art["topic"])
            if art["priority"] < prev["priority"]:
                prev["priority"] = art["priority"]
            if not prev["summary"] and art["summary"]:
                prev["summary"] = art["summary"]

    unique_articles = list(deduped.values())
    unique_articles.sort(
        key=lambda a: (a["penalty"], a["priority"], -(a["published_ts"] or 0))
    )

    isolated_topics = ISOLATED_TOPICS | (extra_isolated or set())
    groups: list[list[dict]] = []
    if len(unique_articles) == 1:
        groups = [unique_articles]
    else:
        try:
            # Weight headlines 2x and include short summaries so differently worded
            # breaking reports (e.g. "Iran" vs "Tehran") still cluster cleanly.
            combined_texts = [
                f"{a['title']} {a['title']} {a['summary'][:200]}"
                for a in unique_articles
            ]
            stop_list = sorted(ENGLISH_STOP_WORDS | NEWSROOM_STOP_WORDS)
            vectorizer = TfidfVectorizer(
                stop_words=stop_list,
                ngram_range=(1, 2),
                min_df=1,
                sublinear_tf=True,
                token_pattern=r"(?u)\b[a-zA-Z0-9]{2,}\b",
            )
            matrix = vectorizer.fit_transform(combined_texts)
            sim_matrix = cosine_similarity(matrix)

            seed_indices: list[int] = []
            for idx, art in enumerate(unique_articles):
                art_topics = set(art["topics"])
                art_isolated = bool(art_topics & isolated_topics)

                best_g = -1
                best_sim = -1.0
                for g_i, seed_idx in enumerate(seed_indices):
                    seed_topics = set(unique_articles[seed_idx]["topics"])
                    shares_topic = bool(art_topics & seed_topics)

                    # Never merge local/positive/specialist/custom-search topics into unrelated topics
                    if not shares_topic and (
                        art_isolated or bool(seed_topics & isolated_topics)
                    ):
                        continue

                    needed = same_topic_threshold if shares_topic else cross_topic_threshold
                    sim = float(sim_matrix[idx, seed_idx])
                    if sim >= needed and sim > best_sim:
                        best_sim = sim
                        best_g = g_i

                if best_g >= 0:
                    groups[best_g].append(art)
                else:
                    seed_indices.append(idx)
                    groups.append([art])
        except Exception:
            groups = [[a] for a in unique_articles]

    clusters = []
    fp_lookup = frontpage_map or {}
    now_ts = time.time()
    for grp in groups:
        grp.sort(
            key=lambda a: (
                a["penalty"],
                a["priority"],
                0 if a["summary"] else 1,
                -(a["published_ts"] or 0),
            )
        )
        lead = grp[0]
        summary_carrier = next((a for a in grp if a["summary"]), None)
        summary_text = summary_carrier["summary"] if summary_carrier else ""
        unique_sources = list(dict.fromkeys(a["source"] for a in grp))
        topics = list(dict.fromkeys(t for a in grp for t in a["topics"]))
        latest_ts = max((a["published_ts"] or 0 for a in grp), default=0) or None

        fp_sources: set[str] = set()
        fp_best_rank: int | None = None
        for a in grp:
            hit = fp_lookup.get(lookup_url_key(a["url"]))
            if hit:
                rank, hit_sources = hit
                fp_sources.update(hit_sources)
                if fp_best_rank is None or rank < fp_best_rank:
                    fp_best_rank = rank

        importance_score, is_major = compute_importance_score(
            title=lead["title"],
            summary=summary_text,
            topics=topics,
            source_count=len(unique_sources),
            latest_ts=latest_ts,
            lead_penalty=lead["penalty"],
            frontpage_hits=len(fp_sources),
            frontpage_best_rank=fp_best_rank,
            now_ts=now_ts,
            isolated_topics=isolated_topics,
        )

        clusters.append(
            {
                "id": make_story_id(lead["url"], lead["title"]),
                "title": lead["title"],
                "lead_source": lead["source"],
                "lead_penalty": lead["penalty"],
                "summary": summary_text,
                "summary_source": summary_carrier["source"] if summary_carrier else "",
                "primary_topic": topics[0],
                "topics": topics,
                "source_count": len(unique_sources),
                "article_count": len(grp),
                "latest_ts": latest_ts,
                "frontpage_hits": len(fp_sources),
                "frontpage_sources": sorted(fp_sources),
                "major_event": is_major,
                "importance_score": importance_score,
                "articles": [
                    {
                        "title": a["title"],
                        "url": a["url"],
                        "canon_url": a["canon_url"],
                        "source": a["source"],
                        "topic": a["topic"],
                        "published_ts": a["published_ts"],
                    }
                    for a in grp
                ],
            }
        )

    clusters.sort(
        key=lambda c: (
            -c["importance_score"],
            -c["source_count"],
            -(c["latest_ts"] or 0),
            c["lead_penalty"],
        )
    )
    return clusters


def build_briefing_data() -> dict:
    feed_list = []
    for topic, feeds in DEFAULT_TOPICS.items():
        for f in feeds:
            entry = dict(f)
            entry["topic"] = topic
            feed_list.append(entry)

    raw_query = WS_RE.sub(" ", os.environ.get("CUSTOM_QUERY", "")).strip()[:120]
    raw_days = os.environ.get("CUSTOM_DAYS", "7").strip()
    try:
        custom_days = max(1, min(14, int(raw_days))) if raw_days else 7
    except ValueError:
        custom_days = 7

    custom_topic, custom_feeds = build_custom_search_feeds(raw_query, custom_days)
    feed_list.extend(custom_feeds)

    all_articles = []
    statuses = []
    frontpage_map: dict[str, tuple[int, set[str]]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        feed_futures = [pool.submit(fetch_single_feed, cfg) for cfg in feed_list]
        fp_futures = [pool.submit(fetch_frontpage_ranks, cfg) for cfg in FRONTPAGE_FEEDS]
        for fut in concurrent.futures.as_completed(feed_futures):
            arts, st = fut.result()
            all_articles.extend(arts)
            statuses.append(st)
        for fut in concurrent.futures.as_completed(fp_futures):
            for key, (rank, src_name) in fut.result().items():
                if key not in frontpage_map:
                    frontpage_map[key] = (rank, {src_name})
                else:
                    old_rank, old_srcs = frontpage_map[key]
                    old_srcs.add(src_name)
                    frontpage_map[key] = (min(old_rank, rank), old_srcs)

    extra_isolated = {custom_topic} if custom_topic else set()
    clusters = cluster_articles_tfidf(
        all_articles,
        extra_isolated=extra_isolated,
        frontpage_map=frontpage_map,
    )
    failed = [s for s in statuses if not s["ok"]]
    now_iso = datetime.now(timezone.utc).isoformat()
    repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
    branch = os.environ.get("GITHUB_REF_NAME", "main").strip() or "main"
    workflow = "daily_news.yml"
    actions_url = f"https://github.com/{repo}/actions/workflows/{workflow}" if repo else ""
    topic_order = ([custom_topic] if custom_topic else []) + list(DEFAULT_TOPICS.keys())

    return {
        "generated_at": now_iso,
        "topic_order": topic_order,
        "custom_query": raw_query,
        "custom_topic": custom_topic,
        "custom_days": custom_days if custom_topic else None,
        "repo": repo,
        "branch": branch,
        "workflow": workflow,
        "actions_url": actions_url,
        "stats": {
            "feeds_total": len(statuses),
            "feeds_ok": len(statuses) - len(failed),
            "articles_scanned": len(all_articles),
            "stories_count": len(clusters),
            "multi_source_count": sum(1 for c in clusters if c["source_count"] >= 2),
            "failed": failed,
        },
        "clusters": clusters,
    }


# ==============================================================================
# 4. STATIC INTERACTIVE WEB APP TEMPLATE (site/index.html)
# ==============================================================================

HTML_TEMPLATE = r"""<!doctype html>
<html lang="en-GB">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Daily Briefing — Paywall-Free UK News</title>
  <style>
    :root {
      color-scheme: light dark;
      --bg: #f6f5f1;
      --card: #ffffff;
      --card-sub: #faf9f6;
      --text: #1c1b18;
      --muted: #5c5952;
      --border: #e1ded6;
      --accent: #1d4ed8;
      --accent-soft: #e8eefc;
      --pill-bg: #efede7;
      --multi-bg: #e6f4ea;
      --multi-text: #176037;
      --save-bg: #fef3c7;
      --save-text: #92400e;
      --hero-a: #0f172a;
      --hero-b: #1e3a8a;
    }
    @media (prefers-color-scheme: dark) {
      :root {
        --bg: #121210;
        --card: #1b1b18;
        --card-sub: #161613;
        --text: #f0eee8;
        --muted: #a6a298;
        --border: #2e2d28;
        --accent: #60a5fa;
        --accent-soft: #1e2d4a;
        --pill-bg: #262520;
        --multi-bg: #173322;
        --multi-text: #86efac;
        --save-bg: #3b2a08;
        --save-text: #fcd34d;
      }
    }

    * { box-sizing: border-box; }
    [hidden] { display: none !important; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      line-height: 1.5;
    }
    .wrap {
      max-width: 880px;
      margin: 0 auto;
      padding: 20px 16px 64px;
    }
    .hero {
      background: linear-gradient(135deg, var(--hero-a) 0%, var(--hero-b) 100%);
      color: #f8fafc;
      padding: 22px 24px;
      border-radius: 14px;
      margin-bottom: 18px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 14px;
    }
    .hero h1 {
      margin: 0 0 4px;
      font-family: Georgia, "Times New Roman", serif;
      font-size: 1.75rem;
      letter-spacing: -0.02em;
    }
    .hero-sub {
      font-size: 0.9rem;
      opacity: 0.88;
    }
    .hero-actions {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }
    .hero-btn {
      display: inline-block;
      text-decoration: none;
      border: 1px solid rgba(255, 255, 255, 0.28);
      background: rgba(255, 255, 255, 0.12);
      color: #ffffff;
      border-radius: 8px;
      padding: 8px 13px;
      font-size: 0.86rem;
      font-weight: 600;
      cursor: pointer;
    }
    .hero-btn:hover { background: rgba(255, 255, 255, 0.22); }
    .hero-btn:disabled { opacity: 0.65; cursor: wait; }
    .hero-btn.icon-btn { padding: 8px 11px; }

    .refresh-banner {
      background: var(--accent-soft);
      border: 1px solid var(--accent);
      color: var(--text);
      border-radius: 10px;
      padding: 10px 14px;
      margin-bottom: 14px;
      font-size: 0.88rem;
      font-weight: 500;
    }
    .refresh-banner.is-ok {
      background: var(--multi-bg);
      border-color: var(--multi-text);
      color: var(--multi-text);
    }
    .refresh-banner.is-err {
      background: var(--save-bg);
      border-color: var(--save-text);
      color: var(--save-text);
    }

    .token-panel {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 14px 16px;
      margin-bottom: 16px;
    }
    .token-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      margin-bottom: 6px;
    }
    .token-help {
      margin: 0 0 10px;
      font-size: 0.85rem;
      color: var(--muted);
    }
    .token-row {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 8px;
    }
    .token-row input {
      flex: 1;
      min-width: 200px;
      padding: 8px 10px;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: var(--card-sub);
      color: var(--text);
      font-size: 0.88rem;
    }
    .token-meta {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 8px;
      font-size: 0.8rem;
      color: var(--muted);
    }
    .token-meta a { color: var(--accent); text-decoration: none; font-weight: 600; }
    .token-meta a:hover { text-decoration: underline; }

    .live-search-box {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 12px 14px;
      margin-bottom: 16px;
    }
    .live-search-head {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: baseline;
      gap: 6px;
      margin-bottom: 8px;
      font-size: 0.84rem;
    }
    .live-search-sub {
      color: var(--muted);
      font-size: 0.79rem;
    }
    .live-search-form {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }
    .live-search-form input {
      flex: 1;
      min-width: 190px;
      padding: 8px 11px;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: var(--card-sub);
      color: var(--text);
      font-size: 0.9rem;
    }
    .live-search-form select {
      padding: 8px 10px;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: var(--card-sub);
      color: var(--text);
      font-size: 0.86rem;
    }
    .live-search-btn {
      border: 1px solid var(--accent);
      background: var(--accent);
      color: #ffffff;
      border-radius: 8px;
      padding: 8px 14px;
      font-size: 0.86rem;
      font-weight: 600;
      cursor: pointer;
    }
    .live-search-btn:hover { opacity: 0.92; }
    .live-search-btn:disabled { opacity: 0.6; cursor: wait; }

    .view-tabs {
      display: flex;
      gap: 8px;
      margin-bottom: 16px;
      border-bottom: 1px solid var(--border);
      padding-bottom: 10px;
    }
    .view-tab {
      border: 1px solid var(--border);
      background: var(--card);
      color: var(--text);
      border-radius: 8px;
      padding: 8px 14px;
      font-size: 0.92rem;
      font-weight: 600;
      cursor: pointer;
    }
    .view-tab.active {
      background: var(--accent);
      border-color: var(--accent);
      color: #ffffff;
    }

    .controls {
      display: flex;
      flex-direction: column;
      gap: 12px;
      margin-bottom: 18px;
      padding-bottom: 14px;
      border-bottom: 1px solid var(--border);
    }
    .topic-pills {
      display: flex;
      flex-wrap: wrap;
      gap: 7px;
    }
    .pill-btn {
      border: 1px solid var(--border);
      background: var(--card);
      color: var(--text);
      border-radius: 999px;
      padding: 6px 12px;
      font-size: 0.84rem;
      cursor: pointer;
    }
    .pill-btn.active {
      background: var(--accent-soft);
      border-color: var(--accent);
      color: var(--accent);
      font-weight: 600;
    }
    .pill-btn.custom-pill {
      border-color: var(--multi-text);
      background: var(--multi-bg);
      color: var(--multi-text);
      font-weight: 600;
    }
    .pill-btn.custom-pill.active {
      background: var(--multi-text);
      border-color: var(--multi-text);
      color: #ffffff;
    }
    .filter-row {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px 14px;
    }
    .filter-row input[type="search"] {
      flex: 1;
      min-width: 200px;
      padding: 8px 12px;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: var(--card);
      color: var(--text);
      font-size: 0.92rem;
    }
    .filter-row select {
      padding: 8px 10px;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: var(--card);
      color: var(--text);
      font-size: 0.85rem;
    }
    .chk {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-size: 0.86rem;
      color: var(--muted);
      cursor: pointer;
      user-select: none;
    }
    .tool-btn {
      border: 1px solid var(--border);
      background: var(--card);
      color: var(--text);
      border-radius: 8px;
      padding: 7px 12px;
      font-size: 0.84rem;
      font-weight: 600;
      cursor: pointer;
    }
    .tool-btn:hover { border-color: var(--accent); color: var(--accent); }

    .status-bar {
      font-size: 0.86rem;
      color: var(--muted);
      margin-bottom: 12px;
    }

    .stories {
      display: flex;
      flex-direction: column;
      gap: 12px;
    }
    details.card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      overflow: hidden;
      transition: opacity 0.15s ease, border-color 0.15s ease;
    }
    details.card[open] { border-color: var(--accent); }
    details.card.is-read { opacity: 0.7; }
    details.card.is-read .headline { font-weight: 500; }

    summary.card-head {
      list-style: none;
      padding: 15px 18px;
      cursor: pointer;
    }
    summary.card-head::-webkit-details-marker { display: none; }
    .head-top {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      margin-bottom: 8px;
    }
    .badges {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 6px;
      font-size: 0.76rem;
      color: var(--muted);
    }
    .badge {
      display: inline-block;
      padding: 2px 9px;
      border-radius: 999px;
      background: var(--pill-bg);
      color: var(--text);
      font-weight: 600;
    }
    .badge.topic { background: var(--accent-soft); color: var(--accent); }
    .badge.multi { background: var(--multi-bg); color: var(--multi-text); }
    .badge.frontpage {
      background: var(--card-sub);
      border: 1px solid var(--accent);
      color: var(--accent);
    }
    .badge.read-tag { opacity: 0.85; }

    .card-actions {
      display: flex;
      gap: 6px;
    }
    .act-btn {
      border: 1px solid var(--border);
      background: var(--card-sub);
      color: var(--text);
      border-radius: 6px;
      padding: 4px 9px;
      font-size: 0.77rem;
      font-weight: 600;
      cursor: pointer;
    }
    .act-btn:hover { border-color: var(--accent); }
    .act-btn.active-read {
      background: var(--multi-bg);
      border-color: var(--multi-text);
      color: var(--multi-text);
    }
    .act-btn.active-save {
      background: var(--save-bg);
      border-color: var(--save-text);
      color: var(--save-text);
    }

    .headline {
      margin: 0 0 6px;
      font-family: Georgia, "Times New Roman", serif;
      font-size: 1.16rem;
      line-height: 1.32;
      font-weight: 700;
    }
    .summary {
      margin: 0;
      font-size: 0.94rem;
      color: var(--muted);
    }
    .attr {
      font-style: italic;
      font-size: 0.85rem;
    }
    .hint {
      margin-top: 8px;
      font-size: 0.8rem;
      color: var(--accent);
      font-weight: 500;
    }
    .sources {
      border-top: 1px solid var(--border);
      padding: 12px 18px 14px;
      background: var(--card-sub);
      display: flex;
      flex-direction: column;
      gap: 10px;
    }
    .src-row {
      display: flex;
      flex-direction: column;
      gap: 2px;
    }
    .src-meta {
      font-size: 0.78rem;
      color: var(--muted);
      font-weight: 600;
    }
    .src-link {
      color: var(--text);
      text-decoration: none;
      font-size: 0.95rem;
      font-weight: 500;
    }
    .src-link:hover { color: var(--accent); text-decoration: underline; }
    .src-link.link-read { opacity: 0.7; }
    .tick { color: var(--multi-text); margin-left: 6px; font-size: 0.75rem; }

    .saved-toolbar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      margin-bottom: 14px;
      padding-bottom: 12px;
      border-bottom: 1px solid var(--border);
    }
    .saved-toolbar-btns {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }
    .empty {
      background: var(--card);
      border: 1px dashed var(--border);
      border-radius: 10px;
      padding: 36px 20px;
      text-align: center;
      color: var(--muted);
    }
    footer {
      margin-top: 28px;
      font-size: 0.8rem;
      color: var(--muted);
      text-align: center;
    }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="hero">
      <div>
        <h1>Daily Briefing</h1>
        <div class="hero-sub" id="heroSub">Paywall-free UK news · Verbatim summaries</div>
      </div>
      <div class="hero-actions">
        <button type="button" class="hero-btn" id="refreshNowBtn" hidden>↻ Refresh Now</button>
        <button type="button" class="hero-btn icon-btn" id="tokenSettingsBtn" title="Refresh token settings" aria-label="Refresh token settings" hidden>⚙</button>
        <button type="button" class="hero-btn" id="downloadHtmlBtn">Download HTML</button>
      </div>
    </div>

    <div class="refresh-banner" id="refreshBanner" role="status" aria-live="polite" hidden></div>

    <div class="token-panel" id="tokenPanel" hidden>
      <div class="token-head">
        <strong>One-Tap Refresh Setup</strong>
        <button type="button" class="act-btn" id="closeTokenBtn">✕ Close</button>
      </div>
      <p class="token-help">
        Paste a GitHub <strong>Fine-grained personal access token</strong> limited to your
        <code>Daily-news</code> repository with <strong>Actions: Read and write</strong> permission.
        It stays privately in this browser only and lets you trigger a fresh scrape in one tap.
      </p>
      <div class="token-row">
        <input type="password" id="tokenInput" placeholder="github_pat_…" autocomplete="off" spellcheck="false" aria-label="GitHub token" />
        <button type="button" class="tool-btn" id="saveTokenBtn">Save &amp; Refresh</button>
        <button type="button" class="tool-btn" id="clearTokenBtn" hidden>Remove Token</button>
      </div>
      <div class="token-meta">
        <span id="tokenStateText">No token saved on this device yet.</span>
        <a id="refreshGithubLink" href="#" target="_blank" rel="noopener noreferrer" hidden>Open GitHub Actions ↗</a>
      </div>
    </div>

    <div class="live-search-box" id="liveSearchBox" hidden>
      <div class="live-search-head">
        <strong>🔍 Live News Scrape</strong>
        <span class="live-search-sub">Search any breaking story across 15 free UK &amp; world outlets</span>
      </div>
      <form class="live-search-form" id="liveSearchForm">
        <input type="search" id="liveSearchInput" placeholder='e.g. "Sudan conflict", "NHS strikes", "Lake District"…' aria-label="Topic to scrape" maxlength="120" />
        <select id="liveSearchDays" aria-label="Search timeframe">
          <option value="2">Last 48 hours</option>
          <option value="7" selected>Last 7 days</option>
          <option value="14">Last 14 days</option>
        </select>
        <button type="submit" class="live-search-btn" id="liveSearchBtn">Scrape Topic</button>
      </form>
    </div>

    <div class="view-tabs">
      <button type="button" class="view-tab active" id="tabBriefing">Daily Briefing</button>
      <button type="button" class="view-tab" id="tabSaved">Saved for Later (0)</button>
    </div>

    <section id="briefingSection">
      <div class="controls">
        <div class="topic-pills" id="topicPills"></div>
        <div class="filter-row">
          <input type="search" id="searchInput" placeholder="Filter headlines, summaries, or outlets…" aria-label="Filter stories" />
          <select id="sortSelect" aria-label="Sort stories">
            <option value="importance" selected>Top stories first</option>
            <option value="outlets">Most outlets</option>
            <option value="newest">Newest first</option>
          </select>
          <label class="chk"><input type="checkbox" id="multiOnly" /> Multi-source only</label>
          <label class="chk"><input type="checkbox" id="strictCalm" /> Strict anti-clickbait</label>
          <label class="chk"><input type="checkbox" id="hideRead" /> Hide read</label>
        </div>
      </div>
      <div class="status-bar" id="statusBar"></div>
      <div class="stories" id="storiesList"></div>
    </section>

    <section id="savedSection" hidden>
      <div class="saved-toolbar">
        <div class="status-bar" id="savedStatus" style="margin:0;"></div>
        <div class="saved-toolbar-btns">
          <button type="button" class="tool-btn" id="downloadSavedBtn">Download Saved (HTML)</button>
          <button type="button" class="tool-btn" id="backupJsonBtn">Backup JSON</button>
          <button type="button" class="tool-btn" id="restoreJsonBtn">Restore JSON</button>
          <button type="button" class="tool-btn" id="clearReadBtn">Clear Read Marks</button>
          <input type="file" id="restoreFileInput" accept=".json,application/json" hidden />
        </div>
      </div>
      <div class="stories" id="savedList"></div>
    </section>

    <footer id="feedFooter"></footer>
  </div>

  <script id="briefing-data" type="application/json">__BRIEFING_JSON__</script>
  <script>
    let DATA = JSON.parse(document.getElementById("briefing-data").textContent);
    const STORAGE_KEY = "dnr_github_pages_state_v1";
    const TOKEN_KEY = "dnr_github_refresh_token_v1";
    let refreshInFlight = false;
    let pendingSearch = null;

    function getSavedToken() {
      try {
        return (localStorage.getItem(TOKEN_KEY) || "").trim();
      } catch {
        return "";
      }
    }

    function setSavedToken(val) {
      try {
        const clean = String(val || "").trim();
        if (clean) localStorage.setItem(TOKEN_KEY, clean);
        else localStorage.removeItem(TOKEN_KEY);
      } catch {}
    }

    function showBanner(msg, kind = "") {
      const banner = document.getElementById("refreshBanner");
      if (!banner) return;
      banner.textContent = msg;
      banner.className = "refresh-banner" + (kind === "ok" ? " is-ok" : kind === "err" ? " is-err" : "");
      banner.hidden = !msg;
    }

    function syncTokenUi() {
      const hasToken = Boolean(getSavedToken());
      const stateText = document.getElementById("tokenStateText");
      const clearBtn = document.getElementById("clearTokenBtn");
      if (stateText) {
        stateText.textContent = hasToken
          ? "✓ Token saved privately in this browser."
          : "No token saved on this device yet.";
      }
      if (clearBtn) clearBtn.hidden = !hasToken;
    }

    async function pollForUpdatedBriefing(prevGeneratedAt, startedMs, searchQuery = "") {
      const maxWaitMs = 210000;
      const runLabel = searchQuery
        ? `Searching free UK & world outlets for "${searchQuery}"`
        : "Scrape running on GitHub";

      while (Date.now() - startedMs < maxWaitMs) {
        const secs = Math.max(1, Math.round((Date.now() - startedMs) / 1000));
        showBanner(`${runLabel}… (${secs}s) — results will appear automatically.`);
        await new Promise((r) => setTimeout(r, 5000));
        try {
          const res = await fetch(`./briefing.json?t=${Date.now()}`, { cache: "no-store" });
          if (res.ok) {
            const fresh = await res.json();
            if (fresh && fresh.generated_at && fresh.generated_at !== prevGeneratedAt) {
              DATA = fresh;
              if (fresh.custom_topic) {
                appState.view = "briefing";
                appState.topic = fresh.custom_topic;
                appState.query = "";
                document.getElementById("searchInput").value = "";
              } else {
                appState.topic = "All";
              }
              render();
              if (fresh.custom_topic) {
                const matchCount = (fresh.clusters || []).filter((c) =>
                  (c.topics || [c.primary_topic]).includes(fresh.custom_topic)
                ).length;
                showBanner(
                  `✓ Live search ready: ${matchCount} ${matchCount === 1 ? "story" : "stories"} found for "${fresh.custom_query}" (last ${fresh.custom_days || 7}d).`,
                  "ok"
                );
              } else {
                showBanner(
                  `✓ Briefing updated (${fmtUk(fresh.generated_at)}) — ${fresh.stats?.stories_count || 0} stories loaded.`,
                  "ok"
                );
              }
              return true;
            }
          }
        } catch {}
      }
      showBanner(
        "GitHub is taking a little longer than usual. Wait a few seconds and reload the page.",
        "err"
      );
      return false;
    }

    async function triggerOneTapRefresh(customQuery = "", customDays = 7) {
      if (refreshInFlight) return;
      const cleanQuery = String(customQuery || "").trim().slice(0, 120);
      const token = getSavedToken();
      if (!token) {
        pendingSearch = cleanQuery ? { query: cleanQuery, days: customDays } : null;
        syncTokenUi();
        document.getElementById("tokenPanel").hidden = false;
        document.getElementById("tokenInput").focus();
        return;
      }
      if (!DATA.repo) {
        showBanner("Repository info missing — run the workflow once on GitHub first.", "err");
        return;
      }

      refreshInFlight = true;
      const refreshBtn = document.getElementById("refreshNowBtn");
      const searchBtn = document.getElementById("liveSearchBtn");
      refreshBtn.disabled = true;
      searchBtn.disabled = true;
      refreshBtn.textContent = "↻ Refreshing…";
      if (cleanQuery) searchBtn.textContent = "Scraping…";
      document.getElementById("tokenPanel").hidden = true;
      showBanner(
        cleanQuery
          ? `Sending live search for "${cleanQuery}" to GitHub…`
          : "Sending refresh request to GitHub…"
      );

      const prevGeneratedAt = DATA.generated_at;
      const startedMs = Date.now();
      const workflow = DATA.workflow || "daily_news.yml";
      const branch = DATA.branch || "main";
      const url = `https://api.github.com/repos/${DATA.repo}/actions/workflows/${encodeURIComponent(workflow)}/dispatches`;
      const payload = cleanQuery
        ? { ref: branch, inputs: { custom_query: cleanQuery, custom_days: String(customDays || 7) } }
        : { ref: branch };

      try {
        const resp = await fetch(url, {
          method: "POST",
          headers: {
            "Accept": "application/vnd.github+json",
            "Authorization": `Bearer ${token}`,
            "X-GitHub-Api-Version": "2022-11-28",
            "Content-Type": "application/json",
          },
          body: JSON.stringify(payload),
        });

        if (resp.status === 204) {
          await pollForUpdatedBriefing(prevGeneratedAt, startedMs, cleanQuery);
        } else if (resp.status === 401 || resp.status === 403) {
          showBanner(
            "GitHub rejected the token — check it hasn't expired and has Actions: Read and write permission.",
            "err"
          );
          syncTokenUi();
          document.getElementById("tokenPanel").hidden = false;
        } else if (resp.status === 422 && cleanQuery) {
          showBanner(
            "Update .github/workflows/daily_news.yml on GitHub first so it accepts live search inputs (HTTP 422).",
            "err"
          );
        } else {
          let detail = `HTTP ${resp.status}`;
          try {
            const errBody = await resp.json();
            if (errBody && errBody.message) detail += `: ${errBody.message}`;
          } catch {}
          showBanner(`Could not start scrape (${detail}).`, "err");
        }
      } catch (err) {
        showBanner(`Network error contacting GitHub: ${err.message}`, "err");
      } finally {
        refreshInFlight = false;
        refreshBtn.disabled = false;
        searchBtn.disabled = false;
        refreshBtn.textContent = "↻ Refresh Now";
        searchBtn.textContent = "Scrape Topic";
      }
    }

    function loadUserState() {
      try {
        const raw = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}");
        return {
          readStories: Array.isArray(raw.readStories) ? raw.readStories : [],
          readUrls: Array.isArray(raw.readUrls) ? raw.readUrls : [],
          savedStories: raw.savedStories && typeof raw.savedStories === "object" ? raw.savedStories : {},
        };
      } catch {
        return { readStories: [], readUrls: [], savedStories: {} };
      }
    }

    function persistUserState(st) {
      try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify({
          readStories: st.readStories.slice(-2500),
          readUrls: st.readUrls.slice(-5000),
          savedStories: st.savedStories,
        }));
      } catch {}
    }

    const appState = {
      view: "briefing",
      topic: DATA.custom_topic || "All",
      query: "",
      sortBy: "importance",
      multiOnly: false,
      strictCalm: false,
      hideRead: false,
      openIds: new Set(),
      user: loadUserState(),
    };

    const ukFmt = new Intl.DateTimeFormat("en-GB", {
      timeZone: "Europe/London",
      weekday: "short",
      day: "numeric",
      month: "short",
      hour: "2-digit",
      minute: "2-digit",
      hour12: false,
      hourCycle: "h23",
      timeZoneName: "short",
    });

    function fmtUk(iso) {
      if (!iso) return "";
      const d = new Date(iso);
      return Number.isNaN(d.getTime()) ? "" : ukFmt.format(d);
    }

    function relTime(tsSec) {
      if (!tsSec) return "";
      const mins = Math.floor((Date.now() / 1000 - tsSec) / 60);
      if (!Number.isFinite(mins) || mins < 0) return "just now";
      if (mins < 60) return `${Math.max(1, mins)}m ago`;
      const hrs = Math.floor(mins / 60);
      if (hrs < 24) return `${hrs}h ago`;
      return `${Math.floor(hrs / 24)}d ago`;
    }

    function el(tag, attrs = {}, ...children) {
      const node = document.createElement(tag);
      for (const [k, v] of Object.entries(attrs)) {
        if (k === "class") node.className = v;
        else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2), v);
        else if (v !== false && v != null) node.setAttribute(k, v === true ? "" : String(v));
      }
      for (const child of children.flat()) {
        if (child != null) node.appendChild(typeof child === "string" ? document.createTextNode(child) : child);
      }
      return node;
    }

    function getFilteredClusters() {
      const readSet = new Set(appState.user.readStories);
      const q = appState.query.trim().toLowerCase();
      const filtered = (DATA.clusters || []).filter((c) => {
        if (appState.topic !== "All" && !(c.topics || [c.primary_topic]).includes(appState.topic)) return false;
        if (appState.multiOnly && (c.source_count || 1) < 2) return false;
        if (appState.strictCalm && (c.lead_penalty || 0) > 0) return false;
        if (appState.hideRead && readSet.has(c.id)) return false;
        if (q) {
          const hay = [
            c.title,
            c.summary,
            ...(c.articles || []).map((a) => `${a.title} ${a.source}`),
          ].join(" ").toLowerCase();
          if (!hay.includes(q)) return false;
        }
        return true;
      });

      const mode = appState.sortBy || "importance";
      return filtered.sort((a, b) => {
        if (mode === "newest") {
          return (b.latest_ts || 0) - (a.latest_ts || 0);
        }
        if (mode === "outlets") {
          return (b.source_count || 1) - (a.source_count || 1)
            || (b.latest_ts || 0) - (a.latest_ts || 0);
        }
        const aScore = a.importance_score != null ? a.importance_score : (a.source_count || 1);
        const bScore = b.importance_score != null ? b.importance_score : (b.source_count || 1);
        return bScore - aScore
          || (b.source_count || 1) - (a.source_count || 1)
          || (b.latest_ts || 0) - (a.latest_ts || 0);
      });
    }

    function getSavedClusters() {
      return Object.values(appState.user.savedStories || {}).sort(
        (a, b) => (b.saved_ts || 0) - (a.saved_ts || 0)
      );
    }

    function toggleRead(storyId) {
      const idx = appState.user.readStories.indexOf(storyId);
      if (idx >= 0) appState.user.readStories.splice(idx, 1);
      else appState.user.readStories.push(storyId);
      persistUserState(appState.user);
      render();
    }

    function markLinkRead(storyId, canonUrl) {
      if (storyId && !appState.user.readStories.includes(storyId)) {
        appState.user.readStories.push(storyId);
      }
      if (canonUrl && !appState.user.readUrls.includes(canonUrl)) {
        appState.user.readUrls.push(canonUrl);
      }
      if (storyId) appState.openIds.add(storyId);
      persistUserState(appState.user);
      // Defer DOM replacement so mobile browsers (e.g. iOS Safari) finish opening the link first
      setTimeout(() => render(), 100);
    }

    function toggleSave(cluster) {
      if (appState.user.savedStories[cluster.id]) {
        delete appState.user.savedStories[cluster.id];
      } else {
        appState.user.savedStories[cluster.id] = { ...cluster, saved_ts: Date.now() / 1000 };
      }
      persistUserState(appState.user);
      render();
    }

    function buildCard(c, savedView) {
      const isRead = appState.user.readStories.includes(c.id);
      const isSaved = Boolean(appState.user.savedStories[c.id]);
      const isOpen = appState.openIds.has(c.id);

      const topicBadges = (c.topics || [c.primary_topic]).slice(0, 3).map((t) =>
        el("span", { class: "badge topic" }, t)
      );
      const srcBadge = c.source_count > 1
        ? el("span", { class: "badge multi" }, `${c.source_count} outlets`)
        : el("span", { class: "badge" }, c.lead_source || "");
      const frontpageBadge = (c.frontpage_hits || 0) > 0
        ? el("span", {
            class: "badge frontpage",
            title: `Featured on ${(c.frontpage_sources || []).join(" & ")} front page`,
          }, "Front page")
        : null;
      const readBadge = isRead ? el("span", { class: "badge read-tag" }, "✓ Read") : null;
      const ageNode = c.latest_ts ? el("span", {}, relTime(c.latest_ts)) : null;

      const readBtn = el("button", {
        type: "button",
        class: isRead ? "act-btn active-read" : "act-btn",
        onclick: (e) => { e.preventDefault(); e.stopPropagation(); toggleRead(c.id); },
      }, isRead ? "✓ Read (undo)" : "Mark read");

      const saveBtn = el("button", {
        type: "button",
        class: isSaved ? "act-btn active-save" : "act-btn",
        onclick: (e) => { e.preventDefault(); e.stopPropagation(); toggleSave(c); },
      }, savedView ? "✕ Remove" : (isSaved ? "★ Saved" : "☆ Save for later"));

      const summaryNode = c.summary
        ? el("p", { class: "summary" }, c.summary, " ", el("span", { class: "attr" }, `— ${c.summary_source}`))
        : el("p", { class: "summary attr" }, `Lead headline from ${c.lead_source}`);

      const closedHint = c.article_count > 1 ? `Compare ${c.article_count} free links ▾` : "Open free article link ▾";
      const hintNode = el("div", { class: "hint" }, isOpen ? "Hide links ▴" : closedHint);

      const rows = (c.articles || []).map((a) => {
        const lRead = appState.user.readUrls.includes(a.canon_url || a.url);
        const metaParts = [a.source, a.topic, a.published_ts ? relTime(a.published_ts) : ""].filter(Boolean);
        return el("div", { class: "src-row" },
          el("div", { class: "src-meta" },
            metaParts.join(" · "),
            lRead ? el("span", { class: "tick" }, "✓ Read") : null
          ),
          el("a", {
            class: lRead ? "src-link link-read" : "src-link",
            href: a.url,
            target: "_blank",
            rel: "noopener noreferrer",
            onclick: () => markLinkRead(c.id, a.canon_url || a.url),
          }, a.title)
        );
      });

      const details = el("details", { class: isRead ? "card is-read" : "card", open: isOpen },
        el("summary", { class: "card-head" },
          el("div", { class: "head-top" },
            el("div", { class: "badges" }, ...topicBadges, frontpageBadge, srcBadge, readBadge, ageNode),
            el("div", { class: "card-actions" }, readBtn, saveBtn)
          ),
          el("h2", { class: "headline" }, c.title),
          summaryNode,
          hintNode
        ),
        el("div", { class: "sources" }, ...rows)
      );

      details.addEventListener("toggle", () => {
        if (details.open) appState.openIds.add(c.id);
        else appState.openIds.delete(c.id);
        hintNode.textContent = details.open ? "Hide links ▴" : closedHint;
      });
      return details;
    }

    function escHtml(s) {
      return String(s || "").replace(/[&<>"']/g, (ch) => ({
        "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
      }[ch]));
    }

    function downloadCleanHtml(clusters, title, filename) {
      const cardsHtml = clusters.map((c) => {
        const links = (c.articles || []).map((a) =>
          `<div style="margin-bottom:8px;"><div style="font-size:0.78rem;color:#5c5952;font-weight:600;">${escHtml(a.source)} · ${escHtml(a.topic)}</div><a href="${escHtml(a.url)}" target="_blank" rel="noopener noreferrer" style="color:#1c1b18;font-weight:500;">${escHtml(a.title)}</a></div>`
        ).join("");
        const sum = c.summary
          ? `<p style="margin:0 0 8px;color:#5c5952;font-size:0.95rem;">${escHtml(c.summary)} <em>— ${escHtml(c.summary_source)}</em></p>`
          : "";
        return `<details style="background:#fff;border:1px solid #e1ded6;border-radius:10px;margin-bottom:12px;overflow:hidden;"><summary style="padding:15px 18px;cursor:pointer;list-style:none;"><div style="font-size:0.78rem;color:#1d4ed8;font-weight:600;margin-bottom:6px;">${escHtml((c.topics || [c.primary_topic]).join(" · "))}</div><h2 style="margin:0 0 6px;font-family:Georgia,serif;font-size:1.18rem;">${escHtml(c.title)}</h2>${sum}<div style="font-size:0.8rem;color:#1d4ed8;">Read free links ▾</div></summary><div style="padding:12px 18px;background:#faf9f6;border-top:1px solid #e1ded6;">${links}</div></details>`;
      }).join("");

      const doc = `<!doctype html><html lang="en-GB"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>${escHtml(title)}</title></head><body style="margin:0;background:#f6f5f1;color:#1c1b18;font-family:system-ui,-apple-system,sans-serif;line-height:1.5;"><div style="max-width:820px;margin:0 auto;padding:28px 16px 64px;"><h1 style="margin:0 0 6px;font-family:Georgia,serif;">${escHtml(title)}</h1><p style="margin:0 0 22px;color:#5c5952;font-size:0.92rem;">Updated ${escHtml(fmtUk(DATA.generated_at))} · ${clusters.length} stories</p>${cardsHtml || "<p>No stories in this view.</p>"}</div></body></html>`;
      const blob = new Blob([doc], { type: "text/html;charset=utf-8" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = filename;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 1500);
    }

    function render() {
      const stats = DATA.stats || {};
      document.getElementById("heroSub").textContent =
        `Updated ${fmtUk(DATA.generated_at)} · ${stats.stories_count || 0} stories (${stats.multi_source_count || 0} multi-source)`;

      const ghLink = document.getElementById("refreshGithubLink");
      if (DATA.actions_url) {
        ghLink.href = DATA.actions_url;
        ghLink.hidden = false;
      }
      const hasRepo = Boolean(DATA.repo);
      document.getElementById("refreshNowBtn").hidden = !hasRepo;
      document.getElementById("tokenSettingsBtn").hidden = !hasRepo;
      document.getElementById("liveSearchBox").hidden = !hasRepo;
      syncTokenUi();

      const savedArr = getSavedClusters();
      const tabBriefing = document.getElementById("tabBriefing");
      const tabSaved = document.getElementById("tabSaved");
      tabSaved.textContent = `Saved for Later (${savedArr.length})`;
      tabBriefing.classList.toggle("active", appState.view === "briefing");
      tabSaved.classList.toggle("active", appState.view === "saved");
      document.getElementById("briefingSection").hidden = appState.view !== "briefing";
      document.getElementById("savedSection").hidden = appState.view !== "saved";

      // Topic pills
      const allClusters = DATA.clusters || [];
      const topics = ["All", ...(DATA.topic_order || [])];
      for (const c of allClusters) {
        for (const t of c.topics || [c.primary_topic]) {
          if (t && !topics.includes(t)) topics.push(t);
        }
      }
      if (!topics.includes(appState.topic)) appState.topic = "All";

      const pillNodes = topics.map((t) => {
        const cnt = t === "All"
          ? allClusters.length
          : allClusters.filter((c) => (c.topics || [c.primary_topic]).includes(t)).length;
        const isCustom = Boolean(DATA.custom_topic && t === DATA.custom_topic);
        const cls = [
          "pill-btn",
          isCustom ? "custom-pill" : "",
          t === appState.topic ? "active" : "",
        ].filter(Boolean).join(" ");
        const label = isCustom ? `🔍 ${t} (${cnt})` : `${t} (${cnt})`;
        return el("button", {
          type: "button",
          class: cls,
          onclick: () => { appState.topic = t; render(); },
        }, label);
      });
      document.getElementById("topicPills").replaceChildren(...pillNodes);

      // Briefing cards
      const filtered = getFilteredClusters();
      document.getElementById("statusBar").textContent =
        `Showing ${filtered.length} of ${allClusters.length} stories · ${appState.user.readStories.length} marked read`;
      const listEl = document.getElementById("storiesList");
      if (filtered.length === 0) {
        const emptyMsg = DATA.custom_topic && appState.topic === DATA.custom_topic
          ? `No paywall-free articles matched "${DATA.custom_query}" in the last ${DATA.custom_days || 7} days. Try broader keywords or switch to 14 days.`
          : "No stories match your current filters.";
        listEl.replaceChildren(el("div", { class: "empty" }, emptyMsg));
      } else {
        listEl.replaceChildren(...filtered.map((c) => buildCard(c, false)));
      }

      // Saved cards
      document.getElementById("savedStatus").textContent =
        `${savedArr.length} saved ${savedArr.length === 1 ? "story" : "stories"} stored privately in this browser`;
      const savedEl = document.getElementById("savedList");
      if (savedArr.length === 0) {
        savedEl.replaceChildren(el("div", { class: "empty" }, "Click ☆ Save for later on any story to keep it here across days."));
      } else {
        savedEl.replaceChildren(...savedArr.map((c) => buildCard(c, true)));
      }

      // Footer health
      const failed = stats.failed || [];
      document.getElementById("feedFooter").textContent = failed.length
        ? `${stats.feeds_ok}/${stats.feeds_total} feeds loaded (${stats.articles_scanned} articles) · Skipped: ${failed.map((f) => `${f.name} (${f.topic})`).join(", ")}`
        : `${stats.feeds_ok}/${stats.feeds_total} feeds loaded · ${stats.articles_scanned} articles scanned · Automated daily via GitHub Actions`;
    }

    document.getElementById("tabBriefing").addEventListener("click", () => { appState.view = "briefing"; render(); });
    document.getElementById("tabSaved").addEventListener("click", () => { appState.view = "saved"; render(); });
    document.getElementById("refreshNowBtn").addEventListener("click", () => triggerOneTapRefresh());
    document.getElementById("liveSearchForm").addEventListener("submit", (e) => {
      e.preventDefault();
      const q = document.getElementById("liveSearchInput").value.trim();
      const days = Number(document.getElementById("liveSearchDays").value) || 7;
      if (!q) {
        showBanner("Type a topic or place into the Live News Scrape box first.", "err");
        return;
      }
      triggerOneTapRefresh(q, days);
    });
    document.getElementById("tokenSettingsBtn").addEventListener("click", () => {
      const panel = document.getElementById("tokenPanel");
      syncTokenUi();
      panel.hidden = !panel.hidden;
    });
    document.getElementById("closeTokenBtn").addEventListener("click", () => {
      document.getElementById("tokenPanel").hidden = true;
    });
    document.getElementById("saveTokenBtn").addEventListener("click", () => {
      const inp = document.getElementById("tokenInput");
      const val = inp.value.trim();
      if (!val) {
        showBanner("Paste your GitHub token into the box first.", "err");
        return;
      }
      setSavedToken(val);
      inp.value = "";
      syncTokenUi();
      const next = pendingSearch;
      pendingSearch = null;
      if (next && next.query) triggerOneTapRefresh(next.query, next.days);
      else triggerOneTapRefresh();
    });
    document.getElementById("clearTokenBtn").addEventListener("click", () => {
      setSavedToken("");
      syncTokenUi();
      showBanner("Token removed from this browser.");
    });
    document.getElementById("searchInput").addEventListener("input", (e) => { appState.query = e.target.value; render(); });
    document.getElementById("sortSelect").addEventListener("change", (e) => { appState.sortBy = e.target.value; render(); });
    document.getElementById("multiOnly").addEventListener("change", (e) => { appState.multiOnly = e.target.checked; render(); });
    document.getElementById("strictCalm").addEventListener("change", (e) => { appState.strictCalm = e.target.checked; render(); });
    document.getElementById("hideRead").addEventListener("change", (e) => { appState.hideRead = e.target.checked; render(); });

    document.getElementById("downloadHtmlBtn").addEventListener("click", () => {
      const clusters = appState.view === "saved" ? getSavedClusters() : getFilteredClusters();
      const label = appState.view === "saved"
        ? "Saved Reading List"
        : (appState.topic === "All" ? "Daily Briefing" : `Daily Briefing — ${appState.topic}`);
      const slug = label.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "");
      downloadCleanHtml(clusters, label, `${slug}.html`);
    });

    document.getElementById("downloadSavedBtn").addEventListener("click", () => {
      downloadCleanHtml(getSavedClusters(), "Saved Reading List", "saved_reading_list.html");
    });

    document.getElementById("backupJsonBtn").addEventListener("click", () => {
      const blob = new Blob([JSON.stringify(appState.user, null, 2)], { type: "application/json" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = "news_reader_backup.json";
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 1500);
    });

    const restoreInput = document.getElementById("restoreFileInput");
    document.getElementById("restoreJsonBtn").addEventListener("click", () => restoreInput.click());
    restoreInput.addEventListener("change", async (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      try {
        const parsed = JSON.parse(await file.text());
        if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
          throw new Error("Backup file must contain a JSON object.");
        }
        const rawSaved = parsed.savedStories ?? parsed.saved_stories;
        appState.user = {
          readStories: Array.isArray(parsed.readStories) ? parsed.readStories : (Array.isArray(parsed.read_stories) ? parsed.read_stories : []),
          readUrls: Array.isArray(parsed.readUrls) ? parsed.readUrls : (Array.isArray(parsed.read_urls) ? parsed.read_urls : []),
          savedStories: rawSaved && typeof rawSaved === "object" && !Array.isArray(rawSaved) ? rawSaved : {},
        };
        persistUserState(appState.user);
        render();
        showBanner("✓ Backup restored!", "ok");
      } catch (err) {
        showBanner("Could not read backup JSON: " + err.message, "err");
      } finally {
        restoreInput.value = "";
      }
    });

    document.getElementById("clearReadBtn").addEventListener("click", () => {
      appState.user.readStories = [];
      appState.user.readUrls = [];
      persistUserState(appState.user);
      render();
    });

    render();
  </script>
</body>
</html>
"""


def main() -> None:
    custom_q = os.environ.get("CUSTOM_QUERY", "").strip()
    if custom_q:
        print(f"Scraping 10 default topics + live search for '{custom_q}'...")
    else:
        print("Scraping all 10 paywall-free news topics...")
    data = build_briefing_data()
    stats = data["stats"]
    print(
        f"Done: {stats['feeds_ok']}/{stats['feeds_total']} feeds OK, "
        f"{stats['articles_scanned']} articles -> {stats['stories_count']} story cards "
        f"({stats['multi_source_count']} multi-source)."
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / ".nojekyll").write_text("", encoding="utf-8")

    json_str = json.dumps(data, ensure_ascii=False)
    (OUTPUT_DIR / "briefing.json").write_text(json_str, encoding="utf-8")

    # Escape </ so embedded JSON can never close the <script> tag prematurely
    safe_json = json_str.replace("</", "<\\/")
    page_html = HTML_TEMPLATE.replace("__BRIEFING_JSON__", safe_json)
    (OUTPUT_DIR / "index.html").write_text(page_html, encoding="utf-8")
    print(f"Wrote {OUTPUT_DIR / 'index.html'}")


if __name__ == "__main__":
    main()
