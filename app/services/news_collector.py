#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Сбор новостей из RSS-ленты Bits.media (для планировщика приложения).

Вызывается из scheduler.py:
  - при запуске приложения (первый прогон сразу);
  - далее каждый час.

Источник — RSS 2.0 лента https://bits.media/rss2/ (бесплатно, без токена).
Тональность и сентимент не рассчитываются.
"""
import asyncio
import time
import urllib.request
import urllib.error
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone

RSS_URL = "https://bits.media/rss2/"
_RFC2822 = "%a, %d %b %Y %H:%M:%S %z"


def _log(msg):
    print(f"[news:{datetime.now(timezone.utc).strftime('%H:%M:%S')}] {msg}", flush=True)


def _text(elem):
    if elem is None or elem.text is None:
        return None
    return elem.text.strip()


def _parse_pub_date(pub_date):
    """RFC 2822 ('Tue, 15 Dec 2026 21:55:16 +0300') → ISO-8601 UTC."""
    if not pub_date:
        return None
    try:
        dt = datetime.strptime(pub_date.strip(), _RFC2822)
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except Exception:
        return None


def _fetch_rss(retries=3):
    """Sync: загрузить RSS и вернуть список нормализованных статей."""
    raw = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                RSS_URL, headers={"User-Agent": "Mozilla/5.0"}
            )
            with urllib.request.urlopen(req, timeout=30) as r:
                raw = r.read().decode("utf-8", "ignore")
            break
        except urllib.error.HTTPError as e:
            _log(f"HTTP {e.code}")
            if e.code in (429, 500, 502, 503):
                time.sleep(5 * (attempt + 1))
                continue
            return []
        except Exception as e:
            _log(f"{type(e).__name__}: {e}")
            time.sleep(5)
            continue
    if raw is None:
        return []

    try:
        root = ET.fromstring(raw)
    except ET.ParseError as e:
        _log(f"XML parse error: {e}")
        return []

    out = []
    for item in root.iter("item"):
        title = _text(item.find("title"))
        link = _text(item.find("link"))
        if not title or not link:
            continue
        pub_date = _parse_pub_date(_text(item.find("pubDate")))
        if not pub_date:
            continue
        categories = [c.text for c in item.findall("category") if c.text]
        out.append({
            "title": title,
            "link": link,
            "description": _text(item.find("description")),
            "categories": ", ".join(categories) if categories else None,
            "pub_date": pub_date,
        })
    return out


async def collect_news():
    """Асинхронный сбор статей из RSS (вызывается планировщиком каждый час)."""
    from app.services.database_repository import db_repository
    articles = await asyncio.to_thread(_fetch_rss)
    n = await db_repository.save_news_articles(articles)
    _log(f"собрано: {n} статей")
    return n


async def run_news_cleanup(days=30):
    """Недельная чистка старых статей (вызывается из weekly.py после переобучения)."""
    from app.services.database_repository import db_repository
    n = await db_repository.delete_old_news(days=days)
    _log(f"недельная чистка: удалено {n} статей старше {days} дней")
    return n
