"""
Fast News Scraper — Top N per Source + Map-Reduce Summary
==========================================================
Phase 1: Hit all news sources in parallel, collect article links
Phase 2: Pick top 3-5 most recent/important per source
Phase 3: Deep-dive each article for full content
Phase 4: MAP — summarize each article via vLLM (parallel)
Phase 5: REDUCE — combine summaries into a final briefing

Usage:
  python3 scraper.py "latest news in AI"
  python3 scraper.py "latest news in AI" --top 5
  python3 scraper.py "crypto news" --top 3 --playwright
  python3 scraper.py "AI news" --no-summary
"""

import httpx
import asyncio
from selectolax.parser import HTMLParser
from urllib.parse import quote_plus, urljoin, urlparse
import trafilatura
import time
import json
import sys
from datetime import datetime
from collections import OrderedDict

# === CONFIG ===
MAX_CONCURRENT = 50
MAX_ARTICLE_CONCURRENT = 30
TIMEOUT = 15
TOP_PER_SOURCE = 5           # default: top N articles per source
USE_PLAYWRIGHT = False

# ===========================
# SOURCES — each has a friendly name
# ===========================

AI_SOURCES = {
    "TechCrunch AI": "https://techcrunch.com/category/artificial-intelligence/",
    "The Verge AI": "https://www.theverge.com/ai-artificial-intelligence",
    "Ars Technica AI": "https://arstechnica.com/ai/",
    "VentureBeat AI": "https://venturebeat.com/category/ai/",
    "The Decoder": "https://the-decoder.com/",
    "Wired AI": "https://www.wired.com/tag/artificial-intelligence/",
    "MIT Tech Review": "https://www.technologyreview.com/topic/artificial-intelligence/",
    "Google AI Blog": "https://blog.google/technology/ai/",
    "Anthropic Research": "https://www.anthropic.com/research",
    "Hugging Face Blog": "https://huggingface.co/blog",
    "Hacker News": "https://news.ycombinator.com/",
    "Lobsters AI": "https://lobste.rs/t/ai",
    "r/artificial": "https://www.reddit.com/r/artificial/hot.json",
    "r/MachineLearning": "https://www.reddit.com/r/MachineLearning/hot.json",
    "r/LocalLLaMA": "https://www.reddit.com/r/LocalLLaMA/hot.json",
    "ArXiv CS.AI": "https://arxiv.org/list/cs.AI/recent",
    "ArXiv CS.CL": "https://arxiv.org/list/cs.CL/recent",
    "ArXiv CS.LG": "https://arxiv.org/list/cs.LG/recent",
}

CRYPTO_SOURCES = {
    "CoinDesk": "https://www.coindesk.com/",
    "CoinTelegraph": "https://cointelegraph.com/",
    "Decrypt": "https://decrypt.co/",
    "The Block": "https://www.theblock.co/",
    "r/CryptoCurrency": "https://www.reddit.com/r/CryptoCurrency/hot.json",
    "r/Bitcoin": "https://www.reddit.com/r/Bitcoin/hot.json",
    "r/ethereum": "https://www.reddit.com/r/ethereum/hot.json",
}

TECH_SOURCES = {
    "Hacker News": "https://news.ycombinator.com/",
    "Lobsters": "https://lobste.rs/",
    "TechCrunch": "https://techcrunch.com/",
    "The Verge": "https://www.theverge.com/",
    "Ars Technica": "https://arstechnica.com/",
    "Wired": "https://www.wired.com/",
    "r/technology": "https://www.reddit.com/r/technology/hot.json",
}

SCIENCE_SOURCES = {
    "Nature News": "https://www.nature.com/news",
    "ScienceDaily": "https://www.sciencedaily.com/",
    "Phys.org": "https://phys.org/",
    "Ars Technica Science": "https://arstechnica.com/science/",
    "New Scientist": "https://www.newscientist.com/",
    "r/science": "https://www.reddit.com/r/science/hot.json",
}

TOPIC_MAP = {
    "ai": AI_SOURCES, "artificial intelligence": AI_SOURCES,
    "machine learning": AI_SOURCES, "ml": AI_SOURCES,
    "llm": AI_SOURCES, "deep learning": AI_SOURCES,
    "gpt": AI_SOURCES, "claude": AI_SOURCES, "openai": AI_SOURCES,
    "crypto": CRYPTO_SOURCES, "bitcoin": CRYPTO_SOURCES,
    "ethereum": CRYPTO_SOURCES, "blockchain": CRYPTO_SOURCES,
    "tech": TECH_SOURCES, "technology": TECH_SOURCES,
    "science": SCIENCE_SOURCES, "physics": SCIENCE_SOURCES,
    "biology": SCIENCE_SOURCES,
}

SEARCH_ENGINES = {
    "Google News": "https://news.google.com/search?q={query}&hl=en",
    "Bing News": "https://www.bing.com/news/search?q={query}",
}

SKIP_DOMAINS = {
    "facebook.com", "twitter.com", "x.com", "instagram.com",
    "youtube.com", "linkedin.com", "pinterest.com", "tiktok.com",
    "apple.com", "play.google.com", "apps.apple.com",
}

SKIP_EXTENSIONS = {".pdf", ".jpg", ".png", ".gif", ".mp4", ".zip", ".exe"}


def build_sources(query: str) -> dict[str, str]:
    """Return {name: url} dict for the query topic + search engines."""
    q = query.lower()
    sources = OrderedDict()

    for keyword, src_map in TOPIC_MAP.items():
        if keyword in q:
            sources.update(src_map)
            break

    encoded = quote_plus(query)
    for name, template in SEARCH_ENGINES.items():
        sources[name] = template.replace("{query}", encoded)

    return sources


def is_valid_article_url(url: str) -> bool:
    try:
        parsed = urlparse(url)
        domain = parsed.netloc.replace("www.", "")
        if domain in SKIP_DOMAINS:
            return False
        if any(url.lower().endswith(ext) for ext in SKIP_EXTENSIONS):
            return False
        if len(parsed.path.strip("/")) < 5:
            return False
        return True
    except Exception:
        return False


# ===========================
# PHASE 1: SCRAPE EACH SOURCE
# ===========================

def extract_links(html: str, base_url: str, source_name: str) -> list[dict]:
    """Extract article links from a listing page."""
    tree = HTMLParser(html)
    for tag in tree.css("script, style, noscript"):
        tag.decompose()

    links = []
    seen = set()

    for a in tree.css("a"):
        text = a.text(strip=True)
        href = a.attributes.get("href", "")

        if not text or len(text) < 20 or not href or href.startswith("#"):
            continue
        if any(s in text.lower() for s in [
            "sign in", "log in", "subscribe", "cookie", "privacy",
            "terms", "about us", "contact", "menu", "skip to", "advertisement",
        ]):
            continue

        full_url = urljoin(base_url, href)
        if full_url in seen or not is_valid_article_url(full_url):
            continue
        seen.add(full_url)

        links.append({
            "headline": text[:200],
            "url": full_url,
            "source_name": source_name,
            "source_url": base_url,
            "position": len(links),  # order on page = recency proxy
        })

    return links


def extract_reddit_json(data: str, url: str, source_name: str) -> list[dict]:
    """Extract posts from Reddit JSON API."""
    try:
        parsed = json.loads(data)
        posts = []
        for i, child in enumerate(parsed.get("data", {}).get("children", [])[:25]):
            d = child.get("data", {})
            title = d.get("title", "")
            post_url = d.get("url", "")
            permalink = f"https://reddit.com{d.get('permalink', '')}"

            if not title:
                continue

            target = post_url if post_url and "reddit.com" not in post_url else permalink
            posts.append({
                "headline": title,
                "url": target,
                "source_name": source_name,
                "source_url": url,
                "position": i,
                "score": d.get("score", 0),
                "comments": d.get("num_comments", 0),
                "reddit_url": permalink,
            })
        return posts
    except (json.JSONDecodeError, KeyError):
        return []


async def fetch_source(client: httpx.AsyncClient, name: str, url: str, sem: asyncio.Semaphore) -> tuple[str, list[dict]]:
    """Fetch one source and return (source_name, links)."""
    async with sem:
        try:
            r = await client.get(url, follow_redirects=True)
            r.raise_for_status()

            if ".json" in url and "reddit" in url:
                links = extract_reddit_json(r.text, url, name)
            else:
                links = extract_links(r.text, url, name)

            print(f"  [OK ] {len(links):>3} links | {name}")
            return (name, links)
        except Exception as e:
            print(f"  [ERR]         | {name} | {str(e)[:40]}")
            return (name, [])


# ===========================
# PHASE 2: PICK TOP N PER SOURCE
# ===========================

def pick_top_per_source(source_links: dict[str, list[dict]], top_n: int) -> dict[str, list[dict]]:
    """For each source, pick the top N articles by importance/recency."""
    result = OrderedDict()

    for source_name, links in source_links.items():
        if not links:
            continue

        # Deduplicate by URL within source
        seen = set()
        unique = []
        for a in links:
            if a["url"] not in seen:
                seen.add(a["url"])
                unique.append(a)

        # Rank: position on page (lower = more recent/prominent), then reddit score
        def importance(a):
            reddit_score = a.get("score", 0) + a.get("comments", 0) * 2
            # Position 0 = top of page = most important, so invert
            position_bonus = max(0, 50 - a.get("position", 50))
            return reddit_score + position_bonus

        unique.sort(key=importance, reverse=True)
        result[source_name] = unique[:top_n]

    return result


# ===========================
# PHASE 3: FULL ARTICLE EXTRACTION
# ===========================

def extract_full_article(html: str, url: str) -> dict:
    """Use trafilatura to extract clean article content."""
    result = trafilatura.extract(
        html,
        include_comments=False,
        include_tables=True,
        include_links=True,
        include_images=False,
        favor_recall=True,
        output_format="json",
        url=url,
    )

    if result:
        data = json.loads(result)
        return {
            "title": data.get("title", ""),
            "author": data.get("author", ""),
            "date": data.get("date", ""),
            "text": data.get("text", ""),
            "excerpt": data.get("excerpt", ""),
            "sitename": data.get("sitename", ""),
            "categories": data.get("categories", ""),
            "tags": data.get("tags", ""),
            "word_count": len(data.get("text", "").split()),
        }

    # Fallback
    tree = HTMLParser(html)
    for tag in tree.css("script, style, noscript, nav, footer, header, aside"):
        tag.decompose()

    title = ""
    t = tree.css_first("title")
    if t:
        title = t.text(strip=True)

    content = ""
    for sel in ["article", "main", '[role="main"]', ".post-content", ".article-body", ".entry-content", "body"]:
        node = tree.css_first(sel)
        if node:
            content = node.text(separator="\n", strip=True)
            if len(content) > 200:
                break

    lines = [l.strip() for l in content.splitlines() if l.strip()]
    return {
        "title": title, "author": "", "date": "",
        "text": "\n".join(lines),
        "excerpt": "\n".join(lines[:3]),
        "sitename": urlparse(url).netloc,
        "word_count": len(content.split()),
    }


async def fetch_article(client: httpx.AsyncClient, article: dict, sem: asyncio.Semaphore) -> dict:
    url = article["url"]
    async with sem:
        try:
            r = await client.get(url, follow_redirects=True)
            r.raise_for_status()
            extracted = extract_full_article(r.text, url)
            wc = extracted.get("word_count", 0)
            title_short = (extracted.get("title") or article.get("headline", ""))[:55]
            src = article.get("source_name", "")[:15]
            print(f"  [ART] {wc:>5}w | {src:<15} | {title_short}")
            return {**article, **extracted, "status": r.status_code, "error": None, "fetched_at": datetime.now().isoformat()}
        except Exception as e:
            print(f"  [ERR]        | {article.get('source_name',''):<15} | {str(e)[:45]}")
            return {**article, "status": None, "error": str(e)}


async def fetch_article_pw(article: dict, sem: asyncio.Semaphore, browser) -> dict:
    url = article["url"]
    async with sem:
        page = None
        try:
            page = await browser.new_page()
            await page.goto(url, wait_until="domcontentloaded", timeout=15000)
            await page.wait_for_timeout(2000)
            html = await page.content()
            extracted = extract_full_article(html, url)
            wc = extracted.get("word_count", 0)
            title_short = (extracted.get("title") or article.get("headline", ""))[:55]
            src = article.get("source_name", "")[:15]
            print(f"  [ART] {wc:>5}w | {src:<15} | {title_short}")
            return {**article, **extracted, "status": 200, "error": None, "fetched_at": datetime.now().isoformat()}
        except Exception as e:
            print(f"  [ERR]        | {article.get('source_name',''):<15} | {str(e)[:45]}")
            return {**article, "status": None, "error": str(e)}
        finally:
            if page:
                await page.close()


# ===========================
# OUTPUT
# ===========================

def print_results(by_source: dict[str, list[dict]], query: str, elapsed: float):
    total_articles = 0
    total_words = 0

    print(f"\n{'='*70}")
    print(f"  TOP NEWS: \"{query}\"")
    print(f"  {len(by_source)} sources | scraped in {elapsed:.2f}s")
    print(f"{'='*70}")

    for source_name, articles in by_source.items():
        valid = [a for a in articles if not a.get("error")]
        if not valid:
            continue

        print(f"\n  {'━'*66}")
        print(f"  {source_name.upper()}")
        print(f"  {'━'*66}")

        for i, a in enumerate(valid, 1):
            title = a.get("title") or a.get("headline", "?")
            author = a.get("author", "")
            date = a.get("date", "")
            wc = a.get("word_count", 0)
            text = a.get("text", "")

            total_articles += 1
            total_words += wc

            print(f"\n    {i}. {title[:90]}")
            meta_parts = []
            if author:
                meta_parts.append(f"By {author}")
            if date:
                meta_parts.append(date)
            meta_parts.append(f"{wc} words")
            print(f"       {' | '.join(meta_parts)}")
            print(f"       {a['url'][:80]}")

            if text:
                preview = " ".join(text.split()[:50])
                print(f"       > {preview}...")

    print(f"\n{'='*70}")
    print(f"  TOTAL: {total_articles} articles from {len(by_source)} sources | {total_words:,} words")
    print(f"{'='*70}")


def save_results(by_source: dict[str, list[dict]], query: str):
    # JSON
    with open("results.json", "w") as f:
        json.dump(by_source, f, indent=2, ensure_ascii=False, default=str)

    # Readable text
    with open("results.txt", "w") as f:
        f.write(f"Query: {query}\nDate: {datetime.now().isoformat()}\n\n")
        for source_name, articles in by_source.items():
            f.write(f"\n{'='*70}\n")
            f.write(f"SOURCE: {source_name}\n")
            f.write(f"{'='*70}\n\n")
            for i, a in enumerate(articles, 1):
                if a.get("error"):
                    continue
                f.write(f"--- [{i}] {a.get('title') or a.get('headline', '')} ---\n")
                f.write(f"URL: {a['url']}\n")
                if a.get("author"):
                    f.write(f"Author: {a['author']}\n")
                if a.get("date"):
                    f.write(f"Date: {a['date']}\n")
                f.write(f"Words: {a.get('word_count', 0)}\n\n")
                f.write(a.get("text", "") + "\n\n")


# ===========================
# MAIN
# ===========================

def parse_args(argv):
    query_parts = []
    top_n = TOP_PER_SOURCE
    playwright = False

    i = 0
    while i < len(argv):
        if argv[i] == "--top" and i + 1 < len(argv):
            top_n = int(argv[i + 1])
            i += 2
        elif argv[i] == "--playwright":
            playwright = True
            i += 1
        else:
            query_parts.append(argv[i])
            i += 1

    return " ".join(query_parts), top_n, playwright


async def main():
    if len(sys.argv) > 1:
        query, top_n, use_pw = parse_args(sys.argv[1:])
    else:
        query = input("\n  What do you want to search? > ").strip()
        top_n = TOP_PER_SOURCE
        use_pw = False

    if not query:
        print("No query.")
        return

    sources = build_sources(query)

    print(f"\n  Query: \"{query}\"")
    print(f"  Top {top_n} per source | {len(sources)} sources")
    print(f"  Mode: {'Playwright' if use_pw else 'httpx (fast)'}")
    print(f"\n  Phase 1: Scanning sources...\n")

    start = time.perf_counter()

    # ── PHASE 1: Scan all sources ──
    sem1 = asyncio.Semaphore(MAX_CONCURRENT)
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/json",
        "Accept-Language": "en-US,en;q=0.9",
    }

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(TIMEOUT),
        limits=httpx.Limits(max_connections=MAX_CONCURRENT, max_keepalive_connections=20),
        headers=headers,
    ) as client:
        tasks = [fetch_source(client, name, url, sem1) for name, url in sources.items()]
        results = await asyncio.gather(*tasks)

    # Organize by source
    source_links = OrderedDict()
    for name, links in results:
        source_links[name] = links

    phase1 = time.perf_counter() - start
    total_links = sum(len(v) for v in source_links.values())
    print(f"\n  Phase 1 done: {total_links} links from {len(sources)} sources in {phase1:.2f}s")

    # ── PHASE 2: Pick top N per source ──
    top_per_source = pick_top_per_source(source_links, top_n)
    all_to_fetch = [a for articles in top_per_source.values() for a in articles]

    print(f"  Phase 2: Fetching top {top_n} from each → {len(all_to_fetch)} articles total\n")

    # ── PHASE 3: Deep-dive articles ──
    sem2 = asyncio.Semaphore(MAX_ARTICLE_CONCURRENT)

    if use_pw:
        from playwright.async_api import async_playwright
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            tasks = [fetch_article_pw(a, sem2, browser) for a in all_to_fetch]
            fetched = await asyncio.gather(*tasks)
            await browser.close()
    else:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(TIMEOUT),
            limits=httpx.Limits(max_connections=MAX_ARTICLE_CONCURRENT, max_keepalive_connections=10),
            headers=headers,
        ) as client:
            tasks = [fetch_article(client, a, sem2) for a in all_to_fetch]
            fetched = await asyncio.gather(*tasks)

    elapsed = time.perf_counter() - start

    # Regroup fetched articles by source
    by_source = OrderedDict()
    for a in fetched:
        src = a.get("source_name", "Unknown")
        if src not in by_source:
            by_source[src] = []
        by_source[src].append(a)

    print_results(by_source, query, elapsed)
    save_results(by_source, query)
    print(f"\n  Saved: results.json + results.txt")
    print(f"  Total time: {elapsed:.2f}s\n")


if __name__ == "__main__":
    asyncio.run(main())
