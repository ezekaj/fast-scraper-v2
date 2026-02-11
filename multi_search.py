"""
Smart Multi-Search Map-Reduce
===============================
Give it a topic → LLM generates 4 diverse search queries → scrapes all → briefing.

Usage:
  python3 multi_search.py "AI search engines"
  python3 multi_search.py "quantum computing" --url http://... --model ...
"""

import subprocess
import json
import sys
import time
import os
import asyncio
import httpx
import trafilatura
from collections import OrderedDict
from duckduckgo_search import DDGS
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# === CONFIG ===
TOP_PER_QUERY = 3
DDG_RESULTS_PER_QUERY = 25     # DDG news results per query
VLLM_URL = "http://localhost:8000/v1/chat/completions"
VLLM_MODEL = "default"
WORKERS = 200
NUM_QUERIES = 4
SCRAPER = os.path.join(os.path.dirname(__file__), "scraper.py")
SUMMARIZER = os.path.join(os.path.dirname(__file__), "summarize.py")


def google_autocomplete(topic: str, max_suggestions: int = 8) -> list[str]:
    """Fetch related search suggestions from Google autocomplete API."""
    try:
        r = httpx.get(
            "https://suggestqueries.google.com/complete/search",
            params={"client": "firefox", "q": topic},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=5,
        )
        r.raise_for_status()
        data = r.json()
        # Response is [query, [suggestions...]]
        if isinstance(data, list) and len(data) > 1 and isinstance(data[1], list):
            suggestions = [s for s in data[1] if s.lower() != topic.lower()]
            return suggestions[:max_suggestions]
    except Exception as e:
        print(f"  [GOOGLE AC] autocomplete failed: {e}")
    return []


def generate_queries(topic: str, vllm_url: str, model: str, n: int = 4) -> list[str]:
    """Ask LLM to generate diverse search queries for a topic."""
    r = httpx.post(vllm_url, json={
        "model": model,
        "messages": [
            {"role": "system", "content": "You generate news search queries. Reply with ONLY a JSON array of strings. No explanation."},
            {"role": "user", "content": (
                f"Generate {n} diverse NEWS search queries about: \"{topic}\"\n\n"
                f"Rules:\n"
                f"- Queries must find RECENT NEWS articles, not Wikipedia or biography pages\n"
                f"- Each query should cover a DIFFERENT angle or aspect\n"
                f"- Think: what are the latest events, controversies, deals, announcements related to this?\n"
                f"- Use words like: news, latest, 2025, 2026, announces, launches, controversy, deal\n"
                f"- Keep queries short (3-7 words)\n"
                f"- NO biography, overview, history, or comparison queries\n\n"
                f"Example for \"Elon Musk\": [\"Elon Musk latest news 2026\", \"Musk DOGE government spending\", \"Tesla stock earnings news\", \"SpaceX xAI merger news\"]\n"
                f"Example for \"AI search\": [\"AI search engines latest 2026\", \"Perplexity Google AI search\", \"ChatGPT search vs Google\", \"AI search impact publishers\"]\n\n"
                f"Reply ONLY with a JSON array:"
            )},
        ],
        "max_tokens": 200,
        "temperature": 0.7,
    }, timeout=30)
    r.raise_for_status()
    content = r.json()["choices"][0]["message"]["content"]
    # Parse JSON array from response
    start = content.find("[")
    end = content.rfind("]") + 1
    if start >= 0 and end > start:
        return json.loads(content[start:end])[:n]
    # Fallback: just use the topic
    return [topic]


def ddg_search(queries: list[str], max_per_query: int = 25) -> list[dict]:
    """Search DDG news for each query, return unique URLs with snippets."""
    results = []
    seen = set()
    with DDGS() as ddgs:
        for q in queries:
            try:
                for r in ddgs.news(q, max_results=max_per_query):
                    url = r.get("url", "")
                    if url and url not in seen:
                        seen.add(url)
                        results.append({
                            "headline": r.get("title", ""),
                            "url": url,
                            "source_name": f"DDG: {r.get('source', 'web')}",
                            "snippet": r.get("body", ""),
                            "date": r.get("date", ""),
                        })
            except Exception as e:
                print(f"  [DDG ERR] {q}: {e}")
    return results


async def fetch_ddg_articles(ddg_results: list[dict]) -> dict:
    """Fetch full article content for DDG URLs using httpx + trafilatura."""
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
        "Accept": "text/html",
    }
    sem = asyncio.Semaphore(30)
    articles_by_source = OrderedDict()

    async def fetch_one(client, item):
        async with sem:
            try:
                r = await client.get(item["url"], follow_redirects=True)
                r.raise_for_status()
                extracted = trafilatura.extract(
                    r.text, include_comments=False, include_tables=True,
                    include_links=True, favor_recall=True, output_format="json", url=item["url"],
                )
                if extracted:
                    data = json.loads(extracted)
                    text = data.get("text", "")
                    if len(text.split()) >= 50:
                        source = item["source_name"]
                        if source not in articles_by_source:
                            articles_by_source[source] = []
                        articles_by_source[source].append({
                            "headline": item["headline"],
                            "url": item["url"],
                            "source_name": source,
                            "title": data.get("title", item["headline"]),
                            "author": data.get("author", ""),
                            "date": data.get("date", item.get("date", "")),
                            "text": text,
                            "word_count": len(text.split()),
                        })
                        return True
            except Exception:
                pass
            return False

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(15),
        limits=httpx.Limits(max_connections=30, max_keepalive_connections=10),
        headers=headers,
    ) as client:
        tasks = [fetch_one(client, item) for item in ddg_results]
        results = await asyncio.gather(*tasks)

    ok = sum(1 for r in results if r)
    print(f"  [DDG] {ok}/{len(ddg_results)} articles fetched successfully")
    return articles_by_source


def run_scraper(query: str, output_file: str, top: int):
    """Run scraper.py for one query, save to a specific file."""
    subprocess.run(
        [sys.executable, SCRAPER, query, "--top", str(top)],
        capture_output=True, text=True,
    )
    # scraper saves to results.json in cwd, move it
    if os.path.exists("results.json"):
        os.rename("results.json", output_file)
        # Also rename the txt
        if os.path.exists("results.txt"):
            os.rename("results.txt", output_file.replace(".json", ".txt"))


def merge_results(files: list[str]) -> dict:
    """Merge multiple results.json files, tag each article with its query."""
    merged = OrderedDict()
    for f in files:
        if not os.path.exists(f):
            continue
        with open(f) as fh:
            data = json.load(fh)
        for source, articles in data.items():
            if source not in merged:
                merged[source] = []
            merged[source].extend(articles)
    return merged


def score_relevance(articles: list[dict], topic: str) -> list[dict]:
    """Score each article's relevance to the topic using TF-IDF cosine similarity."""
    if not articles or not topic:
        return articles
    # Build corpus: topic as first doc, then all articles
    corpus = [topic] + [f"{a['title']} {a['text'][:500]}" for a in articles]
    tfidf = TfidfVectorizer(stop_words="english", max_features=5000).fit_transform(corpus)
    # Cosine similarity of each article against the topic (index 0)
    topic_vec = tfidf[0]
    scores = cosine_similarity(topic_vec, tfidf[1:]).flatten()
    for a, score in zip(articles, scores):
        a["relevance"] = round(float(score), 3)
    # Sort by relevance, highest first
    articles.sort(key=lambda a: a["relevance"], reverse=True)
    return articles


def filter_and_dedup(by_source: dict, min_words=100) -> list[dict]:
    """Filter junk + TF-IDF dedup across all queries."""
    JUNK_SIGNALS = [
        "skip to main content", "log in to reddit", "open menu", "cookie",
        "subscribe", "sign in", "privacy policy", "terms of service",
        "read about our history", "international editions", "editorial guidelines",
        "brand studio", "see all product", "learning & education",
        "ads & commerce", "creating opportunity", "open settings menu",
    ]

    articles = []
    seen_urls = set()
    skipped = 0

    for source, items in by_source.items():
        for a in items:
            text = a.get("text", "")
            title = a.get("title") or a.get("headline", "")
            url = a.get("url", "")
            wc = len(text.split())

            if wc < min_words or not title or len(title) < 10:
                skipped += 1
                continue

            text_lower = text[:500].lower()
            junk_count = sum(1 for sig in JUNK_SIGNALS if sig in text_lower)
            if junk_count >= 3:
                skipped += 1
                continue

            domain_path = url.split("?")[0].rstrip("/")
            if domain_path in seen_urls:
                skipped += 1
                continue
            seen_urls.add(domain_path)

            articles.append({
                "source": source,
                "title": title,
                "text": text[:2000],
                "url": url,
            })

    if skipped:
        print(f"  Filtered: {skipped} junk articles")

    # TF-IDF dedup
    if len(articles) > 1:
        texts = [f"{a['title']} {a['text'][:500]}" for a in articles]
        tfidf = TfidfVectorizer(stop_words="english", max_features=5000).fit_transform(texts)
        sim = cosine_similarity(tfidf)
        dropped = set()
        for i in range(len(articles)):
            if i in dropped:
                continue
            for j in range(i + 1, len(articles)):
                if j in dropped:
                    continue
                if sim[i][j] >= 0.7:
                    shorter = i if len(articles[i]["text"]) < len(articles[j]["text"]) else j
                    dropped.add(shorter)
        if dropped:
            articles = [a for idx, a in enumerate(articles) if idx not in dropped]
            print(f"  Deduped:  {len(dropped)} similar articles (kept longest)")

    return articles


def main():
    topic_parts = []
    top = TOP_PER_QUERY
    vllm_url = VLLM_URL
    model = VLLM_MODEL
    workers = WORKERS

    args = sys.argv[1:]
    i = 0
    while i < len(args):
        if args[i] == "--top" and i + 1 < len(args):
            top = int(args[i + 1])
            i += 2
        elif args[i] == "--url" and i + 1 < len(args):
            vllm_url = args[i + 1]
            i += 2
        elif args[i] == "--model" and i + 1 < len(args):
            model = args[i + 1]
            i += 2
        elif args[i] == "--workers" and i + 1 < len(args):
            workers = int(args[i + 1])
            i += 2
        elif not args[i].startswith("--"):
            topic_parts.append(args[i])
            i += 1
        else:
            i += 1

    topic = " ".join(topic_parts)
    if not topic:
        topic = input("\n  What do you want to research? > ").strip()
    if not topic:
        print("  No topic.")
        return

    start = time.perf_counter()

    # ── PHASE 0: Google autocomplete queries ──
    print(f"\n  Topic: \"{topic}\"")
    print(f"  Fetching Google autocomplete suggestions...")
    suggestions = google_autocomplete(topic, max_suggestions=8)

    queries = [f"{topic} latest news"]
    seen = {queries[0].lower()}
    for s in suggestions:
        if len(queries) >= NUM_QUERIES:
            break
        candidate = f"{s} news" if "news" not in s.lower() else s
        if candidate.lower() not in seen and s.lower() not in seen:
            queries.append(candidate)
            seen.add(candidate.lower())

    if len(queries) < NUM_QUERIES:
        for suffix in ["2026", "latest", "update", "controversy"]:
            if len(queries) >= NUM_QUERIES:
                break
            candidate = f"{topic} {suffix}"
            if candidate.lower() not in seen:
                queries.append(candidate)
                seen.add(candidate.lower())

    for i_q, q in enumerate(queries, 1):
        print(f"    {i_q}. {q}")

    gen_time = time.perf_counter() - start
    print(f"\n  {len(queries)} queries in {gen_time:.1f}s")

    # ── PHASE 1A: DDG news search ──
    print(f"\n  DDG searching {len(queries)} queries...")
    ddg_results = ddg_search(queries, DDG_RESULTS_PER_QUERY)
    print(f"  DDG found {len(ddg_results)} unique URLs")

    # ── PHASE 1B: Existing scraper (fixed sources) + DDG fetch in parallel ──
    print(f"\n  Scraping all in parallel...\n")
    output_files = []
    processes = []
    for idx, q in enumerate(queries):
        out_file = f"results_q{idx}.json"
        output_files.append(out_file)
        tmpdir = f"/tmp/scraper_q{idx}"
        os.makedirs(tmpdir, exist_ok=True)
        p = subprocess.Popen(
            [sys.executable, SCRAPER, q, "--top", str(top)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            cwd=tmpdir,
        )
        processes.append((q, p, out_file, tmpdir))

    # Fetch DDG articles while scrapers run
    print(f"  Fetching {len(ddg_results)} DDG articles...")
    ddg_articles = asyncio.run(fetch_ddg_articles(ddg_results))

    for q, p, out_file, tmpdir in processes:
        stdout, _ = p.communicate()
        tmp_json = os.path.join(tmpdir, "results.json")
        if os.path.exists(tmp_json):
            os.rename(tmp_json, out_file)
        print(f"  [DONE] \"{q}\"")

    scrape_time = time.perf_counter() - start
    print(f"\n  All scraped in {scrape_time:.1f}s")

    # ── PHASE 2: Merge ALL + filter + dedup + relevance scoring ──
    print(f"\n  Merging results...")
    merged = merge_results(output_files)
    for source, items in ddg_articles.items():
        if source not in merged:
            merged[source] = []
        merged[source].extend(items)
    total_raw = sum(len(v) for v in merged.values())
    articles = filter_and_dedup(merged)
    articles = score_relevance(articles, topic)

    # Show top and bottom relevance
    if articles:
        print(f"\n  {total_raw} raw → {len(articles)} clean unique articles")
        print(f"\n  Top 5 most relevant:")
        for a in articles[:5]:
            print(f"    {a['relevance']:.3f} | {a['source']:<20} | {a['title'][:50]}")
        low = [a for a in articles if a["relevance"] < 0.05]
        if low:
            print(f"\n  Dropping {len(low)} irrelevant articles (score < 0.05)")
            articles = [a for a in articles if a["relevance"] >= 0.05]

    # Save merged for summarizer
    merged_file = "results_merged.json"
    by_source = OrderedDict()
    for a in articles:
        src = a["source"]
        if src not in by_source:
            by_source[src] = []
        by_source[src].append(a)
    with open(merged_file, "w") as f:
        json.dump(by_source, f, indent=2, ensure_ascii=False, default=str)

    # ── PHASE 3: Summarize ──
    print(f"\n  Summarizing {len(articles)} articles...\n")
    result = subprocess.run(
        [sys.executable, SUMMARIZER, merged_file,
         "--url", vllm_url, "--model", model, "--workers", str(workers)],
        capture_output=True, text=True,
    )
    print(result.stdout)
    if result.stderr:
        print(result.stderr)

    elapsed = time.perf_counter() - start
    print(f"  Total pipeline: {elapsed:.1f}s")

    # Cleanup temp files
    for f in output_files:
        if os.path.exists(f):
            os.remove(f)
        txt = f.replace(".json", ".txt")
        if os.path.exists(txt):
            os.remove(txt)


if __name__ == "__main__":
    main()
