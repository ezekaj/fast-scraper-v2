"""
Map-Cluster-Reduce Summarizer via vLLM
========================================
Reads results.json from any scraper run and produces a briefing.

MAP:      Structured extraction from each article (parallel)
CLUSTER:  Group similar summaries via TF-IDF + KMeans
REDUCE-1: Synthesize each cluster (parallel)
REDUCE-2: Final briefing from cluster briefs
REFINE:   Self-critique pass to catch gaps and hallucinations

Usage:
  python3 summarize.py                          # reads ./results.json
  python3 summarize.py path/to/results.json
  python3 summarize.py results.json --url http://localhost:8000
  python3 summarize.py results.json --model my-model --workers 20
"""

import httpx
import asyncio
import json
import sys
import time
import random
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans

# === CONFIG ===
VLLM_BASE = "http://localhost:8000/v1/chat/completions"
VLLM_MODEL = "default"
MAX_WORKERS = 200       # no throttle — let vLLM's continuous batching handle it
MAX_TOKENS_MAP = 300
MAX_TOKENS_CLUSTER = 400
MAX_TOKENS_REDUCE = 1500
MAX_TOKENS_REFINE = 1500
INPUT_CAP = 2000  # chars per article for MAP step


async def llm_call(client: httpx.AsyncClient, sem: asyncio.Semaphore,
                   system: str, user: str, max_tokens: int, model: str, url: str) -> str:
    async with sem:
        r = await client.post(url, json={
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": max_tokens,
            "temperature": 0.3,
        })
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]


def cluster_summaries(results: list[str], n_clusters: int = None) -> dict[int, list[str]]:
    """Group MAP summaries into semantic clusters using TF-IDF + KMeans."""
    if len(results) <= 8:
        return {0: results}

    if n_clusters is None:
        n_clusters = max(4, min(8, int(len(results) ** 0.5)))

    tfidf = TfidfVectorizer(stop_words="english", max_features=3000)
    vectors = tfidf.fit_transform(results)

    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = km.fit_predict(vectors)

    clusters = {}
    for idx, label in enumerate(labels):
        clusters.setdefault(int(label), []).append(results[idx])
    return clusters


async def run(input_file: str, vllm_url: str, model: str, workers: int):
    with open(input_file) as f:
        by_source = json.load(f)

    # Collect articles — filter junk, deduplicate
    JUNK_SIGNALS = [
        "skip to main content", "log in to reddit", "open menu", "cookie",
        "subscribe", "sign in", "privacy policy", "terms of service",
        "read about our history", "international editions", "editorial guidelines",
        "brand studio", "see all product", "learning & education",
        "ads & commerce", "creating opportunity", "open settings menu",
    ]
    articles = []
    seen_urls = set()
    seen_titles = set()
    skipped = 0

    for source, items in by_source.items():
        for a in items:
            text = a.get("text", "")
            title = a.get("title") or a.get("headline", "")
            url = a.get("url", "")
            wc = len(text.split())

            if wc < 100:
                skipped += 1
                continue

            if not title or len(title) < 10:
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
                "text": text[:INPUT_CAP],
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
            print(f"  Deduped:  {len(dropped)} similar articles (kept longest of each pair)")

    if not articles:
        print("  No articles with enough content to summarize.")
        return

    print(f"\n  Input: {input_file}")
    print(f"  vLLM:  {vllm_url} ({model})")
    print(f"  Articles: {len(articles)} | Workers: {workers}")

    start = time.perf_counter()
    sem = asyncio.Semaphore(workers)

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(120),
        limits=httpx.Limits(max_connections=workers, max_keepalive_connections=workers),
    ) as client:
        # ── MAP — structured extraction ──
        print(f"\n  MAP — extracting from {len(articles)} articles...\n")
        map_tasks = [
            llm_call(
                client, sem,
                (
                    "You extract key information from news articles. Respond with exactly:\n"
                    "WHAT: [The core event/development in one sentence]\n"
                    "KEY FACTS: [2-3 specific facts: names, numbers, dates, quotes]\n"
                    "UNIQUE: [What is novel or surprising about this specific article]\n"
                    "Keep total response under 4 sentences. No filler."
                ),
                f"Source: {a['source']}\nTitle: {a['title']}\n\n{a['text']}",
                MAX_TOKENS_MAP, model, vllm_url,
            )
            for a in articles
        ]
        summaries = await asyncio.gather(*map_tasks, return_exceptions=True)

        results = []
        for a, s in zip(articles, summaries):
            if isinstance(s, Exception):
                print(f"  [ERR] {a['source']}: {a['title'][:50]} — {s}")
                continue
            results.append(f"[{a['source']}] {a['title']}\n{s}")
            print(f"  [OK ] {a['source']:<20} | {a['title'][:55]}")

        map_time = time.perf_counter() - start
        print(f"\n  MAP done: {len(results)}/{len(articles)} in {map_time:.1f}s")

        if not results:
            print("  No successful summaries. Check vLLM is running.")
            return

        # ── CLUSTER — group similar summaries ──
        clusters = cluster_summaries(results)
        print(f"\n  CLUSTER — {len(results)} summaries → {len(clusters)} clusters")
        for cid, members in sorted(clusters.items()):
            print(f"    Cluster {cid}: {len(members)} articles")

        cluster_time = time.perf_counter() - start

        # ── REDUCE-1 — per-cluster synthesis (parallel) ──
        print(f"\n  REDUCE-1 — synthesizing {len(clusters)} clusters...\n")
        cluster_tasks = []
        for cid, members in sorted(clusters.items()):
            cluster_text = "\n\n".join(members)
            cluster_tasks.append(
                llm_call(
                    client, sem,
                    (
                        "You are a news analyst. Synthesize these related article summaries "
                        "into one coherent cluster summary. Preserve ALL unique facts, "
                        "numbers, names, and developments. Remove only pure duplication. "
                        "Output 3-5 sentences."
                    ),
                    f"Cluster of {len(members)} related articles:\n\n{cluster_text}",
                    MAX_TOKENS_CLUSTER, model, vllm_url,
                )
            )
        cluster_briefs = await asyncio.gather(*cluster_tasks, return_exceptions=True)

        valid_briefs = []
        for i, b in enumerate(cluster_briefs):
            if isinstance(b, Exception):
                print(f"  [ERR] Cluster {i}: {b}")
            else:
                valid_briefs.append(b)
                print(f"  [OK ] Cluster {i}: {len(b.split())} words")

        reduce1_time = time.perf_counter() - start
        print(f"\n  REDUCE-1 done: {len(valid_briefs)}/{len(clusters)} in {reduce1_time - cluster_time:.1f}s")

        if not valid_briefs:
            print("  No cluster briefs. Check vLLM.")
            return

        # ── REDUCE-2 — final briefing from cluster briefs ──
        # Shuffle to prevent positional bias
        indices = list(range(len(valid_briefs)))
        random.shuffle(indices)
        shuffled = [valid_briefs[i] for i in indices]
        numbered_briefs = "\n\n".join(
            f"[CLUSTER {i+1}]\n{b}" for i, b in enumerate(shuffled)
        )

        print(f"\n  REDUCE-2 — final briefing from {len(valid_briefs)} clusters...\n")
        briefing = await llm_call(
            client, sem,
            (
                "You are a senior news analyst producing an executive intelligence briefing. "
                "Every claim must come from the cluster summaries provided. "
                "Do not invent facts, statistics, or attributions not present in the input. "
                "IMPORTANT: Give equal attention to ALL clusters. Do not neglect any cluster "
                "regardless of its position in the input."
            ),
            (
                f"Based on these {len(valid_briefs)} thematic cluster summaries "
                f"covering {len(results)} original articles, write:\n\n"
                f"1. TOP DEVELOPMENTS (3-5 bullet points with specific facts)\n"
                f"2. TRENDS (3-5 emerging patterns across clusters)\n"
                f"3. EXECUTIVE SUMMARY (one dense paragraph)\n\n"
                f"Rules:\n"
                f"- Every bullet must cite at least one specific fact (name, number, date)\n"
                f"- Do not repeat the same development across sections\n"
                f"- TRENDS should identify cross-cutting patterns, not restate developments\n"
                f"- EXECUTIVE SUMMARY should be forward-looking and analytical\n\n"
                f"{numbered_briefs}"
            ),
            MAX_TOKENS_REDUCE, model, vllm_url,
        )

        reduce2_time = time.perf_counter() - start

        # ── REFINE — self-critique pass ──
        print(f"  REFINE — self-critique pass...\n")
        briefing = await llm_call(
            client, sem,
            (
                "You are a fact-checking editor reviewing a news briefing. "
                "You have access to the original source summaries and the generated briefing."
            ),
            (
                f"SOURCE MATERIAL:\n{numbered_briefs}\n\n"
                f"GENERATED BRIEFING:\n{briefing}\n\n"
                f"Review this briefing and produce an IMPROVED version that:\n"
                f"1. Adds any important developments from the source material that were MISSED\n"
                f"2. Removes or corrects any claims not supported by the source material\n"
                f"3. Ensures specific facts (names, numbers, dates) are accurate\n"
                f"4. Keeps the same structure: TOP DEVELOPMENTS, TRENDS, EXECUTIVE SUMMARY\n\n"
                f"If the briefing is already complete and accurate, return it unchanged.\n"
                f"Output ONLY the improved briefing, no commentary."
            ),
            MAX_TOKENS_REFINE, model, vllm_url,
        )

    elapsed = time.perf_counter() - start

    # Output
    print(f"{'='*70}")
    print(f"  BRIEFING ({len(results)} articles → {len(clusters)} clusters → {len(by_source)} sources)")
    print(f"{'='*70}\n")
    print(briefing)
    print(f"\n{'='*70}")
    print(f"  Time: {elapsed:.1f}s (MAP {map_time:.1f}s | CLUSTER+R1 {reduce1_time - map_time:.1f}s | R2 {reduce2_time - reduce1_time:.1f}s | REFINE {elapsed - reduce2_time:.1f}s)")
    print(f"{'='*70}")

    # Save
    out = input_file.replace(".json", "_briefing.txt")
    with open(out, "w") as f:
        f.write(briefing)
    print(f"\n  Saved: {out}\n")


def main():
    input_file = "results.json"
    vllm_url = VLLM_BASE
    model = VLLM_MODEL
    workers = MAX_WORKERS

    args = sys.argv[1:]
    i = 0
    while i < len(args):
        if args[i] == "--url" and i + 1 < len(args):
            vllm_url = args[i + 1]
            i += 2
        elif args[i] == "--model" and i + 1 < len(args):
            model = args[i + 1]
            i += 2
        elif args[i] == "--workers" and i + 1 < len(args):
            workers = int(args[i + 1])
            i += 2
        elif not args[i].startswith("--"):
            input_file = args[i]
            i += 1
        else:
            i += 1

    asyncio.run(run(input_file, vllm_url, model, workers))


if __name__ == "__main__":
    main()
