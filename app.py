"""
Fast Scraper Web UI
=====================
Web interface with visual pipeline: QUERIES → SCRAPE → MAP → CLUSTER → REDUCE → REFINE → BRIEFING

Usage:
  python3 app.py
  python3 app.py --port 5050
  python3 app.py --url http://100.98.229.51:8000/v1/chat/completions --model Qwen/Qwen3-Coder-Next-FP8
"""

import json
import sys
import os
import time
import asyncio
import random
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from urllib.parse import quote_plus, urljoin, urlparse
from flask import Flask, render_template_string, request, Response, stream_with_context
import httpx
import trafilatura
from selectolax.parser import HTMLParser
from duckduckgo_search import DDGS
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans

# === CONFIG ===
VLLM_URL = "http://localhost:8000/v1/chat/completions"
VLLM_MODEL = "default"
WORKERS = 200
NUM_QUERIES = 4
DDG_PER_QUERY = 25
TOP_PER_SOURCE = 5
MAX_FETCH_URLS = 80       # v2: pre-filter, fetch fewer but better
CPU_WORKERS = os.cpu_count() or 4  # for trafilatura extraction

# === NEWS SOURCES (from scraper.py) ===
SEARCH_ENGINES = {
    "Google News": "https://news.google.com/search?q={query}&hl=en",
    "Bing News": "https://www.bing.com/news/search?q={query}",
}

TOPIC_SOURCES = {
    "ai": {
        "TechCrunch AI": "https://techcrunch.com/category/artificial-intelligence/",
        "The Verge AI": "https://www.theverge.com/ai-artificial-intelligence",
        "Ars Technica AI": "https://arstechnica.com/ai/",
        "VentureBeat AI": "https://venturebeat.com/category/ai/",
        "The Decoder": "https://the-decoder.com/",
        "Wired AI": "https://www.wired.com/tag/artificial-intelligence/",
        "Hacker News": "https://news.ycombinator.com/",
        "r/artificial": "https://www.reddit.com/r/artificial/hot.json",
        "r/LocalLLaMA": "https://www.reddit.com/r/LocalLLaMA/hot.json",
    },
    "crypto": {
        "CoinDesk": "https://www.coindesk.com/",
        "CoinTelegraph": "https://cointelegraph.com/",
        "Decrypt": "https://decrypt.co/",
        "The Block": "https://www.theblock.co/",
        "r/CryptoCurrency": "https://www.reddit.com/r/CryptoCurrency/hot.json",
    },
    "tech": {
        "Hacker News": "https://news.ycombinator.com/",
        "TechCrunch": "https://techcrunch.com/",
        "The Verge": "https://www.theverge.com/",
        "Ars Technica": "https://arstechnica.com/",
        "r/technology": "https://www.reddit.com/r/technology/hot.json",
    },
    "science": {
        "Nature News": "https://www.nature.com/news",
        "ScienceDaily": "https://www.sciencedaily.com/",
        "Phys.org": "https://phys.org/",
        "r/science": "https://www.reddit.com/r/science/hot.json",
    },
}

TOPIC_KEYWORDS = {
    "ai": ["ai", "artificial intelligence", "machine learning", "llm", "gpt", "claude", "openai", "deep learning", "neural"],
    "crypto": ["crypto", "bitcoin", "ethereum", "blockchain", "btc", "eth", "defi"],
    "tech": ["tech", "technology", "software", "programming", "startup"],
    "science": ["science", "physics", "biology", "chemistry", "research", "quantum"],
}

SKIP_DOMAINS = {"facebook.com", "twitter.com", "x.com", "instagram.com", "youtube.com", "linkedin.com", "pinterest.com", "tiktok.com"}
SKIP_EXTENSIONS = {".pdf", ".jpg", ".png", ".gif", ".mp4", ".zip", ".exe"}

# === LLM SEARCH PLANNER ===
# All available source keys the planner can pick from
ALL_SOURCES = ["ddg_news", "google_bing", "arxiv", "openalex", "github", "huggingface_models",
               "hf_datasets", "paperswithcode", "pypi", "topic_sites"]

PLANNER_SYSTEM = """You are a search planner. Given a user topic, output a JSON search plan.

Available sources:
- ddg_news: DuckDuckGo news search (for current events, breaking news)
- google_bing: Google News + Bing News (for news articles)
- arxiv: ArXiv papers (for academic research, ML papers)
- openalex: OpenAlex academic database (for scholarly articles)
- github: GitHub repositories (for code, tools, implementations)
- huggingface_models: HuggingFace model hub (for ML models)
- hf_datasets: HuggingFace datasets hub (for ML datasets, benchmarks)
- paperswithcode: Papers With Code (for datasets, papers with implementations)
- pypi: Python Package Index (for Python libraries/packages)
- topic_sites: Specialized news sites (TechCrunch, CoinDesk, etc.)

Rules:
- Pick 3-6 sources that BEST match what the user actually wants
- Generate 4 diverse search queries optimized for those sources
- intent is one of: dataset, code, paper, news, general
- Reply with ONLY valid JSON, no explanation

Example: "sentiment analysis dataset"
{"intent":"dataset","sources":["hf_datasets","paperswithcode","github","arxiv"],"queries":["sentiment analysis dataset","sentiment analysis benchmark NLP","text classification sentiment dataset","sentiment analysis training data huggingface"]}

Example: "transformers library python"
{"intent":"code","sources":["pypi","github","huggingface_models","arxiv"],"queries":["transformers library python","huggingface transformers pip","transformer NLP library github","transformers python tutorial examples"]}

Example: "Elon Musk"
{"intent":"news","sources":["ddg_news","google_bing","topic_sites"],"queries":["Elon Musk latest news 2026","Musk Tesla SpaceX news","Elon Musk DOGE government","Musk xAI controversy"]}"""

def llm_search_plan(topic, vllm_url, model):
    """Ask LLM to create a search plan: intent + sources + queries. Fast single call."""
    try:
        r = httpx.post(vllm_url, json={
            "model": model,
            "messages": [
                {"role": "system", "content": PLANNER_SYSTEM},
                {"role": "user", "content": topic},
            ],
            "max_tokens": 250,
            "temperature": 0.3,
        }, timeout=15)
        r.raise_for_status()
        content = r.json()["choices"][0]["message"]["content"]
        # Extract JSON
        start = content.find("{")
        end = content.rfind("}") + 1
        if start >= 0 and end > start:
            plan = json.loads(content[start:end])
            # Validate
            plan["intent"] = plan.get("intent", "news")
            plan["sources"] = [s for s in plan.get("sources", []) if s in ALL_SOURCES] or ["ddg_news", "google_bing"]
            plan["queries"] = plan.get("queries", [topic])[:6]
            return plan
    except Exception:
        pass
    # Fallback: basic news search
    return {"intent": "news", "sources": ["ddg_news", "google_bing", "arxiv", "github"], "queries": [f"{topic} latest news", topic]}


# === Top-level function for ProcessPoolExecutor (must be picklable) ===
def _extract_article(args):
    """Run trafilatura extraction in a separate process. Returns dict or None."""
    html, url, headline, source_name = args
    try:
        extracted = trafilatura.extract(
            html, include_comments=False, include_tables=True,
            include_links=True, favor_recall=True, output_format="json", url=url,
        )
        if extracted:
            data = json.loads(extracted)
            text = data.get("text", "")
            if len(text.split()) >= 50:
                return {
                    "headline": headline, "url": url,
                    "source_name": source_name,
                    "title": data.get("title", headline),
                    "author": data.get("author", ""),
                    "date": data.get("date", ""),
                    "text": text, "word_count": len(text.split()),
                }
    except Exception:
        pass
    return None


app = Flask(__name__)

HTML = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Fast Scraper</title>
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', system-ui, sans-serif;
    background: #09090b; color: #e0e0e0;
    min-height: 100vh;
  }
  .container { max-width: 960px; margin: 0 auto; padding: 40px 24px; }
  h1 { font-size: 32px; font-weight: 800; margin-bottom: 6px; color: #fff; letter-spacing: -0.5px; }
  .subtitle { color: #52525b; font-size: 14px; margin-bottom: 36px; }
  .search-box { display: flex; gap: 12px; margin-bottom: 16px; }
  .search-box input {
    flex: 1; padding: 14px 20px; border-radius: 12px;
    border: 1px solid #27272a; background: #18181b; color: #fff;
    font-size: 16px; outline: none; transition: border-color 0.2s;
  }
  .search-box input:focus { border-color: #3f3f46; }
  .search-box input::placeholder { color: #52525b; }
  .search-box button {
    padding: 14px 32px; border-radius: 12px; border: none;
    background: linear-gradient(135deg, #6366f1, #8b5cf6);
    color: #fff; font-size: 16px; font-weight: 600;
    cursor: pointer; transition: all 0.2s; white-space: nowrap;
  }
  .search-box button:hover { opacity: 0.9; transform: translateY(-1px); }
  .search-box button:disabled { opacity: 0.3; cursor: not-allowed; transform: none; }

  .examples { margin-bottom: 36px; }
  .examples span { color: #3f3f46; font-size: 13px; }
  .examples a {
    color: #52525b; font-size: 13px; text-decoration: none;
    cursor: pointer; transition: color 0.2s;
  }
  .examples a:hover { color: #a1a1aa; }

  /* Pipeline Steps */
  #pipeline { display: none; margin-bottom: 28px; }
  .pipe-steps {
    display: flex; gap: 0; align-items: center;
    background: #18181b; border: 1px solid #27272a; border-radius: 14px;
    padding: 16px 20px; overflow-x: auto;
  }
  .pipe-step {
    display: flex; align-items: center; gap: 10px;
    padding: 8px 14px; border-radius: 10px; transition: all 0.3s;
    white-space: nowrap;
  }
  .pipe-step .num {
    width: 28px; height: 28px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 12px; font-weight: 700;
    background: #27272a; color: #52525b; transition: all 0.3s;
    flex-shrink: 0;
  }
  .pipe-step .label { font-size: 12px; color: #52525b; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; transition: color 0.3s; }
  .pipe-step .detail { font-size: 11px; color: #3f3f46; font-family: monospace; transition: color 0.3s; }
  .pipe-arrow { color: #27272a; font-size: 16px; margin: 0 2px; flex-shrink: 0; }

  .pipe-step.active { background: rgba(99, 102, 241, 0.1); }
  .pipe-step.active .num { background: #6366f1; color: #fff; animation: pulse 1.5s infinite; }
  .pipe-step.active .label { color: #a5b4fc; }
  .pipe-step.active .detail { color: #6366f1; }

  .pipe-step.done { background: rgba(34, 197, 94, 0.05); }
  .pipe-step.done .num { background: #22c55e; color: #fff; animation: none; }
  .pipe-step.done .label { color: #86efac; }
  .pipe-step.done .detail { color: #22c55e; }

  @keyframes pulse {
    0%, 100% { box-shadow: 0 0 0 0 rgba(99, 102, 241, 0.4); }
    50% { box-shadow: 0 0 0 8px rgba(99, 102, 241, 0); }
  }

  /* Query Tags */
  #queries { display: none; margin-bottom: 20px; }
  .query-tags { display: flex; flex-wrap: wrap; gap: 8px; }
  .query-tag {
    background: #1e1b4b; border: 1px solid #312e81; color: #a5b4fc;
    padding: 6px 14px; border-radius: 20px; font-size: 12px;
    animation: fadeIn 0.3s;
  }

  /* Log */
  #log-area {
    display: none; margin-bottom: 20px;
    background: #18181b; border: 1px solid #27272a; border-radius: 12px;
    padding: 16px 20px; max-height: 200px; overflow-y: auto;
    font-family: 'SF Mono', 'Fira Code', 'Consolas', monospace;
    font-size: 12px; line-height: 1.7; color: #52525b;
  }
  #log-area .ok { color: #22c55e; }
  #log-area .info { color: #60a5fa; }
  #log-area .warn { color: #f59e0b; }

  /* Scores */
  #scores { display: none; margin-bottom: 24px; }
  #scores h3 { font-size: 11px; color: #52525b; margin-bottom: 12px; text-transform: uppercase; letter-spacing: 1.5px; font-weight: 600; }
  .score-item {
    display: flex; align-items: center; gap: 12px; margin-bottom: 8px;
    padding: 8px 12px; border-radius: 8px; transition: background 0.2s;
  }
  .score-item:hover { background: #18181b; }
  .score-val {
    font-family: monospace; font-size: 13px; font-weight: 600;
    color: #22c55e; min-width: 48px;
  }
  .score-bar-bg { width: 80px; height: 4px; background: #27272a; border-radius: 2px; flex-shrink: 0; }
  .score-bar-fill { height: 4px; border-radius: 2px; background: linear-gradient(90deg, #22c55e, #4ade80); transition: width 0.5s; }
  .score-title { font-size: 13px; color: #a1a1aa; flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .score-src { font-size: 11px; color: #3f3f46; min-width: 100px; text-align: right; }

  /* Briefing */
  #briefing {
    display: none; background: #18181b; border: 1px solid #27272a;
    border-radius: 14px; padding: 32px; line-height: 1.85;
    animation: fadeIn 0.5s;
  }
  #briefing h3 {
    font-size: 11px; color: #6366f1; margin-bottom: 20px;
    text-transform: uppercase; letter-spacing: 1.5px; font-weight: 600;
  }
  #briefing-content { font-size: 15px; color: #d4d4d8; }
  #briefing-content strong { color: #fff; font-weight: 600; }
  #briefing-content ul { margin-left: 20px; margin-bottom: 16px; }
  #briefing-content li { margin-bottom: 10px; }

  /* Stats */
  #stats {
    display: none; margin-top: 16px; padding: 14px 20px;
    background: #18181b; border: 1px solid #27272a; border-radius: 10px;
    font-size: 12px; color: #52525b; font-family: monospace;
    display: flex; gap: 24px; flex-wrap: wrap;
  }
  #stats .stat-val { color: #a5b4fc; font-weight: 600; }

  @keyframes fadeIn { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: translateY(0); } }
</style>
</head>
<body>
<div class="container">
  <h1>Fast Scraper v2</h1>
  <p class="subtitle">Smart research — LLM plans the search, routes to the right sources</p>

  <div class="search-box">
    <input type="text" id="topic" placeholder="Enter any topic..." autofocus>
    <button id="btn" onclick="doSearch()">Research</button>
  </div>

  <div class="examples">
    <span>Try: </span>
    <a onclick="tryExample('AI search engines')">AI search</a> &middot;
    <a onclick="tryExample('Elon Musk')">Elon Musk</a> &middot;
    <a onclick="tryExample('sentiment analysis dataset')">sentiment dataset</a> &middot;
    <a onclick="tryExample('transformers library python')">transformers lib</a> &middot;
    <a onclick="tryExample('attention mechanism paper')">attention paper</a>
  </div>

  <div id="pipeline">
    <div class="pipe-steps">
      <div class="pipe-step" id="step-queries">
        <div class="num">1</div>
        <div><div class="label">Queries</div><div class="detail" id="step-queries-d"></div></div>
      </div>
      <div class="pipe-arrow">&#8250;</div>
      <div class="pipe-step" id="step-scrape">
        <div class="num">2</div>
        <div><div class="label">Scrape</div><div class="detail" id="step-scrape-d"></div></div>
      </div>
      <div class="pipe-arrow">&#8250;</div>
      <div class="pipe-step" id="step-map">
        <div class="num">3</div>
        <div><div class="label">MAP</div><div class="detail" id="step-map-d"></div></div>
      </div>
      <div class="pipe-arrow">&#8250;</div>
      <div class="pipe-step" id="step-cluster">
        <div class="num">4</div>
        <div><div class="label">Cluster</div><div class="detail" id="step-cluster-d"></div></div>
      </div>
      <div class="pipe-arrow">&#8250;</div>
      <div class="pipe-step" id="step-reduce">
        <div class="num">5</div>
        <div><div class="label">Reduce</div><div class="detail" id="step-reduce-d"></div></div>
      </div>
      <div class="pipe-arrow">&#8250;</div>
      <div class="pipe-step" id="step-refine">
        <div class="num">6</div>
        <div><div class="label">Refine</div><div class="detail" id="step-refine-d"></div></div>
      </div>
    </div>
  </div>

  <div id="intent-badge" style="display:none; margin-bottom:12px;">
    <span id="intent-label" style="background:#312e81; color:#a5b4fc; padding:5px 14px; border-radius:20px; font-size:12px; font-weight:600; text-transform:uppercase; letter-spacing:0.5px;"></span>
    <span id="intent-sources" style="color:#52525b; font-size:12px; margin-left:8px;"></span>
  </div>

  <div id="queries">
    <div class="query-tags" id="query-tags"></div>
  </div>

  <div id="log-area"></div>

  <div id="scores">
    <h3>Top Articles by Relevance</h3>
    <div id="score-bars"></div>
  </div>

  <div id="briefing">
    <h3>Intelligence Briefing</h3>
    <div id="briefing-content"></div>
  </div>

  <div id="stats"></div>
</div>

<script>
function tryExample(t) { document.getElementById('topic').value = t; doSearch(); }

function setStep(id, state, detail) {
  const el = document.getElementById('step-' + id);
  el.className = 'pipe-step ' + state;
  if (detail) document.getElementById('step-' + id + '-d').textContent = detail;
}

function resetPipeline() {
  ['queries','scrape','map','cluster','reduce','refine'].forEach(s => {
    setStep(s, '', '');
  });
}

function doSearch() {
  const topic = document.getElementById('topic').value.trim();
  if (!topic) return;

  const btn = document.getElementById('btn');
  btn.disabled = true; btn.textContent = 'Researching...';

  document.getElementById('pipeline').style.display = 'block';
  document.getElementById('queries').style.display = 'none';
  document.getElementById('intent-badge').style.display = 'none';
  document.getElementById('log-area').style.display = 'block';
  document.getElementById('log-area').innerHTML = '';
  document.getElementById('scores').style.display = 'none';
  document.getElementById('briefing').style.display = 'none';
  document.getElementById('stats').style.display = 'none';
  resetPipeline();

  const es = new EventSource('/search?topic=' + encodeURIComponent(topic));

  es.onmessage = function(e) {
    const d = JSON.parse(e.data);
    const log = document.getElementById('log-area');

    if (d.type === 'step') {
      setStep(d.id, 'active', d.detail || '');
    }
    if (d.type === 'step_done') {
      setStep(d.id, 'done', d.detail || '');
    }
    if (d.type === 'log') {
      log.innerHTML += '<div class="' + (d.level||'') + '">' + d.msg + '</div>';
      log.scrollTop = log.scrollHeight;
    }
    if (d.type === 'intent') {
      document.getElementById('intent-label').textContent = d.intent;
      document.getElementById('intent-sources').textContent = '→ ' + d.sources.join(', ');
      document.getElementById('intent-badge').style.display = 'block';
    }
    if (d.type === 'queries') {
      document.getElementById('query-tags').innerHTML = d.queries.map(q =>
        '<span class="query-tag">' + q + '</span>').join('');
      document.getElementById('queries').style.display = 'block';
    }
    if (d.type === 'scores') {
      const bars = document.getElementById('score-bars');
      const mx = Math.max(...d.scores.map(s => s[0]));
      bars.innerHTML = d.scores.map(s => {
        const pct = Math.max(3, (s[0]/mx)*100);
        return '<div class="score-item">' +
          '<span class="score-val">' + s[0].toFixed(3) + '</span>' +
          '<div class="score-bar-bg"><div class="score-bar-fill" style="width:'+pct+'%"></div></div>' +
          '<span class="score-title">' + s[2] + '</span>' +
          '<span class="score-src">' + s[1] + '</span></div>';
      }).join('');
      document.getElementById('scores').style.display = 'block';
    }
    if (d.type === 'briefing') {
      let html = d.text
        .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
        .replace(/^- /gm, '<li>')
        .replace(/\n/g, '<br>');
      document.getElementById('briefing-content').innerHTML = html;
      document.getElementById('briefing').style.display = 'block';
    }
    if (d.type === 'stats') {
      document.getElementById('stats').innerHTML = d.html;
      document.getElementById('stats').style.display = 'flex';
    }
    if (d.type === 'done') {
      es.close();
      btn.disabled = false; btn.textContent = 'Research';
    }
  };

  es.onerror = function() {
    es.close();
    btn.disabled = false; btn.textContent = 'Research';
  };
}

document.getElementById('topic').addEventListener('keydown', function(e) {
  if (e.key === 'Enter') doSearch();
});
</script>
</body>
</html>
"""


# === Helper functions ===

def google_autocomplete(topic, max_suggestions=8):
    try:
        r = httpx.get(
            "https://suggestqueries.google.com/complete/search",
            params={"client": "firefox", "q": topic},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=5,
        )
        r.raise_for_status()
        data = r.json()
        if isinstance(data, list) and len(data) > 1 and isinstance(data[1], list):
            return [s for s in data[1] if s.lower() != topic.lower()][:max_suggestions]
    except Exception:
        pass
    return []


def is_valid_article_url(url):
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


def extract_links_from_html(html, base_url, source_name):
    """Extract article links from a source page."""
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
        if any(s in text.lower() for s in ["sign in", "log in", "subscribe", "cookie", "privacy", "terms", "about us", "contact", "menu", "skip to"]):
            continue
        full_url = urljoin(base_url, href)
        if full_url in seen or not is_valid_article_url(full_url):
            continue
        seen.add(full_url)
        links.append({"headline": text[:200], "url": full_url, "source_name": source_name})
    return links


def extract_reddit_json(data, source_name):
    """Extract posts from Reddit JSON API."""
    try:
        parsed = json.loads(data)
        posts = []
        for child in parsed.get("data", {}).get("children", [])[:25]:
            d = child.get("data", {})
            title = d.get("title", "")
            post_url = d.get("url", "")
            permalink = f"https://reddit.com{d.get('permalink', '')}"
            if not title:
                continue
            target = post_url if post_url and "reddit.com" not in post_url else permalink
            posts.append({"headline": title, "url": target, "source_name": source_name})
        return posts
    except Exception:
        return []


def get_topic_sources(topic):
    """Match topic to specific news sources."""
    q = topic.lower()
    sources = {}
    for category, keywords in TOPIC_KEYWORDS.items():
        if any(kw in q for kw in keywords):
            sources.update(TOPIC_SOURCES.get(category, {}))
    return sources


def ddg_search(queries, max_per_query=25):
    """Search DDG news for all queries in parallel."""
    results = []
    seen = set()

    def search_one(q):
        hits = []
        try:
            with DDGS() as ddgs:
                for r in ddgs.news(q, max_results=max_per_query):
                    hits.append(r)
        except Exception:
            pass
        return hits

    with ThreadPoolExecutor(max_workers=len(queries)) as pool:
        futures = {pool.submit(search_one, q): q for q in queries}
        for future in futures:
            for r in future.result():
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
    return results


def search_arxiv(queries, max_per_query=10):
    """Search ArXiv API. Returns articles WITH abstract text (no fetch needed)."""
    import xml.etree.ElementTree as ET
    articles = []
    seen = set()

    def search_one(q):
        hits = []
        try:
            r = httpx.get(
                "http://export.arxiv.org/api/query",
                params={"search_query": f"all:{q}", "start": 0, "max_results": max_per_query,
                         "sortBy": "submittedDate", "sortOrder": "descending"},
                timeout=10,
            )
            r.raise_for_status()
            root = ET.fromstring(r.text)
            ns = {"a": "http://www.w3.org/2005/Atom"}
            for entry in root.findall("a:entry", ns):
                title = entry.findtext("a:title", "", ns).strip().replace("\n", " ")
                abstract = entry.findtext("a:summary", "", ns).strip().replace("\n", " ")
                link = ""
                for l in entry.findall("a:link", ns):
                    if l.get("type") == "text/html":
                        link = l.get("href", "")
                        break
                if not link:
                    link = entry.findtext("a:id", "", ns)
                if title and abstract and link:
                    hits.append({"title": title, "abstract": abstract, "url": link})
        except Exception:
            pass
        return hits

    with ThreadPoolExecutor(max_workers=len(queries)) as pool:
        for future in as_completed([pool.submit(search_one, q) for q in queries]):
            for h in future.result():
                if h["url"] not in seen:
                    seen.add(h["url"])
                    articles.append(h)
    return articles


def search_github(queries, max_per_query=5):
    """Search GitHub repos. Returns items with headline/url/source_name."""
    items = []
    seen = set()

    def search_one(q):
        hits = []
        try:
            r = httpx.get(
                "https://api.github.com/search/repositories",
                params={"q": q, "sort": "updated", "per_page": max_per_query},
                headers={"Accept": "application/vnd.github.v3+json", "User-Agent": "Mozilla/5.0"},
                timeout=8,
            )
            r.raise_for_status()
            for repo in r.json().get("items", []):
                desc = repo.get("description") or ""
                url = repo.get("html_url", "")
                name = repo.get("full_name", "")
                if url and name:
                    hits.append({"headline": f"{name}: {desc[:150]}", "url": url, "source_name": "GitHub"})
        except Exception:
            pass
        return hits

    with ThreadPoolExecutor(max_workers=len(queries)) as pool:
        for future in as_completed([pool.submit(search_one, q) for q in queries]):
            for h in future.result():
                if h["url"] not in seen:
                    seen.add(h["url"])
                    items.append(h)
    return items


def search_huggingface(queries, max_per_query=5):
    """Search Hugging Face models + papers page. Returns items."""
    items = []
    seen = set()

    def search_one(q):
        hits = []
        try:
            # Models API
            r = httpx.get(
                "https://huggingface.co/api/models",
                params={"search": q, "sort": "downloads", "direction": "-1", "limit": max_per_query},
                timeout=8,
            )
            r.raise_for_status()
            for model in r.json():
                model_id = model.get("modelId", "")
                url = f"https://huggingface.co/{model_id}"
                tags = ", ".join(model.get("tags", [])[:5])
                if model_id:
                    hits.append({"headline": f"{model_id} ({tags})", "url": url, "source_name": "HuggingFace"})
        except Exception:
            pass
        try:
            # Daily papers page scrape
            r = httpx.get(f"https://huggingface.co/papers?q={quote_plus(q)}", timeout=8,
                          headers={"User-Agent": "Mozilla/5.0"})
            r.raise_for_status()
            tree = HTMLParser(r.text)
            for a in tree.css("a[href*='/papers/']"):
                text = a.text(strip=True)
                href = a.attributes.get("href", "")
                if text and len(text) > 15 and href:
                    full_url = f"https://huggingface.co{href}" if href.startswith("/") else href
                    hits.append({"headline": text[:200], "url": full_url, "source_name": "HF Papers"})
        except Exception:
            pass
        return hits

    with ThreadPoolExecutor(max_workers=len(queries)) as pool:
        for future in as_completed([pool.submit(search_one, q) for q in queries]):
            for h in future.result():
                if h["url"] not in seen:
                    seen.add(h["url"])
                    items.append(h)
    return items


def search_openalex(queries, max_per_query=10):
    """Search OpenAlex API. Returns articles WITH abstract text (no fetch needed)."""
    articles = []
    seen = set()

    def _reconstruct_abstract(inverted_index):
        if not inverted_index:
            return ""
        try:
            position_words = []
            for word, positions in inverted_index.items():
                for pos in positions:
                    position_words.append((pos, word))
            position_words.sort(key=lambda x: x[0])
            return " ".join(word for _, word in position_words)
        except Exception:
            return ""

    def search_one(q):
        hits = []
        try:
            r = httpx.get(
                "https://api.openalex.org/works",
                params={"search": q, "filter": "has_abstract:true", "per_page": max_per_query},
                headers={"User-Agent": "FastScraper/1.0", "Accept": "application/json"},
                timeout=10,
            )
            r.raise_for_status()
            for work in r.json().get("results", []):
                title = work.get("display_name") or work.get("title", "")
                abstract = _reconstruct_abstract(work.get("abstract_inverted_index"))
                url = work.get("id", "")
                doi = work.get("doi", "")
                if doi:
                    url = doi
                year = work.get("publication_year", "")
                if title and len(abstract) > 50:
                    hits.append({"title": title, "abstract": abstract, "url": url, "year": str(year)})
        except Exception:
            pass
        return hits

    with ThreadPoolExecutor(max_workers=len(queries)) as pool:
        for future in as_completed([pool.submit(search_one, q) for q in queries]):
            for h in future.result():
                if h["url"] not in seen:
                    seen.add(h["url"])
                    articles.append(h)
    return articles


def search_hf_datasets(queries, max_per_query=10):
    """Search HuggingFace Datasets API. Returns items with title/description/url."""
    items = []
    seen = set()

    def search_one(q):
        hits = []
        try:
            r = httpx.get(
                "https://huggingface.co/api/datasets",
                params={"search": q, "sort": "downloads", "direction": "-1", "limit": max_per_query},
                timeout=8,
            )
            r.raise_for_status()
            for ds in r.json():
                ds_id = ds.get("id", "")
                url = f"https://huggingface.co/datasets/{ds_id}"
                desc = ds.get("description", "") or ""
                card = ds.get("cardData", {}) or {}
                tags = ds.get("tags", []) or []
                downloads = ds.get("downloads", 0)
                # Build a meaningful text from what we have
                text_parts = []
                if desc:
                    text_parts.append(desc[:500])
                if card.get("language"):
                    text_parts.append(f"Languages: {card['language']}")
                if card.get("task_categories"):
                    text_parts.append(f"Tasks: {', '.join(card['task_categories'])}")
                if card.get("size_categories"):
                    text_parts.append(f"Size: {', '.join(card['size_categories'])}")
                if tags:
                    text_parts.append(f"Tags: {', '.join(tags[:10])}")
                text_parts.append(f"Downloads: {downloads:,}")
                text = ". ".join(text_parts) if text_parts else ds_id
                if ds_id:
                    hits.append({
                        "title": ds_id, "url": url, "source_name": "HF Datasets",
                        "text": text, "word_count": len(text.split()),
                        "headline": f"{ds_id} — {desc[:100]}" if desc else ds_id,
                    })
        except Exception:
            pass
        return hits

    with ThreadPoolExecutor(max_workers=len(queries)) as pool:
        for future in as_completed([pool.submit(search_one, q) for q in queries]):
            for h in future.result():
                if h["url"] not in seen:
                    seen.add(h["url"])
                    items.append(h)
    return items


def search_paperswithcode(queries, max_per_query=10, search_type="datasets"):
    """Search Papers With Code API for datasets or papers. Returns items with text."""
    items = []
    seen = set()

    def search_one(q):
        hits = []
        try:
            endpoint = f"https://paperswithcode.com/api/v1/{search_type}/"
            r = httpx.get(
                endpoint,
                params={"q": q, "page": 1, "items_per_page": max_per_query},
                headers={"User-Agent": "FastScraper/1.0"},
                timeout=10,
            )
            r.raise_for_status()
            for item in r.json().get("results", []):
                if search_type == "datasets":
                    name = item.get("name", "")
                    url = item.get("url", "") or f"https://paperswithcode.com/dataset/{name.lower().replace(' ', '-')}"
                    desc = item.get("description", "") or ""
                    num_papers = item.get("num_papers", 0)
                    text = f"{desc} Papers using this dataset: {num_papers}." if desc else name
                    if name:
                        hits.append({
                            "title": name, "url": url, "source_name": "PapersWithCode",
                            "text": text, "word_count": len(text.split()),
                            "headline": f"{name} — {desc[:100]}" if desc else name,
                        })
                else:  # papers
                    title = item.get("title", "")
                    url = item.get("url_abs", "") or item.get("paper_url", "")
                    abstract = item.get("abstract", "") or ""
                    if title and abstract:
                        hits.append({
                            "title": title, "url": url, "source_name": "PapersWithCode",
                            "text": abstract, "word_count": len(abstract.split()),
                            "headline": title,
                        })
        except Exception:
            pass
        return hits

    with ThreadPoolExecutor(max_workers=len(queries)) as pool:
        for future in as_completed([pool.submit(search_one, q) for q in queries]):
            for h in future.result():
                if h["url"] not in seen:
                    seen.add(h["url"])
                    items.append(h)
    return items


def search_pypi(queries, max_per_query=5):
    """Search PyPI for Python packages. Returns items with text."""
    items = []
    seen = set()

    def search_one(q):
        hits = []
        try:
            # PyPI XML-RPC search is deprecated; use the simple JSON API via warehouse
            r = httpx.get(
                f"https://pypi.org/search/",
                params={"q": q},
                headers={"User-Agent": "Mozilla/5.0", "Accept": "text/html"},
                timeout=8,
                follow_redirects=True,
            )
            r.raise_for_status()
            tree = HTMLParser(r.text)
            count = 0
            for snippet in tree.css("a.package-snippet"):
                if count >= max_per_query:
                    break
                name_el = snippet.css_first("span.package-snippet__name")
                desc_el = snippet.css_first("p.package-snippet__description")
                ver_el = snippet.css_first("span.package-snippet__version")
                name = name_el.text(strip=True) if name_el else ""
                desc = desc_el.text(strip=True) if desc_el else ""
                ver = ver_el.text(strip=True) if ver_el else ""
                if name:
                    url = f"https://pypi.org/project/{name}/"
                    text = f"{name} v{ver}: {desc}" if desc else f"{name} v{ver}"
                    hits.append({
                        "title": f"{name} ({ver})", "url": url, "source_name": "PyPI",
                        "text": text, "word_count": len(text.split()),
                        "headline": f"{name}: {desc[:100]}" if desc else name,
                    })
                    count += 1
        except Exception:
            pass
        return hits

    with ThreadPoolExecutor(max_workers=len(queries)) as pool:
        for future in as_completed([pool.submit(search_one, q) for q in queries]):
            for h in future.result():
                if h["url"] not in seen:
                    seen.add(h["url"])
                    items.append(h)
    return items


def scrape_sources(sources_dict, queries=None):
    """Scrape listing pages + search engines in parallel. Returns list of {headline, url, source_name}."""
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
        "Accept": "text/html,application/xhtml+xml,application/json",
        "Accept-Language": "en-US,en;q=0.9",
    }
    all_links = []

    def fetch_source(name, url):
        try:
            r = httpx.get(url, follow_redirects=True, headers=headers, timeout=8)
            r.raise_for_status()
            if ".json" in url and "reddit" in url:
                return name, extract_reddit_json(r.text, name)
            else:
                return name, extract_links_from_html(r.text, url, name)
        except Exception:
            return name, []

    # Build full list: topic sources + search engines for each query
    tasks = {}
    for name, url in sources_dict.items():
        tasks[name] = url
    if queries:
        for q in queries:
            encoded = quote_plus(q)
            for eng_name, template in SEARCH_ENGINES.items():
                key = f"{eng_name}: {q[:30]}"
                tasks[key] = template.replace("{query}", encoded)

    with ThreadPoolExecutor(max_workers=min(len(tasks), 20)) as pool:
        futures = {pool.submit(fetch_source, n, u): n for n, u in tasks.items()}
        for future in as_completed(futures):
            name, links = future.result()
            all_links.extend(links[:TOP_PER_SOURCE])

    return all_links


def headline_prefilter(items, topic, max_items=80):
    """Score headlines against topic, return top N most relevant. Fast pre-filter before fetching."""
    if len(items) <= max_items:
        return items
    topic_words = set(topic.lower().split())
    scored = []
    for item in items:
        headline = (item.get("headline") or "").lower()
        # Simple word overlap scoring (fast, no sklearn needed)
        words = set(headline.split())
        overlap = len(topic_words & words)
        # Bonus for DDG items (they already matched a search query)
        bonus = 2 if item.get("source_name", "").startswith("DDG") else 0
        scored.append((overlap + bonus, item))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [item for _, item in scored[:max_items]]


def fetch_articles_sync(url_items):
    """v2: 2-phase fetch. Phase A: async download HTML (I/O). Phase B: ProcessPool trafilatura (CPU)."""

    # Phase A: download all HTML pages in parallel (async I/O)
    async def _download_all(items):
        headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36", "Accept": "text/html"}
        sem = asyncio.Semaphore(80)
        downloaded = []

        async def dl_one(client, item):
            async with sem:
                try:
                    r = await client.get(item["url"], follow_redirects=True)
                    r.raise_for_status()
                    return (r.text, item["url"], item.get("headline", ""), item["source_name"])
                except Exception:
                    return None

        async with httpx.AsyncClient(timeout=httpx.Timeout(7),
            limits=httpx.Limits(max_connections=80, max_keepalive_connections=30), headers=headers) as client:
            tasks = [dl_one(client, item) for item in items]
            results = await asyncio.gather(*tasks)
        return [r for r in results if r]

    html_pages = asyncio.run(_download_all(url_items))

    # Phase B: extract articles using ProcessPoolExecutor (multi-core CPU)
    articles_by_source = OrderedDict()
    ok = 0
    with ProcessPoolExecutor(max_workers=CPU_WORKERS) as pool:
        results = pool.map(_extract_article, html_pages, chunksize=4)
        for article in results:
            if article:
                source = article["source_name"]
                articles_by_source.setdefault(source, []).append(article)
                ok += 1

    return articles_by_source, ok


def score_relevance(articles, topic):
    if not articles or not topic:
        return articles
    corpus = [topic] + [f"{a['title']} {a['text'][:500]}" for a in articles]
    tfidf = TfidfVectorizer(stop_words="english", max_features=5000).fit_transform(corpus)
    scores = cosine_similarity(tfidf[0], tfidf[1:]).flatten()
    for a, score in zip(articles, scores):
        a["relevance"] = round(float(score), 3)
    articles.sort(key=lambda a: a["relevance"], reverse=True)
    return articles


def filter_and_dedup(by_source, min_words=100):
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
                skipped += 1; continue
            junk_count = sum(1 for sig in JUNK_SIGNALS if sig in text[:500].lower())
            if junk_count >= 3:
                skipped += 1; continue
            dp = url.split("?")[0].rstrip("/")
            if dp in seen_urls:
                skipped += 1; continue
            seen_urls.add(dp)
            articles.append({"source": source, "title": title, "text": text[:2000], "url": url})

    if len(articles) > 1:
        texts = [f"{a['title']} {a['text'][:500]}" for a in articles]
        tfidf = TfidfVectorizer(stop_words="english", max_features=5000).fit_transform(texts)
        sim = cosine_similarity(tfidf)
        dropped = set()
        for i in range(len(articles)):
            if i in dropped: continue
            for j in range(i+1, len(articles)):
                if j in dropped: continue
                if sim[i][j] >= 0.7:
                    dropped.add(i if len(articles[i]["text"]) < len(articles[j]["text"]) else j)
        if dropped:
            articles = [a for idx, a in enumerate(articles) if idx not in dropped]
    return articles, skipped




def cluster_summaries(results, n_clusters=None):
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


def llm_call_sync(vllm_url, model, system, user, max_tokens):
    r = httpx.post(vllm_url, json={
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.3,
    }, timeout=120)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def llm_call_batch(vllm_url, model, calls):
    """Yield (idx, result) as each LLM call completes. Streams results live."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def _call(idx, system, user, max_tokens):
        try:
            r = httpx.post(vllm_url, json={
                "model": model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "max_tokens": max_tokens,
                "temperature": 0.3,
            }, timeout=120)
            r.raise_for_status()
            return idx, r.json()["choices"][0]["message"]["content"]
        except Exception:
            return idx, None

    with ThreadPoolExecutor(max_workers=min(len(calls), 200)) as pool:
        futures = [pool.submit(_call, i, s, u, t) for i, (s, u, t) in enumerate(calls)]
        for future in as_completed(futures):
            yield future.result()


def sse(data):
    return f"data: {json.dumps(data)}\n\n"


@app.route('/')
def index():
    return render_template_string(HTML)


@app.route('/search')
def search():
    topic = request.args.get('topic', '').strip()
    if not topic:
        return "No topic", 400

    vllm_url = app.config.get('VLLM_URL', VLLM_URL)
    model = app.config.get('VLLM_MODEL', VLLM_MODEL)

    def generate():
        start = time.perf_counter()

        # ── STEP 1: LLM Search Plan ──
        yield sse({"type": "step", "id": "queries", "detail": "LLM planning..."})

        plan = llm_search_plan(topic, vllm_url, model)
        intent = plan["intent"]
        sources = plan["sources"]
        queries = plan["queries"]

        yield sse({"type": "intent", "intent": intent, "sources": sources})
        yield sse({"type": "log", "level": "info", "msg": f"Intent: {intent} | Sources: {', '.join(sources)}"})

        t1 = time.perf_counter() - start
        yield sse({"type": "queries", "queries": queries})
        yield sse({"type": "step_done", "id": "queries", "detail": f"{len(queries)} queries ({intent})  {t1:.1f}s"})

        # ── STEP 2: Smart source routing based on plan ──
        yield sse({"type": "step", "id": "scrape", "detail": f"{len(sources)} sources..."})
        yield sse({"type": "log", "level": "info", "msg": f"Routing: {' + '.join(sources)}"})

        topic_sources = get_topic_sources(topic)

        # Fire ONLY the sources the planner selected — in parallel
        futures = {}
        with ThreadPoolExecutor(max_workers=len(sources) + 1) as pool:
            if "ddg_news" in sources:
                futures["DDG"] = pool.submit(ddg_search, queries, DDG_PER_QUERY)
            if "google_bing" in sources or "topic_sites" in sources:
                futures["Sources"] = pool.submit(scrape_sources, topic_sources, queries if "google_bing" in sources else None)
            if "arxiv" in sources:
                futures["ArXiv"] = pool.submit(search_arxiv, queries, 10)
            if "openalex" in sources:
                futures["OpenAlex"] = pool.submit(search_openalex, queries, 10)
            if "github" in sources:
                futures["GitHub"] = pool.submit(search_github, queries, 8)
            if "huggingface_models" in sources:
                futures["HF Models"] = pool.submit(search_huggingface, queries, 5)
            if "hf_datasets" in sources:
                futures["HF Datasets"] = pool.submit(search_hf_datasets, queries, 10)
            if "paperswithcode" in sources:
                # datasets or papers depending on intent
                pwc_type = "datasets" if intent == "dataset" else "papers"
                futures["PapersWithCode"] = pool.submit(search_paperswithcode, queries, 10, pwc_type)
            if "pypi" in sources:
                futures["PyPI"] = pool.submit(search_pypi, queries, 5)

            results_map = {}
            for label, f in futures.items():
                results_map[label] = f.result()

        # Log counts
        counts = " | ".join(f"{k}:{len(v)}" for k, v in results_map.items())
        yield sse({"type": "log", "level": "ok", "msg": counts})

        # Separate: items that already have text (no fetch) vs items that need HTML fetch
        direct_inject = []  # already have full text (ArXiv, OpenAlex, HF Datasets, PapersWithCode, PyPI)
        need_fetch = []     # need HTML download + trafilatura
        seen_urls = set()

        for label, items in results_map.items():
            for item in items:
                url = item.get("url", "")
                if url in seen_urls:
                    continue
                seen_urls.add(url)

                if item.get("text") and len(item["text"].split()) >= 20:
                    # Already has text content — inject directly
                    direct_inject.append(item)
                else:
                    need_fetch.append(item)

        # Pre-filter fetch items by headline relevance
        total_before = len(need_fetch)
        need_fetch = headline_prefilter(need_fetch, topic, max_items=MAX_FETCH_URLS)
        if total_before > len(need_fetch):
            yield sse({"type": "log", "level": "info", "msg": f"Pre-filtered: {total_before} → {len(need_fetch)} URLs by headline"})

        # Fetch HTML articles (only for items that need it)
        all_articles = OrderedDict()
        fetch_ok = 0
        if need_fetch:
            yield sse({"type": "log", "level": "info", "msg": f"Fetching {len(need_fetch)} URLs ({CPU_WORKERS}-core extraction)..."})
            all_articles, fetch_ok = fetch_articles_sync(need_fetch)
            yield sse({"type": "log", "level": "ok", "msg": f"Fetched: {fetch_ok}/{len(need_fetch)} articles"})

        # Inject direct items (ArXiv abstracts, HF datasets, PapersWithCode, PyPI, OpenAlex)
        direct_count = 0
        for item in direct_inject:
            source = item.get("source_name", "Direct")
            all_articles.setdefault(source, []).append({
                "headline": item.get("headline", item.get("title", "")),
                "url": item["url"],
                "source_name": source,
                "title": item.get("title", item.get("headline", "")),
                "text": item["text"],
                "word_count": item.get("word_count", len(item["text"].split())),
            })
            direct_count += 1
        if direct_count:
            yield sse({"type": "log", "level": "ok", "msg": f"Direct: {direct_count} items injected (no fetch needed)"})

        # Filter + dedup + relevance (lower min_words for dataset/code — they have short descriptions)
        total_raw = sum(len(v) for v in all_articles.values())
        mw = 20 if intent in ("dataset", "code") else 100
        articles, skipped = filter_and_dedup(all_articles, min_words=mw)
        articles = score_relevance(articles, topic)
        before = len(articles)
        articles = [a for a in articles if a.get("relevance", 0) >= 0.05]
        dropped_low = before - len(articles)

        t2 = time.perf_counter() - start
        yield sse({"type": "log", "level": "ok", "msg": f"{total_raw} raw → {len(articles)} clean ({skipped} junk, {dropped_low} irrelevant)"})
        yield sse({"type": "step_done", "id": "scrape", "detail": f"{len(articles)} articles  {t2:.1f}s"})

        score_data = [[a["relevance"], a["source"], a["title"][:60]] for a in articles[:15]]
        yield sse({"type": "scores", "scores": score_data})

        if not articles:
            yield sse({"type": "log", "level": "warn", "msg": "No relevant articles found."})
            yield sse({"type": "done"})
            return

        # ── STEP 3: MAP — all parallel to vLLM (prompt adapts to intent) ──
        yield sse({"type": "step", "id": "map", "detail": f"firing {len(articles)} parallel..."})
        yield sse({"type": "log", "level": "info", "msg": f"MAP: firing {len(articles)} calls to vLLM ({intent} mode)..."})

        MAP_PROMPTS = {
            "news": (
                "You extract key information from news articles. Respond with exactly:\n"
                "WHAT: [The core event/development in one sentence]\n"
                "KEY FACTS: [2-3 specific facts: names, numbers, dates, quotes]\n"
                "UNIQUE: [What is novel or surprising about this specific article]\n"
                "Keep total response under 4 sentences. No filler."
            ),
            "dataset": (
                "You extract key information about datasets. Respond with exactly:\n"
                "WHAT: [What this dataset is and what task it serves]\n"
                "DETAILS: [Size, format, languages, labels, splits, download info]\n"
                "USE CASE: [What models/tasks this is best suited for]\n"
                "Keep total response under 4 sentences. No filler."
            ),
            "code": (
                "You extract key information about software/libraries. Respond with exactly:\n"
                "WHAT: [What this library/tool does in one sentence]\n"
                "DETAILS: [Language, install method, key features, dependencies]\n"
                "USE CASE: [When to use this, what problems it solves]\n"
                "Keep total response under 4 sentences. No filler."
            ),
            "paper": (
                "You extract key information from research papers. Respond with exactly:\n"
                "WHAT: [The core contribution/finding in one sentence]\n"
                "METHOD: [Key method, architecture, or approach used]\n"
                "RESULTS: [Main quantitative results or conclusions]\n"
                "Keep total response under 4 sentences. No filler."
            ),
        }
        map_system = MAP_PROMPTS.get(intent, MAP_PROMPTS["news"])

        map_calls = [
            (
                map_system,
                f"Source: {a['source']}\nTitle: {a['title']}\n\n{a['text']}",
                300,
            )
            for a in articles
        ]

        summaries = [None] * len(articles)
        map_ok = 0
        for idx, content in llm_call_batch(vllm_url, model, map_calls):
            summaries[idx] = content
            if content:
                map_ok += 1
                yield sse({"type": "log", "level": "ok", "msg": f"MAP [{map_ok}/{len(articles)}] {articles[idx]['title'][:50]}"})
            else:
                yield sse({"type": "log", "level": "warn", "msg": f"MAP err: {articles[idx]['title'][:40]}"})

        results = []
        for a, s in zip(articles, summaries):
            if s:
                results.append(f"[{a['source']}] {a['title']}\n{s}")

        t3 = time.perf_counter() - start
        yield sse({"type": "step_done", "id": "map", "detail": f"{len(results)}/{len(articles)} done  {t3-t2:.1f}s"})

        if not results:
            yield sse({"type": "log", "level": "warn", "msg": "No summaries. Check vLLM."})
            yield sse({"type": "done"})
            return

        # ── STEP 4: CLUSTER ──
        yield sse({"type": "step", "id": "cluster", "detail": "grouping..."})
        clusters = cluster_summaries(results)

        cluster_tasks = []
        for cid, members in sorted(clusters.items()):
            cluster_text = "\n\n".join(members)
            cluster_tasks.append((
                "You are a news analyst. Synthesize these related article summaries "
                "into one coherent cluster summary. Preserve ALL unique facts, "
                "numbers, names, and developments. Remove only pure duplication. "
                "Output 3-5 sentences.",
                f"Cluster of {len(members)} related articles:\n\n{cluster_text}",
                400,
            ))

        cluster_briefs = [None] * len(cluster_tasks)
        for idx, content in llm_call_batch(vllm_url, model, cluster_tasks):
            cluster_briefs[idx] = content
            if content:
                yield sse({"type": "log", "level": "ok", "msg": f"Cluster {idx}: {len(clusters.get(idx, []))} articles → {len(content.split())}w"})
            else:
                yield sse({"type": "log", "level": "warn", "msg": f"Cluster {idx}: failed"})

        valid_briefs = [b for b in cluster_briefs if b]

        t4 = time.perf_counter() - start
        yield sse({"type": "step_done", "id": "cluster", "detail": f"{len(results)} → {len(clusters)} clusters  {t4-t3:.1f}s"})

        if not valid_briefs:
            yield sse({"type": "log", "level": "warn", "msg": "No cluster briefs."})
            yield sse({"type": "done"})
            return

        # ── STEP 5: REDUCE+REFINE (merged into 1 LLM call) ──
        yield sse({"type": "step", "id": "reduce", "detail": f"{len(valid_briefs)} clusters..."})

        indices = list(range(len(valid_briefs)))
        random.shuffle(indices)
        shuffled = [valid_briefs[i] for i in indices]
        numbered_briefs = "\n\n".join(f"[CLUSTER {i+1}]\n{b}" for i, b in enumerate(shuffled))

        REDUCE_TEMPLATES = {
            "news": {
                "system": (
                    "You are a senior news analyst AND fact-checking editor producing an executive intelligence briefing. "
                    "Every claim must come from the cluster summaries provided. "
                    "Do not invent facts, statistics, or attributions not present in the input. "
                    "IMPORTANT: Give equal attention to ALL clusters regardless of position. "
                    "After writing, self-review: verify every fact against the source material."
                ),
                "sections": (
                    "1. TOP DEVELOPMENTS (3-5 bullet points with specific facts)\n"
                    "2. TRENDS (3-5 emerging patterns across clusters)\n"
                    "3. EXECUTIVE SUMMARY (one dense paragraph)"
                ),
            },
            "dataset": {
                "system": (
                    "You are a data science expert producing a dataset/benchmark guide. "
                    "Every claim must come from the cluster summaries provided. "
                    "Do not invent dataset names, sizes, or links not in the input. "
                    "IMPORTANT: Give equal attention to ALL clusters."
                ),
                "sections": (
                    "1. TOP DATASETS (list each with: name, size, task, format, where to download)\n"
                    "2. COMPARISON (how they differ: size, quality, coverage, licensing)\n"
                    "3. RECOMMENDATION (which to use for what, with specific reasons)"
                ),
            },
            "code": {
                "system": (
                    "You are a software engineering expert producing a library/tool guide. "
                    "Every claim must come from the cluster summaries provided. "
                    "Do not invent library names, versions, or features not in the input. "
                    "IMPORTANT: Give equal attention to ALL clusters."
                ),
                "sections": (
                    "1. TOP LIBRARIES/TOOLS (list each with: name, install command, key features, stars/downloads)\n"
                    "2. COMPARISON (how they differ: performance, API design, maturity, community)\n"
                    "3. RECOMMENDATION (which to use for what use case, with specific reasons)"
                ),
            },
            "paper": {
                "system": (
                    "You are a research scientist producing a literature review. "
                    "Every claim must come from the cluster summaries provided. "
                    "Do not invent paper titles, results, or methods not in the input. "
                    "IMPORTANT: Give equal attention to ALL clusters."
                ),
                "sections": (
                    "1. KEY PAPERS (list each with: title, method, main result)\n"
                    "2. TRENDS (emerging research directions, methodological shifts)\n"
                    "3. SYNTHESIS (how these papers relate, open questions, future directions)"
                ),
            },
        }
        tmpl = REDUCE_TEMPLATES.get(intent, REDUCE_TEMPLATES["news"])

        briefing = llm_call_sync(vllm_url, model,
            tmpl["system"],
            (
                f"Based on these {len(valid_briefs)} thematic cluster summaries "
                f"covering {len(results)} original sources, write a verified report:\n\n"
                f"{tmpl['sections']}\n\n"
                f"Rules:\n"
                f"- Every bullet must cite at least one specific fact (name, number, date)\n"
                f"- Do not repeat the same item across sections\n"
                f"- Self-check: ensure no cluster is neglected and all facts are accurate\n\n"
                f"{numbered_briefs}"
            ),
            2000,
        )

        t5 = time.perf_counter() - start
        yield sse({"type": "step_done", "id": "reduce", "detail": f"briefing ready  {t5-t4:.1f}s"})
        yield sse({"type": "step_done", "id": "refine", "detail": f"merged  0s"})

        # ── Output ──
        yield sse({"type": "briefing", "text": briefing})

        n_sources = len(set(a["source"] for a in articles))
        yield sse({"type": "stats", "html":
            f'<div><span class="stat-val">{len(articles)}</span> articles</div>'
            f'<div><span class="stat-val">{n_sources}</span> sources</div>'
            f'<div><span class="stat-val">{len(clusters)}</span> clusters</div>'
            f'<div><span class="stat-val">{t5:.1f}s</span> total</div>'
            f'<div>SCRAPE {t2:.0f}s | MAP {t3-t2:.0f}s | CLUSTER {t4-t3:.0f}s | REDUCE+REFINE {t5-t4:.0f}s</div>'
        })

        # Save
        out_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_merged_briefing.txt")
        with open(out_file, "w") as f:
            f.write(briefing)

        yield sse({"type": "done"})

    return Response(stream_with_context(generate()), mimetype='text/event-stream',
                    headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})


if __name__ == '__main__':
    port = 5050
    args = sys.argv[1:]
    i = 0
    while i < len(args):
        if args[i] == '--port' and i + 1 < len(args):
            port = int(args[i + 1]); i += 2
        elif args[i] == '--url' and i + 1 < len(args):
            app.config['VLLM_URL'] = args[i + 1]; i += 2
        elif args[i] == '--model' and i + 1 < len(args):
            app.config['VLLM_MODEL'] = args[i + 1]; i += 2
        else:
            i += 1

    print(f"\n  Fast Scraper Web UI")
    print(f"  http://localhost:{port}")
    print(f"  vLLM: {app.config.get('VLLM_URL', VLLM_URL)}")
    print(f"  Model: {app.config.get('VLLM_MODEL', VLLM_MODEL)}\n")
    app.run(host='0.0.0.0', port=port, debug=False, threaded=True)
