# imported by docs/paper/orchestra/run_literature.py
import csv
import datetime
import json
import os
import re
from pathlib import Path

S2_SEARCH = "https://api.semanticscholar.org/graph/v1/paper/search"
SERP_SEARCH = "https://serpapi.com/search.json"
S2_PER_QUERY = 8
SERP_MAX_PER_RUN = 40
SERP_FALLBACK_BELOW = 3
SERP_LEDGER = Path("D:/thesis/runs/outputs/orchestra/serp_usage.csv")
YEAR = re.compile(r"\b(19|20)\d{2}\b")

PROMPT = """You help find academic papers for the related-work section of a thesis.
Search task: {focus}
Context: {context}
Only papers published before {cutoff}.
Return JSON in a json code block: {{"queries": [2 or 3 short keyword queries for a paper search engine],
"candidates": [{{"title": exact paper title you are sure of, "year": int, "reason": short}}]}}.
For a task that names one specific paper, give exactly that paper as the only candidate."""


class HybridDiscovery:
    def __init__(self, llm, get, model_name, serp_key, ledger=SERP_LEDGER, s2_key=""):
        self.llm, self.get, self.model_name = llm, get, model_name
        self.serp_key, self.ledger = serp_key, ledger
        self.serp_calls = 0
        self.s2_headers = {"X-API-KEY": s2_key} if s2_key else {}

    def discover(self, task, cutoff_date):
        plan = self.plan(task, cutoff_date)
        found = [
            candidate(c["title"], c.get("year"), c.get("reason", "model knowledge"))
            for c in plan.get("candidates", [])
        ]
        searched = [
            paper for query in plan.get("queries", [])[:3] for paper in self.s2_search(query)
        ]
        if len(searched) < SERP_FALLBACK_BELOW and plan.get("queries"):
            searched += self.serp_search(plan["queries"][0])
        return unique(found + searched)

    def plan(self, task, cutoff_date):
        prompt = PROMPT.format(
            focus=task["focus"], context=task.get("context", ""), cutoff=cutoff_date
        )
        reply = self.llm(
            model_name=self.model_name, contents=[prompt], generation_configs={"temperature": 0.2}
        )
        return reply.get("parsed_response") or {}

    def s2_search(self, query):
        rsp = self.get(
            S2_SEARCH,
            params={"query": query, "limit": S2_PER_QUERY, "fields": "title,year"},
            headers=self.s2_headers,
            timeout=10,
        )
        if rsp.status_code != 200:
            raise RuntimeError(
                f"Semantic Scholar search failed with {rsp.status_code} for {query!r}"
            )
        return [
            candidate(p["title"], p.get("year"), f"Semantic Scholar: {query}")
            for p in rsp.json().get("data", [])
            if p.get("title")
        ]

    def serp_search(self, query):
        if not self.serp_key or self.serp_calls >= SERP_MAX_PER_RUN:
            return []
        self.serp_calls += 1
        self.log_serp(query)
        rsp = self.get(
            SERP_SEARCH,
            params={"engine": "google_scholar", "q": query, "num": 10, "api_key": self.serp_key},
            timeout=30,
        )
        if rsp.status_code != 200:
            raise RuntimeError(f"SerpAPI search failed with {rsp.status_code}")
        return [
            serp_candidate(r, query)
            for r in rsp.json().get("organic_results", [])
            if r.get("title")
        ]

    def log_serp(self, query):
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        new = not self.ledger.exists()
        with self.ledger.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            if new:
                writer.writerow(["date", "query"])
            writer.writerow([datetime.date.today().isoformat(), query])


def candidate(title, year, reason):
    return {"title": title, "year": int(year) if year else None, "reason": reason}


def serp_candidate(result, query):
    match = YEAR.search(result.get("publication_info", {}).get("summary", ""))
    return candidate(result["title"], match.group(0) if match else None, f"Google Scholar: {query}")


def unique(candidates):
    seen, kept = set(), []
    for cand in candidates:
        key = re.sub(r"[^a-z0-9]", "", cand["title"].lower())
        if key and key not in seen:
            seen.add(key)
            kept.append(cand)
    return kept


def serp_used_this_month(ledger=SERP_LEDGER):
    if not ledger.exists():
        return 0
    month = datetime.date.today().isoformat()[:7]
    with ledger.open(encoding="utf-8") as handle:
        return sum(1 for row in csv.DictReader(handle) if row["date"].startswith(month))


def serp_key():
    return os.environ.get("SERP_API_KEY", "")


def dumps(candidates):
    return json.dumps(candidates, indent=2)
