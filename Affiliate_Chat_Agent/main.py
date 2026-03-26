"""
main.py — Maker Sales Agent
Orchestration pipeline:
  1. Embed user query  → all-MiniLM-L6-v2 (384-dim)
  2. Qdrant search     → hackaday_projects top-5
  3. Extract part_names from payloads
  4. Fuzzy-match parts → SQLite product_name → reliability score
  5. LLM narrative     → Ollama structured JSON output
  6. Return MakerReceipt
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import urllib.parse
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from qdrant_client.models import ScoredPoint
from sentence_transformers import SentenceTransformer
from thefuzz import process as fuzz_process

# ── Config ────────────────────────────────────────────────────────────────────
QDRANT_URL     = os.getenv("QDRANT_URL",      "http://qdrant:6333")
COLLECTION     = os.getenv("COLLECTION_NAME", "hackaday_projects")
SQLITE_PATH    = os.getenv("SQLITE_PATH",     "/data/processed/processed_sentiment.db")
OLLAMA_URL     = os.getenv("OLLAMA_URL",      "http://host.docker.internal:11434")
OLLAMA_MODEL   = os.getenv("OLLAMA_MODEL",    "llama3.2:3b")
EMBED_MODEL    = os.getenv("EMBED_MODEL",     "all-MiniLM-L6-v2")
TOP_K          = int(os.getenv("TOP_K_PROJECTS", "5"))
FUZZ_THRESHOLD = int(os.getenv("FUZZ_THRESHOLD",  "55"))

# ── Pydantic models ───────────────────────────────────────────────────────────

class ComponentRecommendation(BaseModel):
    part_name:         str         = Field(description="Maker part name from project")
    product_key:       str         = Field(description="DB product identifier")
    product_name:      str         = Field(description="Human-readable product name")
    reliability_score: float       = Field(description="Sentiment reliability score [0-1]")
    review_count:      int         = Field(description="Number of reviews analysed")
    top_keywords:      list[str]   = Field(description="Descriptive keywords from reviews")
    amazon_search_url: str         = Field(description="Amazon search URL")


class LLMNarrative(BaseModel):
    """Schema passed to Ollama as format= — only narrative fields."""
    project_summary:      str = Field(description="2-3 sentence plain-English project description")
    why_build_this:       str = Field(description="One compelling sentence on why a maker should build this")
    estimated_difficulty: str = Field(description="Exactly one of: Beginner, Intermediate, Advanced")
    build_notes:          str = Field(description="3 bullet points of key technical considerations separated by newline")


class MakerReceipt(BaseModel):
    project_title:        str
    project_url:          str
    project_summary:      str
    why_build_this:       str
    estimated_difficulty: str
    build_notes:          str
    components:           list[ComponentRecommendation]


class ChatRequest(BaseModel):
    message: str = Field(min_length=3, max_length=500)


class ChatResponse(BaseModel):
    query:   str
    receipt: MakerReceipt


# ── App state ─────────────────────────────────────────────────────────────────

class _State:
    embed_model:   SentenceTransformer
    qdrant:        QdrantClient
    # name → (product_key, reliability_score, review_count, top_keywords)
    product_index: dict[str, tuple[str, float, int, list[str]]]


_s = _State()


def _build_product_index(db_path: str) -> dict[str, tuple[str, float, int, list[str]]]:
    try:
        conn  = sqlite3.connect(db_path)
        cur   = conn.cursor()
        cols  = {r[1] for r in cur.execute("PRAGMA table_info(products)").fetchall()}
        if "product_name" in cols:
            rows = cur.execute(
                "SELECT product_key, product_name, reliability_score, review_count, top_keywords FROM products"
            ).fetchall()
            idx = {r[1]: (r[0], r[2], r[3], json.loads(r[4] or "[]")) for r in rows if r[1]}
        else:
            rows = cur.execute(
                "SELECT product_key, reliability_score, review_count, top_keywords FROM products"
            ).fetchall()
            idx = {r[0]: (r[0], r[1], r[2], json.loads(r[3] or "[]")) for r in rows}
        conn.close()
        return idx
    except Exception as e:
        print(f"[WARN] SQLite load failed: {e}")
        return {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    _s.embed_model   = SentenceTransformer(EMBED_MODEL)
    _s.qdrant        = QdrantClient(url=QDRANT_URL, timeout=30)
    _s.product_index = _build_product_index(SQLITE_PATH)
    print(f"[STARTUP] model={EMBED_MODEL}  products={len(_s.product_index):,}")
    yield


# ── FastAPI ───────────────────────────────────────────────────────────────────

app       = FastAPI(title="Maker Sales Agent", lifespan=lifespan)
templates = Jinja2Templates(directory="templates")


# ── Helpers ───────────────────────────────────────────────────────────────────

def _amazon_url(part_name: str) -> str:
    """Search by component name — DB product_name is review titles, not product names."""
    return "https://www.amazon.com/s?k=" + urllib.parse.quote_plus(part_name)


def _extract_parts(hits: list[ScoredPoint]) -> list[str]:
    seen: set[str] = set()
    for h in hits:
        for p in (h.payload or {}).get("part_names", []):
            seen.add(p)
    return sorted(seen)


def _fuzzy_match(part: str) -> ComponentRecommendation | None:
    if not _s.product_index:
        return ComponentRecommendation(
            part_name=part, product_key="N/A", product_name=part,
            reliability_score=0.0, review_count=0, top_keywords=[],
            amazon_search_url=_amazon_url(part),
        )
    candidates = [(n, s) for n, s in fuzz_process.extract(part, _s.product_index.keys(), limit=5)
                  if s >= FUZZ_THRESHOLD]
    if not candidates:
        return None
    best = max(candidates, key=lambda c: _s.product_index[c[0]][1])[0]
    key, score, count, kw = _s.product_index[best]
    return ComponentRecommendation(
        part_name=part, product_key=key, product_name=best,
        reliability_score=round(score, 4), review_count=count,
        top_keywords=kw, amazon_search_url=_amazon_url(part),
    )


def _load_system_prompt() -> str:
    path = os.path.join(os.path.dirname(__file__), "system_prompt.txt")
    try:
        return open(path).read().strip()
    except FileNotFoundError:
        return "You are a hardware expert. Output valid JSON only."


async def _ollama_structured(system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
    """Anthropic Cookbook RAG-agent pattern: inject retrieved context, constrain output via schema."""
    payload = {
        "model":   OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ],
        "format": schema,
        "stream": False,
        "options": {"temperature": 0.3, "num_predict": 512},
    }
    async with httpx.AsyncClient(timeout=90.0) as client:
        r = await client.post(f"{OLLAMA_URL}/api/chat", json=payload)
        r.raise_for_status()
    raw = r.json()["message"]["content"]
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.MULTILINE)
    return json.loads(raw)


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/")
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    # 1. Embed
    vec = _s.embed_model.encode(req.message).tolist()

    # 2. Qdrant search
    hits = _s.qdrant.search(
        collection_name=COLLECTION, query_vector=vec,
        limit=TOP_K, with_payload=True,
    )
    if not hits:
        raise HTTPException(404, "No matching projects found.")

    top     = hits[0].payload or {}
    title   = top.get("title",           "Unnamed Project")
    url     = top.get("url",             "")
    snippet = top.get("content_snippet", "")

    # 3. Extract parts
    parts = _extract_parts(hits)

    # 4. Fuzzy-match → SQLite
    components = [c for p in parts if (c := _fuzzy_match(p))]
    if not components:
        components = [
            ComponentRecommendation(
                part_name=p, product_key="N/A", product_name=p,
                reliability_score=0.0, review_count=0, top_keywords=[],
                amazon_search_url=_amazon_url(p),
            ) for p in parts[:6]
        ]

    # 5. Ollama narrative (Anthropic Cookbook: retrieved context injected into prompt)
    bom_lines = "\n".join(
        f"- {c.part_name} (score={c.reliability_score:.2f}, keywords={', '.join(c.top_keywords)})"
        for c in components
    )
    user_prompt = (
        f"Project: {title}\nURL: {url}\nSnippet: {snippet[:600]}\n\n"
        f"Components found in community reviews:\n{bom_lines}\n\n"
        f"User query: {req.message}\n\nGenerate the Maker Receipt narrative fields."
    )
    try:
        raw = await _ollama_structured(_load_system_prompt(), user_prompt, LLMNarrative.model_json_schema())
        narrative = LLMNarrative(**raw)
    except Exception as e:
        print(f"[WARN] Ollama: {e}")
        narrative = LLMNarrative(
            project_summary=snippet[:300] or "See project URL for details.",
            why_build_this="A solid hands-on hardware project.",
            estimated_difficulty="Intermediate",
            build_notes="Check the project URL for full build instructions.",
        )

    # 6. Assemble receipt
    return ChatResponse(
        query=req.message,
        receipt=MakerReceipt(
            project_title=title, project_url=url,
            project_summary=narrative.project_summary,
            why_build_this=narrative.why_build_this,
            estimated_difficulty=narrative.estimated_difficulty,
            build_notes=narrative.build_notes,
            components=components,
        ),
    )


@app.get("/health")
async def health():
    return {"status": "ok", "model": OLLAMA_MODEL, "products": len(_s.product_index)}
