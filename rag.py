"""RAG HR Policy Assistant over the NovaPay Global HR manual.

Pipeline: PDF -> page text (headers/footers stripped) -> overlapping chunks
-> local embeddings (all-MiniLM-L6-v2 via ChromaDB ONNX) -> persistent ChromaDB
-> retrieve top-k -> grounded answer (Gemini, or extractive fallback) with sources.
"""
import os
import re

import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from pypdf import PdfReader

load_dotenv()

PDF_PATH = os.getenv("PDF_PATH", "data/novapay_global_hr_manual_50p.pdf")
CHROMA_DIR = os.getenv("CHROMA_DIR", "chroma_db")
COLLECTION = "novapay_hr_manual"
CHUNK_SIZE = 800      # characters
CHUNK_OVERLAP = 150   # characters
TOP_K = 4
MAX_DISTANCE = 0.9    # cosine distance; chunks further away are ignored
NOT_FOUND = "[not found]"

_EMBED = embedding_functions.DefaultEmbeddingFunction()  # local, no API key needed

# ---------------------------------------------------------------- ingestion
_BOILERPLATE = [
    r"^NovaPay Global Human Resources, Compensation & Benefits Manual - Official Reference Corpus$",
    r"^Document Page \d+ of \d+$",
    r"^Page \d+ of \d+ \| Confidential Assessment Corpus - Do Not Distribute$",
    r"^=+$",
]


def load_pdf(path: str = PDF_PATH) -> list[dict]:
    """Return [{'page': n, 'text': str}] with repeated headers/footers removed."""
    pages = []
    for i, page in enumerate(PdfReader(path).pages, start=1):
        lines = []
        for line in (page.extract_text() or "").splitlines():
            line = line.strip()
            if line and not any(re.match(p, line) for p in _BOILERPLATE):
                lines.append(line)
        text = re.sub(r"\s+", " ", " ".join(lines)).strip()
        if text:
            pages.append({"page": i, "text": text})
    return pages


# ----------------------------------------------------------------- chunking
def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split into ~size-char chunks with overlap, breaking at sentence ends when possible."""
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = text.rfind(". ", start + size // 2, end)
            if cut != -1:
                end = cut + 1
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def build_chunks(pages: list[dict]) -> list[dict]:
    out = []
    for p in pages:
        for j, c in enumerate(chunk_text(p["text"])):
            out.append({"id": f"p{p['page']}_c{j}", "page": p["page"], "text": c})
    return out


# ------------------------------------------------------------ vector store
def get_collection(rebuild: bool = False):
    """Open the persisted ChromaDB collection; embed and store only if empty."""
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    if rebuild:
        try:
            client.delete_collection(COLLECTION)
        except Exception:
            pass
    col = client.get_or_create_collection(
        COLLECTION, embedding_function=_EMBED, metadata={"hnsw:space": "cosine"}
    )
    if col.count() == 0:
        chunks = build_chunks(load_pdf())
        col.add(
            ids=[c["id"] for c in chunks],
            documents=[c["text"] for c in chunks],
            metadatas=[{"page": c["page"]} for c in chunks],
        )
        print(f"[ingest] embedded {len(chunks)} chunks into {CHROMA_DIR}/")
    return col


_COL = None


def retrieve(question: str, k: int = TOP_K) -> list[dict]:
    global _COL
    if _COL is None:
        _COL = get_collection()
    res = _COL.query(query_texts=[question], n_results=k)
    hits = []
    for cid, doc, meta, dist in zip(
        res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        if dist <= MAX_DISTANCE:
            hits.append({"id": cid, "page": meta["page"], "text": doc, "distance": dist})
    return hits


# --------------------------------------------------------------- generation
_PROMPT = """You are NovaPay's HR policy assistant. Answer the QUESTION using ONLY the CONTEXT.
Rules:
- Use no outside knowledge or assumptions.
- If the CONTEXT does not contain the answer, reply with exactly: [not found]
- Otherwise answer concisely with the exact figures from the CONTEXT, then on a new line
  write "SOURCES:" followed by the chunk ids you used, comma-separated (e.g. SOURCES: p11_c0).

CONTEXT:
{context}

QUESTION: {question}
"""


_LLM = None


def _llm_answer(question: str, hits: list[dict]) -> dict | None:
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key:
        return None
    global _LLM
    from google import genai
    from google.genai import types

    if _LLM is None:
        _LLM = genai.Client(api_key=key)
    context = "\n\n".join(f"[{h['id']} | page {h['page']}]\n{h['text']}" for h in hits)
    resp = _LLM.models.generate_content(
        model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash"),
        contents=_PROMPT.format(context=context, question=question),
        config=types.GenerateContentConfig(temperature=0),
    )
    text = (resp.text or "").strip()
    if not text or (NOT_FOUND in text.lower() and len(text) < 40):
        return {"answer": NOT_FOUND, "sources": []}
    body, _, src = text.partition("SOURCES:")
    valid = {h["id"]: h["page"] for h in hits}
    ids = [s.strip() for s in src.split(",") if s.strip() in valid]
    if not ids:
        return {"answer": NOT_FOUND, "sources": []}
    return {"answer": body.strip(), "sources": [f"page {valid[i]} ({i})" for i in ids]}


_STOP = set("""a an the of for to in on at by is are was were be what which who how many much
and or with within from this that these those after before must does do any all its it
total employee employees novapay""".split())


def _terms(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9$]+(?:-[a-z0-9]+)*", s.lower()) if w not in _STOP and len(w) > 1}


def _extractive_answer(question: str, hits: list[dict]) -> dict:
    """No-LLM fallback: return the sentences that literally match the question's key terms."""
    q = _terms(question)
    best, best_score = None, 0.0
    for h in hits:
        score = len(q & _terms(h["text"])) / max(len(q), 1)
        if score > best_score:
            best, best_score = h, score
    if best is None or best_score < 0.5:
        return {"answer": NOT_FOUND, "sources": []}
    # drop the all-caps "CHAPTER ... SECTION x.y: TITLE" heading before the body text
    body = re.sub(r"^.*?SECTION \d+\.\d+:[A-Z0-9 &()/,\-]+?\s(?=[A-Z][a-z])", "", best["text"])
    sents = re.split(r"(?<=[.!?])\s+", body)
    picked = [s for s in sents if len(q & _terms(s)) >= 2 and "Compliance Note" not in s]
    if not picked:
        return {"answer": NOT_FOUND, "sources": []}
    return {"answer": " ".join(picked), "sources": [f"page {best['page']} ({best['id']})"]}


def answer(question: str) -> dict:
    """Returns {"answer": <str>, "sources": [<page_or_chunk_id>, ...]}"""
    hits = retrieve(question)
    if not hits:
        return {"answer": NOT_FOUND, "sources": []}
    result = _llm_answer(question, hits)
    return result if result is not None else _extractive_answer(question, hits)


if __name__ == "__main__":
    import sys

    if "--rebuild" in sys.argv:
        get_collection(rebuild=True)
    q = " ".join(a for a in sys.argv[1:] if a != "--rebuild")
    if q:
        print(answer(q))
