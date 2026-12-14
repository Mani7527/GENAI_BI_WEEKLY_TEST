# GENAI_BI_WEEKLY_TEST — Project 4: Corporate HR, Compensation & Benefits Policy Assistant

A RAG-based HR policy assistant over **`novapay_global_hr_manual_50p.pdf`** (50 pages). It answers employee questions about compensation, ESOPs, travel reimbursement, leave and benefits. It answers **only** from the PDF, cites page and chunk IDs, and returns exactly `[not found]` when the PDF doesn't contain the answer.

## RAG architecture and workflow

```
            ┌──────────────── INGESTION (runs once, then persisted) ────────────────┐
 PDF ──► pypdf page text ──► strip headers/footers ──► chunk (800 chars, 150 overlap)
                                                               │  id = p<page>_c<n>
                                                               ▼
                                   all-MiniLM-L6-v2 embeddings (local ONNX)
                                                               ▼
                                   ChromaDB PersistentClient  ──►  ./chroma_db/
            └────────────────────────────────────────────────────────────────────────┘

 QUERY:  question ──► embed ──► ChromaDB top-k=4 (cosine) ──► drop hits with distance > 0.9
                                                   │
                                 no hits ──► "[not found]"
                                                   ▼
                     Grounded generation (gemini-3.5-flash, temperature 0, "use ONLY the context")
                        └─ or extractive fallback when no API key is set
                                                   ▼
                     {"answer": ..., "sources": ["page 11 (p11_c0)", ...]}
```

| Component | Implementation (`rag.py`) |
|---|---|
| **PDF ingestion** | `load_pdf()` uses `pypdf` to read each page and removes the boilerplate that repeats on every page (title header, "Document Page X of 50", the confidentiality footer, `====` rules), so they don't pollute the embeddings. The page number is kept for citations. |
| **Text chunking** | `chunk_text()` makes ~800-character chunks with a 150-character overlap and prefers to break at sentence ends. Each chunk gets a stable ID `p<page>_c<index>` and `page` metadata. The 50 pages produce **116 chunks**. |
| **Embedding generation** | ChromaDB's `DefaultEmbeddingFunction` (**all-MiniLM-L6-v2**, 384-dim, runs locally via ONNX, no API key). |
| **Vector database** | `chromadb.PersistentClient(path="chroma_db")`, collection `novapay_hr_manual`, cosine distance. |
| **Persistence** | `get_collection()` embeds only if the collection is empty. Later runs reload `./chroma_db/` without re-embedding. Run `python rag.py --rebuild` to force a re-index. |
| **Retrieval** | top-k = 4, with chunks above a cosine-distance threshold of 0.9 discarded. |
| **Strict grounding** | The LLM prompt tells the model to use only the CONTEXT, to reply `[not found]` otherwise, and to cite the chunk IDs it used. Any cited ID that wasn't actually retrieved is discarded. If no valid source is cited, the answer becomes `[not found]`. |
| **Not-found handling** | Returns exactly `[not found]` (with `sources: []`) when retrieval finds nothing relevant, when the LLM says so, or when the extractive check finds too little term overlap. |
| **Secrets** | `GEMINI_API_KEY` is read from `.env` via `python-dotenv`. It is never hardcoded, and `.env` is git-ignored (see `.env.example`). |

### Required function

```python
from rag import answer
answer("What is the cliff period ... Band-3 engineers?")
# {"answer": "...1-year (12-month) cliff ... 4 years (48 months)...", "sources": ["page 11 (p11_c0)"]}
```

## Setup and run

```bash
pip install -r requirements.txt
cp .env.example .env            # optional: add GEMINI_API_KEY for LLM generation
# place the PDF at data/novapay_global_hr_manual_50p.pdf
python run_questions.py         # first run builds chroma_db/, later runs reuse it
python rag.py "How many weeks of paternity leave?"   # ad-hoc question
```

Without `GEMINI_API_KEY`, the system uses an **extractive** grounded mode: it returns the retrieved sentences that literally contain the question's key terms. This is still 100% from the PDF, with the same sources and `[not found]` rules.

## Assessment questions: expected vs. generated

Generated with **gemini-3.5-flash** (temperature 0) over the top-4 ChromaDB chunks.

| # | Question | Expected answer (from PDF) | Generated answer | Sources | Match |
|---|---|---|---|---|---|
| Q1 | What is the cliff period and total vesting schedule for ESOPs granted to Band-3 engineers? | 1-year (12-month) cliff, then 25% vests; total vesting 4 years (48 months), with the remaining 75% vesting quarterly over 12 quarters (p. 11) | "The cliff period is 1 year (12 months), after which 25% of the granted options vest. The total vesting schedule is 4 years (48 months), with the remaining 75% vesting in equal quarterly installments over the subsequent 12 quarters." | page 11 (p11_c0) | ✅ |
| Q2 | Which items are listed on the 4th-floor cafeteria lunch menu for this Friday? | `[not found]` (no cafeteria menu in the PDF) | `[not found]` | — | ✅ |
| Q3 | What is the maximum daily hotel-lodging reimbursement limit, in USD, for business travel to Tier-1 international cities? | $350 USD per night, excluding local occupancy taxes (p. 27) | "$350 USD per night (excluding local occupancy taxes)." | page 27 (p27_c0) | ✅ |
| Q4 | How many weeks of paid paternity leave, and within what period after birth must it be taken? | 6 weeks (30 working days) of 100% paid leave, taken within 6 months (26 weeks) of birth/adoption (p. 39) | "Full-time NovaPay employees are entitled to 6 weeks (30 working days) of 100% paid paternity leave, which must be taken within 6 months (26 weeks) of the date of birth or adoption placement." | page 39 (p39_c0) | ✅ |
| Q5 | What APR is charged on NovaPay's consumer gold credit card? | `[not found]` (out of scope for an HR manual) | `[not found]` | — | ✅ |

Full machine-readable output: [`outputs.json`](outputs.json). Raw console log: [`run_output.txt`](run_output.txt).

## Screenshot of execution output

![Execution output](screenshots/execution_output.png)

## Project structure

```
rag.py              # ingestion, chunking, embeddings, ChromaDB, retrieval, answer()
run_questions.py    # runs Q1–Q5, prints results, writes outputs.json
requirements.txt
.env.example        # copy to .env (git-ignored)
outputs.json        # generated answers for Q1–Q5
run_output.txt      # console output of the run
screenshots/execution_output.png
chroma_db/          # persisted vector DB (created at first run, git-ignored)
data/               # put the assigned PDF here
```
