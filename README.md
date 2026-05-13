# Vectorless RAG — UDCPR Hierarchical Q&A Engine

> A production-grade, **embedding-free** Retrieval-Augmented Generation system for querying the UDCPR (Unified Development Control and Promotion Regulations) PDF using a hierarchical tree index and LLM-based navigation.

---

## Table of Contents

1. [Overview](#1-overview)
2. [Why Vectorless?](#2-why-vectorless)
3. [Architecture](#3-architecture)
4. [Repository Structure](#4-repository-structure)
5. [Data Schemas](#5-data-schemas)
6. [Phase 1 — Tree Build Pipeline](#6-phase-1--tree-build-pipeline)
7. [Phase 2 — Query Pipeline](#7-phase-2--query-pipeline)
8. [Token Usage & Cost Model](#8-token-usage--cost-model)
9. [Setup & Installation](#9-setup--installation)
10. [Configuration](#10-configuration)
11. [Running the Application](#11-running-the-application)
12. [Troubleshooting](#12-troubleshooting)
13. [Design Decisions & Trade-offs](#13-design-decisions--trade-offs)
14. [Roadmap](#14-roadmap)

---

## 1. Overview

UDCPR is a ~580-page legal document governing building and land development regulations in Maharashtra, India. It contains hundreds of numbered regulations covering FSI, setbacks, zone types, building heights, TDR, and more.

**The system enables natural-language Q&A over this document** without any vector embeddings, FAISS indexes, or similarity search. Instead, it builds a structured 3-level tree from the document's Table of Contents and uses LLM reasoning to navigate the tree at query time.

**Key capabilities:**

| Capability | Detail |
|---|---|
| Natural language queries | "What is the FSI for residential zones?" |
| Regulation citation | Answers always cite "As per Regulation X.Y.Z..." |
| Cross-reference resolution | Auto-fetches referenced sections (e.g. "see Reg 6.3") |
| Confidence scoring | Self-rated 1-10; triggers fallback expansion if low |
| Token tracking | Per-call cost breakdown printed after every query |
| PDF-agnostic | Works with any structured PDF, not just UDCPR |
| Zero vector DB | No embeddings, no FAISS, no Pinecone — plain JSON cache |

---

## 2. Why Vectorless?

Traditional RAG systems:
1. Chunk the document into fixed-size pieces
2. Embed each chunk into a vector
3. At query time, embed the query and find nearest vectors

**Problems with that approach for legal/regulatory documents:**
- Fixed-size chunks split regulations mid-sentence, destroying context
- Embeddings don't understand legal hierarchy (chapter > section > subsection)
- Cross-references (e.g. "as per Regulation 6.3") are never resolved
- Expensive to rebuild when the document is updated

**This system instead uses:**
- The document's own Table of Contents as chunking boundaries
- LLM reasoning to navigate the hierarchy (root -> chapter -> section)
- Zero vector databases — the tree is a plain JSON file (~5-15 MB)
- Automatic cross-reference resolution at query time

---

## 3. Architecture

### 3.1 High-Level System Diagram

```
+----------------------------------------------------------+
|                     PDF DOCUMENT                         |
|             Updated-UDCPR-30.01.25.pdf                   |
+-------------------------+--------------------------------+
                          |
               +----------v----------+
               |    PHASE 1 (Once)   |
               |    Tree Builder     |
               |    tree_builder.py  |
               +----------+----------+
                          |
          +---------------v---------------+
          |        TREE JSON CACHE        |
          |   trees/<md5hash>_tree.json   |
          |                               |
          |  root_summary  (1 node)       |
          |    +-- chapters[]  (N nodes)  |
          |          +-- sections[] (M)   |
          +---------------+---------------+
                          |
               +----------v----------+
               |   PHASE 2 (Each Q)  |
               |    Query Engine     |
               |   query_engine.py   |
               +----------+----------+
                          |
               +----------v----------+
               |    main.py  (CLI)   |
               |  Interactive Loop   |
               +---------------------+
```

### 3.2 Three-Level Tree Structure

```
Level 3 (Root) — 1 node
+-- root_summary: "The UDCPR covers FSI, zones, setbacks, TDR..."
      (Entry point for every query)

Level 2 (Chapters) — ~14 nodes
+-- chapter_1: "CHAPTER 1 - ADMINISTRATION"
|     summary: "Covers definitions, jurisdiction, applicability..."
|     section_ids: [section_1, section_2, ...]
+-- chapter_2: "CHAPTER 2 - GENERAL DEVELOPMENT CONTROL"
|     summary: "Covers development permission procedures..."
...

Level 1 (Sections — Leaf Nodes) — ~236 nodes
+-- section_1:  "1.0 Short Title"         pages 1-1
+-- section_2:  "1.1 Extent"              pages 1-1
+-- section_3:  "1.3 Definitions"         pages 1-16
|     text:    <full regulation text, no truncation>
|     summary: <LLM-generated 3-5 sentence summary>
...
+-- section_236: last section
```

### 3.3 Query Pipeline Flow

```
User Query
    |
    v
[Step 0] Query Rewriting (gpt-4o-mini)
    |   "Can I build near a river?"
    |   -> "minimum marginal distance from water course edge for
    |       construction eligibility per UDCPR"
    |
    v
[Step 1] Chapter Navigation (gpt-4o-mini)
    |   Root summary + all chapter summaries -> picks up to 5 chapters
    |
    v
[Step 2] Section Navigation (gpt-4o-mini)
    |   Section summaries within chosen chapters -> picks up to 5 sections
    |
    v
[Step 3] Answer Generation (gpt-4o — full text, 128k context)
    |   Full regulation text -> answer + CONFIDENCE score (1-10)
    |
    +-- [Step 4] Cross-Reference Resolution  (FREE — regex only)
    |       Extracts "Regulation X.Y.Z" from answer text
    |       -> Fetches those sections from tree (no LLM call)
    |
    +-- [Step 5] Fallback Expansion  (only if confidence < 6)
            Searches remaining chapters -> fetches more sections
                |
                v
           [Step 6] Re-Answer (gpt-4o)
                Combined context -> final answer + final confidence
                |
                v
           Token Usage Table printed to console
```

---

## 4. Repository Structure

```
D:\Vectorless RAG\
|
+-- main.py                        Entry point, CLI interactive loop
+-- tree_builder.py                Phase 1: PDF parsing, tree construction
+-- query_engine.py                Phase 2: Query pipeline, token tracking
+-- requirements.txt               Python dependencies
+-- .env                           API keys (NEVER commit this file)
+-- Updated-UDCPR-30.01.25.pdf     Source PDF document
|
+-- trees\                         Auto-created cache directory
    +-- <md5hash>_tree.json        Cached tree (~5-15 MB, JSON format)
```

### File Responsibilities

| File | Responsibility | Frequency |
|---|---|---|
| `main.py` | CLI entry, orchestrates both phases | Every run |
| `tree_builder.py` | TOC extraction, leaf/chapter/root nodes, summarization | Once per PDF |
| `query_engine.py` | Rewriting, traversal, answering, token tracking | Every query |
| `.env` | API key storage | Loaded at startup |
| `trees/*.json` | Persistent cache of the full built tree | Read after first run |

---

## 5. Data Schemas

### 5.1 TOC Entry (internal, used during tree build)

```json
{
  "level": 2,
  "title": "3.1 Requirements of Site",
  "page_start": 39,
  "page_end": 42
}
```

| Field | Type | Values | Description |
|---|---|---|---|
| `level` | int | 1, 2, 3 | 1=Chapter, 2=Section, 3=Sub-section |
| `title` | str | - | Full title including section number |
| `page_start` | int | 1-576 | First page (1-indexed, matches PDF page numbers) |
| `page_end` | int | 1-576 | Last page (= next entry's page_start - 1) |

### 5.2 Section Node (leaf node — stored in tree JSON)

```json
{
  "node_id": "section_33",
  "type": "section",
  "title": "3.1 Requirements of Site",
  "chapter_title": "CHAPTER 3 - GENERAL LAND DEVELOPMENT REQUIREMENTS",
  "page_start": 39,
  "page_end": 42,
  "text": "No piece of land shall be used as a site for construction...",
  "summary": "This section defines 14 site eligibility criteria including..."
}
```

### 5.3 Chapter Node (stored in tree JSON)

```json
{
  "chapter_id": "chapter_3",
  "title": "CHAPTER 3 - GENERAL LAND DEVELOPMENT REQUIREMENTS",
  "section_ids": ["section_33", "section_34", "section_35"],
  "page_start": 39,
  "page_end": 58,
  "summary": "Chapter 3 covers requirements for site eligibility, means of access..."
}
```

### 5.4 Full Tree JSON (persisted to `trees/<hash>_tree.json`)

```json
{
  "pdf_hash": "71e3b174ba",
  "pdf_path": "Updated-UDCPR-30.01.25.pdf",
  "total_pages": 576,
  "root_summary": "The UDCPR document is a comprehensive regulatory framework...",
  "chapters": [ ... ],
  "sections": [ ... ]
}
```

---

## 6. Phase 1 — Tree Build Pipeline

Phase 1 runs **once per PDF** and is automatically cached. Cache key = MD5 hash of the PDF file, so updating the PDF auto-invalidates the cache.

### Step 1: TOC Extraction (`extract_toc`)

Three-priority fallback chain:

```
Priority 1: PyMuPDF embedded bookmarks  (get_toc())
    Cost: Free. Works for PDFs with proper bookmark metadata.

Priority 2: LLM text TOC parsing  (pages 9-21 for UDCPR)
    - Processes one PDF page at a time (prevents JSON truncation)
    - Model: gpt-4o, max_tokens=8000 per page
    - Recovers truncated JSON by finding last complete entry
    - Deduplicates by (title, page) key
    - Filters out entries with null/zero/non-integer pages

Priority 3: Fixed 20-page chunk fallback
    - Last resort with no TOC awareness
    - Results in lower retrieval accuracy
```

**Why page-by-page LLM parsing?**
The UDCPR TOC spans 13 pages (~386 entries). Sending all pages at once would produce ~15,000 output tokens, exceeding model limits and causing mid-JSON truncation. Processing one page at a time keeps each response under 2,000 tokens and errors are recoverable per-page.

### Step 2: Leaf Node Construction (`build_leaf_nodes`)

- Only **Level 2 entries** become leaf nodes
- Level 1 (chapters) used only for `chapter_title` labeling
- Level 3 (sub-sections) are **text-merged** into their parent Level 2 node
  - This ensures no content is ever split across boundaries
  - `page_end` of the parent is extended to cover the sub-section

### Step 3: Section Summarization (`summarize_section`)

- 1 `gpt-4o-mini` call per section (~236 calls total)
- First 5,000 chars of text passed (sufficient for a summary)
- Summary prompt targets: regulation numbers, zone types, FSI values, height limits, setbacks, conditions/exceptions
- ~25-35 minutes on first run; cached permanently after

### Step 4: Chapter Node Construction (`build_chapter_nodes`)

- Sections grouped by `chapter_title`
- 1 `gpt-4o-mini` call per chapter aggregates all its section summaries
- Chapter summary describes: topics covered, key values, types of answerable questions

### Step 5: Root Summary (`build_root_summary`)

- 1 `gpt-4o-mini` call
- All chapter summaries combined into master index
- Used as the entry point for every query's Step 1 navigation

---

## 7. Phase 2 — Query Pipeline

### Step 0: Query Rewriting
**Model:** `gpt-4o-mini` | **Always runs**

Bridges the vocabulary gap between natural language and UDCPR legalese.

| User Input | Rewritten Query |
|---|---|
| "Can I build near a river?" | "minimum marginal distance from water course edge for site eligibility" |
| "How tall can my building be?" | "permissible building height FSI regulations non-congested area" |
| "What is TDR?" | "Transferable Development Rights eligibility generation utilisation" |

Both the original and rewritten queries are sent to Steps 1 and 2 for broader coverage.

### Step 1: Chapter Navigation
**Model:** `gpt-4o-mini` | **Always runs**

Input: root summary + all chapter summaries + both queries  
Output: up to 5 `chapter_id` strings (comma-separated)

### Step 2: Section Navigation
**Model:** `gpt-4o-mini` | **Always runs**

Input: section summaries of all sections within selected chapters + both queries  
Output: up to 5 `section_id` strings

### Step 3: Answer Generation
**Model:** `gpt-4o` | **Always runs**

Input: full regulation text of selected sections (no character truncation)  
Output: structured answer + `CONFIDENCE: N` (1-10) appended

Confidence scale:
- **10**: Exact answer explicitly stated in text
- **7-9**: Answer clearly derivable from text
- **4-6**: Partial answer, some info missing
- **1-3**: Text does not contain a clear answer

The `CONFIDENCE: N` line is extracted via regex and stripped before displaying.

### Step 4: Cross-Reference Resolution
**Cost: FREE** | **Conditional: only if regulation refs found in answer**

Regex pattern: `Regulation\s*(?:No\.?\s*)?(\d+\.\d+(?:\.\d+)?)`

Process:
1. Extract all regulation numbers from the answer text
2. For each, search tree sections for a title starting with that number
3. Fetch full text of matched sections
4. If new sections found -> trigger Step 6 re-answer

### Step 5: Fallback Expansion
**Model:** `gpt-4o-mini` | **Conditional: confidence < 6 only**

Searches the chapters **not yet queried** in Step 1. Fetches up to 3 more chapters and their sections. If new sections found -> trigger Step 6 re-answer.

### Step 6: Re-Answer
**Model:** `gpt-4o` | **Conditional: new sections found in Steps 4 or 5**

Combines all sections (original + cross-refs + fallback), deduplicates, re-generates the final answer with enriched context.

---

## 8. Token Usage & Cost Model

### Model Pricing (2025)

| Model | Input per 1M tokens | Output per 1M tokens |
|---|---|---|
| `gpt-4o-mini` | $0.15 | $0.60 |
| `gpt-4o` | $2.50 | $10.00 |

### Tree Build (One-Time Cost)

| Step | Calls | Estimated Cost |
|---|---|---|
| TOC parsing (13 pages, gpt-4o) | 13 | ~$0.40 |
| Section summarization (236 sections, gpt-4o-mini) | 236 | ~$0.30 |
| Chapter summarization (~14 chapters, gpt-4o-mini) | 14 | ~$0.02 |
| Root summary (gpt-4o-mini) | 1 | <$0.01 |
| **Total one-time** | ~264 | **~$0.72** |

### Per-Query Cost

| Scenario | Steps Run | LLM Calls | Est. Cost |
|---|---|---|---|
| Fast path (confidence >= 6, no cross-refs) | 0,1,2,3 | 4 | $0.002-$0.006 |
| Cross-refs found, re-answer needed | 0,1,2,3,4,6 | 5 | $0.004-$0.012 |
| Low confidence, fallback, cross-refs | 0,1,2,3,4,5,6 | 7 | $0.008-$0.020 |

### Console Output After Each Query

```
================================================================
  TOKEN USAGE BREAKDOWN
================================================================
Step                         Model       In Tok   Out Tok    Total    Cost USD
----------------------------------------------------------------
Step 0: Query Rewrite        4o-mini        312        18      330   $0.00006
Step 1: Chapter Navigation   4o-mini       1842        12     1854   $0.00035
Step 2: Section Navigation   4o-mini       3210        15     3225   $0.00050
Step 3: Final Answer         4o           12400       680    13080   $0.03880
----------------------------------------------------------------
TOTAL                                     17764       725    18489   $0.03971
================================================================
```

---

## 9. Setup & Installation

### Prerequisites

- Python 3.10 or higher
- OpenAI API key with access to `gpt-4o` and `gpt-4o-mini`
- The UDCPR PDF file

### Installation Steps

```powershell
# 1. Navigate to project directory
cd "D:\Vectorless RAG"

# 2. Create virtual environment
python -m venv venv

# 3. Activate it
.\venv\Scripts\activate

# 4. Install all dependencies
pip install -r requirements.txt

# 5. Create your .env file (see Configuration section)

# 6. Place your PDF in the project root directory

# 7. Run
python main.py
```

### Dependencies

| Package | Version | Purpose |
|---|---|---|
| `openai` | >=1.0.0 | LLM API calls (gpt-4o, gpt-4o-mini) |
| `pymupdf` | >=1.23.0 | PDF text extraction and page rendering |
| `tiktoken` | >=0.5.0 | Token counting utilities |
| `python-dotenv` | >=1.0.0 | Loading API keys from `.env` file |

---

## 10. Configuration

### `.env` File (required)

```env
OPENAI_API_KEY=sk-proj-...your-key-here...
```

> **Security:** Never commit `.env` to version control. Add `.env` to your `.gitignore`.

### PDF Path (`main.py` line 9)

```python
PDF_PATH = "Updated-UDCPR-30.01.25.pdf"
```

Change this to match your actual PDF filename.

### TOC Page Range (`tree_builder.py` line 172)

```python
def extract_toc(pdf_path: str, toc_page_start: int = 9, toc_page_end: int = 21):
```

If your PDF has a Table of Contents on different pages, change these defaults. Check your PDF's TOC page range in any PDF viewer before running.

### Confidence Threshold (`query_engine.py` line 428)

```python
if confidence < 6:
```

Increase this value (e.g. to 7) if you want fallback expansion to trigger more aggressively, or decrease it to reduce extra API calls.

---

## 11. Running the Application

### First Run — Tree Build (~25-40 minutes)

```
=======================================================
   UDCPR Vectorless RAG -- TOC-Based Hierarchical Q&A
=======================================================

[PHASE 1] Building Hierarchical Tree from TOC...
   (Runs once per PDF. Subsequent runs load from cache)

[INFO] Step 1: Extracting Table of Contents...
[WARNING] No embedded TOC bookmarks found.
[INFO] Attempting to parse TOC from pages 9-21...
[INFO] Parsing TOC page 9...
[INFO]   -> 36 entries found on page 9
[INFO] Parsing TOC page 10...
[INFO]   -> 39 entries found on page 10
... (13 pages total)
[INFO] LLM parsed 386 unique TOC entries total.
[INFO] Built 386 TOC entries from text-based TOC.

[INFO] Step 2 & 3: Building leaf nodes from TOC boundaries...
   -> 236 section leaf nodes created

[INFO] Step 4: Summarizing 236 sections...
   [1/236] 1.0 Short Title, Extent and Commencement (pages 1-1)
   [2/236] 1.1 Extent and Jurisdiction (pages 1-1)
   ...
   [236/236] last section

[INFO] Step 5: Building chapter nodes...
   -> 14 chapter nodes created

[INFO] Step 6: Building root master summary...

[SUCCESS] Tree saved -> trees\71e3b174ba_tree.json
```

### Subsequent Runs — Instant Cache Load

```
[SUCCESS] Cached tree found at trees\71e3b174ba_tree.json. Loading...

-------------------------------------------------------
[TREE] Tree Summary:
   Total Pages    : 576
   Chapters (L2)  : 14
   Sections (L1)  : 236 leaf nodes
   Root Summary   : [DONE]
-------------------------------------------------------

[PROMPT] Ask anything about UDCPR. Type 'exit' to quit.

[QUERY] Your Question:
```

### Example Q&A Session

```
[QUERY] Your Question: What is the minimum distance from a river for construction?

[INFO] Step 0: Rewriting query to UDCPR terminology...
   Rewritten: Minimum marginal distance requirement from water course edge
   and flood line for construction eligibility on site.

[INFO] Step 1: Scanning ROOT -> finding relevant chapters...
   * CHAPTER 3 - GENERAL LAND DEVELOPMENT REQUIREMENTS

[INFO] Step 2: Scanning CHAPTERS -> finding relevant sections...
   * 3.1 Requirements of Site (pages 39-42)
   * 3.1.3 Construction within Blue and Red Flood Line (pages 40-41)

[INFO] Step 3: Reading section text -> generating answer...
   [Confidence: 9/10]

[INFO] Step 4: Resolving cross-references: ['3.1.1']
   + Cross-ref fetched: 3.1.1 Site not Eligible for Construction (pages 39-39)

[INFO] Step 6: Re-answering with 1 additional section(s)...
   [Final Confidence: 9/10]

================================================================
  TOKEN USAGE BREAKDOWN
================================================================
...
================================================================

[SUCCESS] Answer:
As per Regulation 3.1.1(ii), no piece of land shall be used as a site
for construction if it is within:
- 6.0 m from the edge of a minor water course (nallah, canal)
- 15.0 m from the edge of a major water course (river)

As per Regulation 3.1.3, where Blue and Red flood lines are marked:
- Area between river bank and blue flood line = PROHIBITED ZONE
  (only parking, gardens, open spaces, public utilities permitted)
- Redevelopment of existing authorized properties in this zone:
  permitted at plinth height 0.45 m above red flood line level
- Area between blue flood line and red flood line = RESTRICTIVE ZONE
  (construction permitted at height 0.45 m above red flood line)
```

### Exit

```
[QUERY] Your Question: exit
Goodbye!
```

---

## 12. Troubleshooting

### Error: `OpenAIError: Missing credentials`
**Cause:** `OPENAI_API_KEY` environment variable not set.  
**Fix:** Ensure `.env` file exists in `D:\Vectorless RAG\` with the correct key.

### Error: `TypeError: '<' not supported between instances of 'NoneType' and 'int'`
**Cause:** LLM returned `"page": null` for some TOC entries.  
**Status:** Fixed in `_build_toc_entries`. The `_valid()` helper now filters out null/zero pages.

### Error: `UnicodeEncodeError: 'charmap' codec can't encode character`
**Cause:** Windows default terminal encoding (cp1252) cannot print Unicode emoji.  
**Status:** Fixed. All emojis replaced with ASCII labels (`[INFO]`, `[SUCCESS]`, etc.).

### Tree build restarts on every run
**Cause:** PDF file was modified (new MD5 hash) or `trees/` directory was deleted.  
**Fix:** Do not modify the PDF between runs. To force rebuild, delete `trees/*.json`.

### Answers say "not found in retrieved sections"
**Cause:** Section navigation picked wrong sections; confidence is low.  
**Fix:** Fallback expansion (Step 5) handles this automatically when confidence < 6. If persistent, try rephrasing with more technical terminology.

### LLM TOC parsing returns 0 entries on some pages
**Cause:** Some TOC pages may contain tables or decorative elements that PyMuPDF extracts poorly.  
**Fix:** Expected and handled — the system skips those pages and deduplicates across all pages.

### TOC parsing is too slow
**Cause:** 13 sequential API calls for TOC (pages 9-21).  
**Fix (future):** Parallelize with `asyncio.gather`. Currently sequential for simplicity.

---

## 13. Design Decisions & Trade-offs

| Decision | Rationale | Trade-off |
|---|---|---|
| No vector embeddings | Avoids embedding cost, deterministic navigation, no semantic drift | May miss semantically similar sections with different vocabulary (mitigated by query rewriting) |
| Level 2 as leaf nodes | Large enough for complete regulation context, small enough for precise retrieval | Level 3 subsections merged into parents — subsection-level retrieval not available separately |
| gpt-4o for final answer | 128k context, superior reasoning for dense legal text | ~10x more expensive than gpt-4o-mini |
| gpt-4o-mini for navigation | Fast and cheap — navigation needs matching, not reasoning | Occasionally misses relevant chapters; mitigated by returning up to 5 |
| Per-page TOC parsing | Avoids JSON truncation from large outputs | 13 API calls instead of 1 for TOC parsing |
| MD5 hash as cache key | Automatic cache invalidation when PDF changes | Full rebuild required on any PDF update |
| Confidence-gated fallback | Prevents unnecessary extra API calls on clear answers | Low threshold (6/10) may not trigger when it should |
| Level 3 merged into Level 2 | No content split at subsection boundaries | Cannot retrieve a specific subsection independently |

---

## 14. Roadmap

### High Priority
- [ ] **Parallel summarization** — Use `asyncio` to parallelize the 236 section summaries; reduce build time from ~35 min to ~5 min
- [ ] **Sub-section leaf nodes** — Index Level 3 entries as separate leaves for finer retrieval
- [ ] **Keyword pre-filter** — Before LLM navigation, filter candidate sections by keyword overlap with query (regex-based, free)

### Medium Priority
- [ ] **Amendment tracking** — Detect and annotate corrigendum references (e.g. "Substituted vide Notification No.CR.236/18")
- [ ] **Table extraction** — Use PyMuPDF's table parser to extract FSI tables as structured JSON for numeric lookups
- [ ] **Multi-turn conversation** — Maintain session history for follow-up questions
- [ ] **Partial rebuild** — When PDF is updated, only re-summarize changed sections instead of full rebuild

### Low Priority
- [ ] **Web UI** — FastAPI backend + React frontend for browser-based access
- [ ] **Multi-PDF support** — Index multiple regulatory documents in a single unified tree
- [ ] **Export** — Save Q&A pairs to PDF/Word with full regulation citations
- [ ] **API server mode** — Expose `query_tree` as a REST endpoint for integration with other tools
