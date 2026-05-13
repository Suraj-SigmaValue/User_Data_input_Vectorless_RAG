import fitz  # PyMuPDF
import json
import hashlib
import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
TREES_DIR = "trees"
os.makedirs(TREES_DIR, exist_ok=True)


# -------------------------------------------------------
# STEP 1a: Extract raw text from a page range
# -------------------------------------------------------
def _extract_raw_text(pdf_path: str, page_start: int, page_end: int) -> str:
    doc = fitz.open(pdf_path)
    texts = []
    for page_num in range(page_start - 1, min(page_end, doc.page_count)):
        text = doc[page_num].get_text().strip()
        if text:
            texts.append(text)
    doc.close()
    return "\n".join(texts)


# -------------------------------------------------------
# STEP 1b: Parse TOC text using LLM
#
# The UDCPR PDF has its TOC as printed text on pages 9-21
# (not as PDF bookmarks). We extract that text and ask GPT
# to parse it into structured chapter/section entries.
# -------------------------------------------------------
def _parse_toc_from_pages(pdf_path: str, toc_page_start: int = 9, toc_page_end: int = 21) -> list[dict]:
    """
    Process the TOC one page at a time, accumulating all entries.
    This avoids token-limit truncation issues with large TOCs.
    """
    system_prompt = """You are parsing a Table of Contents from UDCPR (Unified Development Control and Promotion Regulations).

Each line in the TOC typically shows:
  <section number> <section title> ............ <page number>

Extract ALL entries and return a JSON array. Each entry must have:
  - "level": 1 = Chapter heading (e.g. "CHAPTER 1", "CHAPTER - 2"), 2 = numbered section (e.g. "1.1", "2.3"), 3 = sub-section (e.g. "1.1.1", "2.3.4")
  - "title": full title text including the section number
  - "page": integer page number from the TOC

Rules:
- Skip headers, footers, and decorative lines (e.g. "UDCPR 2020", "INDEX").
- Skip entries where the page number is missing or unclear.
- Return ONLY a valid JSON array — no explanation, no markdown fences."""

    all_entries = []
    doc = fitz.open(pdf_path)

    for pdf_page_num in range(toc_page_start - 1, min(toc_page_end, doc.page_count)):
        page_text = doc[pdf_page_num].get_text().strip()
        if not page_text:
            continue

        print(f"[INFO] Parsing TOC page {pdf_page_num + 1}...")

        user_prompt = f"TOC text from page {pdf_page_num + 1}:\n\n{page_text}"

        try:
            response = client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0,
                max_tokens=8000
            )
        except Exception as e:
            print(f"[ERROR] LLM call failed for page {pdf_page_num + 1}: {e}")
            continue

        raw = response.choices[0].message.content.strip()

        # Strip markdown code fences if the model wraps them
        if raw.startswith("```"):
            parts = raw.split("```")
            raw = parts[1] if len(parts) > 1 else raw
            if raw.startswith("json"):
                raw = raw[4:]
        raw = raw.strip()

        # Attempt to recover truncated JSON by closing an open array
        if not raw.endswith("]"):
            last_complete = raw.rfind("},")
            if last_complete != -1:
                raw = raw[:last_complete + 1] + "\n]"
            elif raw.endswith("}"):
                raw = raw + "\n]"
            else:
                print(f"[WARNING] Could not recover JSON from page {pdf_page_num + 1}, skipping.")
                continue

        try:
            page_entries = json.loads(raw)
            valid = [e for e in page_entries if "page" in e and "title" in e and "level" in e]
            all_entries.extend(valid)
            print(f"[INFO]   -> {len(valid)} entries found on page {pdf_page_num + 1}")
        except json.JSONDecodeError as e:
            print(f"[WARNING] JSON parse error on page {pdf_page_num + 1}: {e}")

    doc.close()

    # Deduplicate by (title, page)
    seen = set()
    unique = []
    for e in all_entries:
        key = (e["title"], e["page"])
        if key not in seen:
            seen.add(key)
            unique.append(e)

    print(f"[INFO] LLM parsed {len(unique)} unique TOC entries total.")
    return unique



# -------------------------------------------------------
# STEP 1c: Convert LLM-parsed TOC entries into structured
#          dicts with page_start and page_end calculated
# -------------------------------------------------------
def _build_toc_entries(parsed: list[dict], total_pages: int) -> list[dict]:
    # Filter: must have all required fields, page must be a non-None positive integer
    def _valid(e: dict) -> bool:
        if not all(k in e for k in ("page", "title", "level")):
            return False
        try:
            return int(e["page"]) > 0
        except (TypeError, ValueError):
            return False

    parsed = [e for e in parsed if _valid(e)]
    parsed.sort(key=lambda e: int(e["page"]))

    toc_entries = []
    for i, entry in enumerate(parsed):
        start_page = int(entry["page"])
        if i + 1 < len(parsed):
            end_page = int(parsed[i + 1]["page"]) - 1
        else:
            end_page = total_pages

        if start_page > end_page:
            end_page = start_page

        toc_entries.append({
            "level": int(entry["level"]),
            "title": str(entry["title"]).strip(),
            "page_start": start_page,
            "page_end": end_page,
        })

    return toc_entries


# -------------------------------------------------------
# STEP 1: Extract TOC from PDF
#
# Priority:
#   1. Try PyMuPDF embedded bookmarks (get_toc)
#   2. Try LLM parsing of text TOC on pages 9-21
#   3. Fall back to fixed 20-page chunks
# -------------------------------------------------------
def extract_toc(pdf_path: str, toc_page_start: int = 9, toc_page_end: int = 21) -> list[dict]:
    doc = fitz.open(pdf_path)
    raw_toc = doc.get_toc()  # [[level, title, page], ...]
    total_pages = doc.page_count
    doc.close()

    # --- Priority 1: Embedded PDF bookmarks ---
    if raw_toc:
        print(f"[INFO] Found {len(raw_toc)} embedded PDF bookmarks.")
        toc_entries = []
        for i, (level, title, start_page) in enumerate(raw_toc):
            end_page = raw_toc[i + 1][2] - 1 if i + 1 < len(raw_toc) else total_pages
            if start_page > end_page:
                end_page = start_page
            toc_entries.append({
                "level": level,
                "title": title.strip(),
                "page_start": start_page,
                "page_end": end_page,
            })
        return toc_entries

    # --- Priority 2: LLM-parsed text TOC ---
    print(f"[WARNING] No embedded TOC bookmarks found.")
    print(f"[INFO] Attempting to parse TOC from pages {toc_page_start}-{toc_page_end}...")
    parsed = _parse_toc_from_pages(pdf_path, toc_page_start, toc_page_end)

    if parsed:
        toc_entries = _build_toc_entries(parsed, total_pages)
        print(f"[INFO] Built {len(toc_entries)} TOC entries from text-based TOC.")
        return toc_entries

    # --- Priority 3: Fixed-size fallback ---
    print("[WARNING] TOC parsing failed. Falling back to fixed-size chunking (20 pages).")
    return _fallback_chunks(total_pages)


# -------------------------------------------------------
# Fallback: if PDF has no TOC, chunk every 20 pages
# -------------------------------------------------------
def _fallback_chunks(total_pages: int) -> list[dict]:
    entries = []
    chunk_size = 20
    for i in range(0, total_pages, chunk_size):
        start = i + 1
        end = min(i + chunk_size, total_pages)
        entries.append({
            "level": 2,
            "title": f"Pages {start} to {end}",
            "page_start": start,
            "page_end": end,
        })
    return entries


# -------------------------------------------------------
# STEP 2: Extract text for a page range from PDF
# -------------------------------------------------------
def extract_text_for_pages(pdf_path: str, page_start: int, page_end: int) -> str:
    doc = fitz.open(pdf_path)
    texts = []
    # PyMuPDF pages are 0-indexed; TOC pages are 1-indexed
    for page_num in range(page_start - 1, min(page_end, doc.page_count)):
        text = doc[page_num].get_text().strip()
        if text:
            texts.append(text)
    doc.close()
    return "\n".join(texts)


# -------------------------------------------------------
# STEP 3: Build leaf nodes (Level 1) from TOC sections
# -------------------------------------------------------
def build_leaf_nodes(pdf_path: str, toc_entries: list[dict]) -> list[dict]:
    leaf_nodes = []
    current_chapter = "General"
    section_count = 0

    for entry in toc_entries:
        if entry["level"] == 1:
            # Track current chapter name for labeling
            current_chapter = entry["title"]
            continue  # Chapters are NOT leaf nodes themselves

        if entry["level"] == 2:
            section_count += 1
            text = extract_text_for_pages(pdf_path, entry["page_start"], entry["page_end"])

            if not text.strip():
                continue  # Skip empty sections

            leaf_nodes.append({
                "node_id": f"section_{section_count}",
                "type": "section",
                "title": entry["title"],
                "chapter_title": current_chapter,
                "page_start": entry["page_start"],
                "page_end": entry["page_end"],
                "text": text,
                "summary": None   # filled in next step
            })

        # Level 3 subsections: MERGE into parent level-2 section
        # This ensures content at section boundaries is never split
        elif entry["level"] == 3 and leaf_nodes:
            extra_text = extract_text_for_pages(pdf_path, entry["page_start"], entry["page_end"])
            last = leaf_nodes[-1]
            # Only merge if this subsection belongs inside the last section
            if entry["page_start"] >= last["page_start"]:
                last["text"] += f"\n\n[Sub-section: {entry['title']}]\n{extra_text}"
                last["page_end"] = max(last["page_end"], entry["page_end"])

    return leaf_nodes


# -------------------------------------------------------
# STEP 4: Summarize each leaf node (1 LLM call per section)
# -------------------------------------------------------
def summarize_section(node: dict) -> str:
    prompt = f"""
You are summarizing a section of the UDCPR (Unified Development Control and Promotion Regulations).

Section Title : {node['title']}
Chapter       : {node['chapter_title']}
Pages         : {node['page_start']} to {node['page_end']}

Summarize the key points in 3-5 sentences. Focus on:
- Regulation numbers mentioned
- Zone types (R1, R2, C1 etc.)
- FSI values, height limits, setback rules
- Any specific conditions or exceptions

Text:
{node['text'][:5000]}
"""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=300
    )
    return response.choices[0].message.content.strip()


# -------------------------------------------------------
# STEP 5: Build chapter nodes (Level 2)
# -------------------------------------------------------
def build_chapter_nodes(leaf_nodes: list[dict]) -> list[dict]:
    # Group sections by chapter
    chapter_map = {}
    for node in leaf_nodes:
        ch = node["chapter_title"]
        if ch not in chapter_map:
            chapter_map[ch] = []
        chapter_map[ch].append(node)

    chapter_nodes = []
    for chapter_num, (chapter_title, sections) in enumerate(chapter_map.items(), 1):
        combined = "\n\n".join(
            f"[{s['title']}, Pages {s['page_start']}-{s['page_end']}]:\n{s['summary']}"
            for s in sections
            if s["summary"]
        )

        prompt = f"""
You are building a hierarchical index for the UDCPR document.

Chapter: {chapter_title}

Below are section summaries within this chapter.
Write a chapter-level summary (4-6 sentences) capturing:
- What regulation topics this chapter covers
- Key rules, zones, or values defined here
- Types of questions this chapter can answer

Sections:
{combined}
"""
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=400
        )

        chapter_nodes.append({
            "chapter_id": f"chapter_{chapter_num}",
            "title": chapter_title,
            "section_ids": [s["node_id"] for s in sections],
            "page_start": sections[0]["page_start"],
            "page_end": sections[-1]["page_end"],
            "summary": response.choices[0].message.content.strip()
        })

    return chapter_nodes


# -------------------------------------------------------
# STEP 6: Build root master summary (Level 3)
# -------------------------------------------------------
def build_root_summary(chapter_nodes: list[dict]) -> str:
    all_chapters = "\n\n".join(
        f"[{c['title']}, Pages {c['page_start']}-{c['page_end']}]:\n{c['summary']}"
        for c in chapter_nodes
    )

    prompt = f"""
You are creating a master index for the UDCPR (Unified Development Control and Promotion Regulations).

Create a root-level summary that:
1. Lists all regulation categories covered in the document
2. Describes what types of questions this document can answer
3. Mentions key concepts: zones, FSI, setbacks, height limits, permissions etc.

Chapter Summaries:
{all_chapters}
"""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=600
    )
    return response.choices[0].message.content.strip()


# -------------------------------------------------------
# MASTER FUNCTION: Build full tree and save as JSON
# -------------------------------------------------------
def build_tree(pdf_path: str) -> dict:
    with open(pdf_path, "rb") as f:
        pdf_hash = hashlib.md5(f.read()).hexdigest()[:10]

    tree_path = os.path.join(TREES_DIR, f"{pdf_hash}_tree.json")

    if os.path.exists(tree_path):
        print(f"[SUCCESS] Cached tree found at {tree_path}. Loading...")
        with open(tree_path, "r", encoding="utf-8") as f:
            return json.load(f)

    print("[INFO] Step 1: Extracting Table of Contents...")
    toc_entries = extract_toc(pdf_path)
    print(f"   -> {len(toc_entries)} TOC entries found")

    print("\n[INFO] Step 2 & 3: Building leaf nodes from TOC boundaries...")
    leaf_nodes = build_leaf_nodes(pdf_path, toc_entries)
    print(f"   -> {len(leaf_nodes)} section leaf nodes created")

    print(f"\n[INFO] Step 4: Summarizing {len(leaf_nodes)} sections...")
    for i, node in enumerate(leaf_nodes):
        print(f"   [{i+1}/{len(leaf_nodes)}] {node['title']} (pages {node['page_start']}-{node['page_end']})")
        node["summary"] = summarize_section(node)

    print(f"\n[INFO] Step 5: Building chapter nodes...")
    chapter_nodes = build_chapter_nodes(leaf_nodes)
    print(f"   -> {len(chapter_nodes)} chapter nodes created")

    print(f"\n[INFO] Step 6: Building root master summary...")
    root_summary = build_root_summary(chapter_nodes)

    tree = {
        "pdf_hash": pdf_hash,
        "pdf_path": pdf_path,
        "total_pages": fitz.open(pdf_path).page_count,
        "root_summary": root_summary,
        "chapters": chapter_nodes,
        "sections": leaf_nodes
    }

    with open(tree_path, "w", encoding="utf-8") as f:
        json.dump(tree, f, indent=2, ensure_ascii=False)

    print(f"\n[SUCCESS] Tree saved -> {tree_path}")
    return tree
