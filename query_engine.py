import os
import re
import json
from dataclasses import dataclass, field
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))


# =======================================================
# TOKEN TRACKER
#
# Accumulates token usage and estimated cost across every
# LLM call made during a single query. Printed at the end.
#
# Pricing (as of 2025):
#   gpt-4o-mini : $0.15 / 1M input,  $0.60 / 1M output
#   gpt-4o      : $2.50 / 1M input,  $10.00 / 1M output
# =======================================================

MODEL_PRICING = {
    "gpt-4o-mini": {"input": 0.15 / 1_000_000, "output": 0.60 / 1_000_000},
    "gpt-4o":      {"input": 2.50 / 1_000_000, "output": 10.00 / 1_000_000},
}

@dataclass
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    calls: list = field(default_factory=list)   # list of per-call dicts

    def add(self, model: str, label: str, usage) -> None:
        """Record a single LLM call's usage."""
        p = usage.prompt_tokens
        c = usage.completion_tokens
        t = usage.total_tokens
        pricing = MODEL_PRICING.get(model, MODEL_PRICING["gpt-4o-mini"])
        cost = p * pricing["input"] + c * pricing["output"]

        self.prompt_tokens     += p
        self.completion_tokens += c
        self.total_tokens      += t
        self.cost_usd          += cost

        self.calls.append({
            "label":      label,
            "model":      model,
            "prompt":     p,
            "completion": c,
            "total":      t,
            "cost_usd":   cost,
        })

    def print_summary(self) -> None:
        col_w = [28, 14, 10, 12, 10, 12]
        header = (
            f"{'Step':<{col_w[0]}} {'Model':<{col_w[1]}} "
            f"{'In Tok':>{col_w[2]}} {'Out Tok':>{col_w[3]}} "
            f"{'Total':>{col_w[4]}} {'Cost USD':>{col_w[5]}}"
        )
        sep = "-" * len(header)

        print(f"\n{'='*len(header)}")
        print("  TOKEN USAGE BREAKDOWN")
        print(f"{'='*len(header)}")
        print(header)
        print(sep)

        for call in self.calls:
            short_model = call["model"].replace("gpt-4o-mini", "4o-mini").replace("gpt-4o", "4o")
            print(
                f"{call['label']:<{col_w[0]}} {short_model:<{col_w[1]}} "
                f"{call['prompt']:>{col_w[2]},} {call['completion']:>{col_w[3]},} "
                f"{call['total']:>{col_w[4]},} ${call['cost_usd']:>{col_w[5]-1}.5f}"
            )

        print(sep)
        print(
            f"{'TOTAL':<{col_w[0]}} {'':<{col_w[1]}} "
            f"{self.prompt_tokens:>{col_w[2]},} {self.completion_tokens:>{col_w[3]},} "
            f"{self.total_tokens:>{col_w[4]},} ${self.cost_usd:>{col_w[5]-1}.5f}"
        )
        print(f"{'='*len(header)}\n")


# =======================================================
# UPGRADE 1: Query Rewriting
# =======================================================
def rewrite_query(query: str, tracker: TokenUsage) -> str:
    prompt = f"""You are an expert on Indian building regulations and UDCPR (Unified Development Control and Promotion Regulations).

Rewrite the user's question into precise UDCPR regulatory terminology that would best match section titles and summaries in the document.
- Use official terms like FSI, FAR, setback, marginal distance, built-up area, permissible uses, zone, etc.
- Keep it concise (1-2 sentences max)
- Do NOT answer the question — just rewrite it

User question: "{query}"

Rewritten query:"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=100
    )
    tracker.add("gpt-4o-mini", "Step 0: Query Rewrite", response.usage)
    return response.choices[0].message.content.strip()


# =======================================================
# TRAVERSAL STEP 1: Root -> Chapters
# =======================================================
def find_relevant_chapters(
    query: str, rewritten_query: str, tree: dict, tracker: TokenUsage
) -> list[str]:
    chapter_index = "\n\n".join(
        f"chapter_id : {c['chapter_id']}\n"
        f"title      : {c['title']}\n"
        f"pages      : {c['page_start']}-{c['page_end']}\n"
        f"summary    : {c['summary']}"
        for c in tree["chapters"]
    )

    prompt = f"""You are navigating a hierarchical index of the UDCPR document to find the answer.

User Question (original): "{query}"
User Question (UDCPR terminology): "{rewritten_query}"

Master Document Summary:
{tree['root_summary']}

Chapter Summaries:
{chapter_index}

Return ONLY the chapter_ids (comma-separated) most likely to contain the answer.
Return up to 5 chapter IDs if the question spans multiple topics — fewer if it is narrow.
No explanation, just IDs.

Example output: chapter_2, chapter_5

chapter_ids:"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=80
    )
    tracker.add("gpt-4o-mini", "Step 1: Chapter Navigation", response.usage)
    raw = response.choices[0].message.content.strip()
    return [c.strip() for c in raw.split(",") if c.strip()]


# =======================================================
# TRAVERSAL STEP 2: Chapters -> Sections
# =======================================================
def find_relevant_sections(
    query: str,
    rewritten_query: str,
    chapter_ids: list[str],
    tree: dict,
    tracker: TokenUsage,
    label: str = "Step 2: Section Navigation",
) -> list[dict]:
    relevant_section_ids = []
    for chapter in tree["chapters"]:
        if chapter["chapter_id"] in chapter_ids:
            relevant_section_ids.extend(chapter["section_ids"])

    candidate_sections = [
        s for s in tree["sections"]
        if s["node_id"] in relevant_section_ids
    ]

    if not candidate_sections:
        return []

    section_index = "\n\n".join(
        f"section_id : {s['node_id']}\n"
        f"title      : {s['title']}\n"
        f"chapter    : {s['chapter_title']}\n"
        f"pages      : {s['page_start']}-{s['page_end']}\n"
        f"summary    : {s['summary']}"
        for s in candidate_sections
    )

    prompt = f"""You are navigating sections of the UDCPR document.

User Question (original): "{query}"
User Question (UDCPR terminology): "{rewritten_query}"

Section Summaries:
{section_index}

Return ONLY the section_ids (comma-separated) most likely to contain the answer.
Return up to 5 section IDs. No explanation, just IDs.

Example output: section_4, section_7

section_ids:"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=80
    )
    tracker.add("gpt-4o-mini", label, response.usage)
    raw = response.choices[0].message.content.strip()
    selected_ids = [s.strip() for s in raw.split(",") if s.strip()]
    return [s for s in candidate_sections if s["node_id"] in selected_ids]


# =======================================================
# UPGRADE 2: Cross-Reference Resolution
# =======================================================
_REG_PATTERN = re.compile(
    r"[Rr]egulation\s*(?:No\.?\s*)?(\d+\.\d+(?:\.\d+)?)",
    re.IGNORECASE
)

def extract_regulation_refs(text: str) -> list[str]:
    return list(set(_REG_PATTERN.findall(text)))


def resolve_cross_references(refs: list[str], tree: dict) -> list[dict]:
    resolved = []
    for ref in refs:
        for section in tree["sections"]:
            if re.match(rf"^{re.escape(ref)}\b", section["title"].strip()):
                resolved.append(section)
                break
    return resolved


# =======================================================
# TRAVERSAL STEP 3: Read text -> Answer + Confidence
# =======================================================
def answer_from_sections(
    query: str,
    sections: list[dict],
    tracker: TokenUsage,
    label: str = "Step 3: Final Answer",
) -> tuple[str, int]:
    context = "\n\n".join(
        f"{'='*50}\n"
        f"Section : {s['title']}\n"
        f"Chapter : {s['chapter_title']}\n"
        f"Pages   : {s['page_start']} to {s['page_end']}\n"
        f"{'='*50}\n"
        f"{s['text']}"
        for s in sections
    )

    prompt = f"""You are an expert on UDCPR (Unified Development Control and Promotion Regulations).

Answer the user's question using ONLY the regulation text provided below.

Instructions:
- Cite the exact regulation number/section when giving values (e.g. "As per Regulation 3.1.2...")
- Include all exact numeric values: FSI, height limits, setbacks, distances, percentages
- If the text references another regulation (e.g. "as per Regulation 6.3"), mention it explicitly
- Structure your answer with clear headings if multiple sub-points apply
- End your answer with a CONFIDENCE line: CONFIDENCE: <number 1-10>
  * 10 = The exact answer is explicitly stated in the text
  * 7-9 = Answer is clearly derivable from the text
  * 4-6 = Partial answer found, some information may be missing
  * 1-3 = The text does not contain a clear answer

Regulation Text:
{context}

User Question: {query}

Answer:"""

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=1500
    )
    tracker.add("gpt-4o", label, response.usage)

    full = response.choices[0].message.content.strip()

    # Extract and strip confidence line
    confidence = 7
    conf_match = re.search(r"CONFIDENCE:\s*(\d+)", full)
    if conf_match:
        confidence = int(conf_match.group(1))
        full = full[:conf_match.start()].strip()

    return full, confidence


# =======================================================
# UPGRADE 3: Fallback Expansion (low-confidence)
# =======================================================
def fallback_expand(
    query: str,
    rewritten_query: str,
    already_used_chapter_ids: list[str],
    tree: dict,
    tracker: TokenUsage,
) -> list[dict]:
    unused_chapter_ids = [
        c["chapter_id"] for c in tree["chapters"]
        if c["chapter_id"] not in already_used_chapter_ids
    ]
    if not unused_chapter_ids:
        return []

    chapter_index = "\n\n".join(
        f"chapter_id : {c['chapter_id']}\n"
        f"title      : {c['title']}\n"
        f"summary    : {c['summary']}"
        for c in tree["chapters"]
        if c["chapter_id"] in unused_chapter_ids
    )

    prompt = f"""A first retrieval attempt for the following question yielded a low-confidence answer.

User Question: "{query}"
UDCPR Terminology: "{rewritten_query}"

These are ADDITIONAL chapters not yet searched. Pick up to 3 that might contain a supplementary answer.
Return ONLY chapter_ids (comma-separated). If none are relevant, return NONE.

Chapters:
{chapter_index}

chapter_ids:"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=60
    )
    tracker.add("gpt-4o-mini", "Step 5: Fallback Chapter Nav", response.usage)

    raw = response.choices[0].message.content.strip()
    if raw.upper() == "NONE" or not raw:
        return []

    extra_chapter_ids = [c.strip() for c in raw.split(",") if c.strip()]
    return find_relevant_sections(
        query, rewritten_query, extra_chapter_ids, tree, tracker,
        label="Step 5: Fallback Section Nav"
    )


# =======================================================
# MAIN QUERY FUNCTION
# =======================================================
def query_tree(query: str, tree: dict, verbose: bool = True) -> str:
    tracker = TokenUsage()

    if verbose:
        print(f"\n{'='*55}")
        print(f"[SEARCH] Query: {query}")
        print(f"{'='*55}")

    # -- Step 0: Rewrite query -------------------------
    if verbose:
        print("\n[INFO] Step 0: Rewriting query to UDCPR terminology...")
    rewritten = rewrite_query(query, tracker)
    if verbose:
        print(f"   Rewritten: {rewritten}")

    # -- Step 1: Root -> Chapters ----------------------
    if verbose:
        print("\n[INFO] Step 1: Scanning ROOT -> finding relevant chapters...")
    chapter_ids = find_relevant_chapters(query, rewritten, tree, tracker)

    if not chapter_ids:
        tracker.print_summary()
        return "[ERROR] Could not identify relevant chapters for this query."

    if verbose:
        matched = [c["title"] for c in tree["chapters"] if c["chapter_id"] in chapter_ids]
        for m in matched:
            print(f"   * {m}")

    # -- Step 2: Chapters -> Sections ------------------
    if verbose:
        print("\n[INFO] Step 2: Scanning CHAPTERS -> finding relevant sections...")
    relevant_sections = find_relevant_sections(query, rewritten, chapter_ids, tree, tracker)

    if not relevant_sections:
        tracker.print_summary()
        return "[ERROR] Could not identify specific sections for this query."

    if verbose:
        for s in relevant_sections:
            print(f"   * {s['title']} (pages {s['page_start']}-{s['page_end']})")

    # -- Step 3: Answer + Confidence -------------------
    if verbose:
        print("\n[INFO] Step 3: Reading section text -> generating answer...")
    answer, confidence = answer_from_sections(query, relevant_sections, tracker)

    if verbose:
        print(f"   [Confidence: {confidence}/10]")

    # -- Step 4: Cross-reference resolution ------------
    refs = extract_regulation_refs(answer)
    if refs and verbose:
        print(f"\n[INFO] Step 4: Resolving cross-references: {refs}")

    cross_ref_sections = resolve_cross_references(refs, tree)
    new_cross_refs = [
        s for s in cross_ref_sections
        if s["node_id"] not in {x["node_id"] for x in relevant_sections}
    ]
    if new_cross_refs and verbose:
        for s in new_cross_refs:
            print(f"   + Cross-ref fetched: {s['title']} (pages {s['page_start']}-{s['page_end']})")

    # -- Step 5: Fallback expansion if low confidence --
    extra_sections = []
    if confidence < 6:
        if verbose:
            print(f"\n[INFO] Step 5: Low confidence ({confidence}/10) -> expanding search...")
        extra_sections = fallback_expand(query, rewritten, chapter_ids, tree, tracker)
        if extra_sections and verbose:
            for s in extra_sections:
                print(f"   + Fallback fetched: {s['title']} (pages {s['page_start']}-{s['page_end']})")

    # -- Step 6: Re-answer if we have new context ------
    all_extra = new_cross_refs + extra_sections
    if all_extra:
        if verbose:
            print(f"\n[INFO] Step 6: Re-answering with {len(all_extra)} additional section(s)...")
        combined_sections = relevant_sections + all_extra
        seen = set()
        unique_sections = []
        for s in combined_sections:
            if s["node_id"] not in seen:
                seen.add(s["node_id"])
                unique_sections.append(s)
        answer, confidence = answer_from_sections(
            query, unique_sections, tracker, label="Step 6: Re-answer"
        )
        if verbose:
            print(f"   [Final Confidence: {confidence}/10]")

    # -- Token usage summary ---------------------------
    tracker.print_summary()

    return answer, tracker
