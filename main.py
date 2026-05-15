import os
from dotenv import load_dotenv

load_dotenv()

from tree_builder import build_tree
from query_engine import query_tree

PDF_PATH = "Updated-UDCPR-30.01.25.pdf"   # ← place your UDCPR PDF here


def main():
    print("=" * 55)
    print("   UDCPR Vectorless RAG -- TOC-Based Hierarchical Q&A")
    print("=" * 55)

    if not os.path.exists(PDF_PATH):
        print(f"\n[ERROR] PDF not found at '{PDF_PATH}'")
        print("   Place your UDCPR PDF in the project folder and rename it to 'udcpr.pdf'")
        return

    # -- Phase 1: Build or load tree -------------------
    print("\n[PHASE 1] Building Hierarchical Tree from TOC...")
    print("   (Runs once per PDF. Subsequent runs load from cache)\n")
    tree = build_tree(PDF_PATH)

    print(f"\n{'-'*55}")
    print(f"[TREE] Tree Summary:")
    print(f"   Total Pages    : {tree['total_pages']}")
    print(f"   Chapters (L2)  : {len(tree['chapters'])}")
    print(f"   Sections (L1)  : {len(tree['sections'])} leaf nodes")
    print(f"   Root Summary   : [DONE]")
    print(f"{'-'*55}")

    # -- Phase 2: Interactive Q&A ----------------------
    print("\n[PROMPT] Ask anything about UDCPR. Type 'exit' to quit.\n")

    while True:
        query = input("[QUERY] Your Question: ").strip()
        if query.lower() in ("exit", "quit", "q"):
            print("Goodbye!")
            break
        if not query:
            continue

        answer, tracker = query_tree(query, tree, verbose=True)
        print(f"\n[SUCCESS] Answer:\n{answer}")
        print(f"\n{'-'*55}")


if __name__ == "__main__":
    main()
