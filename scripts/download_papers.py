"""Download a starter set of arXiv papers into data/inbox/.

Usage:  python scripts/download_papers.py
Then upload them:  python scripts/upload_folder.py

The arXiv IDs below were written from memory. The script prints each file name and
size, and skips anything that fails or is not a PDF. Open a few PDFs yourself to
confirm the titles are the papers you expect before building evaluation data on them.
"""
import time
import urllib.request
from pathlib import Path

ARXIV_IDS = [
    "2005.11401",  # RAG (Lewis et al.)
    "2004.04906",  # Dense Passage Retrieval
    "2004.12832",  # ColBERT
    "2104.08663",  # BEIR benchmark
    "2310.11511",  # Self-RAG
    "2307.03172",  # Lost in the Middle
    "2309.15217",  # RAGAS
    "2212.10496",  # HyDE
    "2112.09118",  # Contriever
    "2312.10997",  # RAG survey (Gao et al.)
]

OUT = Path("data/inbox")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for aid in ARXIV_IDS:
        target = OUT / f"arxiv_{aid.replace('/', '_')}.pdf"
        if target.exists():
            print(f"skip (already have) {target.name}")
            continue
        url = f"https://arxiv.org/pdf/{aid}"
        req = urllib.request.Request(url, headers={"User-Agent": "research-intel-student-project"})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
        except Exception as e:  # network errors, 404s
            print(f"FAILED {aid}: {e}")
            continue
        if not data.startswith(b"%PDF-"):
            print(f"FAILED {aid}: response was not a PDF")
            continue
        target.write_bytes(data)
        print(f"saved {target.name} ({len(data) // 1024} KB)")
        time.sleep(3)  # be polite to arXiv


if __name__ == "__main__":
    main()
