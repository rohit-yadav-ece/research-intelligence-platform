"""Upload every PDF in data/inbox/ to the running API.

Start the server first (uvicorn app.main:app), then:  python scripts/upload_folder.py
Uses only the standard library, so no extra install needed.
"""
import json
import urllib.request
import uuid
from pathlib import Path

API = "http://127.0.0.1:8000/documents"
INBOX = Path("data/inbox")


def build_multipart(paths: list[Path]) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    body = b""
    for p in paths:
        body += (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="files"; filename="{p.name}"\r\n'
            "Content-Type: application/pdf\r\n\r\n"
        ).encode() + p.read_bytes() + b"\r\n"
    body += f"--{boundary}--\r\n".encode()
    return body, f"multipart/form-data; boundary={boundary}"


def main() -> None:
    paths = sorted(INBOX.glob("*.pdf"))
    if not paths:
        print(f"No PDFs found in {INBOX}. Run scripts/download_papers.py first.")
        return
    body, ctype = build_multipart(paths)
    req = urllib.request.Request(API, data=body, headers={"Content-Type": ctype}, method="POST")
    with urllib.request.urlopen(req, timeout=300) as resp:
        for r in json.loads(resp.read()):
            print(f"{r['outcome']:<10} {r['filename']}  id={r.get('document_id')}  {r.get('detail') or ''}")


if __name__ == "__main__":
    main()
