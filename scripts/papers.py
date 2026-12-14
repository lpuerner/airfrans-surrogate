"""Incremental paper index for ``References/``.

Scans ``References/*.pdf``, compares SHA-256 hashes against ``References/index.json``
and reports new or changed PDFs. For those, the full text is extracted page by page
to ``References/.cache/<slug>.txt`` (git-ignored) so it can be searched instead of
re-reading the PDF.

Usage:
    python scripts/papers.py                 # report status, extract text of new PDFs
    python scripts/papers.py --mark SLUG --key KEY --cat C [--slug SHORT] [--same-as SLUG]
    python scripts/papers.py --grep SLUG PATTERN     # pages of a cached text matching a regex
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REF_DIR = ROOT / "References"
INDEX = REF_DIR / "index.json"
CACHE = REF_DIR / ".cache"
PAGE_MARK = "\n\n===== page {} =====\n"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def slugify(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", Path(name).stem.lower()).strip("-")
    return s[:60].rstrip("-")


def load_index() -> dict:
    if INDEX.exists():
        return json.loads(INDEX.read_text(encoding="utf-8"))
    return {"papers": []}


def save_index(index: dict) -> None:
    index["papers"].sort(key=lambda p: p["slug"])
    INDEX.write_text(json.dumps(index, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def extract(pdf: Path, slug: str) -> int:
    from pypdf import PdfReader

    reader = PdfReader(pdf)
    CACHE.mkdir(parents=True, exist_ok=True)
    parts = []
    for i, page in enumerate(reader.pages, start=1):
        parts.append(PAGE_MARK.format(i) + (page.extract_text() or ""))
    (CACHE / f"{slug}.txt").write_text("".join(parts), encoding="utf-8")
    return len(reader.pages)


def scan() -> int:
    index = load_index()
    by_hash = {p["sha256"]: p for p in index["papers"]}
    by_file = {p["file"]: p for p in index["papers"]}
    pending = []
    for pdf in sorted(REF_DIR.glob("*.pdf")):
        digest = sha256(pdf)
        known = by_hash.get(digest)
        if known:
            if known["file"] != pdf.name:
                print(f"renamed: {known['file']} -> {pdf.name}")
                known["file"] = pdf.name
            continue
        old = by_file.get(pdf.name)
        slug = old["slug"] if old else slugify(pdf.name)
        if any(p["slug"] == slug and p is not old for p in index["papers"]):
            slug = f"{slug}-{digest[:6]}"
        pages = extract(pdf, slug)
        pending.append((pdf.name, slug, pages, digest, "changed" if old else "new"))
    if not pending:
        save_index(index)
        print(f"nothing new ({len(index['papers'])} papers indexed)")
        return 0
    for name, slug, pages, digest, kind in pending:
        print(f"{kind}: {name}\n  slug={slug} pages={pages} sha256={digest[:12]}")
        print(f"  text: {(CACHE / f'{slug}.txt').relative_to(ROOT)}")
    pending_file = CACHE / "pending.json"
    pending_file.write_text(
        json.dumps(
            [{"file": n, "slug": s, "pages": p, "sha256": d} for n, s, p, d, _ in pending],
            indent=2,
        ),
        encoding="utf-8",
    )
    return 0


def mark(slug: str, key: str, new_slug: str | None, same_as: str | None, cat: str | None) -> int:
    """Move a pending paper into the index. ``new_slug`` renames it (and its cached text);
    ``same_as`` records it as a duplicate (e.g. preprint) of an already noted slug;
    ``cat`` (project category letter, see References/NOTES.md) renames the PDF to
    ``<cat>_<slug>.pdf``."""
    pending = json.loads((CACHE / "pending.json").read_text(encoding="utf-8"))
    entry = next((p for p in pending if p["slug"] == slug), None)
    if entry is None:
        print(f"{slug} not pending", file=sys.stderr)
        return 1
    if new_slug and new_slug != slug:
        (CACHE / f"{slug}.txt").replace(CACHE / f"{new_slug}.txt")
        entry = {**entry, "slug": new_slug}
    if cat:
        name = f"{cat.upper()}_{entry['slug']}.pdf"
        (REF_DIR / entry["file"]).rename(REF_DIR / name)
        entry = {**entry, "file": name, "category": cat.upper()}
    index = load_index()
    index["papers"] = [p for p in index["papers"] if p["file"] != entry["file"]]
    record = {
        **entry,
        "status": "duplicate" if same_as else "read",
        "date": dt.date.today().isoformat(),
        "key": key,
        "notes": f"notes/{same_as or entry['slug']}.md",
    }
    if same_as:
        record["duplicate_of"] = same_as
    index["papers"].append(record)
    save_index(index)
    rest = [p for p in pending if p["slug"] != slug]
    (CACHE / "pending.json").write_text(json.dumps(rest, indent=2), encoding="utf-8")
    print(f"marked {entry['slug']} as {record['status']} ({key})")
    return 0


def grep(slug: str, pattern: str) -> int:
    text = (CACHE / f"{slug}.txt").read_text(encoding="utf-8")
    rx = re.compile(pattern, re.IGNORECASE)
    for chunk in text.split("===== page ")[1:]:
        num, _, body = chunk.partition(" =====")
        hits = len(rx.findall(body))
        if hits:
            print(f"page {num}: {hits}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--mark", metavar="SLUG")
    ap.add_argument("--key", help="citation key for --mark, e.g. panerati2021")
    ap.add_argument("--slug", help="with --mark: rename the paper to this short slug")
    ap.add_argument("--same-as", metavar="SLUG", help="with --mark: duplicate of this paper")
    ap.add_argument("--cat", help="with --mark: category letter, renames PDF to <CAT>_<slug>.pdf")
    ap.add_argument("--grep", nargs=2, metavar=("SLUG", "PATTERN"))
    args = ap.parse_args()
    if args.mark:
        return mark(args.mark, args.key or args.mark, args.slug, args.same_as, args.cat)
    if args.grep:
        return grep(*args.grep)
    return scan()


if __name__ == "__main__":
    sys.exit(main())
