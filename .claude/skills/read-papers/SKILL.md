---
name: read-papers
description: Read newly added PDFs in References/ incrementally (only new or changed files), write one note per paper, and update References/index.json and References/NOTES.md. Use when the user adds papers or asks to read/summarise the references.
---

# Read new papers incrementally

Goal: every PDF is read once; later sessions read `References/notes/*.md`, never the PDFs.
Keep token use low (roughly 10–15k tokens per paper). Write answers, notes and
code in English (STE, see CLAUDE.md).

## Tools
- Python: `%USERPROFILE%\miniforge3\envs\dronebench\python.exe` (has `pypdf`; shared with the
  drones project).
- Page images: `pdftoppm` from `%USERPROFILE%\miniforge3\envs\dronebench\Library\bin`
  (prepend it to PATH). If missing: `conda install -n dronebench -c conda-forge pypdf poppler`.

## Steps
1. **Scan:** `python scripts/papers.py`. It hashes every `References/*.pdf`, compares with
   `References/index.json`, extracts text of new/changed PDFs to `References/.cache/<slug>.txt`
   (with `===== page N =====` markers) and lists them in `.cache/pending.json`.
   "nothing new" → tell the user and stop.
2. **Estimate first:** tell the user the new files, page counts and a token estimate
   (~2.5k per page image + ~3k text per paper) and wait for their OK. Flag obvious duplicates
   (preprint vs. published version) – read only the published one.
3. **Tiered reading per paper** (never load the whole .txt):
   - title/authors/venue/DOI + abstract from the first ~80 lines; section outline via
     `grep -nE '^[0-9]+(\.[0-9]+)*\.? [A-Z][a-z]'`;
   - find relevant pages: `python scripts/papers.py --grep <slug> "dataset|mesh|nodes|Table|loss|epoch|hyperparameter|GPU|error|split"`;
   - read short text passages with `sed -n` for prose/hyperparameters;
   - render only 2–4 pages with formulas/tables as images:
     `pdftoppm -gray -r 90 -f N -l M -png "<pdf>" <scratchpad>/img/<prefix>` and Read them.
4. **Note** `References/notes/<slug>.md` (slug = `<firstauthor><year>-<topic>`), in English:
   checked citation (authors, title, venue, vol/art., year, DOI/arXiv, code + data link), key
   `<firstauthor><year>`, pages read; core idea in 3–5 sentences; dataset facts (size, mesh,
   fields, splits), model/training setup and benchmark numbers with page numbers; use in this
   project mapped to the steps in `PLAN.md`. Own words, no long quotes.
5. **Index + rename:** `python scripts/papers.py --mark <pending-slug> --slug <short-slug> --key <key> --cat <C>`
   renames the PDF to `<C>_<short-slug>.pdf`; categories (legend in `References/NOTES.md`):
   D dataset/benchmark, M model architecture, P CFD/physics method, X off-topic
   (duplicates: add `--same-as <slug-of-main-note>`). A PDF open in a viewer cannot be
   renamed (Windows lock) – ask the user to close it.
6. **Overview:** add one table row (with category) to `References/NOTES.md`.
7. **Check:** `python scripts/papers.py` → "nothing new". Report 2–3 sentences per paper on its
   use for the project. Do not commit unless asked.
