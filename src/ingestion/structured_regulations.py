"""Structure-aware chunks for the NLP examination regulations (FPO) PDF.

Verified by hand (2026-10-12) on 3_LF_FPO_MSc_NatLanguageProcessing_1F_2026-02-24.pdf.
The plain extraction stored this PDF as size-cut text: words split by line-end hyphens
("Prü- ferin", "Informationsvisualisie- rung"), a sentence cut between two chunks
("Se- mester, ein Auslandsaufenthalt ...") and several "Row: Sem.1=..., Voraussetzungen2=..."
module rows packed into one chunk.

Here instead:
- one chunk per paragraph "§ N" (long ones split between their numbered sub-paragraphs
  "(1)", "(2)", never inside one), each starting with "§ N <heading>" and the document title;
- the Anhang (module plan) gets one chunk per module row, one field per line, with the
  footnote numbers taken off the column labels ("Sem.1" -> "Sem."); a merged cell
  ("gemäß FPO Data Science ...", spanning SWS / Voraussetzungen / Modulprüfung) is labelled
  with all the columns it spans;
- the Anhang prose (section headings, rules, footnotes) is kept as its own chunks;
- line-end hyphens are joined ("Prü-" + "ferin" -> "Prüferin"), but not before a
  conjunction ("Pflicht-" + "und" stays "Pflicht- und");
- page numbers and the footnote rule line are dropped.

Safety: every word of the PDF (after the same hyphen joining, without page numbers) must
appear in the chunks at least as often as in the PDF, otherwise StructureError - and
ingestion falls back to the old chunking (fail closed, like structured_pdf.py).
"""
import re
import unicodedata
from collections import Counter
from io import BytesIO

import pdfplumber

MAX_CHUNK_CHARS = 1000
_MIN_TABLE_COLUMNS = 2

_SECTION = re.compile(r"^§\s*\d+\s+\S")                          # "§ 5 Prüfungsausschuss"
_ANHANG_SECTION = re.compile(r"^(?:\d+\.|\d+\.\d+)\s+[A-ZÄÖÜ]")   # "1. Modulplan", "1.2 Wahlpflichtmodule (25 LP)"
_PARAGRAPH_START = re.compile(r"^(?:\(\d+\)|\d\.\s|[a-z]\)\s|- )")  # "(1)", "1. ", "a) ", "- " ("21. Oktober" is not)
_FOOTNOTE_RULE = re.compile(r"^_{5,}$")
_FOOTNOTE = re.compile(r"^\d\s+[A-ZÄÖÜ][\wäöüß]*:")              # "1 Semester: Meint ..."
_HYPHEN_END = re.compile(r"[A-Za-zÄÖÜäöüß]-$")
_KEEP_HYPHEN_BEFORE = {"und", "oder", "bzw", "bzw.", "sowie", "bis"}
_LABEL_FOOTNOTE = re.compile(r"^(.*?[A-Za-zÄÖÜäöüß.])\d+$")      # "Sem.1" -> "Sem."


class StructureError(Exception):
    """The structured extraction is not safe for this document; use the old path."""


def _clean_line(line: str) -> str:
    # bullets in this PDF are a private-use glyph; everything else invisible is dropped
    line = "".join("-" if unicodedata.category(ch) == "Co" else ch for ch in line
                   if ch.isspace() or unicodedata.category(ch) not in ("Cf", "Cn", "Cc", "Cs"))
    return " ".join(line.split())


def join_hyphenated(lines: list[str]) -> list[str]:
    """Joins a word split by a line-end hyphen with the start of the next line."""
    out: list[str] = []
    for line in lines:
        if out and _HYPHEN_END.search(out[-1]) and line[:1].islower():
            first = line.split()[0]
            if first.lower() in _KEEP_HYPHEN_BEFORE:
                out[-1] = out[-1] + " " + line          # "Pflicht- und" stays
            else:
                out[-1] = out[-1][:-1] + line           # "Prü-" + "ferin ..." -> "Prüferin ..."
            continue
        out.append(line)
    return out


def _cell(text) -> str:
    if text is None:
        return ""
    return " ".join(join_hyphenated([_clean_line(l) for l in str(text).splitlines() if l.strip()]))


def _label(header: str) -> str:
    m = _LABEL_FOOTNOTE.match(header)
    return m.group(1) if m else header


def _page_lines(page, table_bboxes) -> list[tuple[float, str]]:
    """(top, text) of every text line outside the tables, without page number / footnote rule."""
    def outside(obj):
        return not any(b[0] <= obj["x0"] and obj["x1"] <= b[2] and b[1] <= obj["top"] and obj["bottom"] <= b[3]
                       for b in table_bboxes)
    src = page.filter(outside) if table_bboxes else page
    lines = [(l["top"], _clean_line(l["text"])) for l in src.extract_text_lines()]
    lines = [(top, text) for top, text in lines if text]
    if lines and lines[-1][1] == str(page.page_number):        # page number
        lines.pop()
    return [(top, text) for top, text in lines if not _FOOTNOTE_RULE.match(text)]


def _paragraphs(lines: list[str]) -> list[str]:
    paras: list[str] = []
    force_new = False
    for line in join_hyphenated(lines):
        if line == "\x01":
            force_new = True
            continue
        if not paras or force_new or _PARAGRAPH_START.match(line):
            paras.append(line)
        else:
            paras[-1] += " " + line
        force_new = False
    return paras


def _split_long(text: str, limit: int) -> list[str]:
    """A single paragraph above the limit is split between sentences."""
    if len(text) <= limit:
        return [text]
    pieces, current = [], ""
    for sentence in re.split(r"(?<=[.;:])\s+(?=[A-ZÄÖÜ(])", text):
        if current and len(current) + 1 + len(sentence) > limit:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


def _pack(head: str, paras: list[str]) -> list[str]:
    """Chunks of '<head>\\n<paragraphs>' of at most MAX_CHUNK_CHARS, split between paragraphs."""
    budget = max(MAX_CHUNK_CHARS - len(head) - 1, 200)
    pieces = [p for para in paras for p in _split_long(para, budget)]
    chunks, current = [], []
    for p in pieces:
        if current and len("\n".join(current + [p])) > budget:
            chunks.append(current)
            current = []
        current.append(p)
    if current:
        chunks.append(current)
    return [head + "\n" + "\n".join(c) for c in chunks]


def _tokens(text: str) -> Counter:
    return Counter(t.lower() for t in re.findall(r"\w+", text))


def build_regulation_chunks(source) -> list[tuple[str, dict]]:
    """[(text, extra_metadata)] for the FPO PDF (path or bytes), or raise StructureError."""
    pdf_file = BytesIO(source) if isinstance(source, (bytes, bytearray)) else source
    main_lines: list[tuple[int, str]] = []        # (page, line) before "Anhang"
    annex_lines: list[tuple[int, str]] = []       # prose of the Anhang
    modules: list[dict] = []
    source_lines: list[str] = []                  # all text outside the tables, for the word check
    source_cells: list[str] = []                  # every table cell (hyphens joined), for the word check
    in_annex = False
    with pdfplumber.open(pdf_file) as pdf:
        for page in pdf.pages:
            tables = [t for t in page.find_tables()
                      if max((len(r) for r in t.extract()), default=0) >= _MIN_TABLE_COLUMNS]
            lines = _page_lines(page, [t.bbox for t in tables])
            source_lines += [text for _, text in lines]
            # text lines and tables in reading order (a table goes where its top edge is)
            items = [(top, "line", text) for top, text in lines] + [(t.bbox[1], "table", t) for t in tables]
            for _, kind, item in sorted(items, key=lambda x: x[0]):
                if kind == "line":
                    if item == "Anhang":
                        in_annex = True
                    (annex_lines if in_annex else main_lines).append((page.page_number, item))
                    continue
                t = item
                group = None                                   # sub-group label rows apply within one table
                rows = t.extract()
                header = [_cell(c) for c in rows[0]]
                source_cells.extend(_label(h) for h in header)              # footnote numbers dropped
                source_cells.extend(_cell(c) for r in rows[1:] for c in r if c)
                if header[:2] != ["Nr.", "Modulname"]:
                    raise StructureError(f"page {page.page_number}: unexpected table header {header}")
                table_marker = len(modules)
                annex_lines.append((page.page_number, f"\x00table{table_marker}"))   # position marker
                for row in rows[1:]:
                    cells = [_cell(c) if c is not None else None for c in row]
                    if cells[0] and all(c is None for c in cells[1:]):        # "Preparation Course."
                        group = cells[0]
                        continue
                    fields = []
                    i = 2
                    while i < len(cells):
                        span = 1
                        while i + span < len(cells) and cells[i + span] is None:
                            span += 1
                        labels = [_label(h) for h in header[i:i + span]]
                        fields.append((", ".join(labels), cells[i] or ""))
                        i += span
                    modules.append({"nr": cells[0], "name": cells[1], "group": group,
                                    "fields": fields, "page": page.page_number,
                                    "marker": len(modules), "table": table_marker})
    if not main_lines or not modules:
        raise StructureError("FPO layout not recognised (no § text or no module table)")

    title_lines = [l for _, l in main_lines[:4]]
    try:
        title = " ".join(title_lines[title_lines.index("Nichtamtliche Lesefassung") + 1:3])
    except ValueError:
        raise StructureError(f"FPO title not found in {title_lines}")
    title = title.replace("„", "").replace("“", "")   # same title as on the first page, without quotes

    chunks: list[tuple[str, dict]] = []

    # --- main part: preamble + one block per "§ N"
    blocks: list[list[tuple[int, str]]] = [[]]
    for pno, line in main_lines:
        if _SECTION.match(line):
            blocks.append([])
        blocks[-1].append((pno, line))
    for block in blocks:
        if not block:
            continue
        first = block[0][1]
        if _SECTION.match(first):
            head = f"{first}\n{title}"
            body = [l for _, l in block[1:]]
            meta = {"content_type": "regulation_section", "section": first}
        else:
            head = "Präambel"
            body = [l for _, l in block]
            meta = {"content_type": "regulation_preamble"}
            head = body[0]                               # "Nichtamtliche Lesefassung"
            body = body[1:]
        for text in _pack(head, _paragraphs(body)):
            chunks.append((text, {**meta, "page_start": block[0][0], "page_end": block[-1][0]}))

    # --- Anhang: prose sections (tables replaced by their module chunks)
    section, section_lines, footnotes = "Anhang", [], []
    group_heading_for_marker: dict[int, str] = {}
    pending: list[str] = []          # sections too small to stand alone, merged into the next one

    def table_overview(first_marker: int) -> list[str]:
        """'<Nr> <Modulname>' lines of one table, with its sub-group rows, at the table's place."""
        out, group = [], None
        for m in modules:
            if m["table"] != first_marker:
                continue
            if m["group"] != group:
                group = m["group"]
                out.append(f"- {group}")
            out.append(f"- {m['nr']} {m['name']}")
        return out

    def flush():
        nonlocal pending
        prose = pending + [l for l in section_lines if not l.startswith("\x00")]
        while prose and prose[-1] == "\x01":
            prose.pop()
        if len(" ".join(prose)) < 200 and prose:
            pending = prose
            return
        pending = []
        if prose:
            for text in _pack(f"{title} – Anhang", _paragraphs(prose)):
                chunks.append((text, {"content_type": "annex_prose", "section": section}))

    in_footnotes = False
    for pno, line in annex_lines:
        if line.startswith("\x00table"):
            marker = int(line[6:])
            group_heading_for_marker[marker] = section
            section_lines.extend(table_overview(marker))
            section_lines.append("\x01")              # the text after a table starts a new paragraph
            in_footnotes = False
            continue
        if _FOOTNOTE.match(line) and (in_footnotes or pno == 5):
            in_footnotes = True
            footnotes.append(line)
            continue
        if in_footnotes and not _ANHANG_SECTION.match(line) and footnotes:
            footnotes[-1] += " " + line
            continue
        in_footnotes = False
        if _ANHANG_SECTION.match(line):
            flush()
            section, section_lines = line, [line]
        else:
            section_lines.append(line)
    flush()
    if pending:
        for text in _pack(f"{title} – Anhang", _paragraphs(pending)):
            chunks.append((text, {"content_type": "annex_prose", "section": section}))
    if footnotes:
        text = f"{title} – Anhang, Fußnoten zum Modulplan\n" + "\n".join(join_hyphenated(footnotes))
        chunks.append((text, {"content_type": "annex_footnotes"}))

    # --- one chunk per module row
    sorted_markers = sorted(group_heading_for_marker)
    for m in modules:
        table_start = max(k for k in sorted_markers if k <= m["marker"])
        section_heading = group_heading_for_marker[table_start]
        lines = [m["name"], f"Nr.: {m['nr']}", f"Modulname: {m['name']}"]
        lines += [f"{label}: {value}" for label, value in m["fields"]]
        lines.append(section_heading + (f" – {m['group']}" if m["group"] else ""))
        lines.append(f"{title} – Anhang 1. Modulplan")
        chunks.append(("\n".join(lines), {"content_type": "annex_module", "module_group": m["name"],
                                          "section": section_heading, "page_start": m["page"],
                                          "page_end": m["page"]}))

    # --- safety: no word of the PDF may be lost
    source_tokens = _tokens(" ".join(join_hyphenated(source_lines)) + " " + " ".join(source_cells))
    output_tokens = _tokens("\n".join(text for text, _ in chunks))
    missing = {w: n - output_tokens[w] for w, n in source_tokens.items() if output_tokens[w] < n}
    if missing:
        raise StructureError(f"words missing from structured FPO output: {missing}")
    return chunks


if __name__ == "__main__":
    import sys
    for i, (text, meta) in enumerate(build_regulation_chunks(sys.argv[1])):
        print("=" * 90)
        print(i, meta, f"{len(text)} chars")
        print(text)
