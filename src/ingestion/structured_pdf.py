"""Structure-aware extraction for table-based study-plan PDFs.

Verified by hand (IPython, 2026-09-24) on NATLP_MA_1F_Svp.pdf (study plan):
- the column header is printed ONCE, as plain text above the first table on page 1
  (not inside the table), so labels are taken from those header words by x-position;
- module-level cells (title / Sem. / CP / convenor) are merged vertically -> pdfplumber
  returns None for them on course rows; rows are therefore grouped per module instead;
- module code (left) and language/comment (right) sit OUTSIDE the table bbox, and for the
  last module of some tables pdfplumber builds no cell at all -> every word in the table's
  band that is in no cell is placed by column (header x-position) and row (y-position);
- safety: every word in a table's band must appear in the output (words are only
  rearranged, never added or dropped), otherwise the document is rejected.

Used by src/ingestion/ingestion.py for the PDFs listed in DOCUMENT_TYPES only; any failure
falls back to the normal chunk_text() path.
"""

import re
import sys
import unicodedata
from collections import Counter
from io import BytesIO

import pdfplumber

LINE_TOL = 3            # words closer than this vertically = same line
HEADER_GAP = 15         # max gap (pt) between header lines, and between header and first table
BLOCK_GAP = 6           # vertical gap (pt) that separates two blocks of loose words in one column
MAX_PROSE_CHARS = 1000  # prose is split at line boundaries above this size
MIN_PROSE_WORDS = 8     # smaller prose pieces are merged into the previous prose chunk

STRUCTURED_CHUNK_STRATEGY = "structured_v1"   # stored as structure_strategy; chunk_strategy stays CHUNK_STRATEGY_VERSION

NATLP_OVERVIEW_URL = ("https://www.uni-trier.de/fileadmin/studium/STUDIENVERLAUFSINFOS/"
                      "MODULUEBERSICHTEN_QuS/Computerlinguistik___Digital_Humanities/NATLP_MA_1F.pdf")
NATLP_STUDY_PLAN_URL = ("https://www.uni-trier.de/fileadmin/studium/STUDIENVERLAUFSINFOS/"
                        "STUDIENVERLAEUFE_QuS/Computerlinguistik__Digital_Humanities/NATLP_MA_1F_Svp.pdf")

NATLP_FPO_URL = ("https://www.uni-trier.de/fileadmin/studium/STUDIENVERLAUFSINFOS/ORDNUNGEN/PruefungsO/"
                 "2-MA/FPO_MA/FPO_MA_NatLangProcessing/FPO_MA_NatLangProcessing_1F/FPO_MA_NatLangProc_1F_2020/"
                 "3_LF_FPO_MSc_NatLanguageProcessing_1F_2026-02-24.pdf")

# url -> document_type, only for PDFs whose structured output has been verified by hand
DOCUMENT_TYPES = {
    NATLP_OVERVIEW_URL: "module_overview",
    NATLP_STUDY_PLAN_URL: "study_plan",
    NATLP_FPO_URL: "exam_regulations",          # src/ingestion/structured_regulations.py
}


def _open(source):
    """pdfplumber.open for a path or raw PDF bytes (a fresh stream on every call)."""
    return pdfplumber.open(BytesIO(source) if isinstance(source, (bytes, bytearray)) else source)


class StructureError(Exception):
    """The structured extraction is not safe for this document; use the old path."""


# ----------------------------------------------------------------------------- helpers

def _clean(v):
    if not v:
        return ""
    # drop invisible characters (format / private-use / unassigned / control), keep real whitespace
    v = "".join(ch for ch in v
                if ch.isspace() or unicodedata.category(ch) not in ("Cf", "Co", "Cn", "Cc", "Cs"))
    return " ".join(v.split())


def _norm(s):
    return _clean(s).strip("();:,")


def _lines(words):
    lines = []
    for w in sorted(words, key=lambda w: (w["top"], w["x0"])):
        if lines and abs(w["top"] - lines[-1][0]["top"]) < LINE_TOL:
            lines[-1].append(w)
        else:
            lines.append([w])
    return [sorted(l, key=lambda w: w["x0"]) for l in lines]


def _words_text(ws):
    return _clean(" ".join(w["text"] for line in _lines(ws) for w in line))


def _ncols(t):
    return max(len(r.cells) for r in t.rows)


def _xc(w):
    return (w["x0"] + w["x1"]) / 2


def _mid(w):
    return (w["top"] + w["bottom"]) / 2


def _boiler_key(s):
    return re.sub(r"[\d/]+", "", _clean(s)).strip()


def _footer_keys(page_texts):
    """Page footer = same last line (ignoring page numbers) on 2+ pages -> boilerplate."""
    counts = Counter(_boiler_key(lines[-1]) for lines in page_texts if lines)
    return {k for k, n in counts.items() if k and n >= 2}


def _col_ranges(t):
    """x-range of each grid column, taken from its NARROWEST cell (merged cells are wider)."""
    out = []
    for j in range(_ncols(t)):
        cs = [r.cells[j] for r in t.rows if r.cells[j]]
        if cs:
            c = min(cs, key=lambda c: c[2] - c[0])
            out.append((j, c[0], c[2]))
    return out


def _pick(cols, xc):
    """Narrowest column containing xc; otherwise the nearest one."""
    inside = [c for c in cols if c[1] <= xc <= c[2]]
    if inside:
        return min(inside, key=lambda c: c[2] - c[1])
    return min(cols, key=lambda c: min(abs(xc - c[1]), abs(xc - c[2])))


# ----------------------------------------------------------------------------- header

def _find_header(pdf):
    """Column labels = the PDF's own header words above the first table, placed by x-position."""
    for page in pdf.pages:
        tables = page.find_tables()
        if not tables or _ncols(max(tables, key=_ncols)) < 5:
            continue
        ref = max(tables, key=_ncols)
        first_top = min(t.bbox[1] for t in tables)
        above = [w for w in page.extract_words() if w["bottom"] <= first_top + 1]
        band, edge = [], first_top
        for line in reversed(_lines(above)):
            text = " ".join(w["text"] for w in line).rstrip()
            if edge - max(w["bottom"] for w in line) > HEADER_GAP or text.endswith((".", ":")):
                break
            band.extend(line)
            edge = min(w["top"] for w in line)
        rx0, _, rx1, _ = ref.bbox
        cols = _col_ranges(ref)
        refcols = {"L": {"x0": -1e9, "x1": rx0}, "R": {"x0": rx1, "x1": 1e9}}
        for j, a, b in cols:
            refcols[j] = {"x0": a, "x1": b}
        for c in refcols.values():
            c["words"] = []
        for w in band:
            xc = _xc(w)
            key = "L" if xc < rx0 else "R" if xc > rx1 else _pick(cols, xc)[0]
            refcols[key]["words"].append(w)
        for c in refcols.values():
            ws = sorted(c.pop("words"), key=lambda w: (w["top"], w["x0"]))
            c["label"] = _clean(" ".join(w["text"] for w in ws)) or None
            c["xc"] = sum(_xc(w) for w in ws) / len(ws) if ws else None
        band_y = (min(w["top"] for w in band), max(w["bottom"] for w in band)) if band else None
        return refcols, page.page_number, band_y, (cols[0][0] if cols else None)
    return {}, None, None, None


def _cell_label(refcols, x0, x1):
    hits = [c["label"] for k, c in refcols.items()
            if k not in ("L", "R") and c["xc"] is not None and x0 - 1 <= c["xc"] <= x1 + 1]
    return hits[0] if len(hits) == 1 else None          # spans several columns -> no label


def _refkey(refcols, xc):
    if xc < refcols["L"]["x1"]:
        return "L"
    if xc > refcols["R"]["x0"]:
        return "R"
    inner = [(k, c["x0"], c["x1"]) for k, c in refcols.items() if k not in ("L", "R")]
    return _pick(inner, xc)[0]


# ----------------------------------------------------------------------------- rows

def _table_rows(t, in_zone, refcols, title_key):
    """Yield (module_title_or_empty, line) per row. Words that sit in no cell are placed by column."""
    rows, vals, tbot = t.rows, t.extract(), t.bbox[3]
    cells = [c for r in rows for c in r.cells if c]
    tops = [min(c[1] for c in r.cells if c) for r in rows]
    spans = [(tops[i], tops[i + 1] if i + 1 < len(tops) else tbot + 1) for i in range(len(tops))]

    def row_of(y):
        return next((i for i, (a, b) in enumerate(spans) if a - 1 <= y < b),
                    0 if y < spans[0][0] else len(spans) - 1)

    tc = refcols[title_key]
    title_x = (tc["x0"] + tc["x1"]) / 2

    def cell_head(i):
        for v, c in zip(vals[i], rows[i].cells):
            if c and _clean(v) and c[0] <= title_x <= c[2]:
                return _clean(v)
        return ""

    loose = [w for w in in_zone
             if not any(c[0] <= _xc(w) <= c[2] and c[1] <= _mid(w) <= c[3] for c in cells)]
    by_col = {}
    for w in loose:
        by_col.setdefault(_refkey(refcols, _xc(w)), []).append(w)

    def blocks(ws, starts):
        out = []
        for w in sorted(ws, key=lambda w: (w["top"], w["x0"])):
            if out:
                cur = out[-1]
                gap = w["top"] - max(x["bottom"] for x in cur)
                crosses = row_of(w["top"]) != row_of(cur[-1]["top"]) and row_of(w["top"]) in starts
                if gap <= BLOCK_GAP and not crosses:
                    cur.append(w)
                    continue
            out.append([w])
        return out

    starts = {i for i in range(len(rows)) if cell_head(i)}
    title_blocks = blocks(by_col.get(title_key, []), starts)
    loose_heads = {}
    for b in title_blocks:                       # a module title outside any cell starts a module too
        i = row_of(min(w["top"] for w in b))
        starts.add(i)
        loose_heads[i] = _words_text(b)

    extra = {}
    for key, ws in by_col.items():
        for b in (title_blocks if key == title_key else blocks(ws, starts)):
            c = refcols[key]
            extra.setdefault(row_of(min(w["top"] for w in b)), []).append(
                (c["x0"], _words_text(b), c["label"]))

    for i in range(len(rows)):
        items = [(c[0], _clean(v), _cell_label(refcols, c[0], c[2]))
                 for v, c in zip(vals[i], rows[i].cells) if c and _clean(v)]
        items += extra.get(i, [])
        items.sort(key=lambda it: it[0])
        line = "; ".join(f"{lab}: {txt}" if lab else txt for _, txt, lab in items if txt)
        if line:
            yield cell_head(i) or loose_heads.get(i, ""), line


# ----------------------------------------------------------------------------- document

def extract_structured_pdf(path):
    """Read-only. One block per module (module row + its course/assessment rows)."""
    with _open(path) as pdf:
        refcols, header_page, band_y, title_key = _find_header(pdf)
        page_texts = [(p.extract_text() or "").splitlines() for p in pdf.pages]
        context = " | ".join(_clean(l) for l in page_texts[0][:2]) if page_texts and page_texts[0] else ""
        boiler = _footer_keys(page_texts)

        all_tables = {p.page_number: sorted(p.find_tables(), key=lambda t: t.bbox[1]) for p in pdf.pages}
        widest = max((_ncols(t) for ts in all_tables.values() for t in ts), default=0)
        min_cols = max(5, widest - 2)
        res = {"refcols": refcols, "header_page": header_page, "context": context,
               "groups": [], "prose": [], "fallback_pages": [], "missing": {}}
        if title_key is None:
            res["fallback_pages"] = [p.page_number for p in pdf.pages]
            return res

        section, group = None, None
        for page in pdf.pages:
            pno, tables = page.page_number, all_tables[page.page_number]
            if not any(_ncols(t) >= min_cols for t in tables):
                res["fallback_pages"].append(pno)
                continue
            words = page.extract_words()
            zones = [(t.bbox[1], t.bbox[3]) for t in tables]
            if pno == header_page and band_y:
                zones.append(band_y)
            start_section, page_sections = section, []

            for t in tables:
                ttop, tbot = t.bbox[1], t.bbox[3]
                in_zone = [w for w in words if ttop - 1 <= _mid(w) <= tbot + 1]
                vals = t.extract()
                nonempty = [_clean(v) for r in vals for v in r if _clean(v)]
                produced = []
                if len(vals) == 1 and len(nonempty) == 1:          # section title, e.g. "1. Semester (Wi)"
                    section, group = nonempty[0], None
                    page_sections.append((ttop, section))
                    produced.append(section)
                else:
                    for head, line in _table_rows(t, in_zone, refcols, title_key):
                        if head or group is None:                  # module title present = new module
                            group = {"module_group": head or None, "section": section,
                                     "page_start": pno, "page_end": pno, "lines": []}
                            res["groups"].append(group)
                        group["lines"].append(line)
                        group["page_end"] = pno
                        produced.append(line)
                # safety: we only rearranged - every word in this table's band must be in the output
                have = Counter(n for n in map(_norm, " ".join(produced).split()) if n)
                need = Counter(n for n in (_norm(w["text"]) for w in in_zone) if n)
                if need - have:
                    res["missing"].setdefault(pno, Counter()).update(need - have)

            # prose = text outside the tables, cut at each section title
            def outside(o, zones=zones):
                if o.get("object_type") != "char":
                    return True
                m = (o["top"] + o["bottom"]) / 2
                return not any(a - 1 <= m <= b + 1 for a, b in zones)

            x0, top, x1, bottom = page.bbox
            cuts = [top] + [min(max(s_top, top), bottom) for s_top, _ in page_sections] + [bottom]
            secs = [start_section] + [s for _, s in page_sections]
            for (a, b), sec in zip(zip(cuts, cuts[1:]), secs):
                if b <= a:
                    continue
                raw = page.crop((x0, a, x1, b)).filter(outside).extract_text() or ""
                lines = [_clean(l) for l in raw.splitlines()]
                lines = [l for l in lines if l and _boiler_key(l) not in boiler]
                if not lines:
                    continue
                last = res["prose"][-1] if res["prose"] else None
                if last and last["page"] == pno and last["section"] == sec:
                    last["text"] += "\n" + "\n".join(lines)
                else:
                    res["prose"].append({"page": pno, "section": sec, "text": "\n".join(lines)})
    return res


# ----------------------------------------------------------------------------- chunks

def _split_prose(text, limit=MAX_PROSE_CHARS):
    out, cur = [], ""
    for line in text.splitlines():
        if cur and len(cur) + 1 + len(line) > limit:
            out.append(cur)
            cur = line
        else:
            cur = f"{cur}\n{line}" if cur else line
    if cur:
        out.append(cur)
    return out


def _group_text(ctx, g):
    """Module name first, one module-level field per line, generic context last.

    Measured on "Elements of Statistics" (2026-09-24): with the document title + section
    first and all fields on one long line, bge-m3 distance was 0.488-0.491 (above the 0.45
    retrieval threshold) and the CrossEncoder scored it -5.51 / -0.22. Same words, this
    order: 0.394-0.402 and -2.59 / 1.90. Words are only reordered, never changed.

    Fields that also appear on the module's course rows (Type / hours / Course title) are
    course-level: the first course keeps them together on one line, like the other courses.
    """
    first, rest = g["lines"][0].split("; "), g["lines"][1:]
    row_labels = {p.split(": ", 1)[0] for line in rest for p in line.split("; ") if ": " in p}

    def is_row(p):
        return ": " in p and p.split(": ", 1)[0] in row_labels

    out = [g["module_group"]] if g["module_group"] else []
    out += [p for p in first if not is_row(p)]
    course = [p for p in first if is_row(p)]
    if course:
        out.append("; ".join(course))
    out += rest + ([g["section"]] if g["section"] else []) + [ctx]
    return "\n".join(out)


def build_structured_chunks(path, doc_type):
    """Return [(text, extra_metadata)] for one PDF, or raise StructureError if not safe."""
    items = []
    if doc_type == "exam_regulations":
        from src.ingestion.structured_regulations import build_regulation_chunks
        return build_regulation_chunks(path)
    if doc_type == "module_overview":
        from src.ingestion.web_loader import extract_grid_page
        with _open(path) as pdf:
            for page in pdf.pages:
                g = extract_grid_page(page)
                if g is None:
                    raise StructureError(f"{path} page {page.page_number}: grid not recognised")
                items.append((g, {"content_type": "grid",
                                  "page_start": page.page_number, "page_end": page.page_number}))
        return items

    r = extract_structured_pdf(path)
    if r["missing"]:
        raise StructureError(f"{path}: words missing from structured output: "
                             f"{ {p: dict(c) for p, c in r['missing'].items()} }")
    if not r["groups"]:
        raise StructureError(f"{path}: no module tables recognised")
    ctx = r["context"]

    for g in r["groups"]:
        text = _group_text(ctx, g)
        items.append((text, {"content_type": "table_module_group", "module_group": g["module_group"],
                             "section": g["section"], "page_start": g["page_start"],
                             "page_end": g["page_end"]}))

    # prose from table pages + pages without module tables (notes / abbreviations), footer removed
    prose = [(p["page"], p["text"]) for p in r["prose"]]
    with _open(path) as pdf:
        texts = [(pg.extract_text() or "").splitlines() for pg in pdf.pages]
    boiler = _footer_keys(texts)
    for pno in r["fallback_pages"]:
        lines = [l for l in (_clean(x) for x in texts[pno - 1]) if l and _boiler_key(l) not in boiler]
        if lines:
            prose.append((pno, "\n".join(lines)))

    # NO section on prose: its position on the page does not reliably say which section it
    # belongs to (e.g. the "M Mobility window" legend sits under "4. Semester" but refers to 3).
    prose_items = []
    for pno, text in sorted(prose, key=lambda x: x[0]):
        for piece in _split_prose(text):
            if prose_items and len(piece.split()) < MIN_PROSE_WORDS:   # too small to stand alone
                prose_items[-1][0] += "\n" + piece
                prose_items[-1][1]["page_end"] = max(prose_items[-1][1]["page_end"], pno)
                continue
            prose_items.append([piece, {"content_type": "prose", "page_start": pno, "page_end": pno}])
    for piece, meta in prose_items:
        items.append(("\n".join([ctx, piece]), meta))
    return items


def structured_metadata(url, category, doc_type, extra, chunk_strategy):
    """Existing fields keep their meaning; new fields only where known. Chroma: no None/lists/dicts.

    chunk_strategy must be the production CHUNK_STRATEGY_VERSION: ensure_ingested() peeks ONE
    chunk and rebuilds the whole shared collection if its chunk_strategy differs. The
    structured tag therefore lives in its own field, structure_strategy.
    """
    m = {"source": url, "url": url, "category": category, "synthesized": False,
         "chunk_strategy": chunk_strategy, "structure_strategy": STRUCTURED_CHUNK_STRATEGY,
         "document_type": doc_type, **extra}
    m = {k: v for k, v in m.items() if v is not None}
    for k, v in m.items():
        if not isinstance(v, (str, int, float, bool)):
            raise ValueError(f"invalid Chroma metadata {k}={v!r}")
    return m


def chunk_id(url, i):
    return url.replace("https://", "").replace("http://", "").replace("/", "_") + f"_s1_{i:03d}"


if __name__ == "__main__":
    # python -m src.ingestion.structured_pdf /tmp/pdf_3.pdf study_plan
    path, doc_type = sys.argv[1], sys.argv[2]
    chunks = build_structured_chunks(path, doc_type)
    for i, (text, meta) in enumerate(chunks):
        print("=" * 80)
        print(i, meta)
        print(text)
    print(f"\n{len(chunks)} chunks")
