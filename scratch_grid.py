import os
import re
import sys
from collections import Counter

import pdfplumber

CP_LINE = re.compile(r"^\d+ CP$")      # label of a box, e.g. "10 CP"
LEGEND_WORD = re.compile(r"^\(\d+$")   # legend entries look like "(45 CP)"
LINE_TOL = 3                           # points: words closer than this vertically = same line


def _group_lines(words):
    """Group words into lines, top-to-bottom, each line left-to-right."""
    lines = []
    for w in sorted(words, key=lambda w: (w["top"], w["x0"])):
        if lines and abs(w["top"] - lines[-1][0]["top"]) < LINE_TOL:
            lines[-1].append(w)
        else:
            lines.append([w])
    return [" ".join(x["text"] for x in sorted(l, key=lambda w: w["x0"])) for l in lines]


def extract_grid_page(page):
    """Column-aware text for a semester-grid page, or None if the page isn't one."""
    # 1. Column boundaries = the thin vertical divider lines (drawn as rects).
    dividers = sorted((r["x0"] + r["x1"]) / 2 for r in page.rects
                      if r["width"] < 1.5 and r["height"] > 50)
    if not dividers:
        return None
    n_cols = len(dividers) + 1

    def col_of(w):
        return sum((w["x0"] + w["x1"]) / 2 > d for d in dividers)

    words = page.extract_words()

    # 2. Header row: exactly one single-digit semester number per column, on one line.
    digits = [w for w in words if len(w["text"]) == 1 and w["text"].isdigit()]
    header = None
    for d in digits:
        row = [w for w in digits if abs(w["top"] - d["top"]) < LINE_TOL]
        if len(row) == n_cols and sorted(col_of(w) for w in row) == list(range(n_cols)):
            header = sorted(row, key=col_of)
            break
    if header is None:
        return None
    grid_top = min(w["top"] for w in header)
    header_ids = {id(w) for w in header}

    # 3. Legend starts at the first "(45 CP)"-style word below the header.
    legend_tops = [w["top"] for w in words if LEGEND_WORD.match(w["text"]) and w["top"] > grid_top]
    legend_top = min(legend_tops) - LINE_TOL if legend_tops else page.height + 1

    preamble = [w for w in words if w["top"] < grid_top - LINE_TOL]
    legend = [w for w in words if w["top"] >= legend_top]
    body = [w for w in words
            if grid_top - LINE_TOL <= w["top"] < legend_top and id(w) not in header_ids]

    # "M" marker above a column = mobility window for that semester.
    m_marks = [w for w in preamble if w["text"] == "M"]
    preamble = [w for w in preamble if w["text"] != "M"]
    mobility = [f"Mobility window (M): Semester {header[col_of(m)]['text']}" for m in m_marks]

    # 4. Per column: a box starts at its "<n> CP" line; the lines under it are the module name.
    grid_lines = []
    for c in range(n_cols):
        sem = header[c]["text"]
        boxes = []
        for line in _group_lines([w for w in body if col_of(w) == c]):
            if CP_LINE.match(line):
                boxes.append([line, []])
            elif not boxes:
                return None        # text above the first CP label -> layout not understood
            else:
                boxes[-1][1].append(line)
        for cp, name_lines in boxes:
            if not name_lines:
                return None        # CP label with no module name -> layout not understood
            grid_lines.append(f"Semester {sem}: {' '.join(name_lines)} ({cp})")

    sections = ["\n".join(_group_lines(preamble)),
                "\n".join(mobility + grid_lines),
                "\n".join(_group_lines(legend))]
    text = "\n\n".join(s for s in sections if s)

    # 5. Safety: we only rearranged words - every word on the page must appear in the output.
    norm = lambda t: t.strip("():")
    missing = Counter(norm(w["text"]) for w in words) - Counter(norm(t) for t in text.split())
    if missing:
        return None
    return text


def show(pdf_path):
    """Print GRID/normal for every page of a PDF, plus the new text for grid pages."""
    with pdfplumber.open(os.path.expanduser(pdf_path)) as pdf:
        for i, page in enumerate(pdf.pages, 1):
            result = extract_grid_page(page)
            print(f"--- page {i}: {'GRID' if result else 'normal (fallback)'}")
            if result:
                print(result)


if __name__ == "__main__":
    show(sys.argv[1])



import pdfplumber
from collections import Counter

LINE_TOL = 3      # words closer than this vertically = same line
HEADER_GAP = 15   # max gap (pt) between header lines, and between the header and the first table


def _lines(words):
    lines = []
    for w in sorted(words, key=lambda w: (w["top"], w["x0"])):
        if lines and abs(w["top"] - lines[-1][0]["top"]) < LINE_TOL:
            lines[-1].append(w)
        else:
            lines.append([w])
    return [sorted(l, key=lambda w: w["x0"]) for l in lines]


def _clean(v):
    return " ".join(v.split()) if v else ""


def _ncols(t):
    return max(len(r.cells) for r in t.rows)


def _xc(w):
    return (w["x0"] + w["x1"]) / 2


def _mid(w):
    return (w["top"] + w["bottom"]) / 2


def _find_header(pdf):
    """Column labels = the PDF's own header words above the first table, grouped by x-position."""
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
        if not band:
            return [], None, None
        cols = []
        for j in range(_ncols(ref)):
            cs = [r.cells[j] for r in ref.rows if r.cells[j]]
            if cs:
                cols.append((j, min(c[0] for c in cs), min(c[2] for c in cs)))
        x0, _, x1, _ = ref.bbox
        groups = {}
        for w in band:
            xc = _xc(w)
            if xc < x0:
                key = "L"
            elif xc > x1:
                key = "R"
            else:
                key = min(cols, key=lambda c: 0 if c[1] <= xc <= c[2]
                          else min(abs(xc - c[1]), abs(xc - c[2])))[0]
            groups.setdefault(key, []).append(w)
        labels = []
        for key, ws in groups.items():
            ws.sort(key=lambda w: (w["top"], w["x0"]))
            labels.append({"key": key, "text": " ".join(w["text"] for w in ws),
                           "xc": sum(_xc(w) for w in ws) / len(ws)})
        labels.sort(key=lambda l: l["xc"])
        band_y = (min(w["top"] for w in band), max(w["bottom"] for w in band))
        return labels, page.page_number, band_y
    return [], None, None


def _cell_label(labels, x0, x1):
    hits = [l for l in labels if l["key"] not in ("L", "R") and x0 - 1 <= l["xc"] <= x1 + 1]
    return hits[0]["text"] if len(hits) == 1 else None      # spans several columns -> no label


def _side_label(labels, side):
    hits = [l for l in labels if l["key"] == side]
    return hits[0]["text"] if len(hits) == 1 else None


def _render_row(vals, cells, side_words, labels):
    parts = []

    def add_side(s):
        ws = side_words.get(s)
        if ws:
            text = " ".join(w["text"] for line in _lines(ws) for w in line)
            lab = _side_label(labels, s)
            parts.append(f"{lab}: {text}" if lab else text)

    add_side("L")
    for v, c in zip(vals, cells):
        v = _clean(v)
        if v and c:
            lab = _cell_label(labels, c[0], c[2])
            parts.append(f"{lab}: {v}" if lab else v)
    add_side("R")
    return "; ".join(parts)


def extract_structured_pdf(path):
    """Read-only. One block per module (module row + its course/assessment rows)."""
    with pdfplumber.open(path) as pdf:
        labels, header_page, band_y = _find_header(pdf)
        first_lines = (pdf.pages[0].extract_text() or "").splitlines()
        context = " | ".join(_clean(l) for l in first_lines[:2])
        all_tables = {p.page_number: sorted(p.find_tables(), key=lambda t: t.bbox[1]) for p in pdf.pages}
        widest = max((_ncols(t) for ts in all_tables.values() for t in ts), default=0)
        min_cols = max(5, widest - 2)

        res = {"labels": labels, "header_page": header_page, "context": context,
               "groups": [], "prose": [], "fallback_pages": [], "missing": {}}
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

            for t in tables:
                vals, rows = t.extract(), t.rows
                tx0, ttop, tx1, tbot = t.bbox
                in_zone = [w for w in words if ttop - 1 <= _mid(w) <= tbot + 1]
                produced = []
                nonempty = [_clean(v) for r in vals for v in r if _clean(v)]

                if len(vals) == 1 and len(nonempty) == 1:        # section title, e.g. "1. Semester (Wi)"
                    section, group = nonempty[0], None
                    produced.append(section)
                else:
                    tops = [min(c[1] for c in r.cells if c) for r in rows]
                    spans = [(tops[i], tops[i + 1] if i + 1 < len(tops) else tbot + 1)
                             for i in range(len(tops))]
                    side_words = {}
                    for w in in_zone:                               # module code (left) / language (right)
                        if tx0 <= _xc(w) <= tx1:
                            continue
                        i = next((i for i, (a, b) in enumerate(spans) if a - 1 <= _mid(w) < b), 0)
                        side_words.setdefault(i, {}).setdefault("L" if _xc(w) < tx0 else "R", []).append(w)
                    for i, (v, r) in enumerate(zip(vals, rows)):
                        line = _render_row(v, r.cells, side_words.get(i, {}), labels)
                        if not line:
                            continue
                        head = _clean(v[0]) if v else ""
                        if head or group is None:                   # filled first cell = new module
                            group = {"module_group": head or None, "section": section,
                                     "page_start": pno, "page_end": pno, "lines": []}
                            res["groups"].append(group)
                        group["lines"].append(line)
                        group["page_end"] = pno
                        produced.append(line)

                # safety: we only rearranged - every word in this table's band must be in the output
                norm = lambda s: s.strip("();:,")
                missing = (Counter(norm(w["text"]) for w in in_zone)
                           - Counter(norm(x) for x in " ".join(produced).split()))
                if missing:
                    res["missing"].setdefault(pno, Counter()).update(missing)

            def outside(o):
                if o.get("object_type") != "char":
                    return True
                m = (o["top"] + o["bottom"]) / 2
                return not any(a - 1 <= m <= b + 1 for a, b in zones)

            prose = (page.filter(outside).extract_text() or "").strip()
            if prose:
                res["prose"].append({"page": pno, "section": section, "text": prose})
    return res


def show_structured(path):
    r = extract_structured_pdf(path)
    print(f"HEADER LABELS (from page {r['header_page']}):")
    for l in r["labels"]:
        print(f"  column {l['key']!s:>2}  x={l['xc']:.0f}  ->  {l['text']}")
    print("PAGES LEFT TO THE OLD EXTRACTION:", r["fallback_pages"])
    if r["missing"]:
        print("!!! WORDS MISSING FROM THE OUTPUT (not safe yet):")
        for p, c in r["missing"].items():
            print(f"  page {p}: {dict(c)}")
    for g in r["groups"]:
        print("=" * 80)
        print(f"[table_module_group | module_group={g['module_group']!r} | "
              f"section={g['section']!r} | pages {g['page_start']}-{g['page_end']}]")
        print(r["context"])
        if g["section"]:
            print(g["section"])
        print("\n".join(g["lines"]))
    for p in r["prose"]:
        print("=" * 80)
        print(f"[prose | page {p['page']} | section={p['section']!r}]")
        print(p["text"])


import unicodedata
from collections import Counter

import pdfplumber

LINE_TOL = 3      # words closer than this vertically = same line
HEADER_GAP = 15   # max gap (pt) between header lines, and between the header and the first table
BLOCK_GAP = 6     # vertical gap (pt) that separates two blocks of loose words in one column


def _clean(v):
    if not v:
        return ""
    v = "".join(ch for ch in v if unicodedata.category(ch) != "Cf")   # drop invisible format chars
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


def extract_structured_pdf(path):
    """Read-only. One block per module (module row + its course/assessment rows)."""
    with pdfplumber.open(path) as pdf:
        refcols, header_page, band_y, title_key = _find_header(pdf)
        first_lines = (pdf.pages[0].extract_text() or "").splitlines()
        context = " | ".join(_clean(l) for l in first_lines[:2])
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

            prose_words = [w for w in words if not any(a - 1 <= _mid(w) <= b + 1 for a, b in zones)]
            for line in _lines(prose_words):
                sec = start_section
                for top_s, s in page_sections:
                    if top_s <= line[0]["top"]:
                        sec = s
                text = _clean(" ".join(w["text"] for w in line))
                if not text:
                    continue
                last = res["prose"][-1] if res["prose"] else None
                if last and last["page"] == pno and last["section"] == sec:
                    last["text"] += "\n" + text
                else:
                    res["prose"].append({"page": pno, "section": sec, "text": text})
    return res


def show_structured(path):
    r = extract_structured_pdf(path)
    print(f"COLUMN LABELS (from the header on page {r['header_page']}):")
    for k, c in r["refcols"].items():
        if c.get("label"):
            print(f"  {k!s:>2}  ->  {c['label']}")
    print("PAGES LEFT TO THE OLD EXTRACTION:", r["fallback_pages"])
    if r["missing"]:
        print("!!! WORDS MISSING FROM THE OUTPUT (not safe yet):")
        for p, c in r["missing"].items():
            print(f"  page {p}: {dict(c)}")
    for g in r["groups"]:
        print("=" * 80)
        print(f"[table_module_group | module_group={g['module_group']!r} | "
              f"section={g['section']!r} | pages {g['page_start']}-{g['page_end']}]")
        print(r["context"])
        if g["section"]:
            print(g["section"])
        print("\n".join(g["lines"]))
    for p in r["prose"]:
        print("=" * 80)
        print(f"[prose | page {p['page']} | section={p['section']!r}]")
        print(p["text"])
