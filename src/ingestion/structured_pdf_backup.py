"""Structure-aware extraction for table-based module PDFs (study plans, FPO regulations).

Unlike web_loader._extract_text_from_pdf's "Row: Col=Val" flattening - which zips a
table's cells against rows[0] BY LIST INDEX - this module matches each cell to its real
header by X-POSITION. pdfplumber's own column-index assignment shifts row to row
whenever a cell is visually merged: a continuation row's populated columns land at
different list indices than a course row's, and a wide merged cell can swallow several
real columns into one list slot. See the diagnosis this implements: on
NATLP_MA_1F_Svp.pdf, list-index zipping turns the first course row's own values into
fake header names (module/course/convenor become the "header" for the CP/Sem/Type
columns); on the FPO PDF's Wahlpflichtmodule table, a merged "gemaess FPO ..." cell
swallows three real columns (SWS/Voraussetzungen/Modulpruefung) into one list slot.
"""

import logging
from collections import Counter
from dataclasses import dataclass, field

from src.ingestion.web_loader import extract_grid_page

logger = logging.getLogger(__name__)

# How far above a table's top edge to look for a prose (non-table) header line.
_HEADER_SEARCH_MARGIN = 40
# A cell/word is confidently assigned to a column if it overlaps that column's
# x-range by at least this fraction of the shorter of the two ranges' widths.
_OVERLAP_THRESHOLD = 0.5
_LINE_TOL = 3


def _group_lines_of_words(words):
    """Groups words into visual lines, top-to-bottom, each line left-to-right."""
    lines = []
    for w in sorted(words, key=lambda w: (w["top"], w["x0"])):
        if lines and abs(w["top"] - lines[-1][0]["top"]) < _LINE_TOL:
            lines[-1].append(w)
        else:
            lines.append([w])
    return lines


def _overlap_fraction(a, b):
    """Fraction of the shorter range [a] or [b] that the two (x0, x1) ranges share."""
    lo, hi = max(a[0], b[0]), min(a[1], b[1])
    if hi <= lo:
        return 0.0
    shorter = min(a[1] - a[0], b[1] - b[0])
    return (hi - lo) / shorter if shorter > 0 else 0.0


def _reference_column_bounds(bbox_rows):
    """Column x-ranges for a table, taken from the single row with the most populated
    (non-merged) cells - the row least likely to itself contain a merge. Mixing bounds
    in from different rows per column (e.g. taking whichever row first has a cell at
    index 4) pulls in a merged row's abnormally wide cell as if it were column 4's
    normal range, which then falsely overlaps every real column and makes every row
    look ambiguous. Returns {col_idx: (x0, x1)}."""
    best_row = max(bbox_rows, key=lambda row: sum(1 for c in row if c is not None), default=[])
    return {ci: (cell[0], cell[2]) for ci, cell in enumerate(best_row) if cell is not None}


def _row_fully_populated(values):
    return len(values) > 0 and all(v not in (None, "") for v in values)


def _in_any_bbox(word, bboxes):
    return any(bbox[0] <= word["x0"] and word["x1"] <= bbox[2]
               and bbox[1] <= word["top"] and word["bottom"] <= bbox[3] for bbox in bboxes)


def _header_from_prose(page, table_top, bounds, exclude_bboxes):
    """The real header is plain text above the table, not a table row at all (true for
    the Svp PDF's module tables). Matches header words to table columns by x-position -
    the header's own text lines don't share the table's column grid, they're just
    words positioned on the page.

    exclude_bboxes must cover every OTHER table on the page (e.g. the semester-divider
    row sitting just above this one, or the previous module's trailing rows) - without
    excluding them, the search margin glues their text onto the header, since a
    divider label spans the full page width and coincidentally overlaps real columns.
    """
    bottom_limit = max(0.0, table_top - _HEADER_SEARCH_MARGIN)
    words = [
        w for w in page.extract_words()
        if bottom_limit <= w["top"] < table_top and not _in_any_bbox(w, exclude_bboxes)
    ]
    if not words:
        return None

    header = {}
    for line in _group_lines_of_words(words):
        for w in line:
            word_range = (w["x0"], w["x1"])
            best_ci, best_frac = None, 0.0
            for ci, col_range in bounds.items():
                frac = _overlap_fraction(word_range, col_range)
                if frac > best_frac:
                    best_ci, best_frac = ci, frac
            if best_ci is not None and best_frac >= _OVERLAP_THRESHOLD:
                header[best_ci] = f"{header[best_ci]} {w['text']}" if best_ci in header else w["text"]
    return header or None


@dataclass
class _ShapeState:
    """Per-column-count state carried across tables/pages within one PDF, so a table
    that continues without its own header can reuse the last real one seen (only for
    a table with the same column count), and forward-fill continues seamlessly across
    the page break that split one logical table in two."""

    header: dict | None = None
    bounds: dict = field(default_factory=dict)
    fillable: set = field(default_factory=set)
    # ci -> last non-None value seen in a "fillable" column, reset whenever a fresh
    # module row starts (see _fillable_columns for why only some columns fill).
    ffill: dict = field(default_factory=dict)


def _fillable_columns(bbox_rows):
    """A column is 'fillable' (its None cells may inherit the value from the row
    above, within the same module) only if its cells structurally tend to span
    multiple sub-rows - e.g. a module-name or convenor cell drawn as one tall box
    covering several course rows. A column whose own cells are always a single row
    tall (course type, weekly hours, course title) is never filled: a None there
    means the row genuinely has none of its own, not that it inherited one. Both
    patterns can have a cell boundary that exactly touches the next row's top, so
    this is decided by the column's typical cell HEIGHT, not by bbox adjacency."""
    heights_by_col = {}
    for row in bbox_rows:
        for ci, cell in enumerate(row):
            if cell is None:
                continue
            heights_by_col.setdefault(ci, []).append(cell[3] - cell[1])
    all_heights = [h for hs in heights_by_col.values() for h in hs]
    if not all_heights:
        return set()
    threshold = min(all_heights) * 1.5
    return {ci for ci, hs in heights_by_col.items() if max(hs) > threshold}


def _assign_row(values, bbox_row, header, bounds):
    """Maps one row's populated cells to header labels by x-overlap against the
    table's reference column bounds. Returns (assigned_dict, ok) - ok is False if any
    populated cell's bbox overlaps more than one (or zero) reference columns with
    confidence, meaning the row can't be keyed without risking a wrong pairing."""
    assigned = {}
    for ci, val in enumerate(values):
        if val in (None, ""):
            continue
        cell_bbox = bbox_row[ci] if ci < len(bbox_row) else None
        if cell_bbox is None:
            # No distinct cell at this index (came from forward-fill, or the table
            # never draws a boundary here) - trust the column index directly, since
            # forward-fill only ever copies a value into the same index it was read
            # from.
            assigned[header.get(ci, f"col{ci}")] = val
            continue
        cell_range = (cell_bbox[0], cell_bbox[2])
        overlapping = [
            h_ci for h_ci, col_range in bounds.items()
            if _overlap_fraction(cell_range, col_range) >= _OVERLAP_THRESHOLD
        ]
        if len(overlapping) != 1:
            return assigned, False
        assigned[header.get(overlapping[0], f"col{overlapping[0]}")] = val
    return assigned, True


def _process_table(page, table, state_by_shape, other_table_bboxes=()):
    """Extracts one pdfplumber Table into a list of entries, each either:
    - {"kind": "label", "text": ..., "top": ..., "bottom": ...}       (section heading)
    - {"kind": "row", "fields": {header: value, ...}, "group_start": bool,
       "top": ..., "bottom": ...}                                     (keyed row)
    - {"kind": "row_unkeyed", "values": [...], "group_start": bool,
       "top": ..., "bottom": ...}                                     (fail-closed row)
    Returns (entries, table_bounds) or (None, None) if no header could ever be
    determined for this table (fail closed at the whole-table level).
    """
    extracted = table.extract()
    bbox_rows = [row.cells for row in table.rows]
    if not extracted:
        return None, None

    n_cols = max(len(r) for r in extracted)
    populated_cols = {ci for row in extracted for ci, v in enumerate(row) if v not in (None, "")}
    if len(populated_cols) < 2:
        # Fewer than 2 columns ever actually carry a value: this is a paragraph
        # wrapped across "rows" or a single section-divider label, not a data table
        # (pdfplumber's line-based detection hallucinates these - see web_loader's
        # _MIN_TABLE_COLUMNS gate for the same issue on plain narrative pages). The
        # caller treats a None return as "not a table".
        return None, None
    ref_bounds = _reference_column_bounds(bbox_rows)

    state = state_by_shape.setdefault(n_cols, _ShapeState())

    header_is_row0 = _row_fully_populated(extracted[0])
    if header_is_row0:
        header = {ci: extracted[0][ci].strip() for ci in range(len(extracted[0])) if ci in ref_bounds}
        data_start = 1
        fresh = True
    else:
        header = _header_from_prose(page, table.bbox[1], ref_bounds, other_table_bboxes)
        data_start = 0
        fresh = header is not None
        if header is None:
            header = state.header

    force_unkeyed = header is None
    if force_unkeyed:
        header = {}

    if fresh:
        state.header = header
        state.bounds = ref_bounds
        state.fillable = _fillable_columns(bbox_rows)
        state.ffill = {}
    bounds = state.bounds or ref_bounds
    fillable = state.fillable
    ffill_state = state.ffill

    entries = []
    for raw_row, bbox_row in zip(extracted[data_start:], bbox_rows[data_start:]):
        row_top = next((b[1] for b in bbox_row if b is not None), table.bbox[1])
        row_bottom = next((b[3] for b in bbox_row if b is not None), table.bbox[3])

        is_label_row = raw_row[0] not in (None, "") and all(
            v in (None, "") for i, v in enumerate(raw_row) if i != 0
        )
        if is_label_row:
            entries.append({"kind": "label", "text": raw_row[0], "top": row_top, "bottom": row_bottom})
            continue

        group_start = raw_row[0] not in (None, "")
        if group_start:
            ffill_state.clear()  # fresh module - never inherit the previous one's values

        filled = list(raw_row)
        for ci in range(len(filled)):
            if ci not in fillable:
                continue
            if filled[ci] is None:
                if ci in ffill_state:
                    filled[ci] = ffill_state[ci]
            else:
                ffill_state[ci] = filled[ci]

        assigned, ok = (({}, False) if force_unkeyed else _assign_row(filled, bbox_row, header, bounds))
        if ok:
            entries.append({
                "kind": "row", "fields": assigned, "group_start": group_start,
                "top": row_top, "bottom": row_bottom,
            })
        else:
            values = [v for v in filled if v not in (None, "")]
            entries.append({
                "kind": "row_unkeyed", "values": values, "group_start": group_start,
                "top": row_top, "bottom": row_bottom,
            })

    return entries, {"x0": table.bbox[0], "x1": table.bbox[2]}


def _words_outside(words, bboxes, tol=0.5):
    def inside(w):
        return any(
            bbox[0] - tol <= w["x0"] and w["x1"] <= bbox[2] + tol
            and bbox[1] - tol <= w["top"] and w["bottom"] <= bbox[3] + tol
            for bbox in bboxes
        )
    return [w for w in words if not inside(w)]


def _detach_side_text(words, row_top, row_bottom, table_x0, table_x1, tol=2.0):
    """Off-table words on the same visual row-band as a module's first row, split by
    which side of the table they sit on - a module code sits left of the Svp table
    grid, a language value sits right of it (see the Step 0 diagnosis: both are
    printed outside the table's own column boundaries entirely, so they never appear
    as table cells at all)."""
    left, right, consumed = [], [], []
    for w in words:
        if not (row_top - tol <= w["top"] < row_bottom + tol):
            continue
        if w["x1"] <= table_x0 + tol:
            left.append(w)
            consumed.append(w)
        elif w["x0"] >= table_x1 - tol:
            right.append(w)
            consumed.append(w)

    def join(ws):
        return " ".join(w["text"] for line in _group_lines_of_words(ws) for w in line) if ws else None

    return join(left), join(right), consumed


def extract_structured_page(page, state_by_shape, page_number):
    """Extracts one page into a page-level result:
    - {"kind": "grid", "text": ..., "page": ...} for a semester-grid page (delegates
      to web_loader.extract_grid_page - never reimplemented here).
    - {"kind": "structured", "entries": [...], "prose": "...", "page": ...} for a
      table-based page. `entries` is a flat, reading-order (top-to-bottom) list of:
        {"type": "module_row", "keyed": bool, "fields" or "values", "group_start",
         "page", "top", "bottom"}
        {"type": "label", "text": ..., "page", "top", "bottom"}    (section heading)
        {"type": "note", "text": ..., "page", "top", "bottom"}     (a pdfplumber
            "table" that turned out to be a wrapped paragraph, not real data - kept
            verbatim rather than dropped)
    """
    grid_text = extract_grid_page(page)
    if grid_text is not None:
        return {"kind": "grid", "text": grid_text, "page": page_number}

    tables = page.find_tables()
    all_bboxes = [t.bbox for t in tables]
    all_words = page.extract_words()
    off_table_words = _words_outside(all_words, all_bboxes)

    entries = []
    consumed_ids = set()

    for ti, table in enumerate(tables):
        other_bboxes = [b for j, b in enumerate(all_bboxes) if j != ti]
        result, table_bounds = _process_table(page, table, state_by_shape, other_bboxes)
        if result is None:
            note_text = (page.within_bbox(table.bbox, strict=False).extract_text() or "").strip()
            if note_text:
                entries.append({
                    "type": "note", "text": note_text, "page": page_number,
                    "top": table.bbox[1], "bottom": table.bbox[3],
                })
            continue

        for row in result:
            if row["kind"] == "label":
                entries.append({
                    "type": "label", "text": row["text"], "page": page_number,
                    "top": row["top"], "bottom": row["bottom"],
                })
                continue

            entry = {
                "type": "module_row", "keyed": row["kind"] == "row",
                "group_start": row["group_start"], "page": page_number,
                "top": row["top"], "bottom": row["bottom"],
            }
            entry["fields"] = dict(row["fields"]) if row["kind"] == "row" else None
            entry["values"] = list(row["values"]) if row["kind"] == "row_unkeyed" else None

            if row["group_start"]:
                left, right, used = _detach_side_text(
                    off_table_words, row["top"], row["bottom"],
                    table_bounds["x0"], table_bounds["x1"],
                )
                if left:
                    if entry["keyed"]:
                        entry["fields"]["Module code"] = left
                    else:
                        entry["values"].insert(0, left)
                if right:
                    if entry["keyed"]:
                        entry["fields"]["Language"] = right
                    else:
                        entry["values"].append(right)
                consumed_ids.update(id(w) for w in used)

            entries.append(entry)

    entries.sort(key=lambda e: e["top"])

    prose_words = [w for w in off_table_words if id(w) not in consumed_ids]
    prose = "\n".join(" ".join(w["text"] for w in line) for line in _group_lines_of_words(prose_words))

    return {"kind": "structured", "entries": entries, "prose": prose, "page": page_number}


def _normalize_word(text):
    return text.strip("():;,.„“”")


def check_word_conservation(page, produced_texts):
    """Every word pdfplumber extracted from the page must appear somewhere in the
    structured output (ignoring punctuation/quote/bullet trimming and repeat counts -
    a header repeated in every chunk of a split module group is expected). Returns
    False if anything was dropped, so the caller can fall back to the flat extractor
    for this page and log it, rather than silently lose content."""
    source_words = Counter(
        _normalize_word(w["text"]) for w in page.extract_words() if _normalize_word(w["text"])
    )
    produced_words = Counter()
    for text in produced_texts:
        for token in text.split():
            norm = _normalize_word(token)
            if norm:
                produced_words[norm] += 1

    missing = source_words - produced_words
    if missing:
        logger.warning("structured_pdf: word conservation failed on page, missing=%s", dict(missing))
        return False
    return True
