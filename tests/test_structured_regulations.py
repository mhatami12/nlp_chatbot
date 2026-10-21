from pathlib import Path

import pytest

from src.ingestion.structured_regulations import (
    _cell,
    _label,
    _paragraphs,
    build_regulation_chunks,
    join_hyphenated,
)

FPO_PDF = Path(__file__).resolve().parent.parent / "logs" / "fpo.pdf"   # local copy, not in git


def test_join_hyphenated_joins_line_end_hyphens():
    assert join_hyphenated(["für den Masterstudien-", "gang „Natural Language Processing“"]) == [
        "für den Masterstudiengang „Natural Language Processing“"]
    assert join_hyphenated(["von einer Prü-", "ferin oder einem Prüfer"]) == ["von einer Prüferin oder einem Prüfer"]


def test_join_hyphenated_keeps_hyphen_before_conjunction_and_capital():
    assert join_hyphenated(["(Pflicht-", "und Wahlpflichtveranstaltungen)"]) == ["(Pflicht- und Wahlpflichtveranstaltungen)"]
    assert join_hyphenated(["Universität Trier -", "Amtliche Bekanntmachungen"]) == [
        "Universität Trier -", "Amtliche Bekanntmachungen"]


def test_table_cells_and_labels():
    assert _cell("Informationsvisualisie-\nrung") == "Informationsvisualisierung"
    assert _cell("Semantische Technolo-\ngien") == "Semantische Technologien"
    assert _label("Sem.1") == "Sem."
    assert _label("Voraussetzungen2") == "Voraussetzungen"
    assert _label("LP") == "LP"


def test_paragraphs_split_at_numbered_subparagraphs_but_not_dates():
    lines = ["(1) Diese Ordnung tritt", "in Kraft.", "(2) Gleichzeitig treten die Ordnung vom",
             "21. Oktober 2013 außer Kraft.", "a) erster Punkt", "b) zweiter Punkt"]
    assert _paragraphs(lines) == ["(1) Diese Ordnung tritt in Kraft.",
                                  "(2) Gleichzeitig treten die Ordnung vom 21. Oktober 2013 außer Kraft.",
                                  "a) erster Punkt", "b) zweiter Punkt"]


@pytest.mark.skipif(not FPO_PDF.exists(), reason="logs/fpo.pdf not downloaded")
def test_fpo_pdf_structured_chunks():
    chunks = build_regulation_chunks(str(FPO_PDF))
    texts = [t for t, _ in chunks]
    assert all(len(t) <= 1000 for t in texts)
    assert not any("Row:" in t or "Prü- ferin" in t or "Se- mester" in t for t in texts)
    modules = {m["module_group"]: t for t, m in chunks if m["content_type"] == "annex_module"}
    assert len(modules) == 17
    assert "Informationsvisualisierung" in modules
    assert "Sem.: 1 oder 3" in modules["Applied Linguistics"]
    assert "SWS, Voraussetzungen, Modulprüfung: gemäß FPO Data Science (M.Sc., 1F)" in modules["Elements of Statistics"]
    sections = [m.get("section") for _, m in chunks if m["content_type"] == "regulation_section"]
    assert "§ 10 Masterarbeit" in sections
    assert any("Das Mobilitätsfenster liegt im 3. Semester, ein Auslandsaufenthalt" in t for t in texts)
