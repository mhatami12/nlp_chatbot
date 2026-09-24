import re

from src.config import settings

_FEE_EVALUATION_AMOUNT_PATTERN = re.compile(r"evaluation fee of\s+(\d+)\s*euro", re.IGNORECASE)
_FEE_EVALUATION_ONCE_PATTERN = re.compile(r"evaluation fee is charged only once", re.IGNORECASE)
_FEE_APPLICATION_NONE_PATTERN = re.compile(
    r"is there an application fee\?\s*no,\s*trier university does not ask for an application fee",
    re.IGNORECASE,
)

_IELTS_SCORE_PATTERN = re.compile(r"IELTS[^.\n]*?at least\s+([\d.]+)\s+points", re.IGNORECASE)
_TOEFL_SCORE_PATTERN = re.compile(
    # Raw source pages join all three scores with "or" ("...(computer based) or 550
    # points..."); the already-synthesized chunk (see extract_english_proficiency_facts
    # below) instead uses a comma-separated list style ("...(computer-based), 550
    # points..., or 80..."). extract_toefl_mention() runs this same pattern against
    # both raw pages and already-retrieved chunks, so both separator styles must match.
    r"TOEFL[^.\n]*?at least\s+(\d+)\s+points\s*\(computer[- ]based\)[,]?\s*(?:or\s+)?(\d+)\s+points"
    r"\s*\(paper[- ]based\)[,]?\s*or\s+(\d+)\s+points\s*\(internet[- ]based\)",
    re.IGNORECASE,
)
_CEF_LEVEL_PATTERN = re.compile(r"equivalent to\s+([A-C][12])\s+of the CEF", re.IGNORECASE)

# The proof-of-English-proficiency page states its validity window, its two
# score-report caveats, and its exemptions list in sentences separate from the
# IELTS/TOEFL/CEF ones above - each pattern here is scoped to exactly the one
# sentence, kept independent so a page missing one of these (e.g. no exemptions
# section) still lets the others through rather than failing the whole batch.
_PROFICIENCY_VALIDITY_PATTERN = re.compile(
    r"test must have been taken within the last\s+(\w+)\s+years", re.IGNORECASE
)
# Wildcards (`.{0,N}`) stand in for the quote glyph around the term - source pages
# inconsistently use straight or curly quotes, and matching on the surrounding
# words rather than a specific quote character keeps this working either way.
_SCORE_REPORT_NOT_SUFFICIENT_PATTERN = re.compile(
    r"Test Taker Score Report.{0,5}is not sufficient as proof of the score", re.IGNORECASE
)
_TOEFL_VALID_REPORT_REQUIRED_PATTERN = re.compile(
    r"valid.{0,3}Test Results Report.{0,3}directly from TOEFL,?\s*enrolment is not possible",
    re.IGNORECASE,
)
_NATIVE_SPEAKER_COUNTRIES_PATTERN = re.compile(
    r"Native speaker coming from\s+(.+?)(?=\s*Two years of full time study|\.|$)",
    re.IGNORECASE,
)
_TWO_YEARS_STUDY_COUNTRIES_PATTERN = re.compile(
    r"Two years of full time study in an English taught program,?\s*"
    r"undertaken within the past two years,?\s*in one of these countries:\s*(.+?)\.",
    re.IGNORECASE,
)
_ABITUR_EXEMPTION_PATTERN = re.compile(
    r"At least\s+(\d+)\s+school years of English in secondary education and at least\s+"
    r"(\d+)\s+points in English at .Abitur. level \(only Germany and Luxembourg\)",
    re.IGNORECASE,
)

# Sentences scoped to one narrow applicant subgroup that source pages state right next
# to general "how do I apply" text, with nothing marking the boundary. Left in place,
# paragraph chunking glues them to the general instructions and the model presents them
# as if they applied to every applicant (observed: "How can I apply?" answers opening
# with the India-only callout). Matched by audience so callouts for other subgroups
# (Pakistan, China, Vietnam, ...) can be added the same way if the same bleed shows up.
#
# The source pages phrase this callout inconsistently - "applicants who completed the
# Bachelor in India", "applicants with a Bachelor from India", "your Bachelor course in
# India" - so rather than enumerate every lead-in phrase, match the whole sentence that
# mentions both "Bachelor" and "India" together.
_AUDIENCE_SPECIFIC_PATTERNS = {
    "india": re.compile(
        r"[^.\n]*\bBachelor\b[^.\n]*\bIndia\b[^.\n]*\.?",
        re.IGNORECASE,
    ),
}


def extract_fee_facts(documents: list[dict]) -> str | None:
    """Scans across all crawled documents for the evaluation-fee amount and the
    application-fee/evaluation-fee distinction - which live on two different source
    pages - and synthesizes ONE combined chunk stating both facts together in the same
    sentence. This is deliberately one fused chunk rather than two independently
    rankable ones: retrieval has been observed to rank the two facts separately, and a
    user question can end up with only the "no application fee" half of the picture
    while the €70 evaluation-fee half quietly misses the retrieval cutoff.

    Fails closed: returns None unless BOTH facts are actually found somewhere in the
    combined document text, so this never fabricates a number or claim that isn't in
    the source.
    """
    combined = re.sub(r"\s+", " ", " ".join(doc.get("text", "") for doc in documents))

    amount_match = _FEE_EVALUATION_AMOUNT_PATTERN.search(combined)
    no_application_fee = _FEE_APPLICATION_NONE_PATTERN.search(combined)
    if not amount_match or not no_application_fee:
        return None

    amount = amount_match.group(1)
    facts = [
        "Trier University does not charge a general application fee - there is no fee to "
        "submit an application.",
        f"However, a separate one-time evaluation fee of {amount} Euro applies when the "
        "admissions office has to check formal entrance requirements or evaluate "
        "international certificates and diplomas.",
    ]
    if _FEE_EVALUATION_ONCE_PATTERN.search(combined):
        facts.append(
            f"This {amount} Euro evaluation fee is charged only once, even if you apply "
            "to more than one programme."
        )
    return " ".join(facts)


def find_evaluation_fee_source(documents: list[dict]) -> dict | None:
    """Returns the document whose text contains the evaluation-fee amount, so the
    combined fee-facts chunk synthesized by extract_fee_facts() can be attributed to a
    real source page instead of an invented one."""
    for doc in documents:
        if _FEE_EVALUATION_AMOUNT_PATTERN.search(re.sub(r"\s+", " ", doc.get("text", ""))):
            return doc
    return None


_PROGRAM_DURATION_PATTERN = re.compile(r"Length of study:\s*(\d+)\s*semesters?", re.IGNORECASE)
_NLP_PROGRAM_TITLE_PATTERN = re.compile(r"Natural Language Processing\s*\(Master\)", re.IGNORECASE)


def _find_nlp_program_duration(documents: list[dict]) -> str | None:
    """Finds the semester count from the specific NLP program page, not just any
    "Length of study:" match in the crawled corpus - other English-taught Master's
    programmes are crawled too and state their own (different) semester counts, so a
    single regex over all documents combined could silently attribute the wrong
    program's duration to this one.
    """
    for doc in documents:
        normalized = re.sub(r"\s+", " ", doc.get("text", ""))
        if not _NLP_PROGRAM_TITLE_PATTERN.search(normalized):
            continue
        match = _PROGRAM_DURATION_PATTERN.search(normalized)
        if match:
            return match.group(1)
    return None


def find_program_duration_source(documents: list[dict]) -> dict | None:
    """Returns the document whose text is the NLP program page itself, so the
    combined duration-facts chunk synthesized by extract_program_duration_facts() can
    be attributed to a real source page instead of an invented one."""
    for doc in documents:
        if _NLP_PROGRAM_TITLE_PATTERN.search(re.sub(r"\s+", " ", doc.get("text", ""))):
            return doc
    return None


def extract_program_duration_facts(documents: list[dict]) -> str | None:
    """Scans across all crawled documents for the NLP program's semester count (on its
    own program page) and the three module-category LP totals (on the FPO ordinance
    PDF - see extract_module_list_facts's header patterns, reused directly here rather
    than re-parsed) and synthesizes ONE combined chunk stating both facts together.
    Mirrors extract_fee_facts's rationale: the two facts live on different pages, and
    retrieval has been observed to surface the wrong stand-alone number (e.g.
    misreading a "3. Semester" *course-timing* label as the *program's* duration) when
    the actual "Length of study: 4 semester" chunk doesn't make a given query's
    retrieved set at all.

    Fails closed: returns None unless the program-specific duration AND all three LP
    category headers (Pflichtmodule, Wahlpflichtmodule, Wahlmodule) are independently
    found in raw source text - never derived from another extractor's already-
    synthesized output, so a wording change there can't silently break the
    verification here into producing a wrong or fabricated total.
    """
    duration = _find_nlp_program_duration(documents)
    if duration is None:
        return None

    combined = re.sub(r"\s+", " ", " ".join(doc.get("text", "") for doc in documents))
    pflicht_match = _PFLICHTMODULE_HEADER_PATTERN.search(combined)
    wahlpflicht_match = _WAHLPFLICHTMODULE_HEADER_PATTERN.search(combined)
    wahlmodule_match = _WAHLMODULE_HEADER_PATTERN.search(combined)
    if not (pflicht_match and wahlpflicht_match and wahlmodule_match):
        return None

    pflicht_lp = int(pflicht_match.group(1))
    wahlpflicht_lp = int(wahlpflicht_match.group(1))
    wahlmodule_lp = int(wahlmodule_match.group(1))
    total_lp = pflicht_lp + wahlpflicht_lp + wahlmodule_lp

    return (
        f"The Natural Language Processing M.Sc. programme has a standard length of "
        f"study of {duration} semester, totaling {total_lp} LP (credit points) overall: "
        f"Pflichtmodule {pflicht_lp} LP, Wahlpflichtmodule {wahlpflicht_lp} LP, and "
        f"Wahlmodule {wahlmodule_lp} LP."
    )


def extract_toefl_mention(text: str) -> str | None:
    """Pulls just the TOEFL score sentence out of a chunk of text, if present.

    Used as a targeted patch for the observed failure mode where the model lists
    IELTS/UNIcert/CAE from a 4-item context sentence but drops TOEFL (the last item)
    unless the question names it explicitly - the fact is in context, retrieval isn't
    at fault, this recovers it without fabricating a number that isn't in the source.
    """
    match = _TOEFL_SCORE_PATTERN.search(re.sub(r"\s+", " ", text))
    if not match:
        return None
    computer, paper, internet = match.group(1), match.group(2), match.group(3)
    return (
        f"TOEFL: at least {computer} points (computer-based), {paper} points "
        f"(paper-based), or {internet} points (internet-based)."
    )


def extract_english_proficiency_facts(text: str) -> str | None:
    """Scans raw source text for the English-proficiency requirements page and
    synthesizes one clean, self-contained chunk listing every accepted test together
    with its exact score threshold, the test's validity window, both score-report
    caveats, and the full exemptions list - normal paragraph chunking fragments all
    of this across separate chunks (one page produces 7 distinct non-redundant
    fact-fragments; see the retrieval investigation this extends), and top-k
    retrieval only ever has room for 3-4 of them, so whichever fragment loses out
    varies from query to query. Originally this only covered the 4 tests + CEF
    level, which is why a `?` was still landing without the exemptions/validity/
    score-report facts even though they were correctly categorized and retrievable
    on their own - they just couldn't all fit in the same top-k pull as the tests.
    Folding every fact into the one synthesized chunk removes that capacity
    contention entirely, mirroring extract_fee_facts's rationale for its own
    multi-fact page.

    Fails closed at two levels: the whole chunk returns None unless both the IELTS
    and TOEFL score patterns are found (unchanged from before), and each of the
    newly added facts (validity window, the two score-report caveats, the three
    exemption conditions) is independently gated on its own pattern actually
    matching `text` - a page with the tests but no exemptions section still
    produces a valid (shorter) chunk rather than fabricating an exemptions list
    that isn't there.
    """
    normalized = re.sub(r"\s+", " ", text)

    ielts_match = _IELTS_SCORE_PATTERN.search(normalized)
    toefl_match = _TOEFL_SCORE_PATTERN.search(normalized)
    if not ielts_match or not toefl_match:
        return None

    cef_match = _CEF_LEVEL_PATTERN.search(normalized)
    lowered = normalized.lower()
    has_unicert = "unicert iii" in lowered
    has_cae = "cambridge certificate in advanced english" in lowered

    intro = "Accepted proof of English language proficiency for ETM applicants:"
    if cef_match:
        intro += f" applicants must prove proficiency at a level equivalent to {cef_match.group(1)} of the CEF."
    facts = [intro, f"IELTS / IELTS Academic Online: total score of at least {ielts_match.group(1)} points."]
    if has_unicert:
        facts.append("UNIcert III: accepted as proof with no additional score requirement.")
    if has_cae:
        facts.append(
            "Cambridge Certificate in Advanced English (CAE): accepted as proof with no "
            "additional score requirement."
        )
    computer, paper, internet = toefl_match.group(1), toefl_match.group(2), toefl_match.group(3)
    facts.append(
        f"TOEFL: at least {computer} points (computer-based), {paper} points (paper-based), "
        f"or {internet} points (internet-based)."
    )

    validity_match = _PROFICIENCY_VALIDITY_PATTERN.search(normalized)
    if validity_match:
        facts.append(f"The test must have been taken within the last {validity_match.group(1)} years.")

    if _SCORE_REPORT_NOT_SUFFICIENT_PATTERN.search(normalized):
        facts.append('The "Test Taker Score Report" alone is not sufficient as proof of the score.')
    if _TOEFL_VALID_REPORT_REQUIRED_PATTERN.search(normalized):
        facts.append('Without a valid "Test Results Report" sent directly from TOEFL, enrolment is not possible.')

    native_speaker_match = _NATIVE_SPEAKER_COUNTRIES_PATTERN.search(normalized)
    if native_speaker_match:
        exemptions = [f"native speakers coming from {native_speaker_match.group(1).strip()}"]
        two_years_match = _TWO_YEARS_STUDY_COUNTRIES_PATTERN.search(normalized)
        if two_years_match:
            exemptions.append(
                "applicants with two years of full-time study in an English-taught program, "
                "undertaken within the past two years, in one of these countries: "
                f"{two_years_match.group(1).strip()}"
            )
        abitur_match = _ABITUR_EXEMPTION_PATTERN.search(normalized)
        if abitur_match:
            exemptions.append(
                f"applicants with at least {abitur_match.group(1)} school years of English in "
                f"secondary education and at least {abitur_match.group(2)} points in English at "
                "Abitur level (only Germany and Luxembourg)"
            )
        facts.append(
            "Applicants are exempt from providing this proof if at least one of the following "
            "conditions is met: " + "; ".join(exemptions) + "."
        )

    return " ".join(facts)


_PFLICHTMODULE_HEADER_PATTERN = re.compile(r"1\.1\s*Pflichtmodule\s*\((\d+)\s*LP\)", re.IGNORECASE)
_WAHLPFLICHTMODULE_HEADER_PATTERN = re.compile(r"1\.2\s*Wahlpflichtmodule\s*\((\d+)\s*LP\)", re.IGNORECASE)
_WAHLMODULE_HEADER_PATTERN = re.compile(r"1\.3\s*Wahlmodule\s*\((\d+)\s*LP\)", re.IGNORECASE)


_ROW_ENTRY_PATTERN = re.compile(r"Row: Nr\.=(\d+), Modulname=(.+?), Sem\.1=[^,]*, LP=(\d+)", re.IGNORECASE)


def _parse_module_table_rows(text: str) -> list[dict]:
    """Parses "Row: Nr.=N, Modulname=..., Sem.1=..., LP=X, ..." lines - the format
    produced by web_loader._extract_text_from_pdf's pdfplumber table extraction -
    into module table rows.

    A row is only accepted where its number is exactly one greater than the last
    accepted row (starting at 1). This lets a stray Row: entry from an adjacent
    subsection - if the table_text slice below overshoots its boundary - get
    silently skipped instead of corrupting the row list.
    """
    rows: list[dict] = []
    expected_nr = 1
    for match in _ROW_ENTRY_PATTERN.finditer(text):
        nr, name, lp = int(match.group(1)), match.group(2).strip(), int(match.group(3))
        if nr != expected_nr:
            continue
        rows.append({"nr": nr, "name": name, "lp": lp})
        expected_nr += 1

    return rows


def extract_module_list_facts(text: str) -> str | None:
    """Scans the FPO (examination regulations) PDF's raw extracted text for the
    Pflichtmodule (mandatory modules) table in the Anhang/Modulplan and synthesizes
    one clean, self-contained chunk listing every mandatory module's number, name,
    and credit points (LP) - the source table has no reliable column delimiters once
    PDF extraction flattens it to one value per line, so normal paragraph chunking
    fragments or drops it, leaving retrieval with only the generic surrounding
    sentence (observed: "...ten core courses... see module handbook") instead of the
    actual module list.

    Fails closed: returns None unless the Pflichtmodule table is found AND the sum of
    the parsed rows' credit points matches the table's own declared total (e.g.
    "Pflichtmodule (75 LP)") - a mismatch means the row parse is unreliable, so this
    never presents a possibly-wrong module list as fact.

    Also folds in the Wahlpflichtmodule (compulsory-elective) and Wahlmodule
    (free-elective) category totals when their headers are present, so the answer can
    distinguish all three module categories - but only their declared LP totals, since
    those tables mix in differently-shaped rows (missing SWS/Modulpruefung columns,
    multi-value Sem fields like "2 oder 3") that the same row parser can't reliably
    extract without risking a fabricated module list.
    """
    header_match = _PFLICHTMODULE_HEADER_PATTERN.search(text)
    if not header_match:
        return None
    declared_total = int(header_match.group(1))

    end_match = _WAHLPFLICHTMODULE_HEADER_PATTERN.search(text, header_match.end())
    end_index = end_match.start() if end_match else header_match.end() + 4000
    table_text = text[header_match.end():end_index]

    rows = _parse_module_table_rows(table_text)
    if not rows or sum(row["lp"] for row in rows) != declared_total:
        return None

    facts = [
        f"The Natural Language Processing M.Sc. programme (1-Fach) has {len(rows)} mandatory "
        f"modules (Pflichtmodule), totaling {declared_total} LP (credit points):"
    ]
    for row in rows:
        facts.append(f"Module {row['nr']}: {row['name']} ({row['lp']} LP).")

    wahlpflicht_match = _WAHLPFLICHTMODULE_HEADER_PATTERN.search(text)
    wahlmodule_match = _WAHLMODULE_HEADER_PATTERN.search(text)
    if wahlpflicht_match and wahlmodule_match:
        wahlpflicht_lp = int(wahlpflicht_match.group(1))
        wahlmodule_lp = int(wahlmodule_match.group(1))
        facts.append(
            f"In addition to the mandatory modules, students complete Compulsory Elective "
            f"Modules (Wahlpflichtmodule) totaling {wahlpflicht_lp} LP and Free Elective "
            f"Modules (Wahlmodule) totaling {wahlmodule_lp} LP, for "
            f"{declared_total + wahlpflicht_lp + wahlmodule_lp} LP overall."
        )
    elif wahlpflicht_match:
        facts.append(
            f"In addition, students complete Compulsory Elective Modules (Wahlpflichtmodule) "
            f"totaling {int(wahlpflicht_match.group(1))} LP."
        )
    elif wahlmodule_match:
        facts.append(
            f"In addition, students complete Free Elective Modules (Wahlmodule) totaling "
            f"{int(wahlmodule_match.group(1))} LP."
        )

    return " ".join(facts)


_MODULE_ENTRY_PATTERN = re.compile(r"Module (\d+): (.+?) \((\d+) LP\)\.")


def extract_mandatory_module_entries(text: str) -> list[tuple[str, str, str]]:
    """Pulls (number, name, LP) triples out of a synthesized module-list chunk
    (the "Module N: Name (X LP)." sentences produced by extract_module_list_facts).

    Used as a targeted patch for the observed failure mode where the model drops one
    of the five mandatory modules from its answer despite the complete, verified list
    being present in context - the fact is in context, retrieval isn't at fault, this
    recovers the verbatim list without fabricating a module that isn't in the source.
    """
    return _MODULE_ENTRY_PATTERN.findall(text)


def extract_audience_specific_notes(text: str) -> tuple[str, list[dict]]:
    """Pulls sentences scoped to one narrow applicant subgroup out of the general text.

    Returns (remaining_text, notes) where remaining_text has the matched sentences
    removed - so they no longer sit next to generic "how do I apply" instructions and
    read as universal - and notes is a list of {"audience": ..., "text": ...} to be
    stored as their own separately-tagged chunks, surfaced only when a question
    actually mentions that audience (see retrieval._is_audience_relevant).
    """
    remaining = text
    notes: list[dict] = []
    for audience, pattern in _AUDIENCE_SPECIFIC_PATTERNS.items():
        match = pattern.search(remaining)
        if match:
            notes.append({"audience": audience, "text": match.group(0).strip()})
            remaining = pattern.sub("", remaining)
    return remaining, notes


def snap_start_to_word(text, pos, window=20):
    """Move a chunk start back so it doesn't begin in the middle of a word."""
    if pos <= 0 or pos >= len(text) or text[pos - 1].isspace():
        return pos
    for p in range(pos - 1, max(pos - window, 1) - 1, -1):
        if text[p - 1].isspace():
            return p
    return pos


def _split_long_paragraph(paragraph: str, chunk_size: int, overlap: int) -> list[str]:
    """Split very long paragraphs while trying to preserve sentence boundaries."""
    if len(paragraph) <= chunk_size:
        return [paragraph]

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", paragraph) if s.strip()]
    if len(sentences) <= 1:
        # Fallback when no sentence boundaries are available.
        chunks = []
        start = 0
        step = max(1, chunk_size - overlap)
        while start < len(paragraph):
            chunks.append(paragraph[start : start + chunk_size].strip())
            start = snap_start_to_word(paragraph, start + step)
        return [c for c in chunks if c]

    chunks = []
    current = ""
    for sentence in sentences:
        candidate = sentence if not current else f"{current} {sentence}"
        if len(candidate) <= chunk_size:
            current = candidate
            continue
        if current:
            chunks.append(current.strip())
        current = sentence

    if current:
        chunks.append(current.strip())

    return chunks


def chunk_text(text: str, chunk_size: int = settings.chunk_size, overlap: int = settings.chunk_overlap) -> list[str]:
    """Chunk text by paragraph first to avoid mid-word/mid-sentence fragments."""
    normalized = re.sub(r"\r\n?", "\n", text).strip()
    if not normalized:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", normalized) if p.strip()]
    chunks: list[str] = []
    current = ""

    for paragraph in paragraphs:
        paragraph_chunks = _split_long_paragraph(paragraph, chunk_size, overlap)
        for paragraph_chunk in paragraph_chunks:
            candidate = paragraph_chunk if not current else f"{current}\n\n{paragraph_chunk}"
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current.strip())
                current = paragraph_chunk

    if current:
        chunks.append(current.strip())

    return chunks
