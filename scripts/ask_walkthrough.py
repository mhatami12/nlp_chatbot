# %% [markdown]
# POST /api/ask, step by step, using the project's own functions
# ==================================================================
# Every cell imports the real function from the module it lives in and calls it with
# the same arguments its caller uses, in the same order. Nothing here re-implements a
# function: where a cell "opens" a function, it runs that function's body line by line
# by calling the functions IT calls, so you can see each intermediate value.
#
# Call hierarchy (file:line as of 2026-10-13; in IPython,  fn??  shows the current source):
#
#   ask()                                    src/api/routes/ask.py:243 -> _answer() :178
#     (ask_with_attachment() :254: the same, plus the PDF text -> answer_question(attachment_text=...))
#   ├─ get_collection()                      src/vectordb/chroma_client.py:60
#   ├─ try_answer_gpa_conversion()           src/services/gpa_conversion.py:122
#   ├─ ensure_ingested()                     src/ingestion/ingestion.py:366      (NOT run here: can rebuild the shared DB)
#   ├─ answer_question()                     src/retrieval/retrieval.py:911
#   │  ├─ retrieve()  (whole question)       src/retrieval/retrieval.py:844
#   │  │  ├─ _build_fusion_retriever()       src/retrieval/retrieval.py:759
#   │  │  │    VectorDistanceTaggingRetriever  :714   ChromaKeywordRetriever :633
#   │  │  ├─ _rerank_nodes()                 src/retrieval/retrieval.py:803
#   │  │  ├─ _detect_question_categories()   src/retrieval/postprocessors.py:35
#   │  │  ├─ CategoryFilterPostprocessor     src/retrieval/postprocessors.py:92
#   │  │  ├─ DistanceThresholdPostprocessor  src/retrieval/postprocessors.py:55
#   │  │  └─ _node_to_source_hit()           src/retrieval/retrieval.py:829
#   │  ├─ decompose_question()               src/retrieval/multipart.py:87
#   │  ├─ is_multipart()                     src/retrieval/multipart.py:127
#   │  │
#   │  ├─ MULTI-PART path
#   │  │  ├─ retrieve_contexts()             src/retrieval/multipart.py:472   (logs each item's context chunks)
#   │  │  │  ├─ retrieve()  (per sub-question)
#   │  │  │  └─ focus_hits() -> name_bigrams()   multipart.py:452 / :440
#   │  │  ├─ retrieve()  (preface)
#   │  │  ├─ merge_hits()                    src/retrieval/multipart.py:131
#   │  │  └─ answer_multipart()              src/retrieval/multipart.py:674
#   │  │     ├─ generate_answers()           multipart.py:525  -> build_subquestion_prompt() prompts.py:146
#   │  │     │                               (-> format_context() :18 -> _join_page_chunks() :38), _chat() retrieval.py:875
#   │  │     │  └─ NOT_ANSWERED + rerank score >= 2.0 -> quote_relevant_context() multipart.py:513
#   │  │     │                               -> build_relevant_quote_prompt() prompts.py:181, _chat()
#   │  │     ├─ validate_grounding()         multipart.py:560  -> grounded_lines() :366 -> grounded_text() :335
#   │  │     │                               -> unsupported_facts() :316, support_ratio() :308, unsupported_yes_no() :330
#   │  │     └─ assemble_answer()            multipart.py:621  (nothing covered -> NOTHING_COVERED_TEXT once)
#   │  │        ├─ build_titles_prompt() prompts.py:198 -> _chat() -> _parse_titles() multipart.py:413
#   │  │        ├─ build_general_info_prompt() prompts.py:209 -> _chat() -> grounded_text()
#   │  │        ├─ build_next_steps_prompt() prompts.py:235 -> _chat() -> grounded_text()
#   │  │        ├─ situation_facts()  multipart.py:597 -> build_situation_facts_prompt() prompts.py:218,
#   │  │        │                     _chat(), grounded_text(), best_source_url()
#   │  │        ├─ regarding_heading() :405, _fallback_title() :426
#   │  │        └─ source_urls()  multipart.py:286 -> best_source_url() :264, answer_sentences() :277,
#   │  │                          _best_source() :250 -> document_frequencies() :219, answer_support() :206
#   │  │
#   │  ├─ SINGLE-QUESTION path
#   │  │  ├─ build_prompt()                  src/prompts/prompts.py:82
#   │  │  ├─ _chat()  (NOT_ANSWERED -> quote_relevant_context())
#   │  │  └─ grounded_lines()                multipart.py:366 -> grounded_text()
#   │  │
#   │  └─ answer guards                      src/retrieval/retrieval.py
#   │     _strip_fabricated_amounts() :294, _strip_fabricated_ects_conversion() :347,
#   │     _strip_false_acknowledgment_of_user_details() :418,
#   │     _ensure_mandatory_module_list_complete() :463 (single only),
#   │     _ensure_related_entry_facts_included() :508, _expand_semester_abbreviations() :570,
#   │     _strip_urls_from_text() :610
#   ├─ _select_primary_source()              src/api/routes/ask.py:73 -> _score_primary_source_candidate() :41
#   │                                        (no chip for multi-part or NOTHING_COVERED_TEXT answers)
#   ├─ _select_cited_sources()               src/api/routes/ask.py:142 -> multipart.source_urls()
#   └─ _persist_exchange()                   src/api/routes/ask.py:161             (NOT run here: writes chat history)
#
# How to use: start IPython in the project root and paste the cells one by one
# (or run them with "Run Cell" in VS Code / PyCharm). Change QUESTION in cell 1.
# Read-only: nothing is written to ChromaDB or to the chat history.


# %% [0] models - the same as main.py lifespan()
import src.vectordb.chroma_client  # noqa: F401  (main.py imports this first: cache paths)
from src.config import settings
from src.embeddings.embeddings import configure_llamaindex_embed_model
from src.llm.model_provider import _resolve_device, configure_llamaindex_llm

device = _resolve_device(settings.device)
configure_llamaindex_embed_model(device)
configure_llamaindex_llm(device)
print("device:", device, "| collection:", settings.collection_name, "| default_k:", settings.default_k,
      "| max_retrieval_distance:", settings.max_retrieval_distance)


def show_hits(hits):
    """print helper only"""
    for i, h in enumerate(hits, 1):
        print(f"#{i} score={h.distance:.2f} [{h.category}] {h.source}\n    {' '.join(h.text.split())[:160]}")


def show_nodes(nodes):
    """print helper only (LlamaIndex NodeWithScore)"""
    for i, n in enumerate(nodes, 1):
        md = n.node.metadata or {}
        print(f"#{i} score={n.score:.3f} vector_distance={md.get('_vector_distance')} "
              f"[{md.get('category')}] {md.get('source')}")


# %% [1] the question
QUESTION = """I am an admitted MSc Natural Language Processing student at Trier University for the coming Winter semester. Due to a delay in my visa process, I will arrive in Trier later than the start of the semester.
Questions about my late arrival:
1. Is it possible to follow these modules online or through lecture recordings until I arrive?
2. Can I still register for and take the exams in this semester if I arrive late?
Questions about my study plan:
3. In which semester is Applied Linguistics usually offered?"""
K = settings.default_k          # AskRequest.k default (src/api/schemas.py)
# text of an attached PDF, as POST /api/ask/attachment passes it (None = no attachment):
# from src.services.attachments import validate_and_extract_pdf
# ATTACHMENT_TEXT = validate_and_extract_pdf("x.pdf", "application/pdf", open("x.pdf", "rb").read())
ATTACHMENT_TEXT = None


# %% [2] ask() -> _answer()  src/api/routes/ask.py:243 / :178
from src.vectordb.chroma_client import get_collection
from src.services.gpa_conversion import try_answer_gpa_conversion

collection = get_collection()
gpa_answer = try_answer_gpa_conversion(QUESTION)
print("GPA question?", gpa_answer is not None)      # not None -> ask() returns this, nothing else runs
# ensure_ingested(collection, settings.data_dir)    # skipped on purpose (may rebuild the shared DB)


# %% [3] answer_question() starts  src/retrieval/retrieval.py:911
print("chunks in collection:", collection.count())  # 0 -> EmptyCollectionError


# %% [4] retrieve(collection, QUESTION, K), opened  src/retrieval/retrieval.py:844
from llama_index.core.schema import QueryBundle
from src.retrieval.retrieval import _build_fusion_retriever, _node_to_source_hit, _rerank_nodes
from src.retrieval.postprocessors import (
    CategoryFilterPostprocessor, DistanceThresholdPostprocessor, _detect_question_categories)

k = K or settings.default_k
retriever = _build_fusion_retriever(collection)       # vector (0.8) + keyword (0.2) fusion
query_bundle = QueryBundle(QUESTION)

candidate_nodes = retriever.retrieve(query_bundle)
print(f"--- 4a hybrid candidates: {len(candidate_nodes)}")
show_nodes(candidate_nodes)

# %% [4b] CrossEncoder rerank -> top k
reranked_nodes = _rerank_nodes(QUESTION, candidate_nodes, top_n=k)
print(f"--- 4b reranked top {k}")
show_nodes(reranked_nodes)

# %% [4c] category filter
categories_used = _detect_question_categories(QUESTION)
nodes = CategoryFilterPostprocessor().postprocess_nodes(reranked_nodes, query_bundle)
print("--- 4c categories detected:", categories_used, f"| {len(reranked_nodes)} -> {len(nodes)} node(s)")
show_nodes(nodes)

# %% [4d] distance threshold
nodes = DistanceThresholdPostprocessor(max_distance=settings.max_retrieval_distance).postprocess_nodes(
    nodes, query_bundle)
print(f"--- 4d after distance <= {settings.max_retrieval_distance}: {len(nodes)} node(s)")
show_nodes(nodes)

# %% [4e] -> SourceHit
hits = [_node_to_source_hit(n) for n in nodes]
print("--- 4e hits of the whole question")
show_hits(hits)

# the same thing in one call:
from src.retrieval.retrieval import retrieve
hits_check, cats_check = retrieve(collection, QUESTION, K)
print("\nretrieve() gives the same sources:", [h.source for h in hits_check] == [h.source for h in hits])


# %% [5] decompose_question() + is_multipart()  src/retrieval/multipart.py:87 / :127
from src.retrieval.multipart import decompose_question, is_multipart

preface, sub_questions = decompose_question(QUESTION)
MULTI = is_multipart(sub_questions)
print("preface:", preface or "(none)")
for sq in sub_questions:
    print(f"{sq.label}. {sq.text}   [heading: {sq.heading or '-'}]")
print("\nMULTI-PART path (cells 6-12)" if MULTI else "\nSINGLE-QUESTION path (cell 13)")


# %% [6] MULTI - retrieve_contexts(), opened  src/retrieval/multipart.py:472
assert MULTI, "single question -> go to cell 13"
from src.retrieval.multipart import focus_hits, name_bigrams

general_hits = hits                                   # answer_question: general_hits = hits
for i, sq in enumerate(sub_questions):
    if i < settings.multipart_max_subquestions:
        sub_hits = retrieve(collection, sq.text, settings.multipart_k_per_subquestion)[0]
    else:
        sub_hits = list(general_hits)                 # beyond the limit: whole-question hits
    sq.hits = focus_hits(sq.text, sub_hits)
    print(f"\n=== Q{sq.label}: {sq.text}")
    print(f"retrieve -> {len(sub_hits)} hit(s); names {name_bigrams(sq.text)}; "
          f"focus_hits keeps {len(sq.hits)}")
    show_hits(sq.hits)
# one call:  retrieve_contexts(sub_questions, lambda q, k: retrieve(collection, q, k)[0],
#                              settings.multipart_k_per_subquestion, settings.multipart_max_subquestions,
#                              fallback_hits=general_hits)


# %% [7] MULTI - preface retrieval + merge_hits()  answer_question / multipart.py:131
assert MULTI
from src.retrieval.multipart import merge_hits

preface_hits = retrieve(collection, preface, settings.multipart_k_per_subquestion)[0] if preface else []
print("--- preface hits")
show_hits(preface_hits)
hits = merge_hits(sub_questions, list(general_hits) + list(preface_hits))
print(f"\nmerged hits (used by the guards and the source chip): {len(hits)}")
# if not hits: answer_question returns NO_RELEVANT_CONTEXT_ANSWER (= NOTHING_COVERED_TEXT) without calling the model


# %% [8] MULTI - generate_answers(), opened  src/retrieval/multipart.py:525
# one model call per question part: "Can I still register ...? Are there any deadlines ...?" = 2 parts
assert MULTI
from src.prompts.prompts import SUBQUESTION_NOT_ANSWERED, build_subquestion_prompt
from src.retrieval.multipart import QUOTE_FALLBACK_MIN_SCORE, question_parts, quote_relevant_context
from src.retrieval.retrieval import _chat

for sq in sub_questions:
    sq.part_answers = []
    if not sq.hits:
        sq.raw_answer = ""                            # no context -> no model call
        print(f"Q{sq.label}: no context, no model call")
        continue
    for part in question_parts(sq.text):
        prompt = build_subquestion_prompt(sq.text, sq.hits, part, ATTACHMENT_TEXT)
        reply = _chat(prompt).strip()
        print(f"Q{sq.label} part: {part}\n   -> {reply}")
        if SUBQUESTION_NOT_ANSWERED in reply:
            # second call only if a chunk has rerank score >= QUOTE_FALLBACK_MIN_SCORE
            reply = quote_relevant_context(part, sq.hits, _chat)
            print(f"   NOT_ANSWERED -> quote fallback (scores {[round(h.distance, 2) for h in sq.hits]}, "
                  f"min {QUOTE_FALLBACK_MIN_SCORE}): {reply!r}")
        sq.part_answers.append((part, reply))
    sq.raw_answer = " ".join(r for _, r in sq.part_answers if r)
# print(prompt.as_text())     # the last prompt, if you want to see it


# %% [9] MULTI - validate_grounding(), opened  src/retrieval/multipart.py:560
assert MULTI
from src.retrieval.multipart import (NOT_COVERED_PART_TEXT, NOT_COVERED_TEXT, MIN_SUPPORT, _LIST_MARKER,
                                     _SENTENCE_BOUNDARY, _repeats, grounded_lines, grounded_text)

for sq in sub_questions:
    sq.dropped = []
    parts = sq.part_answers or ([(sq.text, sq.raw_answer)] if sq.raw_answer else [])
    answered, missing, kept_sentences = [], [], []
    for part, reply in parts:
        # line by line: a quoted list keeps its items on their own lines
        grounded = grounded_lines(reply, sq.context, dropped=sq.dropped) if reply else ""
        lines = []
        for line in grounded.splitlines():
            marker = m.group(0) if (m := _LIST_MARKER.match(line)) else ""
            new = [x for x in _SENTENCE_BOUNDARY.split(line[len(marker):])
                   if x and not _repeats(x, kept_sentences)]
            kept_sentences += new                      # a sentence repeating an earlier part is dropped
            if new:
                lines.append(marker + " ".join(new))
        grounded = "\n".join(lines)
        (answered if grounded else missing).append(grounded or part)
    if answered and missing and len(parts) > 1:
        answered += [f'{NOT_COVERED_PART_TEXT}"{part}"' for part in missing]
    joiner = "\n" if any("\n" in a for a in answered) else " "
    sq.answer = joiner.join(answered) if answered else NOT_COVERED_TEXT
    print(f"\nQ{sq.label}: {sq.answer}")
    for s_ in sq.dropped:
        print("   dropped:", s_)

# %% [9b] look inside grounded_text() for ONE sub-question  multipart.py:335
# the checks it makes per sentence: unsupported_facts() (rule a), support_ratio() (rule b),
# unsupported_yes_no() (rule d: "Yes"/"No" the context never says)
assert MULTI
from src.retrieval.multipart import (MIN_SUPPORT, _SENTENCE_BOUNDARY, content_words, support_ratio,
                                     unsupported_facts, unsupported_yes_no, word_set)

sq = sub_questions[0]                                 # <- choose the sub-question
for sentence in _SENTENCE_BOUNDARY.split(" ".join(sq.raw_answer.split())):
    facts = unsupported_facts(sentence, sq.context)
    ratio = support_ratio(sentence, sq.context)
    missing = [w for w in content_words(sentence) if w not in word_set(sq.context)]
    yes_no = unsupported_yes_no(sentence, sq.context)
    verdict = "DROP" if facts or ratio < MIN_SUPPORT or yes_no else "KEEP"
    print(f"{verdict}  facts not in context={facts}  support={ratio:.2f}  missing={missing}\n      {sentence}")
# (grounded_text also strips "Explanation:"/"Answer:" labels, skips questions, keeps
#  "sources do not cover ..." sentences and stops after max_sentences=3)


# %% [10] MULTI - situation_facts(), opened  src/retrieval/multipart.py:597
assert MULTI
import re
from src.prompts.prompts import build_situation_facts_prompt
from src.retrieval.multipart import MAX_SITUATION_FACTS, best_source_url, source_urls

facts = []
if preface and preface_hits:
    reply = _chat(build_situation_facts_prompt(preface, preface_hits)).strip()
    print("model:", reply)
    if reply and not reply.upper().startswith("NONE"):
        context = "\n".join(h.text for h in preface_hits)
        for line in reply.splitlines():
            line = re.sub(r"^\s*(?:[-*•]|\d{1,2}[.)])\s*", "", line).strip()
            if not line or line.upper() == "NONE":
                continue
            fact = grounded_text(line, context, max_sentences=1)
            if fact and fact not in (f for f, _ in facts):
                facts.append((fact, best_source_url(fact, preface_hits)))
            if len(facts) == MAX_SITUATION_FACTS:
                break
print("situation fact(s):", facts)


# %% [11] MULTI - assemble_answer(), opened  src/retrieval/multipart.py:621
assert MULTI
from src.prompts.prompts import build_general_info_prompt, build_next_steps_prompt, build_titles_prompt
from src.retrieval.multipart import (
    GENERAL_INFO_FALLBACK, NEXT_STEPS_FALLBACK, NOTHING_COVERED_TEXT, _fallback_title, _parse_titles,
    regarding_heading)

if all(sq.answer == NOT_COVERED_TEXT for sq in sub_questions):
    # nothing answered at all: the not-covered sentence ONCE + the admission office e-mail,
    # no layout and no titles / general info / next steps model calls
    for sq in sub_questions:
        sq.source_url = ""
    answer = NOTHING_COVERED_TEXT
else:
    labels = [sq.label for sq in sub_questions]
    titles_reply = _chat(build_titles_prompt([(sq.label, sq.text) for sq in sub_questions]))
    titles = _parse_titles(titles_reply, labels)
    print("titles reply:", titles_reply, "\nparsed titles:", titles)

    general = ""
    if preface:
        general_reply = _chat(build_general_info_prompt(preface))
        general = grounded_text(general_reply, preface, max_sentences=2)
        print("\ngeneral info reply:", general_reply, "\n -> grounded against the user's own text:", general)

    covered = "\n".join(sq.answer for sq in sub_questions if sq.answer != NOT_COVERED_TEXT)
    next_steps = ""
    if covered:
        steps_reply = _chat(build_next_steps_prompt(covered)).strip()
        if steps_reply.upper() != "NONE":
            next_steps = grounded_text(steps_reply, covered, max_sentences=2)
        print("\nnext steps reply:", steps_reply, "\n -> grounded against the answers:", next_steps)

    general_lines = [general or GENERAL_INFO_FALLBACK]
    for fact, url in facts:                               # = situation_facts(preface, preface_hits, chat)
        general_lines.append(f"- {fact}" + (f"\nSource: {url}" if url else ""))
    parts = ["General information\n" + "\n".join(general_lines)]
    current_heading = None
    for sq in sub_questions:
        if sq.heading and sq.heading != current_heading:
            current_heading = sq.heading
            parts.append(regarding_heading(sq.heading))
        title = titles.get(sq.label) or _fallback_title(sq.text)
        sq.source_urls = source_urls(sq.answer, sq.hits) if sq.answer != NOT_COVERED_TEXT else []
        sq.source_url = sq.source_urls[0] if sq.source_urls else ""
        source_lines = "".join(f"\nSource: {url}" for url in sq.source_urls)
        parts.append(f"{sq.label}. {title}\n{sq.answer}{source_lines}")
    parts.append("Next steps\n" + (next_steps or NEXT_STEPS_FALLBACK))
    answer = "\n\n".join(parts)
print("\n================ assembled answer (before the guards)\n" + answer)

# %% [11b] look inside best_source_url() for ONE sub-question  multipart.py:264
assert MULTI
from src.retrieval.multipart import citable_url, answer_support, document_frequencies

sq = sub_questions[0]                                 # <- choose the sub-question
freq = document_frequencies([h.text for h in sq.hits])
for h in sq.hits:
    url = citable_url(h)
    score = answer_support(sq.answer, h.text, freq, len(sq.hits)) if url else None
    print(f"{h.source:<45} citable url={url or '-':<60} support={score}")
print("chosen:", sq.source_url or "(none)")
# further pages: a sentence whose best-matching page is another one (support >= MIN_SUPPORT)
from src.retrieval.multipart import MIN_SUPPORT, _best_source, answer_sentences
for sentence in answer_sentences(sq.answer):
    support, url = _best_source(sentence, sq.hits, freq)
    print(f"  {support:.1f} {url or '-':<60} {sentence[:70]!r}")
print("all links:", sq.source_urls or "(none)", f"(min support {MIN_SUPPORT})")


# %% [12] MULTI - answer guards, in answer_question's order  src/retrieval/retrieval.py:911 (multi-part branch)
assert MULTI
from src.retrieval.retrieval import (
    _expand_semester_abbreviations, _ensure_related_entry_facts_included, _strip_fabricated_amounts,
    _strip_fabricated_ects_conversion, _strip_false_acknowledgment_of_user_details, _strip_urls_from_text)

for name, guard in [
    ("_strip_fabricated_amounts", lambda a: _strip_fabricated_amounts(hits, a)),
    ("_strip_fabricated_ects_conversion", lambda a: _strip_fabricated_ects_conversion(a)),
    ("_strip_false_acknowledgment_of_user_details", lambda a: _strip_false_acknowledgment_of_user_details(a, QUESTION)),
    ("_ensure_related_entry_facts_included", lambda a: _ensure_related_entry_facts_included(a, general_hits)),
    ("_expand_semester_abbreviations", lambda a: _expand_semester_abbreviations(a)),
    ("_strip_urls_from_text", lambda a: _strip_urls_from_text(a)),
]:
    new = guard(answer)
    print(f"{name}: {'changed' if new != answer else 'no change'}")
    answer = new
final_answer = answer
final_hits = hits
print("\n================ FINAL ANSWER\n" + final_answer)


# %% [13] SINGLE - the single-question path  src/retrieval/retrieval.py:911 (single branch)
assert not MULTI, "multi-part question -> cells 6-12"
from src.prompts.prompts import SUBQUESTION_NOT_ANSWERED, build_prompt
from src.retrieval.multipart import NOTHING_COVERED_TEXT, grounded_lines
from src.retrieval.retrieval import (
    _chat, _ensure_mandatory_module_list_complete, _ensure_related_entry_facts_included, _expand_semester_abbreviations,
    _strip_urls_from_text,
    _strip_fabricated_amounts, _strip_fabricated_ects_conversion, _strip_false_acknowledgment_of_user_details)

chat_prompt = build_prompt(QUESTION, hits, ATTACHMENT_TEXT)
raw_answer = _chat(chat_prompt)
print("model:", raw_answer)
if SUBQUESTION_NOT_ANSWERED in raw_answer:
    from src.retrieval.multipart import quote_relevant_context
    raw_answer = quote_relevant_context(QUESTION, hits, _chat) or raw_answer
    print("NOT_ANSWERED -> quote fallback:", raw_answer)
dropped = []
answer = "" if SUBQUESTION_NOT_ANSWERED in raw_answer else grounded_lines(
    raw_answer, "\n".join(h.text for h in hits), dropped=dropped)
print("\ndropped by grounding:", dropped)
answer = answer or NOTHING_COVERED_TEXT          # not-covered sentence + admission office e-mail
for name, guard in [
    ("_strip_fabricated_amounts", lambda a: _strip_fabricated_amounts(hits, a)),
    ("_strip_fabricated_ects_conversion", lambda a: _strip_fabricated_ects_conversion(a)),
    ("_strip_false_acknowledgment_of_user_details", lambda a: _strip_false_acknowledgment_of_user_details(a, QUESTION)),
    ("_ensure_mandatory_module_list_complete", lambda a: _ensure_mandatory_module_list_complete(QUESTION, hits, a)),
    ("_ensure_related_entry_facts_included", lambda a: _ensure_related_entry_facts_included(a, hits)),
    ("_expand_semester_abbreviations", lambda a: _expand_semester_abbreviations(a)),
    ("_strip_urls_from_text", lambda a: _strip_urls_from_text(a)),
]:
    new = guard(answer)
    print(f"{name}: {'changed' if new != answer else 'no change'}")
    answer = new
final_answer = answer
final_hits = hits
print("\n================ FINAL ANSWER\n" + final_answer)


# %% [14] back in ask(): the source chips under the answer  src/api/routes/ask.py:73 / :142
from src.api.routes.ask import _score_primary_source_candidate, _select_cited_sources, _select_primary_source
from src.retrieval.multipart import document_frequencies
from src.retrieval.retrieval import AnswerResult

result = AnswerResult(answer=final_answer, prompt="", sources=final_hits, categories_used=categories_used)
doc_freq = document_frequencies([s.text or "" for s in result.sources])
print("(text_amount_match, amount_match, answer_support, category_match, rerank)")
for s in result.sources:
    print(_score_primary_source_candidate(s, result.categories_used, QUESTION, result.answer,
                                          doc_freq, len(result.sources)), s.url or s.source)
# a multi-part answer gets no chip under the whole answer (every item has its own link);
# nor does an answer where nothing was covered (only the not-covered text + e-mail)
from src.retrieval.multipart import NOTHING_COVERED_TEXT
primary = None if MULTI or result.answer == NOTHING_COVERED_TEXT else _select_primary_source(result, QUESTION)
print("\nchip:", primary)
# every page the answer is drawn from: the chip above first, then each page one answer
# sentence comes from (multipart.source_urls)
for i, cited in enumerate(_select_cited_sources(result, primary), 1):
    print(f"chip {i}:", cited.url)
# _persist_exchange(...) is skipped: it writes the chat history


# %% [15] check: the real answer_question() must give the same answer (do_sample=False)
from src.retrieval.retrieval import answer_question

real = answer_question(collection, QUESTION, K, attachment_text=ATTACHMENT_TEXT)
print("same answer as the walkthrough:", real.answer == final_answer)
if real.answer != final_answer:
    print("\n--- real answer_question():\n" + real.answer)



import re
import src.vectordb.chroma_client  # noqa: F401  (sets the cache paths first)
from src.vectordb.chroma_client import get_collection
from src.ingestion.structured_pdf import DOCUMENT_TYPES

col = get_collection()

def order(cid):
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", cid)]

for url, dtype in DOCUMENT_TYPES.items():
    res = col.get(where={"url": url}, include=["documents", "metadatas"])
    print(f"\n===== {dtype}: {len(res['ids'])} chunk(s)\n{url}")
    for cid, doc, m in sorted(zip(res["ids"], res["documents"], res["metadatas"]), key=lambda x: order(x[0])):
        print(f"\n--- {cid.rsplit('_', 1)[-1]} | {m.get('content_type')} | "
              f"{m.get('module_group') or m.get('section') or ''} | "
              f"{m.get('structure_strategy', '-')} | synthesized={m.get('synthesized')}")
        print(doc)