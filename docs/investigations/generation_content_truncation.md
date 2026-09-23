# Bug: LLM generation silently drops sentences from multi-sentence context

**Status:** open, root cause not yet fixed
**Found:** 2026-09-20
**Affects:** `answer_question()` / `Settings.llm.chat()` generation step in
`src/retrieval/retrieval.py` (downstream of retrieval — not a retrieval bug)

## Summary

When a retrieved chunk's answer spans 3+ sentences, the LLM (Qwen2.5-3B-Instruct
via `HuggingFaceLLM`, see `src/llm/model_provider.py`) frequently omits one or
more sentences of real, correct, verbatim-available context from its generated
answer — usually the trailing sentence(s), occasionally a middle sentence. This
is not a retrieval, category-filter, or `default_k` truncation problem: the
correct chunk is retrieved, ranks #1 after CrossEncoder reranking, survives the
category/distance filters, and its full text (confirmed present, character for
character) is included in the context string handed to the model. The model
itself fails to reproduce all of it.

`max_new_tokens=512` is not the limiting factor — generated answers that lose
content are typically 150-300 chars / well under 100 tokens, nowhere near the
cap.

## How this was found

Originally investigated for `manual_qa_23_chunk0` (visa-delay-after-enrollment
Q&A entry) after a paraphrased query returned an answer missing the trailing
PORTA-reapplication and Admissions-Office-contact sentences, despite the chunk
being retrieved at rank #1. Re-run against all 14 manual QA entries (in
`eval_data/curated_manual_qa.yaml`) whose curated answer has 3+ sentences,
using each entry's own **exact** curated question text (the most favorable
case — no paraphrase-induced retrieval noise), via the real pipeline
(`retrieve()` → `build_prompt()` → real `Settings.llm.chat()`, not `MockLLM`).

## Results (14 multi-sentence entries tested, exact question text)

| id | sentences | outcome |
|----|-----------|---------|
| 1  | 3 | complete |
| 2  | 3 | **middle sentence dropped**: "Language classes, grammar classes, and Translation/Interpreting coursework do not count, even if extensive." |
| 7  | 2 | complete |
| 8  | 3 | **trailing sentence dropped**: "...it may be possible for some completed modules to count toward the new programme." |
| 9  | 3 | **trailing sentence dropped**: pointer to "separate information on the official certification of documents" |
| 10 | 4 | complete |
| 11 | 3 | **trailing sentence dropped**: "This information is stated on the official letter of admission, which applicants should rely on..." |
| 12 | 4 | **2 trailing sentences dropped/compressed**: mandatory-attendance/no-lecture-recording detail and the informal-part-time-work note both collapsed into one vague sentence |
| 15 | 4 | **2 trailing sentences dropped**: the 30-LP/semester total + elective credit detail, and "credit points only awarded if all classes attended" |
| 17 | 2 | minor: named examples "(e.g. Elements of Statistics, Algorithmische Methoden)" dropped, sentences otherwise intact |
| 19 | 3 | complete |
| 21 | 2 | complete |
| 23 | 4 | **trailing sentence dropped**: Admissions Office contact link/instructions (original finding) |

**6 of 14 (43%) lose real sentence-level content; 1 of 14 loses a minor
parenthetical detail.**

(id 6 was also flagged by the initial automated pass but turned out to be an
unrelated bug: `manual_qa_6_chunk0` is tagged `category: admission` but
`_detect_question_categories()` classifies its own question as `['tuition']`,
so `CategoryFilterPostprocessor` excludes the correct, top-reranked chunk —
filed separately below, not part of this generation-truncation pattern.)

## Reproduction

```bash
python scripts/diagnose_retrieval.py "<question>"   # confirms chunk ranks #1, survives filters
```

then, to observe the actual (non-mocked) generation:

```python
from src.config import settings
from src.embeddings.embeddings import configure_llamaindex_embed_model
from src.llm.model_provider import _resolve_device, configure_llamaindex_llm
from src.vectordb.chroma_client import get_collection
from src.retrieval.retrieval import retrieve
from src.prompts.prompts import build_prompt
from llama_index.core import Settings
from llama_index.core.llms import ChatMessage, MessageRole

device = _resolve_device(settings.device)
configure_llamaindex_embed_model(device)
configure_llamaindex_llm(device)

collection = get_collection()
question = "Can I apply for a second Master's degree if it overlaps with a Master's programme I already completed?"
hits, _ = retrieve(collection, question)
chat_prompt = build_prompt(question, hits)
messages = [
    ChatMessage(role=MessageRole.SYSTEM, content=chat_prompt.system),
    ChatMessage(role=MessageRole.USER, content=chat_prompt.user),
]
answer = Settings.llm.chat(messages).message.content
print(answer)  # missing the trailing "modules may count toward the new programme" sentence
```

## What's ruled out

- **Keyword extraction** (`_extract_keywords`) — not implicated; not all
  affected queries are verb-heavy or noun-sparse.
- **`default_k` / candidate-pool truncation** — not implicated; the correct
  chunk consistently ranks #1 post-rerank in every case tested.
- **Category filter / distance threshold** — not implicated for the 6
  confirmed truncation cases (all pass both filters cleanly). It *is* the
  cause of the separate id-6 issue noted above.
- **`max_new_tokens=512`** — not implicated; generated answers are far short
  of the token cap.
- **Prompt context assembly** (`build_prompt`) — not implicated; verified the
  full source sentence text, character for character, is present in the
  context string handed to the model.

## Suspected root cause (not yet confirmed)

Model behavior: Qwen2.5-3B-Instruct appears to summarize/compress
multi-sentence source material rather than reproduce it in full, even though
the system prompt says "include all relevant requirements from the context."
Greedy decoding (`do_sample=False`) is deterministic — re-running the same
question reproduces the same (incomplete) answer, so this isn't sampling
noise. Candidate directions for a fix (not evaluated yet):

1. Strengthen/restructure the system prompt to more explicitly require
   sentence-by-sentence completeness for the source Q&A chunk, especially the
   `manual_qa` synthesized ones which are already pre-formatted as tight
   Q/A pairs.
2. Post-generation completeness check for `manual_qa`-sourced hits specific to
   the single winning chunk, similar in spirit to the existing deterministic
   backstops in `src/retrieval/retrieval.py`
   (`_ensure_mandatory_module_list_complete`,
   `_strip_fabricated_amounts`) — i.e. detect when the top hit is a
   `manual_qa` chunk and the generated answer omits a sentence from it,
   and append/repair rather than relying on generation alone.
3. Consider whether a larger model or different `repetition_penalty` /
   generation params reduce the compression tendency (not tested here).

## Separate, related issue found during this investigation

**`manual_qa_6_chunk0` category mismatch** — tagged `category: admission` in
`eval_data/curated_manual_qa.yaml`, but `_detect_question_categories()`
classifies its own curated question ("Does the university charge tuition
fees, and are scholarships available?") as `['tuition']`. The chunk reranks
#1 (CrossEncoder score 10.10, raw vector distance 0.235 — clearly the best
candidate) but is excluded by `CategoryFilterPostprocessor` for the category
mismatch, letting a weaker crawled `tuition`-category page win instead. Should
be tracked/fixed independently of the truncation issue above (either retag
entry 6's category, or make `CategoryFilterPostprocessor` more permissive for
same-institution admission/tuition overlap).
