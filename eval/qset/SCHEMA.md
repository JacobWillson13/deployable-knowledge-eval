# Question Set Schema (`questions_v2.jsonl`)

Each line in a v2 evaluation question set (`questions_v2.jsonl`) is a single JSON object produced by `build_v2.py` from hand-authored definitions (`qdefs_v2.py`), corpus metadata (`meta.csv`), and extracted DK chunks (`chunks.jsonl.gz`).

> **Note:** The evaluated corpus of about 520 publicly available academic research papers (not redistributed) and its 33-question set are **not distributed** in this repository. See [`examples/questions.example.jsonl`](examples/questions.example.jsonl) for 5 illustrative examples written against public arXiv RAG papers.

---

## Fields

| Field | Type | Description |
| --- | --- | --- |
| `qid` | `string` | Unique question identifier (e.g., `"v2_01"` or `"ex_01"`). |
| `category` | `string` | One of 9 evaluation groups: `list_all`, `expertise`, `synthesis`, `methods_data`, `numeric_compare`, `inventory`, `evolution`, `claim_check`, `metadata_oot`. |
| `type` | `string` | Grading subtype: `enumeration`, `enumeration_count`, `expertise`, `synthesis`, `methods_data`, `numeric_compare`, `inventory`, `evolution`, `claim_check`, `metadata_oot`. |
| `rung` | `int \| null` | Cardinality ladder rung for `list_all` questions (target count of required distinct works); `null` for non-ladder questions. |
| `question` | `string` | User prompt sent verbatim to Deployable Knowledge. |
| `definition` | `string \| null` | Explicit inclusion/exclusion criteria used during annotation and grading (especially for list/enumeration questions). |
| `reference_answer` | `string` | Reference narrative answer grounded in the source documents (context for the judge, not a strict checklist). |
| `key_facts` | `list[string]` | Atomic factual claims checked individually by the LLM judge (`key_fact_score` = fraction supported). |
| `answerable` | `boolean` | Whether the corpus contains sufficient information to answer the question (`false` for `metadata_oot` / unanswerable abstention tests). |
| `expected_behavior` | `string` | Expected system behavior (e.g., `"complete_list"`, `"grounded_synthesis"`, `"correct_false_premise"`, `"abstain_missing_metadata"`). |
| `valid_tiers` | `list[string]` | Corpus tiers where this question applies (e.g., `["full"]` or `["core", "full"]`). |
| `notes` | `string \| null` | Annotator notes, edge-case adjudication guidance, or provenance tags. |
| `required_file_ids` | `list[string]` | Corpus file IDs that **must** be identified/covered. |
| `acceptable_file_ids` | `list[string]` | Borderline file IDs scored as neutral (neither reward nor false-positive penalty). |
| `must_not_file_ids` | `list[string]` | Confusable distractor file IDs tracked separately as hard false positives (`must_not_hits`). |
| `required_document_ids` | `list[string]` | Deployable Knowledge internal `documents.id` hashes corresponding to `required_file_ids`. |
| `acceptable_document_ids` | `list[string]` | Deployable Knowledge internal `documents.id` hashes corresponding to `acceptable_file_ids`. |
| `must_not_document_ids` | `list[string]` | Deployable Knowledge internal `documents.id` hashes corresponding to `must_not_file_ids`. |
| `required_titles` | `list[string]` | Human-readable `"<year> <first_author>: <title>"` strings for required works. |
| `evidence` | `list[object]` | Source-grounded evidence objects: `{"file_id": str, "quote": str, "chunk_ids": list[str], "pages": list[int]}`. |
| `source_chunk_ids` | `list[string]` | Deduplicated union of `chunk_ids` across `evidence` entries (used for retrieval recall and trace analysis). |
| `title_group` | `dict[str, str]` | Map from `file_id` to canonical work ID so preprint/published duplicates count as one distinct work. |
| `required_group_count` | `int` | Count of distinct `title_group` values among `required_file_ids`. |

## Building a Custom Question Set

1. Prepare `meta.csv` (`file_id`, `year`, `first_author`, `title`, `title_group`), `chunks.jsonl.gz` (exported DK chunks with `file_id`, `document_id`, `chunk_id`, `page_index`, `content`), and `qdefs_v2.py` defining `Q = [...]`.
2. Run `python3 build_v2.py` to verify every evidence quote resolves to at least one chunk and emit `questions_v2.jsonl`.
3. Run `python3 review_v2.py` to render a human-readable `questions_v2_review.md`.
