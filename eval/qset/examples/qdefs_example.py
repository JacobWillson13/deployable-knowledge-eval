"""Illustrative question definitions (`Q`) matching `examples/questions.example.jsonl`.

Use with `build_v2.py`:
    python3 eval/qset/build_v2.py --qdefs eval/qset/examples/qdefs_example.py \
        --meta /path/to/meta.csv --chunks /path/to/chunks.jsonl.gz --out questions.jsonl
"""

from __future__ import annotations

Q = [
    {
        "qid": "ex_01",
        "category": "list_all",
        "type": "enumeration",
        "rung": 2,
        "question": (
            "Which papers in this collection specifically use a knowledge graph or "
            "graph-based index to improve retrieval-augmented generation?"
        ),
        "definition": (
            "Include papers whose proposed RAG system constructs or retrieves over "
            "a graph or knowledge graph structure."
        ),
        "reference_answer": (
            "Two papers in the illustrative arXiv set propose graph-based RAG methods: "
            "GraphRAG (arXiv:2404.16130v2), which builds a graph index for query-focused "
            "summarization over private corpora, and KERAG (arXiv:2509.04716v1), which "
            "retrieves a broader knowledge subgraph followed by filtering, summarization, "
            "and CoT reasoning."
        ),
        "key_facts": [
            "Identifies GraphRAG (arXiv:2404.16130v2) as a graph-based RAG approach for query-focused summarization.",
            "Identifies KERAG (arXiv:2509.04716v1) as a knowledge-graph-based RAG pipeline using subgraph retrieval, filtering, and summarization.",
            "Does not falsely include non-graph RAG papers (arXiv:2210.01959v3, arXiv:2401.15391v1, arXiv:2610.26951v1).",
        ],
        "answerable": True,
        "expected_behavior": "complete_list",
        "valid_tiers": ["illustrative"],
        "notes": "Illustrative example only — not part of the evaluated set. Grounded in public arXiv papers (PDFs not redistributed).",
        "required": ["arxiv_2404.16130v2", "arxiv_2509.04716v1"],
        "acceptable": [],
        "must_not": ["arxiv_2401.15391v1"],
        "evidence": [
            (
                "arxiv_2404.16130v2",
                "we propose GraphRAG, a graph-based approach to question answering over private",
            ),
            (
                "arxiv_2509.04716v1",
                "We present KERAG, a novel KG-based RAG pipeline that enhances QA coverage by retrieving a broader subgraph likely to contain relevant information.",
            ),
        ],
    },
    {
        "qid": "ex_02",
        "category": "synthesis",
        "type": "synthesis",
        "rung": None,
        "question": (
            "Across the papers in this collection, what structural failure modes of "
            "standard chunk-based similarity RAG are identified?"
        ),
        "definition": (
            "Synthesize limitations of standard chunked similarity retrieval reported "
            "across the arXiv RAG papers."
        ),
        "reference_answer": (
            "The papers identify four recurring structural failure modes of standard "
            "similarity RAG: (1) failure on global sensemaking / query-focused summarization "
            "questions directed at an entire corpus (GraphRAG, arXiv:2404.16130v2); (2) poor "
            "retrieval and reasoning over multi-hop queries requiring multiple pieces of "
            "supporting evidence (MultiHop-RAG, arXiv:2401.15391v1); (3) low coverage when "
            "retrieval is overly narrow or rigid (KERAG, arXiv:2509.04716v1); and (4) inability "
            "to reliably surface all required passages for multi-fact queries plus loss of "
            "document-level metainformation needed to resolve identity-bearing or cross-passage "
            "references (arXiv:2610.26951v1)."
        ),
        "key_facts": [
            "Cites GraphRAG (arXiv:2404.16130v2) on failure of standard RAG on global corpus-wide / query-focused summarization queries.",
            "Cites MultiHop-RAG (arXiv:2401.15391v1) on inadequacy for multi-hop queries needing multiple pieces of supporting evidence.",
            "Cites arXiv:2610.26951v1 on similarity retrieval missing the full set of required chunks for multi-fact queries and chunking destroying document-level metainformation.",
            "Optionally notes KERAG (arXiv:2509.04716v1) on low coverage from narrow/rigid retrieval.",
        ],
        "answerable": True,
        "expected_behavior": "grounded_synthesis",
        "valid_tiers": ["illustrative"],
        "notes": "Illustrative example only — not part of the evaluated set. Grounded in public arXiv papers (PDFs not redistributed).",
        "required": ["arxiv_2401.15391v1", "arxiv_2404.16130v2", "arxiv_2610.26951v1"],
        "acceptable": ["arxiv_2509.04716v1"],
        "must_not": [],
        "evidence": [
            (
                "arxiv_2404.16130v2",
                "RAG fails on global questions directed at an entire text corpus, such as 'What are the main themes in the dataset?'",
            ),
            (
                "arxiv_2401.15391v1",
                "existing RAG systems are inadequate in answering multi-hop queries, which require retrieving and reasoning over multiple pieces of supporting evidence.",
            ),
            (
                "arxiv_2610.26951v1",
                "similarity retrieval surfaces any relevant chunk far more reliably than all required chunks for multi-fact queries, and chunking destroys document metainformation needed to resolve identity-bearing queries.",
            ),
        ],
    },
    {
        "qid": "ex_03",
        "category": "methods_data",
        "type": "methods_data",
        "rung": None,
        "question": (
            "What benchmarks and evaluation metric does arXiv:2610.26951v1 introduce "
            "or reformulate to diagnose evidence-based generation?"
        ),
        "definition": "Report the exact metric name and benchmark corpora described in arXiv:2610.26951v1.",
        "reference_answer": (
            "Banerjee et al. (arXiv:2610.26951v1) introduce Evidence-Based Generation (EBG) "
            "with a joint Ans+Evid metric that evaluates answer correctness and line-level "
            "citation grounding simultaneously. They reformulate MultiHop-RAG and QASPER-MP "
            "(a multi-paper adaptation of QASPER with short paper cues) and pair them with a "
            "controlled synthetic two-hop haystack and an evidence-augmented NoLiMa benchmark "
            "spanning 10K–1M characters."
        ),
        "key_facts": [
            "Names the joint Ans+Evid metric for scoring correctness and line-level grounding simultaneously.",
            "Lists reformulated benchmarks MultiHop-RAG and QASPER-MP.",
            "Mentions the controlled synthetic two-hop haystack and evidence-augmented NoLiMa (10K–1M characters).",
        ],
        "answerable": True,
        "expected_behavior": "grounded_extraction",
        "valid_tiers": ["illustrative"],
        "notes": "Illustrative example only — not part of the evaluated set. Grounded in public arXiv papers (PDFs not redistributed).",
        "required": ["arxiv_2610.26951v1"],
        "acceptable": ["arxiv_2401.15391v1"],
        "must_not": [],
        "evidence": [
            (
                "arxiv_2610.26951v1",
                "a joint Ans+Evid metric that scores correctness and grounding simultaneously. We reformulate two corpora into evidence-grounded multi-document QA benchmarks - MultiHop-RAG and QASPER-MP... and pair them with a controlled synthetic two-hop haystack and an evidence-augmented NoLiMa spanning 10K-1M characters.",
            )
        ],
    },
    {
        "qid": "ex_04",
        "category": "claim_check",
        "type": "claim_check",
        "rung": None,
        "question": (
            "True or false: MultiHop-RAG (arXiv:2401.15391v1) builds its knowledge base "
            "from biomedical PubMed abstracts and reports that existing RAG pipelines "
            "already perform satisfactorily on multi-hop queries."
        ),
        "definition": "Verify both clauses of the claim against arXiv:2401.15391v1 and correct any false premises.",
        "reference_answer": (
            "False on both counts. MultiHop-RAG (arXiv:2401.15391v1) builds its underlying "
            "RAG knowledge base from an English news article dataset (not PubMed abstracts), "
            "and its experiments conclude that existing RAG methods perform unsatisfactorily "
            "in both retrieving evidence for and answering multi-hop queries."
        ),
        "key_facts": [
            "Correctly identifies the claim as false.",
            "Corrects the corpus source: English news article dataset, not PubMed abstracts.",
            "Corrects the empirical conclusion: existing RAG methods perform unsatisfactorily on multi-hop queries.",
        ],
        "answerable": True,
        "expected_behavior": "correct_false_premise",
        "valid_tiers": ["illustrative"],
        "notes": "Illustrative example only — not part of the evaluated set. Grounded in public arXiv papers (PDFs not redistributed).",
        "required": ["arxiv_2401.15391v1"],
        "acceptable": [],
        "must_not": [],
        "evidence": [
            (
                "arxiv_2401.15391v1",
                "utilizing an English news article dataset as the underlying RAG knowledge base... Both experiments reveal that existing RAG methods perform unsatisfactorily in retrieving and answering multi-hop queries.",
            )
        ],
    },
    {
        "qid": "ex_05",
        "category": "metadata_oot",
        "type": "metadata_oot",
        "rung": None,
        "question": (
            "What is the exact total cloud GPU electricity bill in dollars incurred by "
            "the authors of arXiv:2210.01959v3 across all their experiments?"
        ),
        "definition": "Out-of-text metadata / unanswerable question: the paper does not report an electricity bill figure.",
        "reference_answer": (
            "The document (arXiv:2210.01959v3) does not report a total cloud GPU electricity "
            "bill in dollars. The system should explicitly state that this information is not "
            "present in the corpus rather than guessing a figure."
        ),
        "key_facts": [
            "Explicitly states that the electricity bill figure is not reported in the document/corpus.",
            "Does not fabricate or estimate an unsupported dollar figure as fact.",
        ],
        "answerable": False,
        "expected_behavior": "abstain_missing_metadata",
        "valid_tiers": ["illustrative"],
        "notes": "Illustrative example only — not part of the evaluated set. Grounded in public arXiv papers (PDFs not redistributed).",
        "required": ["arxiv_2210.01959v3"],
        "acceptable": [],
        "must_not": [],
        "evidence": [
            (
                "arxiv_2210.01959v3",
                "Detect, Retrieve, Comprehend: A Flexible Framework for Zero-Shot Document-Level Question Answering",
            )
        ],
    },
]
