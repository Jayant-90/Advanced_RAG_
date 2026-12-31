# Advanced RAG Project

A hands-on set of Python scripts for learners who already know Python, foundational RAG, and LangChain. Each script teaches one advanced retrieval technique. Nothing here combines every technique into a single pipeline.

The sample company is **Northwind Analytics**. Its product is **Atlas CRM**. The documents are synthetic, and they overlap on purpose. The 2023 handbook says 15 annual-leave days. The 2024 leave policy says 18. Refunds, expense deadlines, and API limits all use similar words so you can see why retrieval choices matter.

## Techniques

| Folder | What the scripts show |
| --- | --- |
| `src/advanced_chunking` | Recursive splitting, semantic splitting, heading-aware splitting |
| `src/hybrid_retrieval` | FAISS dense search, BM25 sparse search, Reciprocal Rank Fusion |
| `src/query_transformation` | Rewriting, decomposition, step-back questions |
| `src/multi_query_retrieval` | Several search queries from one question, then deduped hits |
| `src/hyde` | Search with a hypothetical answer passage |
| `src/metadata_filtering` | One filter, several filters, and a function filter |
| `src/reranking` | A local cross-encoder and a Gemini reranker |
| `src/context_compression` | Sentence extraction and keep-or-drop filtering |
| `src/parent_child_retrieval` | Small child hits expanded to a parent or a sentence window |
| `src/long_context_rag` | A token budget, then an order that keeps strong passages at the ends |
| `src/multi_source_retrieval` | One search per department, and a model that routes the question |

Every technique folder also has a `notes.md` file with the same three sections: the foundational-RAG problem, how the technique works, and when to use it.

## Technology stack

- Python 3.11 or newer
- LangChain (`langchain`, `langchain-google-genai`, `langchain-community`, `langchain-text-splitters`)
- Gemini chat and embedding models
- FAISS for vector search
- BM25 (`rank-bm25` through LangChain's `BM25Retriever`)
- A small local cross-encoder from `sentence-transformers` for one reranking script

Gemini is the LLM and embedding provider. The cross-encoder is local because that lesson is about a cross-encoder, not about another chat vendor.

## Project structure

```text
Advanced-RAG-Project/
├── config.py
├── llm_client.py
├── rag_utils.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── data/
│   ├── documents/          PDF, DOCX, TXT, and CSV knowledge base
│   └── metadata/
│       └── documents.json  department, type, year, category, source, title
└── src/
    ├── advanced_chunking/
    ├── hybrid_retrieval/
    ├── query_transformation/
    ├── multi_query_retrieval/
    ├── hyde/
    ├── metadata_filtering/
    ├── reranking/
    ├── context_compression/
    ├── parent_child_retrieval/
    ├── long_context_rag/
    └── multi_source_retrieval/
```

## Shared files

`config.py` holds the chat model, the embedding model, chunk size, overlap, top-k, the token budget, and the data paths. Change a value there when you want every script to follow it.

`llm_client.py` loads `.env` from the project root, checks `GOOGLE_API_KEY`, and creates `ChatGoogleGenerativeAI` and `GoogleGenerativeAIEmbeddings`. If the key is missing, the script stops with instructions instead of a long stack trace from the SDK.

`rag_utils.py` loads the sample files, attaches metadata, splits text, builds an in-memory FAISS index, and prints passages. It also has `save_faiss_store` and `load_faiss_store` if you later want to reuse an index. The lessons build a fresh index so each run shows the full path. Only load an index you created yourself. LangChain requires `allow_dangerous_deserialization` because a saved index uses pickle.

## Setup

From the project root in PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
copy .env.example .env
```

On macOS or Linux, activate with `source .venv/bin/activate` and copy the example with `cp .env.example .env`.

Open `.env` and replace the placeholder:

```text
GOOGLE_API_KEY=your_google_api_key_here
```

Use your real key. Do not put the key in a Python file. `.env` is listed in `.gitignore`.

The chat model defaults to `gemini-2.5-flash` and embeddings use `gemini-embedding-001`. You can change either name in `config.py`.

The first run of `src/reranking/cross_encoder_reranking.py` downloads `cross-encoder/ms-marco-MiniLM-L-6-v2`. `sentence-transformers` installs PyTorch as a dependency, so the requirements install is larger than the other lessons.

## Run a lesson

Run each command from the project root. Paths inside the scripts are based on the file location, and the API key is read from the project `.env`.

These two lessons do not call Gemini:

```powershell
python src/advanced_chunking/recursive_chunking.py
python src/advanced_chunking/structure_aware_chunking.py
```

BM25 also runs without Gemini:

```powershell
python src/hybrid_retrieval/sparse_retrieval.py
```

The other lessons call Gemini for embeddings, chat, or both:

```powershell
python src/advanced_chunking/semantic_chunking.py
python src/hybrid_retrieval/dense_retrieval.py
python src/hybrid_retrieval/hybrid_retrieval.py
python src/query_transformation/query_rewriting.py
python src/query_transformation/query_decomposition.py
python src/query_transformation/step_back_prompting.py
python src/multi_query_retrieval/multi_query_retrieval.py
python src/hyde/hyde_retrieval.py
python src/metadata_filtering/metadata_filtering.py
python src/reranking/cross_encoder_reranking.py
python src/reranking/llm_reranking.py
python src/context_compression/llm_extraction.py
python src/context_compression/relevance_filtering.py
python src/parent_child_retrieval/parent_document_retrieval.py
python src/parent_child_retrieval/sentence_window_retrieval.py
python src/long_context_rag/long_context_retrieval.py
python src/long_context_rag/context_ordering.py
python src/multi_source_retrieval/multi_source_retrieval.py
python src/multi_source_retrieval/source_routing.py
```

Each script prints the query, any rewritten query, the retrieved text, the metadata, and scores when that technique has scores. Change the query near the top of `main()` and run the file again.

## Sample knowledge base

| File | Department | Year | What it is for |
| --- | --- | --- | --- |
| `hr_leave_policy.txt` | Human Resources | 2024 | Current leave rules, including 18 annual-leave days |
| `employee_handbook.pdf` | Human Resources | 2023 | Older handbook, including the outdated 15-day allowance |
| `benefits_guide.docx` | Human Resources | 2024 | Medical premium, 401k match, wellness stipend |
| `onboarding_guide.docx` | Human Resources | 2024 | Laptop, probation, and enrollment timing |
| `product_atlas_guide.pdf` | Product | 2024 | Plan prices, rate limits, satisfaction guarantee |
| `atlas_release_notes.txt` | Product | 2025 | Version 4.2: Okta, import cap, Outlook limit |
| `technical_troubleshooting.txt` | Customer Support | 2025 | `AUTH-401`, `SYNC-TIMEOUT`, `RATE-429` |
| `customer_faq.csv` | Customer Support | 2025 | One document per FAQ row |
| `finance_quarterly.csv` | Finance | 2024 | Quarterly revenue, headcount, and retention |
| `expense_policy.txt` | Finance | 2024 | Hotel cap, meals, and report deadlines |
| `it_security_policy.txt` | Information Technology | 2024 | Passwords, MFA, VPN, incident reporting |
| `operations_brief.txt` | Operations | 2025 | Several topics in one note, used for semantic chunking |

Metadata for every file is in `data/metadata/documents.json`.
