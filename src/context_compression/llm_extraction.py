import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import CANDIDATE_K, CHAT_MODEL
from llm_client import chat
from rag_utils import (
    count_tokens,
    create_faiss_store,
    display_documents,
    load_documents,
    print_banner,
    split_documents,
)


def extract_relevant_text(question: str, passage: str) -> str:
    """Copy helpful sentences or return an empty string."""
    prompt = f"""Question:
{question}

Passage:
{passage}

Copy only the sentences from the passage that help answer the question.
Do not add facts that are not in the passage.
If nothing helps, return the single word NONE.
"""
    extracted = chat(prompt).strip()
    if extracted.upper() == "NONE":
        return ""
    return extracted


def main() -> None:
    print_banner("LLM context extraction")
    print(f"Chat model: {CHAT_MODEL}")
    question = (
        "What monthly premium does an employee pay for employee-only coverage "
        "on the Northstar Health PPO?"
    )
    print(f"Question: {question}")

    chunks = split_documents(load_documents())
    store = create_faiss_store(chunks)
    found = store.similarity_search_with_score(question, k=CANDIDATE_K)
    documents = [document for document, _score in found]
    distances = [round(float(score), 4) for _document, score in found]
    display_documents(
        documents,
        distances,
        score_label="FAISS distance (lower is closer)",
        heading="Passages before extraction",
    )

    original_text = "\n\n".join(document.page_content for document in documents)
    extracts = []
    print_banner("Extraction from each passage")
    for index, document in enumerate(documents, start=1):
        extracted = extract_relevant_text(question, document.page_content)
        before = count_tokens(document.page_content)
        after = count_tokens(extracted)
        print(f"\nPassage {index}: {before} tokens before, {after} tokens after")
        print(extracted or "(nothing kept)")
        if extracted:
            extracts.append(extracted)

    compressed = "\n\n".join(extracts)
    print_banner("Token comparison")
    print(f"Tokens in retrieved passages: {count_tokens(original_text)}")
    print(f"Tokens in extracted evidence: {count_tokens(compressed)}")
    print("The answer step below sees only the extracted evidence.")

    answer = chat(
        "Answer the question in two or three sentences using only the evidence.\n\n"
        f"Question: {question}\n\nEvidence:\n{compressed}"
    )
    print_banner("Answer from compressed context")
    print(answer)


if __name__ == "__main__":
    main()
