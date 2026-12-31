### 1. Problem with Foundational RAG

Foundational RAG pastes retrieved passages into the answer prompt. Those passages contain the useful fact and a lot of neighboring rules. The model has to find the fact, and you pay tokens for text that does not answer the question.

Example: a benefits chunk can mention the $85 medical premium, the 401k match, and the wellness stipend. The question only asks for the employee-only premium. A broad search about monthly cost and 30-day deadlines can also return refund rules and expense deadlines that the premium question does not need.

### 2. Understanding the Advanced RAG Technique

Context compression shrinks the retrieved text before answer generation. The answer model should see evidence, not the raw search dump.

Workflow:

1. Retrieve a wider candidate set (`CANDIDATE_K`).
2. Remove text that does not help.
3. Count tokens before and after.
4. Ask for the answer from the smaller context only.

This folder shows two variations.

**LLM extraction** (`llm_extraction.py`) keeps the passages and asks the model to copy only the sentences that help. The question is the Northstar Health PPO employee-only premium. Extra sentences in an otherwise relevant passage are dropped. If a passage contributes nothing, the model is told to return `NONE`. The script prints token counts and then answers from the extracts.

**Relevance filtering** (`relevance_filtering.py`) makes a keep-or-drop decision for each whole passage. The search query is intentionally broader than the answer question: the monthly health premium and tasks that must be finished within 30 days. The filter question is only the Northstar Health PPO employee-only premium. Passages about a different 30-day rule should be dropped. Dropped text is not included in the answer prompt. The script prints the decision, the reason, and the tokens removed.

Extraction is the finer tool. It can keep one sentence from a long passage. Filtering is the coarser tool. It removes an entire passage.

### 3. Practical Considerations

- Advantages: lower token use, less distraction, and a prompt that is easier to inspect.
- Disadvantages: each passage needs another model call. An aggressive filter can drop the only useful sentence.
- Trade-off: extraction preserves more of a mixed passage and costs a generation. Filtering is a simpler yes-or-no and can throw away useful context sitting beside an off-topic sentence.
- Use extraction when chunks are long and only a sentence or two answers the question. Use filtering when the search often returns the wrong document entirely.
- Avoid compression when the top passages are already short and entirely about the question. The extra calls do not change the answer.
- In industry, contract review extracts clauses before summarization, and support bots drop unrelated articles before they draft a reply.
