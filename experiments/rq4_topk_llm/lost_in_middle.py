"""
E4.2 context arrangement: one relevant chunk at a fixed position among hard negatives.

Every position of one question uses the same relevant chunk and the same distractors in
the same order, so position is the only thing that differs between runs and the runs are
paired per question (Liu et al. 2023, "Lost in the Middle").

Candidate rule, the same for every question:
  relevant    = the source product's highest-scoring chunk under the run's embedder and cosine
  distractors = the size − 1 highest-scoring chunks of OTHER products, in rank order
Both are read from the top-LITM_POOL retrieved list. If the source product is not in that
list, the list is extended deterministically until its first chunk would appear: the source's
best chunk is fetched by the same query restricted to that product (source_lookup; same model,
same score), which is exactly the first source chunk of a deeper ranking. Distractors do not
change, because the first size − 1 non-source chunks of a deeper ranking are those of the pool.
For every question whose source is in the pool the rule gives the original context.

E4.2 controls the context, so a question built through source_lookup tells nothing about
retrieval quality: its natural retrieval metrics (recall@10 etc.) stay as measured (0).
"""

from collections.abc import Callable

from shared.types import RetrievalResult

# (question, source product id) -> that product's highest-scoring chunk, or None
SourceLookup = Callable[[str, str], RetrievalResult | None]


def relevant_chunk(
    qa: dict,
    results: list[RetrievalResult],
    source_lookup: SourceLookup | None = None,
) -> tuple[RetrievalResult | None, bool]:
    """(the source product's best chunk, whether the pool had to be extended to find it)."""
    source = qa.get("source_product_id", "")
    found = next((r for r in results if r.chunk.doc_id == source), None)
    if found is not None or not source or source_lookup is None:
        return found, False
    extended = source_lookup(qa["question"], source)
    return extended, extended is not None


def arrange_context(
    qa: dict,
    results: list[RetrievalResult],
    position: int,
    size: int,
    source_lookup: SourceLookup | None = None,
) -> list[str] | None:
    """
    position is 1-based. Other chunks of the source product are left out, so exactly one
    context can carry the answer.

    Returns None when the question cannot be built (source product not found even after the
    extension, or too few distractors); those questions are skipped at every position alike.
    """
    if not 1 <= position <= size:
        raise ValueError(f"position musi być w zakresie 1..{size}, jest {position}")
    source = qa.get("source_product_id", "")
    relevant, _ = relevant_chunk(qa, results, source_lookup)
    if relevant is None:
        return None
    distractors = [r for r in results if r.chunk.doc_id != source][: size - 1]
    if len(distractors) < size - 1:
        return None
    texts = [r.chunk.text for r in distractors]
    return texts[: position - 1] + [relevant.chunk.text] + texts[position - 1:]
