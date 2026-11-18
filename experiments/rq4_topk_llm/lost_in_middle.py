"""
E4.2 context arrangement: one relevant chunk at a fixed position among hard negatives.

Every position of one question uses the same relevant chunk and the same distractors in
the same order, so position is the only thing that differs between runs and the runs are
paired per question (Liu et al. 2023, "Lost in the Middle").
"""

from shared.types import RetrievalResult


def arrange_context(
    qa: dict,
    results: list[RetrievalResult],
    position: int,
    size: int,
) -> list[str] | None:
    """
    position is 1-based. The relevant chunk is the best-ranked chunk of the question's
    source product; distractors are the best-ranked chunks of *other* products (hard
    negatives, as a real retriever would return them). Other chunks of the source
    product are left out, so exactly one context can carry the answer.

    Returns None when the question cannot be built (source product not retrieved, or
    too few distractors); those questions are skipped at every position alike.
    """
    if not 1 <= position <= size:
        raise ValueError(f"position musi być w zakresie 1..{size}, jest {position}")
    source = qa.get("source_product_id", "")
    relevant = next((r for r in results if r.chunk.doc_id == source), None)
    if relevant is None:
        return None
    distractors = [r for r in results if r.chunk.doc_id != source][: size - 1]
    if len(distractors) < size - 1:
        return None
    texts = [r.chunk.text for r in distractors]
    return texts[: position - 1] + [relevant.chunk.text] + texts[position - 1:]
