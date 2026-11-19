"""
One colour assignment for every page, so a metric keeps its colour across RQs.

Plotly's Set2 (suggested earlier) fails colour-vision-deficiency separation
(#e78ac3 vs #8da0cb is ΔE 1.5 under protanopia), so the validated default
categorical palette is used instead. Two slots are below 3:1 contrast on white,
which is why every chart here keeps a legend and the page has a table view.
"""

import plotly.graph_objects as go

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]

RAGAS_METRICS = ["context_precision", "context_recall", "answer_relevance", "faithfulness"]
METRIC_LABELS = {
    "context_precision": "Context precision",
    "context_recall": "Context recall",
    "answer_relevance": "Answer relevance",
    "faithfulness": "Faithfulness",
    "precision@5": "Precision@5",
    "recall@5": "Recall@5",
    "mrr": "MRR",
    "recall@1": "Recall@1",
    "recall@10": "Recall@10",
    "mrr@10": "MRR@10",
    "ndcg@10": "nDCG@10",
    "recall@3": "Recall@3",
    "mrr@5": "MRR@5",
    "answer_correctness": "Answer correctness",
    "refusal_rate": "Refusal rate",
}
# Fixed by entity, never by rank — filtering metrics must not repaint the others.
# answer_correctness (RQ4 onwards) takes the fifth slot, after the four RAGAS metrics
METRIC_COLORS = dict(zip([*RAGAS_METRICS, "answer_correctness"], SERIES))
RETRIEVAL_METRICS = ["recall@5", "mrr@10", "ndcg@10"]
RETRIEVAL_METRIC_COLORS = dict(zip(RETRIEVAL_METRICS, SERIES))

# Embedding models, RQ2 onwards. Five slots pass the CVD validator (worst adjacent
# protan ΔE 9.1); slots 3–5 are below 3:1 on white, so the legend and table stay
EMBEDDING_MODELS = [
    "text-embedding-3-small",
    "text-embedding-3-large",
    "jina-embeddings-v3",
    "BAAI/bge-m3",
    "Qwen/Qwen3-Embedding-0.6B",
]
MODEL_COLORS = dict(zip(EMBEDDING_MODELS, SERIES))

SIGNIFICANT_COLOR = "#2a78d6"
NOT_SIGNIFICANT_COLOR = "#898781"
SEQUENTIAL_SCALE = ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]

INK_SECONDARY = "#52514e"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"


def style(fig: go.Figure, height: int = 420) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=50, b=10),
        font=dict(color=INK_SECONDARY),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title_text=""),
        hoverlabel=dict(bgcolor="white"),
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=BASELINE, linecolor=BASELINE)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=BASELINE, linecolor=BASELINE)
    return fig

# Retrieval strategy families, RQ3 onwards. Same five validated slots as the models;
# variants within a family (alpha values, rerankers) are told apart by label, not hue
STRATEGY_FAMILIES = ["Vector", "BM25", "Hybrid", "Hybrid + reranking", "HyDE"]
STRATEGY_COLORS = dict(zip(STRATEGY_FAMILIES, SERIES))

# Generation LLMs, RQ4 onwards: OpenAI blue/orange, Anthropic green/amber
LLM_MODELS = ["gpt-4o-mini", "gpt-4o", "claude-haiku-5-5", "claude-sonnet-5-5"]
LLM_COLORS = dict(zip(LLM_MODELS, SERIES))

# Research questions, RQ6 onwards (cross-RQ charts): one slot per RQ that produced the run
RQ_GROUPS = ["RQ1", "RQ2", "RQ3", "RQ4", "RQ5"]
RQ_COLORS = dict(zip(RQ_GROUPS, SERIES))
