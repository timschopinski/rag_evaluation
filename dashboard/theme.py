"""
One colour assignment for every page, so a metric keeps its colour across RQs.

Plotly's Set2 (suggested earlier) fails colour-vision-deficiency separation
(#e78ac3 vs #8da0cb is ΔE 1.5 under protanopia), so the validated default
categorical palette is used instead. Two slots are below 3:1 contrast on white,
which is why every chart here keeps a legend and the page has a table view.
"""

import plotly.graph_objects as go

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]

RAGAS_METRICS = ["context_precision", "context_recall", "answer_relevance", "faithfulness"]
METRIC_LABELS = {
    "context_precision": "Context precision",
    "context_recall": "Context recall",
    "answer_relevance": "Answer relevance",
    "faithfulness": "Faithfulness",
    "precision@5": "Precision@5",
    "recall@5": "Recall@5",
    "mrr": "MRR",
}
# Fixed by entity, never by rank — filtering metrics must not repaint the others
METRIC_COLORS = dict(zip(RAGAS_METRICS, SERIES))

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
