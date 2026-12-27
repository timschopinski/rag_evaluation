import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from guide.data import RQ2_RETRIEVAL, TOP_K_STAGE, chunk_counts, per_query, relevant_chunks
from guide.drawing import CORRECT_FILL, ERROR_FILL, INK, CellNames, confusion_grid, line, titled
from shared.classification import ConfusionMatrix
from shared.metrics import retrieval_metrics_at_ks
from theme import MODEL_COLORS, SERIES

EXAMPLE_RANKING = ["B", "A", "A", "C", "D"]
CUTOFFS = [1, 3, 5, 10]
VECTOR_RUN = "rq4-top-k-10"


def ranking_example() -> go.Figure:
    ks = list(range(1, len(EXAMPLE_RANKING) + 1))
    scores = retrieval_metrics_at_ks(EXAMPLE_RANKING, ["A"], ks)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.26, 0.74], vertical_spacing=0.06)
    for position, product in enumerate(EXAMPLE_RANKING, start=1):
        fig.add_shape(type="rect", x0=position - 0.42, x1=position + 0.42, y0=0, y1=1, line_width=0,
                      fillcolor=CORRECT_FILL if product == "A" else ERROR_FILL, row=1, col=1)
        fig.add_annotation(x=position, y=0.5, text=f"<b>produkt {product}</b><br>{'trafny' if product == 'A' else 'nietrafny'}",
                           showarrow=False, font=dict(color=INK), row=1, col=1)
    fig.add_trace(go.Scatter(x=[], y=[], showlegend=False), row=1, col=1)
    for slot, metric in enumerate(["precision", "recall", "mrr", "ndcg"]):
        values = [scores[f"{metric}@{k}"] for k in ks]
        fig.add_trace(line(ks, values, {"mrr": "MRR", "ndcg": "nDCG"}.get(metric, metric.capitalize()) + "@k", slot),
                      row=2, col=1)
    fig.update_yaxes(visible=False, range=[0, 1], row=1, col=1)
    fig.update_yaxes(title="Wartość", range=[-0.05, 1.1], row=2, col=1)
    fig.update_xaxes(range=[0.5, 5.5], tickvals=ks)
    fig.update_xaxes(title="k (ile pierwszych wyników bierzemy)", row=2, col=1)
    return titled(fig, "Jeden ranking, cztery metryki", 480)


def rank_discount() -> go.Figure:
    ranks = np.arange(1, 11)
    reciprocal, discounted = 1 / ranks, 1 / np.log2(ranks + 1)
    labelled = {1, 2, 3, 5, 10}
    fig = go.Figure([
        line(ranks, discounted, "nDCG = 1 / log₂(pozycja + 1)", 2,
             [f"{v:.2f}" if r in labelled else "" for r, v in zip(ranks, discounted)]),
        line(ranks, reciprocal, "MRR = 1 / pozycja", 1,
             [f"{v:.2f}" if r in labelled and r > 1 else "" for r, v in zip(ranks, reciprocal)]),
    ])
    fig.update_xaxes(title="Pozycja pierwszego trafienia", tickvals=ranks)
    fig.update_yaxes(title="Wynik pytania", range=[0, 1.12])
    return titled(fig, "MRR karze spadek w rankingu mocniej niż nDCG", 400)


def _retrieved_relevant(k: int) -> pd.Series:
    return (per_query(TOP_K_STAGE, VECTOR_RUN)[f"precision@{k}"] * k).round()


def precision_recall_at_k() -> go.Figure:
    relevant = relevant_chunks()
    run = per_query(TOP_K_STAGE, VECTOR_RUN)
    ceiling = [float((np.minimum(relevant, k) / k).mean()) for k in CUTOFFS]
    fig = go.Figure([
        line(CUTOFFS, [run[f"recall@{k}"].mean() for k in CUTOFFS], "Recall@k: czy produkt trafiony", 0),
        line(CUTOFFS, [(_retrieved_relevant(k) / relevant).mean() for k in CUTOFFS],
             "Recall@k: ile chunków produktu", 2),
        line(CUTOFFS, [run[f"precision@{k}"].mean() for k in CUTOFFS], "Precision@k", 1),
    ])
    fig.add_trace(go.Scatter(x=CUTOFFS, y=ceiling, name="Maksimum możliwe dla precision@k", mode="lines",
                             line=dict(width=1.5, dash="dash", color=INK)))
    fig.update_xaxes(title="k", tickvals=CUTOFFS)
    fig.update_yaxes(title="Średnia z 300 pytań", range=[0, 1.05])
    return titled(fig, "Precision spada z k, bo trafnych chunków jest mało", 440, legend_rows=2)


def first_hit_positions() -> go.Figure:
    order = ["1", "2", "3", "4–5", "6–10", "brak w top-10"]
    fig = go.Figure()
    for model, run in [("text-embedding-3-small", "rq2-embedding-text-embedding-3-small"),
                       ("BAAI/bge-m3", "rq2-embedding-bge-m3")]:
        reciprocal = per_query(RQ2_RETRIEVAL, run)["mrr@10"]
        counts = reciprocal.map(_position_label).value_counts().reindex(order, fill_value=0)
        mean = f"{reciprocal.mean():.3f}"
        fig.add_trace(go.Bar(x=order, y=counts, name=f"{model} (MRR@10 = {mean})", marker_color=MODEL_COLORS[model],
                             text=counts, textposition="outside", cliponaxis=False))
    fig.update_layout(barmode="group")
    fig.update_xaxes(title="Pozycja pierwszego chunka właściwego produktu")
    fig.update_yaxes(title="Liczba pytań (z 300)", range=[0, 310])
    return titled(fig, "Skąd bierze się różnica MRR: ile trafień jest na 1. miejscu", 420)


def _position_label(reciprocal_rank: float) -> str:
    if reciprocal_rank == 0:
        return "brak w top-10"
    position = round(1 / reciprocal_rank)
    if position <= 3:
        return str(position)
    return "4–5" if position <= 5 else "6–10"


def chunk_confusion_at(k: int) -> ConfusionMatrix:
    relevant = relevant_chunks()
    hits = int(_retrieved_relevant(k).sum())
    retrieved = k * len(relevant)
    decisions = int(chunk_counts().sum()) * len(relevant)
    missed = int(relevant.sum()) - hits
    return ConfusionMatrix(tp=hits, fp=retrieved - hits, fn=missed, tn=decisions - retrieved - missed)


def chunk_confusions() -> go.Figure:
    names = CellNames("trafny", "nietrafny", "Chunk w rzeczywistości", "w top-k → trafny, poza → nietrafny")
    return confusion_grid({f"k = {k}": chunk_confusion_at(k) for k in (1, 3, 5)}, names,
                          "Decyzje o chunkach: 300 pytań × 1128 chunków", 400)
