from dataclasses import dataclass

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from shared.classification import ConfusionMatrix
from theme import BASELINE, INK_SECONDARY, SERIES, style

INK = "#1f1e1b"
CORRECT_FILL = "#cde2fb"
ERROR_FILL = "#fbdccd"
NODE_FILLS = {"data": "#e6f0fc", "step": "#ffffff", "result": "#dff5ec", "reject": "#fbe6dc", "judge": "#fdf1d3"}


@dataclass(frozen=True)
class Node:
    x: float
    y: float
    text: str
    kind: str = "step"
    width: float = 20
    height: float = 14


@dataclass(frozen=True)
class CellNames:
    positive: str
    negative: str
    actual_axis: str
    predicted_axis: str


def titled(fig: go.Figure, title: str, height: int, legend_rows: int = 1) -> go.Figure:
    style(fig, height=height)
    fig.update_layout(
        template="plotly_white",
        title=dict(text=f"<b>{title}</b>", x=0.012, xref="container", y=1, yref="container", yanchor="top",
                   pad=dict(t=14), font=dict(size=16, color=INK)),
        margin=dict(l=10, r=20, t=62 + 24 * legend_rows, b=10),
        plot_bgcolor="white", paper_bgcolor="white", font=dict(size=13, color=INK_SECONDARY),
        bargap=0.35,
    )
    return fig


def flow(nodes: dict[str, Node], edges: list[tuple[str, str]], title: str, height: int) -> go.Figure:
    fig = go.Figure()
    for node in nodes.values():
        fig.add_shape(type="rect", x0=node.x - node.width / 2, x1=node.x + node.width / 2,
                      y0=node.y - node.height / 2, y1=node.y + node.height / 2,
                      fillcolor=NODE_FILLS[node.kind], line=dict(color=BASELINE, width=1), layer="below")
        fig.add_annotation(x=node.x, y=node.y, text=node.text, showarrow=False, font=dict(size=12.5, color=INK))
    for source, target in edges:
        _add_arrow(fig, nodes[source], nodes[target])
    fig.update_xaxes(visible=False, range=[0, 100])
    fig.update_yaxes(visible=False, range=[0, 100])
    titled(fig, title, height, legend_rows=0)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


def _add_arrow(fig: go.Figure, source: Node, target: Node) -> None:
    horizontal_gap = abs(target.x - source.x) - (source.width + target.width) / 2
    if horizontal_gap >= 0:
        direction = 1 if target.x > source.x else -1
        start = (source.x + direction * source.width / 2, source.y)
        end = (target.x - direction * target.width / 2, target.y)
    else:
        direction = 1 if target.y > source.y else -1
        start = (source.x, source.y + direction * source.height / 2)
        end = (target.x, target.y - direction * target.height / 2)
    fig.add_annotation(x=end[0], y=end[1], ax=start[0], ay=start[1], xref="x", yref="y", axref="x", ayref="y",
                       text="", showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=1.6, arrowcolor=INK_SECONDARY)


def confusion_grid(matrices: dict[str, ConfusionMatrix], names: CellNames, title: str, height: int = 380,
                   footer: bool = True) -> go.Figure:
    fig = make_subplots(rows=1, cols=len(matrices), subplot_titles=list(matrices), horizontal_spacing=0.05,
                        shared_yaxes=True)
    for column, matrix in enumerate(matrices.values(), start=1):
        _add_confusion(fig, matrix, column, footer)
    fig.update_xaxes(range=[0, 2], tickvals=[0.5, 1.5], ticktext=[names.positive, names.negative],
                     title=names.predicted_axis, showgrid=False)
    fig.update_yaxes(range=[0, 2], tickvals=[1.5, 0.5], ticktext=[names.positive, names.negative], showgrid=False)
    fig.update_yaxes(title=names.actual_axis, col=1)
    titled(fig, title, height, legend_rows=1)
    if footer:
        fig.update_layout(margin_b=112)
    return fig


def _add_confusion(fig: go.Figure, matrix: ConfusionMatrix, column: int, footer: bool) -> None:
    cells = [("TP", matrix.tp, 0, 1, CORRECT_FILL), ("FN", matrix.fn, 1, 1, ERROR_FILL),
             ("FP", matrix.fp, 0, 0, ERROR_FILL), ("TN", matrix.tn, 1, 0, CORRECT_FILL)]
    fig.add_trace(go.Scatter(
        x=[x + 0.5 for _, _, x, _, _ in cells], y=[y + 0.5 for _, _, _, y, _ in cells], mode="text",
        text=[f"<b>{value:,}</b><br>{name}".replace(",", " ") for name, value, _, _, _ in cells],
        textfont=dict(size=17, color=INK), showlegend=False, hoverinfo="skip"), row=1, col=column)
    for _, _, x, y, fill in cells:
        fig.add_shape(type="rect", x0=x + 0.02, x1=x + 0.98, y0=y + 0.02, y1=y + 0.98, fillcolor=fill, line_width=0,
                      layer="below", row=1, col=column)
    if footer:
        axis = "" if column == 1 else str(column)
        fig.add_annotation(
            x=0.5, xref=f"x{axis} domain", y=0, yref="paper", yanchor="top", yshift=-62, showarrow=False,
            font=dict(size=12.5, color=INK),
            text=f"precision {matrix.precision:.3f} · recall {matrix.recall:.3f}<br>"
                 f"F1 {matrix.f1:.3f} · FPR {matrix.false_positive_rate:.3f}")


def dot_marker(color: str, size: int = 10) -> dict:
    return dict(size=size, color=color, line=dict(width=2, color="white"))


def line(x: list, y: list, name: str, slot: int, text: list[str] | None = None) -> go.Scatter:
    return go.Scatter(x=x, y=y, name=name, mode="lines+markers+text" if text else "lines+markers", text=text,
                      textposition="top center", line=dict(width=2, color=SERIES[slot]),
                      marker=dot_marker(SERIES[slot]))
