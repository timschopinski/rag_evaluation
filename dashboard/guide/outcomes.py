import plotly.graph_objects as go
from plotly.subplots import make_subplots

from experiments.rq6_cost_quality.analysis_spec import COMPOSITE_STAGES, label, load_runs, pareto_mask
from guide.data import RESULTS, TOP_K_STAGE
from guide.drawing import INK, dot_marker, titled
from shared.config import Config
from shared.results_io import load_final_results
from theme import METRIC_COLORS, METRIC_LABELS, NOT_SIGNIFICANT_COLOR, SERIES

LABELLED_CONFIGS = {"baseline (k=3)": "top center", "k=1": "top center", "gpt-4o": "top center",
                    "claude-sonnet-5-5": "bottom center", "propositional, text-embedding-3-small, k=5": "top right",
                    "hybrid-a0.7+jina-reranker-v2-base-multilingual, k=5": "top right"}


def top_k_quality_and_cost() -> go.Figure:
    results = load_final_results(RESULTS / TOP_K_STAGE).sort_values("top_k")
    fig = make_subplots(rows=1, cols=2, column_widths=[0.62, 0.38], horizontal_spacing=0.12,
                        subplot_titles=["Jakość", "Koszt: $ na 1000 zapytań"])
    for metric in ["answer_correctness", "faithfulness", "context_recall", "context_precision"]:
        fig.add_trace(go.Scatter(x=results["top_k"], y=results[metric], name=METRIC_LABELS[metric], mode="lines+markers",
                                 line=dict(width=2, color=METRIC_COLORS[metric]),
                                 marker=dot_marker(METRIC_COLORS[metric])), row=1, col=1)
    cost = results["cost_per_query_usd"] * 1000
    fig.add_trace(go.Bar(x=results["top_k"].astype(str), y=cost, marker_color=NOT_SIGNIFICANT_COLOR, showlegend=False,
                         text=[f"{c:.2f}" for c in cost], textposition="outside", cliponaxis=False), row=1, col=2)
    fig.update_xaxes(title="top-k", tickvals=results["top_k"].tolist(), row=1, col=1)
    fig.update_xaxes(title="top-k", type="category", row=1, col=2)
    fig.update_yaxes(title="Wynik (oś od 0.85)", range=[0.85, 1.0], row=1, col=1)
    fig.update_yaxes(range=[0, cost.max() * 1.15], row=1, col=2)
    titled(fig, "Od k = 3 jakość stoi, a koszt rośnie", 440, legend_rows=2)
    fig.update_layout(legend_y=1.1)
    return fig


def pareto_front() -> go.Figure:
    runs = load_runs(RESULTS, COMPOSITE_STAGES, Config.load().rq6_amortized_queries)
    runs = runs[~runs["is_replicate"]].copy()
    runs["cost"] = runs["cost_total_query_usd"] * 1000
    runs["name"] = runs.apply(label, axis=1)
    runs["front"] = pareto_mask(runs["cost"].to_numpy(), runs["composite"].to_numpy())
    front = runs[runs["front"]].sort_values("cost")
    fig = go.Figure(go.Scatter(x=front["cost"], y=front["composite"], mode="lines", name="front Pareto",
                               line=dict(width=2, color=SERIES[0])))
    for flag, name, color in [(False, "zdominowana", NOT_SIGNIFICANT_COLOR), (True, "na froncie", SERIES[0])]:
        part = runs[runs["front"] == flag]
        fig.add_trace(go.Scatter(x=part["cost"], y=part["composite"], mode="markers+text", name=name,
                                 text=[_short(n) if n in LABELLED_CONFIGS else "" for n in part["name"]],
                                 textposition=[LABELLED_CONFIGS.get(n, "top center") for n in part["name"]],
                                 textfont=dict(color=INK), marker=dot_marker(color, 12)))
    fig.update_xaxes(title="$ na 1000 zapytań (skala log)", type="log", range=[-1.3, 0.95],
                     tickvals=[0.05, 0.1, 0.2, 0.5, 1, 2, 5], ticktext=["0.05", "0.1", "0.2", "0.5", "1", "2", "5"])
    fig.update_yaxes(title="Composite RAGAS", range=[0.69, 1.0])
    return titled(fig, "Najlepsza konfiguracja jest prawie najtańsza", 460)


def _short(name: str) -> str:
    if name.startswith("hybrid"):
        return "hybrid + Jina"
    return "propositional" if name.startswith("propositional") else name
