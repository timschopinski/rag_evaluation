import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import rankdata

from guide.data import RQ2_RETRIEVAL, TOP_K_STAGE, per_query
from guide.drawing import CORRECT_FILL, ERROR_FILL, INK, dot_marker, titled
from shared.stats import paired_bootstrap_ci, significance_table
from theme import BASELINE, NOT_SIGNIFICANT_COLOR, SERIES, SIGNIFICANT_COLOR

ALPHA = 0.05
RESAMPLES = 10_000
SEED = 42
EMBEDDING_RUNS = {
    "3-small": "rq2-embedding-text-embedding-3-small",
    "3-large": "rq2-embedding-text-embedding-3-large",
    "jina-v3": "rq2-embedding-jina-embeddings-v3",
    "bge-m3": "rq2-embedding-bge-m3",
    "Qwen3": "rq2-embedding-qwen3-embedding-0.6b",
}
WILCOXON_EXAMPLE = {"q1": 0.5, "q2": 0.1, "q3": -0.2, "q4": 0.0, "q5": 0.3, "q6": 0.7, "q7": -0.05, "q8": 0.4}


def paired_outcomes() -> go.Figure:
    first = per_query(TOP_K_STAGE, "rq4-top-k-1")["answer_correctness"] == 1
    third = per_query(TOP_K_STAGE, "rq4-top-k-3")["answer_correctness"] == 1
    cells = [(0, 1, first & third, "obie poprawne", "#f4f3ef"), (1, 1, first & ~third, "tylko k = 1", ERROR_FILL),
             (0, 0, ~first & third, "tylko k = 3", CORRECT_FILL), (1, 0, ~first & ~third, "obie błędne", "#f4f3ef")]
    fig = go.Figure()
    for x, y, mask, text, fill in cells:
        fig.add_shape(type="rect", x0=x + 0.01, x1=x + 0.99, y0=y + 0.02, y1=y + 0.98, fillcolor=fill, line_width=0)
        fig.add_annotation(x=x + 0.5, y=y + 0.5, text=f"<b style='font-size:20px'>{int(mask.sum())}</b><br>{text}",
                           showarrow=False, font=dict(color=INK, size=14))
    fig.update_xaxes(range=[0, 2], tickvals=[0.5, 1.5], ticktext=["poprawna", "błędna"], title="k = 3", showgrid=False,
                     zeroline=False)
    fig.update_yaxes(range=[0, 2], tickvals=[1.5, 0.5], ticktext=["poprawna", "błędna"], title="k = 1", showgrid=False,
                     zeroline=False)
    return titled(fig, "O różnicy decyduje 16 pytań z 300", 360, legend_rows=0)


def _embedding_differences() -> tuple[np.ndarray, np.ndarray]:
    a = per_query(RQ2_RETRIEVAL, EMBEDDING_RUNS["3-small"])["mrr@10"]
    b = per_query(RQ2_RETRIEVAL, EMBEDDING_RUNS["bge-m3"])["mrr@10"].reindex(a.index)
    return a.to_numpy(), b.to_numpy()


def bootstrap_distribution() -> go.Figure:
    a, b = _embedding_differences()
    differences = b - a
    rng = np.random.default_rng(SEED)
    means = differences[rng.integers(0, differences.size, size=(RESAMPLES, differences.size))].mean(axis=1)
    low, high = paired_bootstrap_ci(a, b, RESAMPLES, seed=SEED)
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.12, column_widths=[0.42, 0.58],
                        subplot_titles=["Krok 1: różnice na 300 pytaniach", "Krok 2: 10 000 średnich z losowań"])
    fig.add_trace(go.Histogram(x=differences, xbins=dict(start=-1.05, end=1.05, size=0.1), marker_color=SERIES[0]),
                  row=1, col=1)
    fig.add_trace(go.Histogram(x=means, nbinsx=60, marker_color=SERIES[0]), row=1, col=2)
    fig.add_vrect(x0=low, x1=high, fillcolor=CORRECT_FILL, opacity=0.5, line_width=0, layer="below", row=1, col=2)
    fig.add_vline(x=0, line=dict(color=INK, dash="dash", width=1.5), annotation_text="0 = brak różnicy",
                  annotation_position="top right", row=1, col=2)
    fig.add_annotation(x=(low + high) / 2, y=1, yref="y2 domain", xref="x2", showarrow=False, font=dict(color=INK),
                       text=f"95% CI [{low:+.3f}, {high:+.3f}]", yanchor="bottom", yshift=-18)
    fig.update_yaxes(type="log", dtick=1, title="Liczba pytań (skala log)", row=1, col=1)
    fig.update_yaxes(title="Liczba losowań", row=1, col=2)
    fig.update_yaxes(range=[0, 780], row=1, col=2)
    fig.update_xaxes(title="Różnica MRR@10 na pytaniu", row=1, col=1)
    fig.update_xaxes(title="Średnia różnica (bge-m3 − 3-small)", range=[-0.012, 0.1], row=1, col=2)
    titled(fig, "Bootstrap: czy średnia różnica mogła wyjść przypadkiem?", 420)
    fig.update_layout(showlegend=False)
    return fig


def _unpaired_ci(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    means_a = a[rng.integers(0, a.size, size=(RESAMPLES, a.size))].mean(axis=1)
    means_b = b[rng.integers(0, b.size, size=(RESAMPLES, b.size))].mean(axis=1)
    low, high = np.quantile(means_b - means_a, [ALPHA / 2, 1 - ALPHA / 2])
    return float(low), float(high)


def paired_vs_unpaired() -> go.Figure:
    a = per_query(TOP_K_STAGE, "rq4-top-k-1")["answer_correctness"]
    b = per_query(TOP_K_STAGE, "rq4-top-k-3")["answer_correctness"].reindex(a.index)
    a, b = a.to_numpy(), b.to_numpy()
    difference = float((b - a).mean())
    fig = go.Figure()
    for label, (low, high), color in [("test sparowany", paired_bootstrap_ci(a, b), SIGNIFICANT_COLOR),
                                      ("bez parowania", _unpaired_ci(a, b), NOT_SIGNIFICANT_COLOR)]:
        fig.add_trace(go.Scatter(
            x=[difference], y=[label], mode="markers+text", text=[f"[{100 * low:+.1f}, {100 * high:+.1f}] pp"],
            textposition="top center", marker=dot_marker(color, 12), showlegend=False,
            error_x=dict(type="data", symmetric=False, array=[high - difference], arrayminus=[difference - low],
                         color=color, thickness=2.5)))
    fig.add_vline(x=0, line=dict(color=INK, dash="dash", width=1.5))
    fig.update_xaxes(title="Różnica answer correctness (k = 3 − k = 1), 95% CI", tickformat="+.0%")
    fig.update_yaxes(range=[-0.6, 1.7])
    return titled(fig, "Te same dane: parowanie zwęża przedział", 300, legend_rows=0)


def wilcoxon_ranks() -> go.Figure:
    kept = {q: d for q, d in WILCOXON_EXAMPLE.items() if d != 0}
    values = np.array(list(kept.values()))
    signed = rankdata(np.abs(values)) * np.sign(values)
    fig = go.Figure()
    for name, mask, slot in [("B lepsze", signed > 0, 0), ("A lepsze", signed < 0, 1)]:
        fig.add_trace(go.Bar(x=np.array(list(kept))[mask], y=signed[mask], marker_color=SERIES[slot],
                             name=f"{name}: suma rang {abs(signed[mask].sum()):.0f}",
                             text=[f"d = {d:+.2f}<br>ranga {abs(r):.0f}" for d, r in zip(values[mask], signed[mask])],
                             textposition="outside", cliponaxis=False))
    fig.update_xaxes(categoryorder="array", categoryarray=list(kept))
    fig.update_yaxes(title="Ranga ze znakiem różnicy", range=[-5, 9])
    return titled(fig, "Test Wilcoxona na 8 pytaniach (przykład; q4 z różnicą 0 odpada)", 400)


def family_error() -> go.Figure:
    tests = np.arange(1, 41)
    risk = 1 - (1 - ALPHA) ** tests
    marked = {1: "1 test", 7: "E4.2: 7 testów", 20: "E2.1: 20 testów"}
    fig = go.Figure(go.Scatter(x=tests, y=risk, mode="lines", line=dict(width=2, color=SERIES[1]),
                               name="bez korekty: 1 − 0.95ᵐ"))
    fig.add_trace(go.Scatter(x=[1, 40], y=[ALPHA, ALPHA], mode="lines", line=dict(width=2, color=SERIES[0]),
                             name="z korektą Holma: najwyżej 5%"))
    fig.add_trace(go.Scatter(x=list(marked), y=[risk[m - 1] for m in marked], mode="markers+text", showlegend=False,
                             text=[f"{label} → {risk[m - 1]:.0%}" for m, label in marked.items()],
                             textposition=["top right", "bottom right", "bottom right"], marker=dot_marker(SERIES[1], 12)))
    fig.update_xaxes(title="Liczba testów w rodzinie (m)", range=[0, 41])
    fig.update_yaxes(title="Szansa na ≥ 1 fałszywe odkrycie", tickformat=".0%", range=[0, 1])
    return titled(fig, "Im więcej testów, tym pewniejszy fałszywy alarm", 400)


def embedding_family() -> pd.DataFrame:
    runs = {label: per_query(RQ2_RETRIEVAL, name) for label, name in EMBEDDING_RUNS.items()}
    labels = list(runs)
    pairs = [(a, b) for i, a in enumerate(labels) for b in labels[i + 1:]]
    table = significance_table(runs, pairs, ["recall@5", "mrr@10"]).sort_values("p", kind="stable")
    table["rank"] = np.arange(1, len(table) + 1)
    table["holm_threshold"] = ALPHA / (len(table) - table["rank"] + 1)
    return table.reset_index(drop=True)


def holm_staircase() -> go.Figure:
    table = embedding_family()
    size = len(table)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=table["rank"], y=table["holm_threshold"], mode="lines", name="próg Holma: 0.05 / (m − i + 1)",
                             line=dict(width=2, color=SERIES[1], shape="hvh")))
    for y, name, dash in [(ALPHA, "bez korekty: 0.05", "dash"), (ALPHA / size, f"Bonferroni: 0.05 / {size}", "dot")]:
        fig.add_trace(go.Scatter(x=[0.5, size + 0.5], y=[y, y], mode="lines", name=name,
                                 line=dict(width=1.5, color=INK, dash=dash)))
    for flag, name, color in [(True, "istotny po Holmie", SIGNIFICANT_COLOR), (False, "nieistotny", NOT_SIGNIFICANT_COLOR)]:
        part = table[table["significant_holm"] == flag]
        fig.add_trace(go.Scatter(x=part["rank"], y=part["p"], mode="markers", name=name, marker=dot_marker(color, 12)))
    fig.update_xaxes(title="Numer testu i po posortowaniu p-value rosnąco", dtick=1, range=[0.3, size + 0.7])
    fig.update_yaxes(title="p-value (skala log)", type="log", range=[-4.6, 0.2],
                     tickvals=[0.0001, 0.001, 0.01, 0.05, 0.1, 1], ticktext=["0.0001", "0.001", "0.01", "0.05", "0.1", "1"])
    return titled(fig, "Korekta Holma na 20 prawdziwych testach z RQ2 (E2.1)", 480, legend_rows=2)


def correction_counts() -> go.Figure:
    table = embedding_family()
    counts = {"bez korekty (p < 0.05)": int((table["p"] < ALPHA).sum()),
              "Holm": int(table["significant_holm"].sum()),
              "Bonferroni": int((table["p"] * len(table) < ALPHA).sum())}
    fig = go.Figure(go.Bar(x=list(counts.values()), y=list(counts), orientation="h", marker_color=SERIES[0],
                           text=list(counts.values()), textposition="outside", cliponaxis=False))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(title="Liczba „istotnych” różnic z 20 testów", range=[0, 10])
    return titled(fig, "Ile różnic uznajemy za prawdziwe", 260, legend_rows=0)


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    rate = successes / n
    centre = (rate + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(rate * (1 - rate) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return float(centre - half), float(centre + half)


def wilson_vs_normal(n: int = 50) -> go.Figure:
    successes = [0, 1, 11, 25, 48, 50]
    fig = go.Figure()
    for name, slot, offset in [("przedział Wilsona", 0, -0.12), ("przybliżenie normalne", 1, 0.12)]:
        rates = np.array(successes) / n
        if slot == 0:
            bounds = np.array([wilson_interval(s, n) for s in successes])
        else:
            half = 1.96 * np.sqrt(rates * (1 - rates) / n)
            bounds = np.column_stack([rates - half, rates + half])
        fig.add_trace(go.Scatter(
            x=np.arange(len(successes)) + offset, y=rates, mode="markers", name=name, marker=dot_marker(SERIES[slot], 11),
            error_y=dict(type="data", symmetric=False, array=bounds[:, 1] - rates, arrayminus=rates - bounds[:, 0],
                         color=SERIES[slot], thickness=2)))
    for limit in (0, 1):
        fig.add_hline(y=limit, line=dict(color=BASELINE, width=1.5))
    fig.update_xaxes(tickvals=np.arange(len(successes)), ticktext=[f"{s}/{n}" for s in successes], title="Wynik (sukcesy z 50 pytań)")
    fig.update_yaxes(title="Odsetek i 95% CI", tickformat=".0%", range=[-0.08, 1.1])
    return titled(fig, "Wilson nie udaje pewności przy 0% i 100%", 400)
