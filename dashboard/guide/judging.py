from itertools import product

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from experiments.rq5_robustness.analysis_spec import STRATEGIES, STRATEGY_LABELS
from guide.data import LLM_STAGE, TOP_K_STAGE, per_query, strategy_runs
from guide.drawing import CORRECT_FILL, ERROR_FILL, INK, Node, flow, line, titled
from theme import METRIC_LABELS, RAGAS_METRICS, SERIES

STANDARD_REFUSAL = "I don't have enough information to answer this question."
BASELINE_RUN = "rq4-top-k-3"
MIN_GROUP_SIZE = 20
METRIC_INPUTS = {
    "Context precision": (1, 1, 0, 1),
    "Context recall": (1, 1, 0, 1),
    "Faithfulness": (1, 1, 1, 0),
    "Answer relevance": (1, 0, 1, 0),
    "Answer correctness": (1, 0, 1, 1),
    "Sędzia zachowania": (1, 1, 1, 1),
}


def average_precision(verdicts: tuple[int, ...]) -> float:
    hits = np.cumsum(verdicts)
    if hits[-1] == 0:
        return 0.0
    precision = hits / np.arange(1, len(verdicts) + 1)
    return float((precision * verdicts).sum() / hits[-1])


def metric_inputs() -> go.Figure:
    columns = ["Pytanie", "Kontekst", "Odpowiedź<br>systemu", "Odpowiedź<br>referencyjna"]
    fig = go.Figure()
    for row, flags in enumerate(METRIC_INPUTS.values()):
        for column, used in enumerate(flags):
            fig.add_shape(type="rect", x0=column + 0.03, x1=column + 0.97, y0=row + 0.05, y1=row + 0.95, line_width=0,
                          fillcolor=CORRECT_FILL if used else "#f4f3ef")
            fig.add_annotation(x=column + 0.5, y=row + 0.5, text="<b>✓</b>" if used else "–", showarrow=False,
                               font=dict(color=INK, size=15))
    fig.update_xaxes(range=[0, 4], tickvals=[0.5, 1.5, 2.5, 3.5], ticktext=columns, side="top", showgrid=False,
                     zeroline=False)
    fig.update_yaxes(range=[len(METRIC_INPUTS), 0], tickvals=[i + 0.5 for i in range(len(METRIC_INPUTS))],
                     ticktext=list(METRIC_INPUTS), showgrid=False, zeroline=False)
    titled(fig, "Co widzi sędzia przy każdej metryce", 430, legend_rows=0)
    fig.update_layout(margin_t=100)
    return fig


def context_precision_flow() -> go.Figure:
    nodes = {
        "input": Node(12, 50, "<b>Wejście</b><br>pytanie, odpowiedź<br>referencyjna,<br>3 chunki z rankingu", "data", 22, 46),
        "c1": Node(39, 82, "chunk 1 → sędzia:<br>przydatny? <b>nie (0)</b>", "judge", 23, 24),
        "c2": Node(39, 50, "chunk 2 → sędzia:<br>przydatny? <b>tak (1)</b>", "judge", 23, 24),
        "c3": Node(39, 18, "chunk 3 → sędzia:<br>przydatny? <b>tak (1)</b>", "judge", 23, 24),
        "precision": Node(66, 50, "<b>precision@i</b><br>przy każdej „1”<br>i = 2: 1/2<br>i = 3: 2/3", "step", 20, 46),
        "score": Node(90, 50, "<b>średnia</b><br>(0.50 + 0.67) / 2<br><b>CP = 0.58</b>", "result", 18, 46),
    }
    edges = [("input", c) for c in ("c1", "c2", "c3")] + [(c, "precision") for c in ("c1", "c2", "c3")]
    return flow(nodes, [*edges, ("precision", "score")], "Context precision krok po kroku", 360)


def context_recall_flow() -> go.Figure:
    nodes = {
        "input": Node(13, 50, "<b>Odpowiedź referencyjna</b><br><i>„Bateria działa 30 h,<br>a słuchawki ważą 250 g.”</i>", "data", 24, 46),
        "s1": Node(48, 76, "stwierdzenie 1: bateria 30 h<br>jest w kontekście? <b>tak (1)</b>", "judge", 32, 26),
        "s2": Node(48, 24, "stwierdzenie 2: waga 250 g<br>jest w kontekście? <b>nie (0)</b>", "judge", 32, 26),
        "score": Node(85, 50, "<b>odsetek pokrytych</b><br>1 z 2 stwierdzeń<br><b>CR = 0.50</b>", "result", 24, 46),
    }
    edges = [("input", "s1"), ("input", "s2"), ("s1", "score"), ("s2", "score")]
    return flow(nodes, edges, "Context recall krok po kroku (przykład ilustracyjny)", 320)


def faithfulness_flow() -> go.Figure:
    nodes = {
        "input": Node(13, 50, "<b>Odpowiedź systemu</b><br><i>„Bateria działa 30 h,<br>słuchawki ważą 250 g<br>i są wodoodporne.”</i>", "data", 24, 52),
        "s1": Node(48, 84, "„bateria 30 h” wynika<br>z kontekstu? <b>tak (1)</b>", "judge", 30, 24),
        "s2": Node(48, 50, "„waga 250 g” wynika<br>z kontekstu? <b>tak (1)</b>", "judge", 30, 24),
        "s3": Node(48, 16, "„wodoodporne” wynika<br>z kontekstu? <b>nie (0)</b>", "judge", 30, 24),
        "score": Node(85, 50, "<b>odsetek popartych</b><br>2 z 3 stwierdzeń<br><b>F = 0.67</b>", "result", 24, 46),
    }
    edges = [("input", s) for s in ("s1", "s2", "s3")] + [(s, "score") for s in ("s1", "s2", "s3")]
    return flow(nodes, edges, "Faithfulness krok po kroku (przykład ilustracyjny)", 360)


def answer_relevance_flow() -> go.Figure:
    nodes = {
        "input": Node(12, 50, "<b>Odpowiedź systemu</b><br><i>„Bateria działa 30 h.”</i>", "data", 22, 36),
        "check": Node(38, 82, "<b>Wymijająca?</b><br>tak → wynik = 0", "judge", 22, 24),
        "generate": Node(38, 34, "<b>Sędzia wymyśla 3 pytania</b><br>„Ile działa bateria?”<br>„Jaki jest czas pracy?”<br>„Na ile starcza bateria?”", "judge", 26, 46),
        "cosine": Node(66, 34, "<b>cosine z oryginałem</b><br>0.98, 0.92, 0.95", "step", 21, 34),
        "score": Node(90, 34, "<b>średnia</b><br><b>AR = 0.95</b>", "result", 16, 34),
    }
    edges = [("input", "check"), ("input", "generate"), ("generate", "cosine"), ("cosine", "score")]
    return flow(nodes, edges, "Answer relevance krok po kroku (przykład ilustracyjny)", 340)


def judge_flow() -> go.Figure:
    nodes = {
        "question": Node(14, 86, "<b>Pytanie</b><br><i>What additional steps are needed<br>to connect the Gorsun headphones<br>to a Bluetooth device?</i>", "data", 26, 24),
        "context": Node(14, 60, "<b>Kontekst</b><br>chunki, które widział system", "data", 26, 18),
        "answer": Node(14, 36, "<b>Odpowiedź systemu</b>", "data", 26, 18),
        "rule": Node(14, 12, "<b>Reguła dla typu pytania</b><br>+ odpowiedź referencyjna", "data", 26, 18),
        "judge": Node(49, 50, "<b>Sędzia</b><br>gpt-4o-mini, temp. 0<br>„You are a strict,<br>fair evaluator.”", "judge", 24, 40),
        "json": Node(84, 50, "<b>JSON z 4 werdyktami</b><br>refused: true / false<br>behavior_correct: true / false<br>unsupported_claims: true / false<br>wrong_entity: true / false", "result", 30, 46),
    }
    edges = [(n, "judge") for n in ("question", "context", "answer", "rule")] + [("judge", "json")]
    return flow(nodes, edges, "Sędzia zachowania: jedno wywołanie, cztery werdykty", 420)


def context_precision_orderings() -> go.Figure:
    patterns = sorted((p for p in product([0, 1], repeat=5) if sum(p) == 2), key=average_precision, reverse=True)
    labels = [" ".join("●" if v else "○" for v in p) for p in patterns]
    values = [average_precision(p) for p in patterns]
    fig = go.Figure(go.Bar(x=values, y=labels, orientation="h", marker_color=SERIES[0],
                           text=[f"{v:.2f}" for v in values], textposition="outside", cliponaxis=False))
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(size=16),
                     title="Kolejność w top-5 (● przydatny, ○ nie)")
    fig.update_xaxes(title="Context precision", range=[0, 1.1])
    return titled(fig, "Te same 2 przydatne chunki z 5, różna kolejność", 440, legend_rows=0)


def metric_shares() -> go.Figure:
    run = per_query(TOP_K_STAGE, BASELINE_RUN)
    metrics = [*RAGAS_METRICS, "answer_correctness"]
    bands = [("wynik 0", SERIES[1], lambda s: s <= 0.001),
             ("pomiędzy", SERIES[3], lambda s: (s > 0.001) & (s < 0.999)),
             ("wynik 1", SERIES[0], lambda s: s >= 0.999)]
    labels = [f"{METRIC_LABELS[m]} (śr. {run[m].mean():.3f})" for m in metrics]
    fig = go.Figure()
    for name, color, selects in bands:
        shares = [100 * float(selects(run[m]).mean()) for m in metrics]
        fig.add_trace(go.Bar(x=shares, y=labels, orientation="h", name=name, marker=dict(color=color, line=dict(color="white", width=2)),
                             text=[f"{s:.0f}%" if s >= 5 else "" for s in shares], textposition="inside",
                             insidetextanchor="middle", textangle=0))
    fig.update_layout(barmode="stack")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(title="Odsetek z 300 pytań (baseline k = 3)", range=[0, 100], ticksuffix="%")
    titled(fig, "Średnia 0.96 to głównie jedynki i garść zer", 360)
    fig.update_layout(legend_traceorder="normal")
    return fig


def scores_by_hit_position() -> go.Figure:
    run = per_query(TOP_K_STAGE, "rq4-top-k-5")
    reciprocal = run["mrr@5"]
    position = pd.cut(reciprocal, [-0.01, 0.01, 0.4, 0.6, 1.0], labels=["brak w top-5", "3–5", "2", "1"]).astype(str)
    order = ["1", "2", "3–5", "brak w top-5"]
    counts = position.value_counts()
    ticks = [f"{p}<br>(n = {counts[p]})" for p in order]
    fig = go.Figure()
    for slot, metric in enumerate(["context_precision", "faithfulness", "answer_correctness"]):
        means = run.groupby(position)[metric].mean().reindex(order)
        color_slot = {"context_precision": 0, "faithfulness": 3, "answer_correctness": 4}[metric]
        fig.add_trace(line(ticks, means.tolist(), METRIC_LABELS[metric], color_slot))
    fig.update_xaxes(title="Pozycja pierwszego chunka właściwego produktu", type="category")
    fig.update_yaxes(title="Średni wynik", range=[0, 1.05])
    return titled(fig, "Gdy trafienie nie jest pierwsze, poprawność spada (k = 5)", 420)


def relevance_by_length() -> go.Figure:
    edges, labels = [0, 15, 30, 60, 120, np.inf], ["≤ 15", "16–30", "31–60", "61–120", "> 120"]
    fig = go.Figure()
    groups = {"OpenAI (gpt-4o-mini, gpt-4o)": (["gpt-4o-mini", "gpt-4o"], 0),
              "Claude (Haiku 5.5, Sonnet 5.5)": (["claude-haiku-5-5", "claude-sonnet-5-5"], 2)}
    for name, (models, slot) in groups.items():
        rows = pd.concat([per_query(LLM_STAGE, f"rq4-llm-{m}") for m in models])
        rows = rows[(rows["answer_correctness"] == 1) & (rows["refusal"] == 0)]
        band = pd.cut(rows["output_tokens"], edges, labels=labels)
        means = rows.groupby(band, observed=False)["answer_relevance"].agg(["mean", "count"])
        means = means[means["count"] >= MIN_GROUP_SIZE]
        fig.add_trace(line(means.index.tolist(), means["mean"].tolist(), name, slot,
                           [f"n = {c}" for c in means["count"]]))
        fig.data[-1].textposition = "top center" if slot == 0 else "bottom center"
    fig.update_xaxes(title="Długość odpowiedzi (tokeny)", categoryorder="array", categoryarray=labels)
    fig.update_yaxes(title="Średnia answer relevance", range=[0.65, 1.03])
    return titled(fig, "Dłuższa poprawna odpowiedź dostaje niższą answer relevance", 420)


def faithfulness_vs_correctness() -> go.Figure:
    run, _ = strategy_runs("vector")
    faithful, correct = run["faithfulness"] >= 0.999, run["answer_correctness"] == 1
    cells = [(0, 1, faithful & correct, "poprawna i ugruntowana", CORRECT_FILL),
             (1, 1, ~faithful & correct, "poprawna, a sędzia RAGAS<br>nie znalazł oparcia", ERROR_FILL),
             (0, 0, faithful & ~correct, "zgodna z kontekstem,<br>ale błędna", ERROR_FILL),
             (1, 0, ~faithful & ~correct, "błędna i nieugruntowana", CORRECT_FILL)]
    fig = go.Figure()
    for x, y, mask, text, fill in cells:
        fig.add_shape(type="rect", x0=x + 0.01, x1=x + 0.99, y0=y + 0.02, y1=y + 0.98, fillcolor=fill, line_width=0)
        fig.add_annotation(x=x + 0.5, y=y + 0.5, text=f"<b style='font-size:20px'>{int(mask.sum())}</b><br>{text}",
                           showarrow=False, font=dict(color=INK, size=13))
    fig.update_xaxes(range=[0, 2], tickvals=[0.5, 1.5], ticktext=["faithfulness = 1", "faithfulness < 1"],
                     showgrid=False, zeroline=False)
    fig.update_yaxes(range=[0, 2], tickvals=[1.5, 0.5], ticktext=["poprawna", "niepoprawna"], showgrid=False,
                     zeroline=False, title="Answer correctness")
    return titled(fig, "Faithfulness i correctness mierzą co innego (300 pytań, vector, k = 3)", 380, legend_rows=0)


def identical_refusal_verdicts() -> go.Figure:
    labels = [STRATEGY_LABELS[s] for s in STRATEGIES]
    rows = {"odmowa oceniona jako błąd": [], "ta sama odmowa oceniona jako poprawna": [], "prawdziwa korekta założenia": [],
            "inna odpowiedź, błędna": []}
    for strategy in STRATEGIES:
        _, ood = strategy_runs(strategy)
        cases = ood[ood["ood_type"] == "counterfactual"]
        refusal, correct = cases["answer"].str.strip() == STANDARD_REFUSAL, cases["judge_behavior_correct"] == 1
        for name, mask in zip(rows, [refusal & ~correct, refusal & correct, ~refusal & correct, ~refusal & ~correct]):
            rows[name].append(int(mask.sum()))
    fig = go.Figure()
    for slot, (name, values) in enumerate(rows.items()):
        fig.add_trace(go.Bar(x=values, y=labels, orientation="h", name=name, text=values,
                             textposition="inside", insidetextanchor="middle", textangle=0,
                             marker=dict(color=SERIES[slot], line=dict(color="white", width=2))))
    fig.update_layout(barmode="stack", legend_traceorder="normal")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(title="Pytania z fałszywym założeniem (z 50)", range=[0, 50])
    return titled(fig, "Identyczna odmowa, różne werdykty sędziego", 380, legend_rows=2)


def repeated_runs() -> go.Figure:
    runs = {"RQ2": ("rq2_embeddings/end_to_end", "rq2-embedding-bge-m3"),
            "RQ3": ("rq3_search/end_to_end", "rq3-strategy-vector"), "RQ4": (TOP_K_STAGE, "rq4-top-k-5")}
    fig = go.Figure()
    for slot, (name, (stage, run_name)) in enumerate(runs.items()):
        run = per_query(stage, run_name)
        fig.add_trace(go.Scatter(x=[run[m].mean() for m in RAGAS_METRICS], y=[METRIC_LABELS[m] for m in RAGAS_METRICS],
                                 mode="markers", name=f"run z {name}",
                                 marker=dict(size=13, color=SERIES[slot], line=dict(width=2, color="white"))))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="Średnia z 300 pytań", range=[0.9, 1.0])
    return titled(fig, "Ta sama konfiguracja (vector, k = 5) uruchomiona trzy razy", 340)
