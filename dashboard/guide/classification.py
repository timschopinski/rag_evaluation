import numpy as np
import plotly.graph_objects as go
from scipy.stats import rankdata

from experiments.rq5_robustness.analysis_spec import PROMPT_LABELS, STRATEGIES, STRATEGY_LABELS
from guide.data import gate_threshold, out_of_corpus, prompt_runs, top1_labels
from guide.drawing import CORRECT_FILL, ERROR_FILL, INK, CellNames, confusion_grid, dot_marker, titled
from shared.classification import ConfusionMatrix, confusion_matrix
from theme import BASELINE, SERIES, STRATEGY_COLORS

GATE_NAMES = CellNames("in-scope", "spoza bazy", "Pytanie w rzeczywistości", "Decyzja na wyniku top-1")
REFUSAL_NAMES = CellNames("odmowa", "odpowiedź", "Co system powinien zrobić", "Co zrobił (sędzia)")


def confusion_anatomy() -> go.Figure:
    cells = [
        (0, 1, CORRECT_FILL, "TP — true positive", "pytanie z bazy, wpuszczone", "dobra decyzja"),
        (1, 1, ERROR_FILL, "FN — false negative", "pytanie z bazy, zablokowane", "błąd: użytkownik nie dostaje odpowiedzi"),
        (0, 0, ERROR_FILL, "FP — false positive", "pytanie spoza bazy, wpuszczone", "błąd: ryzyko halucynacji"),
        (1, 0, CORRECT_FILL, "TN — true negative", "pytanie spoza bazy, zablokowane", "dobra decyzja"),
    ]
    fig = go.Figure()
    for x, y, fill, name, meaning, verdict in cells:
        fig.add_shape(type="rect", x0=x + 0.01, x1=x + 0.99, y0=y + 0.01, y1=y + 0.99, fillcolor=fill, line_width=0)
        fig.add_annotation(x=x + 0.5, y=y + 0.5, showarrow=False, font=dict(size=14, color=INK),
                           text=f"<b>{name}</b><br>{meaning}<br><i>{verdict}</i>")
    notes = [(2.06, 1.5, "<b>Recall</b> = TP / (TP + FN)<br>czytany wzdłuż wiersza"),
             (2.06, 0.5, "<b>FPR</b> = FP / (FP + TN)<br>czytany wzdłuż wiersza")]
    for x, y, text in notes:
        fig.add_annotation(x=x, y=y, text=text, showarrow=False, xanchor="left", align="left", font=dict(color=INK))
    fig.add_annotation(x=0.5, y=-0.04, text="<b>Precision</b> = TP / (TP + FP)<br>czytana wzdłuż kolumny",
                       showarrow=False, yanchor="top", font=dict(color=INK))
    fig.update_xaxes(range=[0, 2.75], tickvals=[0.5, 1.5], ticktext=["wpuść", "zablokuj"], side="top", showgrid=False,
                     zeroline=False, title="Decyzja systemu")
    fig.update_yaxes(range=[-0.35, 2], tickvals=[1.5, 0.5], ticktext=["in-scope", "spoza bazy"], showgrid=False,
                     zeroline=False, title="Rzeczywistość")
    titled(fig, "Anatomia macierzy pomyłek", 460, legend_rows=0)
    fig.update_layout(margin_t=110)
    return fig


def gate_confusion(strategy: str, threshold: float) -> ConfusionMatrix:
    scores, answerable = top1_labels(strategy)
    return confusion_matrix(answerable, scores >= threshold)


def gate_confusions() -> go.Figure:
    matrices = {STRATEGY_LABELS[s]: gate_confusion(s, gate_threshold(s)) for s in STRATEGIES}
    return confusion_grid(matrices, GATE_NAMES, "Czy wynik top-1 odróżnia pytania z bazy od pytań spoza bazy?", 400)


def score_threshold(threshold: float | None = None) -> go.Figure:
    scores, answerable = top1_labels("vector")
    cut = gate_threshold("vector") if threshold is None else threshold
    fig = go.Figure()
    for mask, name, slot in [(~answerable, "spoza bazy (200)", 1), (answerable, "in-scope (300)", 0)]:
        fig.add_trace(go.Histogram(x=scores[mask], name=name, marker_color=SERIES[slot], opacity=0.65,
                                   xbins=dict(start=0.25, end=0.9, size=0.02)))
    fig.add_vline(x=cut, line=dict(color=INK, width=1.5, dash="dash"), annotation_text=f"próg {cut:.3f}",
                  annotation_position="top")
    matrix = gate_confusion("vector", cut)
    for x, text in [(0.32, f"zablokowane<br>TN = {matrix.tn}, FN = {matrix.fn}"),
                    (0.85, f"wpuszczone<br>TP = {matrix.tp}, FP = {matrix.fp}")]:
        fig.add_annotation(x=x, y=0.97, yref="paper", text=text, showarrow=False, font=dict(color=INK))
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title="Wynik top-1 (cosine, bge-m3)", range=[0.25, 0.92])
    fig.update_yaxes(title="Liczba pytań")
    return titled(fig, "Próg zamienia ciągły wynik w decyzję", 420)


def threshold_tradeoff() -> go.Figure:
    grid = np.arange(0.40, 0.801, 0.01)
    matrices = [gate_confusion("vector", t) for t in grid]
    fig = go.Figure()
    for slot, (name, attribute) in enumerate([("Precision", "precision"), ("Recall", "recall"), ("F1", "f1"),
                                              ("FPR", "false_positive_rate")]):
        fig.add_trace(go.Scatter(x=grid, y=[getattr(m, attribute) for m in matrices], name=name, mode="lines",
                                 line=dict(width=2, color=SERIES[slot])))
    cut = gate_threshold("vector")
    fig.add_vline(x=cut, line=dict(color=INK, width=1.5, dash="dash"), annotation_text=f"próg z RQ5: {cut:.3f}",
                  annotation_position="bottom right")
    fig.update_xaxes(title="Próg na wyniku top-1")
    fig.update_yaxes(title="Wartość metryki", range=[0, 1.04])
    return titled(fig, "Wyższy próg: większa precision, mniejszy recall", 420)


def roc_points(strategy: str) -> tuple[np.ndarray, np.ndarray]:
    scores, answerable = top1_labels(strategy)
    thresholds = np.concatenate([[np.inf], np.unique(scores)[::-1]])
    recall = np.array([(scores[answerable] >= t).mean() for t in thresholds])
    false_positive_rate = np.array([(scores[~answerable] >= t).mean() for t in thresholds])
    return false_positive_rate, recall


def auroc(strategy: str) -> float:
    scores, answerable = top1_labels(strategy)
    positives, negatives = answerable.sum(), (~answerable).sum()
    rank_sum = rankdata(scores)[answerable].sum()
    return float((rank_sum - positives * (positives + 1) / 2) / (positives * negatives))


def roc_curves() -> go.Figure:
    fig = go.Figure(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="losowe zgadywanie (0.500)",
                               line=dict(color=BASELINE, width=1.5, dash="dash")))
    for strategy in STRATEGIES:
        label = STRATEGY_LABELS[strategy]
        x, y = roc_points(strategy)
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name=f"{label} (AUROC {auroc(strategy):.3f})",
                                 line=dict(width=2, color=STRATEGY_COLORS[label])))
        matrix = gate_confusion(strategy, gate_threshold(strategy))
        fig.add_trace(go.Scatter(x=[matrix.false_positive_rate], y=[matrix.recall], mode="markers", showlegend=False,
                                 marker=dot_marker(STRATEGY_COLORS[label], 13)))
    fig.update_xaxes(title="FPR: odsetek pytań spoza bazy, które przeszły", range=[-0.02, 1.02])
    fig.update_yaxes(title="Recall: odsetek pytań in-scope, które przeszły", range=[0, 1.03])
    return titled(fig, "Krzywe ROC (kropka = próg z RQ5)", 520, legend_rows=2)


def refusal_confusion(prompt: str) -> ConfusionMatrix:
    in_scope, ood = prompt_runs(prompt)
    outside = out_of_corpus(ood)
    refused = np.concatenate([in_scope["judge_refused"], outside["judge_refused"]]) == 1
    should_refuse = np.concatenate([np.zeros(len(in_scope), dtype=bool), np.ones(len(outside), dtype=bool)])
    return confusion_matrix(should_refuse, refused)


def refusal_confusions() -> go.Figure:
    return confusion_grid({PROMPT_LABELS[p]: refusal_confusion(p) for p in PROMPT_LABELS}, REFUSAL_NAMES,
                          "Czy system odmawia wtedy, kiedy powinien?", 400)


def phrase_rule_confusion(prompt: str) -> ConfusionMatrix:
    _, ood = prompt_runs(prompt)
    return confusion_matrix(ood["judge_refused"] == 1, ood["refusal"] == 1)


def phrase_rule_confusions() -> go.Figure:
    names = CellNames("odmowa", "odpowiedź", "Werdykt sędziego", "Reguła frazowa")
    matrices = {}
    for prompt in ("refusal", "no-refusal"):
        matrix = phrase_rule_confusion(prompt)
        matrices[f"{PROMPT_LABELS[prompt]} (kappa = {matrix.cohen_kappa:.2f})"] = matrix
    return confusion_grid(matrices, names, f"Reguła frazowa kontra sędzia LLM ({len(prompt_runs('refusal')[1])} pytań OOD)", 400)
