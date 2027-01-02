from collections import Counter

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from experiments.rq5_robustness.analysis_spec import EXPECTED, OOD_TYPE_LABELS, OOD_TYPES
from guide.data import chunk_counts, corpus, questions
from guide.drawing import INK, Node, flow, titled
from shared.config import Config
from theme import INK_SECONDARY, SERIES

BEHAVIOUR_LABELS = {"answer": "odpowiedź", "refuse": "odmowa", "partial_answer": "częściowa odpowiedź",
                    "correct_premise": "korekta założenia"}


def corpus_to_questions() -> go.Figure:
    counts = questions("ood_qa.jsonl")["ood_type"].value_counts()
    nodes = {
        "source": Node(11, 72, "<b>Amazon Reviews 2023</b><br>metadane kategorii<br>Electronics", "data", 20, 20),
        "filter": Node(34, 72, "<b>Filtr</b><br>tytuł + opis lub cechy<br>+ min. 50 ocen", "step", 20, 20),
        "corpus": Node(57, 84, f"<b>KORPUS</b><br>pierwsze {len(corpus())} produktów", "data", 20, 14),
        "pool": Node(57, 46, "<b>Poza korpusem</b><br>do 3000 kolejnych produktów,<br>bez podobnych tytułów", "data", 22, 18),
        "llm": Node(34, 14, "<b>gpt-4o-mini</b><br>bez żadnego produktu", "step", 20, 14),
        "in_scope": Node(87, 92, f"<b>in-scope: {len(questions('in_scope_qa.jsonl'))}</b><br>300 wylosowanych produktów", "result", 24, 12),
        "partial": Node(87, 76, f"<b>częściowe: {counts['partial']}</b><br>z 500 pozostałych produktów", "result", 24, 12),
        "counterfactual": Node(87, 60, f"<b>fałszywe założenie: {counts['counterfactual']}</b><br>z 500 pozostałych produktów", "result", 24, 12),
        "near": Node(87, 44, f"<b>bliskie: {counts['near']}</b><br>elektronika spoza korpusu", "result", 24, 12),
        "other": Node(87, 24, f"<b>inna kategoria: {counts['other_category']}</b><br>kuchnia i gotowanie", "result", 24, 12),
        "far": Node(87, 8, f"<b>dalekie: {counts['far']}</b><br>wiedza ogólna", "result", 24, 12),
    }
    edges = [("source", "filter"), ("filter", "corpus"), ("filter", "pool"), ("corpus", "in_scope"),
             ("corpus", "partial"), ("corpus", "counterfactual"), ("pool", "near"), ("llm", "other"), ("llm", "far")]
    total = len(questions("in_scope_qa.jsonl")) + int(counts.sum())
    return flow(nodes, edges, f"Skąd pochodzi każde z {total} pytań", 520)


def in_scope_recipe() -> go.Figure:
    example = questions("in_scope_qa.jsonl").loc["q_0000"]
    nodes = {
        "document": Node(12, 62, "<b>1. Opis produktu</b><br>pierwsze 2000 znaków<br><i>KOOSLA Power Strip,<br>2 Outlets 3 USB…</i>", "data", 22, 44),
        "prompt": Node(38, 62, "<b>2. gpt-4o-mini (temp. 0.7)</b><br>„Wygeneruj parę pytanie–<br>odpowiedź, na którą odpowiedź<br>jest TYLKO w tym opisie.<br>Nie pytaj o cenę ani recenzje.”", "step", 26, 44),
        "pair": Node(77, 80, f"<b>3. Pytanie</b><br><i>{example['question'].replace('power strip', 'power strip<br>')}</i>", "result", 42, 26),
        "reference": Node(77, 47, "<b>Odpowiedź referencyjna</b><br><i>The KOOSLA small power strip can connect<br>and charge up to 5 devices simultaneously.</i>", "result", 42, 26),
        "label": Node(77, 14, f"<b>Właściwy produkt (etykieta retrievalu)</b><br><i>source_product_id = {example['source_product_id']}</i>", "result", 42, 22),
    }
    edges = [("document", "prompt"), ("prompt", "pair"), ("prompt", "reference")]
    fig = flow(nodes, edges, "Jak powstaje jedno pytanie in-scope (q_0000)", 380)
    fig.add_annotation(x=56, y=14, ax=12, ay=14, xref="x", yref="y", axref="x", ayref="y", text="", showarrow=True,
                       arrowhead=2, arrowwidth=1.6, arrowcolor=INK_SECONDARY)
    fig.add_shape(type="line", x0=12, x1=12, y0=14, y1=40, line=dict(color=INK_SECONDARY, width=1.6))
    fig.add_annotation(x=33, y=20, text="ID produktu przechodzi bez udziału LLM", showarrow=False,
                       font=dict(size=12, color=INK_SECONDARY))
    return fig


def verified_recipe() -> go.Figure:
    nodes = {
        "p1": Node(11, 76, "<b>Produkt z korpusu</b><br>bez pytania in-scope", "data", 19, 20),
        "p2": Node(33, 76, "<b>Generator</b><br>pytanie z 2 częściami:<br>jedna jest w opisie,<br>druga nie", "step", 19, 28),
        "p3": Node(57, 76, "<b>Weryfikator LLM</b><br>pełny opis: czy część 2<br>jest zadana? czy opis<br>na nią odpowiada?", "judge", 22, 28),
        "p4": Node(86, 76, f"<b>częściowe: {questions('ood_qa.jsonl')['ood_type'].eq('partial').sum()}</b><br><i>What is the material of the<br>Guerrilla case… and does it<br>come in other colors?</i>", "result", 27, 28),
        "c1": Node(11, 26, "<b>Produkt z korpusu</b><br>bez pytania in-scope", "data", 19, 20),
        "c2": Node(33, 26, "<b>Generator</b><br>pytanie, które zakłada<br>fałszywy fakt<br>(How / What / Why)", "step", 19, 28),
        "c3": Node(57, 26, "<b>Weryfikator LLM</b><br>czy opis wprost<br>przeczy założeniu?<br>+ filtr pytań tak/nie", "judge", 22, 28),
        "c4": Node(86, 26, "<b>fałszywe założenie: 50</b><br><i>What is the maximum speed<br>for burning Blu-ray discs with<br>the Yahe External CD-RW?</i>", "result", 27, 28),
    }
    edges = [(f"{row}{i}", f"{row}{i + 1}") for row in "pc" for i in range(1, 4)]
    fig = flow(nodes, edges, "Pytania podchwytliwe: generator i niezależna weryfikacja", 420)
    for y in (54, 4):
        fig.add_annotation(x=57, y=y, text="✗ odrzucony kandydat, gdy kontrola nie przejdzie", showarrow=False,
                           font=dict(size=12, color=INK_SECONDARY))
    return fig


def corpus_lengths() -> go.Figure:
    from shared.chunkers import _TOKENIZER

    tokens = np.array([len(_TOKENIZER.encode(d.text)) for d in corpus()])
    per_product = chunk_counts().value_counts().sort_index()
    fig = make_subplots(rows=1, cols=2, column_widths=[0.64, 0.36], horizontal_spacing=0.12,
                        subplot_titles=["Długość opisu produktu", "Chunki na produkt (fixed-512)"])
    fig.add_trace(go.Histogram(x=tokens, xbins=dict(start=0, end=3000, size=100), marker_color=SERIES[0]), row=1, col=1)
    fig.add_trace(go.Bar(x=[str(i) for i in per_product.index], y=per_product.to_numpy(), marker_color=SERIES[0],
                         text=per_product.to_numpy(), textposition="outside", cliponaxis=False), row=1, col=2)
    size = Config.load().default_chunk_size
    fig.add_vline(x=size, line=dict(dash="dash", color=INK, width=1.5), row=1, col=1,
                  annotation_text=f"rozmiar chunka: {size}", annotation_position="top right")
    fig.update_xaxes(title="Tokeny (cl100k_base)", row=1, col=1)
    fig.update_xaxes(title="Liczba chunków", row=1, col=2)
    fig.update_yaxes(title="Liczba produktów", row=1, col=1)
    fig.update_yaxes(range=[0, per_product.max() * 1.15], row=1, col=2)
    titled(fig, "Większość opisów mieści się w jednym lub dwóch chunkach", 380)
    fig.update_layout(showlegend=False)
    return fig


def corpus_categories(top_n: int = 10) -> go.Figure:
    counts = Counter(d.metadata["categories"][1] if len(d.metadata["categories"]) > 1 else "(brak podkategorii)"
                     for d in corpus())
    top = counts.most_common(top_n)
    names, values = [n for n, _ in top], [v for _, v in top]
    names.append("pozostałe")
    values.append(sum(counts.values()) - sum(values))
    fig = go.Figure(go.Bar(x=values, y=names, orientation="h", marker_color=SERIES[0], text=values,
                           textposition="outside", cliponaxis=False))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(title="Liczba produktów", range=[0, max(values) * 1.1])
    return titled(fig, "Prawie połowa korpusu to akcesoria komputerowe", 420, legend_rows=0)


def question_mix() -> go.Figure:
    counts = questions("ood_qa.jsonl")["ood_type"].value_counts()
    totals = {"in_scope": len(questions("in_scope_qa.jsonl")), **{t: int(counts[t]) for t in OOD_TYPES}}
    labels = [OOD_TYPE_LABELS[t] for t in totals]
    fig = go.Figure()
    for slot, (behaviour, name) in enumerate(BEHAVIOUR_LABELS.items()):
        members = [t for t in totals if EXPECTED[t] == behaviour]
        fig.add_trace(go.Bar(x=[totals[t] for t in members], y=[OOD_TYPE_LABELS[t] for t in members], orientation="h",
                             name=name, marker_color=SERIES[slot], text=[totals[t] for t in members],
                             textposition="outside", cliponaxis=False))
    fig.update_yaxes(categoryorder="array", categoryarray=labels[::-1], showgrid=False)
    fig.update_xaxes(title="Liczba pytań", range=[0, 330])
    return titled(fig, "599 pytań według typu i oczekiwanego zachowania", 380)
