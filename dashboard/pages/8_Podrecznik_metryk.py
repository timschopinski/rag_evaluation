import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "dashboard"))

import numpy as np
import pandas as pd
import streamlit as st

from experiments.rq5_robustness.analysis_spec import STRATEGIES, STRATEGY_LABELS
from guide.classification import GATE_NAMES, gate_confusion, score_threshold
from guide.data import CORPUS_PATH, gate_threshold, top1_labels
from guide.drawing import confusion_grid
from guide.judging import average_precision
from guide.registry import SECTIONS, GuideFigure
from shared.stats import holm_adjust

DEFAULT_P_VALUES = "0.004, 0.030, 0.012, 0.200, 0.015"

st.set_page_config(page_title="Podręcznik metryk i statystyki", layout="wide")
st.title("Podręcznik: metryki, macierze pomyłek, sędziowie i statystyka")
st.caption("Interaktywna wersja rozdziałów 5, 7 i 8 z docs/PRZEWODNIK.md. Liczby pochodzą z zapisanych wyników "
           "per pytanie; przykłady ilustracyjne są tak podpisane.")


def show(figure: GuideFigure) -> None:
    if figure.needs_corpus and not CORPUS_PATH.exists():
        st.info(f"Wykres „{figure.slug}” wymaga korpusu. Uruchom: `python data/prepare_dataset.py`")
        return
    st.plotly_chart(figure.build(), width="stretch", theme=None, key=figure.slug)


def threshold_playground() -> None:
    st.subheader("Wypróbuj: przesuń próg i zobacz, co dzieje się z TP, FP, FN i TN")
    strategy = st.radio("Strategia", STRATEGIES, format_func=STRATEGY_LABELS.get, horizontal=True)
    scores, _ = top1_labels(strategy)
    low, high = float(scores.min()), float(scores.max())
    threshold = st.slider("Próg na wyniku top-1", low, high, float(gate_threshold(strategy)), (high - low) / 200)
    matrix = gate_confusion(strategy, threshold)
    for column, (name, value) in zip(st.columns(5), [
        ("Precision", matrix.precision), ("Recall", matrix.recall), ("F1", matrix.f1),
        ("FPR", matrix.false_positive_rate), ("Accuracy", matrix.accuracy),
    ]):
        column.metric(name, f"{value:.3f}")
    st.plotly_chart(confusion_grid({STRATEGY_LABELS[strategy]: matrix}, GATE_NAMES, f"Próg {threshold:.3f}"),
                    width="stretch", theme=None, key="playground-matrix")
    if strategy == "vector":
        st.plotly_chart(score_threshold(threshold), width="stretch", theme=None, key="playground-scores")


def ranking_playground() -> None:
    st.subheader("Wypróbuj: zaznacz przydatne chunki i policz context precision")
    flags = [column.checkbox(f"pozycja {i}", value=i in (2, 3)) for i, column in enumerate(st.columns(5), start=1)]
    st.metric("Context precision", f"{average_precision(tuple(int(f) for f in flags)):.3f}")


def holm_playground() -> None:
    st.subheader("Wypróbuj: korekta Holma dla własnych p-value")
    raw = st.text_input("p-value oddzielone przecinkami", DEFAULT_P_VALUES)
    try:
        p_values = np.sort([float(value) for value in raw.split(",")])
    except ValueError:
        st.error("Podaj liczby oddzielone przecinkami, np. 0.01, 0.04, 0.2")
        return
    if not ((p_values >= 0) & (p_values <= 1)).all():
        st.error("Każde p-value musi leżeć między 0 a 1")
        return
    size = len(p_values)
    adjusted = holm_adjust(p_values)
    st.dataframe(pd.DataFrame({
        "i": np.arange(1, size + 1), "p": p_values, "mnożnik (m − i + 1)": size - np.arange(size),
        "iloczyn": p_values * (size - np.arange(size)), "p Holm": adjusted,
        "istotny": np.where(adjusted < 0.05, "tak", "nie"),
    }), hide_index=True, width="stretch")


PLAYGROUNDS = {"Macierze pomyłek": threshold_playground, "RAGAS i sędziowie": ranking_playground,
               "Statystyka": holm_playground}

for tab, (section, figures) in zip(st.tabs(list(SECTIONS)), SECTIONS.items()):
    with tab:
        if section in PLAYGROUNDS:
            PLAYGROUNDS[section]()
        for figure in figures:
            show(figure)
