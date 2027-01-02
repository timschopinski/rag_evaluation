import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "dashboard"))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from experiments.rq4_topk_llm.analysis_spec import (
    LITM_POSITIONS,
    LLM_MODELS,
    LLM_RUN,
    TOP_KS,
    add_labels,
    litm_scores,
    planned_families,
    refusal_breakdown,
)
from shared.results_io import load_final_results, load_per_query, per_query_runs
from shared.stats import significance_table
from theme import (
    GRID,
    LLM_COLORS,
    METRIC_COLORS,
    METRIC_LABELS,
    NOT_SIGNIFICANT_COLOR,
    RAGAS_METRICS,
    SIGNIFICANT_COLOR,
    style,
)

RESULTS_DIR = ROOT / "results" / "rq4_topk_llm"
STAGE_DIRS = {"e4.1": RESULTS_DIR / "e4_1", "e4.2": RESULTS_DIR / "e4_2", "e4.3": RESULTS_DIR / "e4_3"}
QUALITY = ["answer_correctness", *RAGAS_METRICS]

st.set_page_config(page_title="RQ4 — Top-k i model LLM", layout="wide")
st.title("RQ4: Wpływ top-k i modelu LLM na jakość i wydajność RAG")


def file_mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_data
def load(results_dir: Path, mtime: float) -> pd.DataFrame:
    return add_labels(load_final_results(results_dir))


@st.cache_data
def per_query(results_dir: Path, run_name: str, mtime: float) -> pd.DataFrame | None:
    return load_per_query(results_dir, run_name)


available = {e: d for e, d in STAGE_DIRS.items() if (d / "results.csv").exists()}
if not available:
    st.warning("Brak wyników. Uruchom najpierw: `python experiments/rq4_topk_llm/run_experiment.py --experiment e4.1`")
    st.stop()

res = {e: load(d, file_mtime(d / "results.csv")) for e, d in available.items()}
pq: dict[str, pd.DataFrame] = {}
for e, d in available.items():
    for r in per_query_runs(d):
        if r.endswith(".before_rescore"):
            continue
        frame = per_query(d, r, file_mtime(d / "per_query" / f"{r}.csv"))
        if frame is not None:
            pq[r] = frame
labels = {r: l for df in res.values() for r, l in zip(df["run_name"], df["label"])}
families = planned_families(set(pq))


def forest(table: pd.DataFrame, title: str, height: int) -> go.Figure:
    fig = go.Figure()
    for flag, color, name in [(True, SIGNIFICANT_COLOR, "Istotna po korekcie Holma"),
                              (False, NOT_SIGNIFICANT_COLOR, "Nieistotna")]:
        part = table[table["significant_holm"] == flag]
        if part.empty:
            continue
        fig.add_trace(go.Scatter(
            x=part["diff"], y=part["Porównanie"], mode="markers", name=name,
            marker=dict(size=11, color=color, line=dict(width=2, color="white")),
            error_x=dict(type="data", symmetric=False, color=color, thickness=2,
                         array=part["ci_high"] - part["diff"], arrayminus=part["diff"] - part["ci_low"]),
            customdata=part[["ci_low", "ci_high", "p", "p_holm"]],
            hovertemplate="%{y}: %{x:+.4f}<br>95% CI [%{customdata[0]:+.4f}, %{customdata[1]:+.4f}]"
                          "<br>p = %{customdata[2]:.4f} · p Holm = %{customdata[3]:.4f}<extra></extra>",
        ))
    fig.add_vline(x=0, line_dash="dash", line_color="#52514e")
    fig.update_layout(title=title, xaxis_title="Różnica średnich (B − A)", yaxis=dict(autorange="reversed"))
    return style(fig, height=height)


def significance_block(family: str, title: str) -> None:
    if family not in families:
        return
    pairs, metrics = families[family]
    table = significance_table(pq, pairs, metrics)
    if table.empty:
        return
    table["Porównanie"] = (table["B"].map(labels) + " − " + table["A"].map(labels) + " · "
                           + table["metric"].map(lambda m: METRIC_LABELS.get(m, m)))
    st.plotly_chart(forest(table, title, 120 + 32 * len(table)), width="stretch")
    st.dataframe(
        table[["Porównanie", "n", "mean_A", "mean_B", "diff", "ci_low", "ci_high", "p", "p_holm"]]
        .rename(columns={"mean_A": "A", "mean_B": "B", "diff": "Różnica B − A", "ci_low": "CI dolne",
                         "ci_high": "CI górne", "p": "p (Wilcoxon)", "p_holm": "p (Holm)"})
        .style.format({"A": "{:.3f}", "B": "{:.3f}", "Różnica B − A": "{:+.4f}", "CI dolne": "{:+.4f}",
                       "CI górne": "{:+.4f}", "p (Wilcoxon)": "{:.4f}", "p (Holm)": "{:.4f}"}),
        hide_index=True, width="stretch",
    )
    st.caption(f"Korekta Holma w rodzinie {len(table)} testów ({len(pairs)} par × {len(metrics)} metryk). "
               "Kryterium główne: 95% bootstrapowy CI różnicy sparowanej.")


def metric_lines(df: pd.DataFrame, x: str, metrics: list[str], refusal: bool = False) -> go.Figure:
    fig = go.Figure()
    for m in metrics:
        fig.add_trace(go.Scatter(x=df[x], y=df[m], name=METRIC_LABELS[m], mode="lines+markers",
                                 line=dict(width=2, color=METRIC_COLORS[m]),
                                 marker=dict(size=9, line=dict(width=2, color="white"))))
    if refusal:
        fig.add_trace(go.Scatter(x=df[x], y=df["refusal_rate"], name=METRIC_LABELS["refusal_rate"],
                                 mode="lines+markers", line=dict(width=2, color=NOT_SIGNIFICANT_COLOR, dash="dot"),
                                 marker=dict(size=9, line=dict(width=2, color="white"))))
    return fig


first = next(iter(res.values())).iloc[0]
st.caption(
    f"n = {int(first['eval_sample'])} pytań · embedding: {first['embedding_model']} · chunking: fixed-size "
    f"{int(first['chunk_size'])} tokenów, overlap {int(first['overlap_pct'])}% · retrieval: {first['retrieval_strategy']} · "
    f"sędzia: {first['eval_llm_model']} · metryka główna: answer correctness (zgodność z odpowiedzią referencyjną)"
)

cols = st.columns(4)
if "e4.1" in res:
    e41 = res["e4.1"].sort_values("top_k")
    best_k = e41.sort_values(["answer_correctness", "top_k"], ascending=[False, True]).iloc[0]
    cols[0].metric("Najlepsze top-k (correctness)", f"k = {int(best_k['top_k'])}", f"{best_k['answer_correctness']:.3f}",
                   delta_color="off")
if "e4.2" in res:
    s = litm_scores(res["e4.2"])
    if s:
        cols[1].metric("Efekt pierwszeństwa (poz. 1 − środek)", f"{s['primacy']:+.3f}")
        cols[2].metric("Efekt końca (poz. 10 − środek)", f"{s['recency']:+.3f}")
if "e4.3" in res:
    top = res["e4.3"].sort_values("answer_correctness", ascending=False).iloc[0]
    cols[3].metric("Najlepszy LLM (correctness)", top["label"], f"{top['answer_correctness']:.3f}", delta_color="off")

tab_41, tab_42, tab_43 = st.tabs(["E4.1 Top-k", "E4.2 Lost in the Middle", "E4.3 Modele LLM"])

# ── E4.1 ─────────────────────────────────────────────────────────────────────
with tab_41:
    if "e4.1" not in res:
        st.info("Brak runów E4.1. Uruchom: `... run_experiment.py --experiment e4.1`")
    else:
        st.subheader("Jakość i koszt vs top-k")
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Bar(x=e41["top_k"], y=e41["cost_per_query_usd"] * 1000, name="$ / 1000 zapytań",
                             marker_color=GRID, marker_line_width=0), secondary_y=True)
        for trace in metric_lines(e41, "top_k", ["answer_correctness", "faithfulness", "context_recall",
                                                 "context_precision"]).data:
            fig.add_trace(trace, secondary_y=False)
        fig.update_xaxes(title="top-k", tickvals=TOP_KS)
        fig.update_yaxes(title="Wynik", secondary_y=False)
        fig.update_yaxes(title="$ / 1000 zapytań (generacja)", secondary_y=True, showgrid=False)
        st.plotly_chart(style(fig, height=440), width="stretch")
        st.caption("LLM widzi dokładnie k chunków w kolejności rankingu (gpt-4o-mini). Słupki: koszt serwowania, "
                   "rośnie liniowo z liczbą tokenów wejściowych. Oś wyników nie zaczyna się od zera.")

        st.subheader("Istotność: k następne − k poprzednie")
        significance_block("E4.1", "Sąsiednie wartości k (95% CI)")

        st.subheader("Tabela")
        st.dataframe(
            e41[["label", *QUALITY, "refusal_rate", "avg_input_tokens", "avg_generation_latency_ms",
                 "cost_per_query_usd", "ragas_failed_samples"]]
            .assign(cost_per_query_usd=lambda d: d["cost_per_query_usd"] * 1000)
            .rename(columns={"label": "config", **METRIC_LABELS, "avg_input_tokens": "tokeny wej./zap.",
                             "avg_generation_latency_ms": "generacja (ms)", "cost_per_query_usd": "$ / 1000 zapytań",
                             "ragas_failed_samples": "nieudane RAGAS"})
            .style.format(precision=3),
            hide_index=True, width="stretch",
        )

# ── E4.2 ─────────────────────────────────────────────────────────────────────
with tab_42:
    if "e4.2" not in res:
        st.info("Brak runów E4.2. Uruchom: `... run_experiment.py --experiment e4.2`")
    else:
        e42 = res["e4.2"].sort_values("relevant_position")
        st.subheader("Jakość wg pozycji relevantnego chunka")
        fig = metric_lines(e42, "relevant_position", ["answer_correctness", "faithfulness", "answer_relevance"],
                           refusal=True)
        fig.update_xaxes(title="Pozycja chunka z produktu źródłowego (z 10)", tickvals=LITM_POSITIONS)
        fig.update_yaxes(title="Wynik / odsetek", range=[0, 1])
        st.plotly_chart(style(fig, height=420), width="stretch")
        st.caption("10 kontekstów: 1 chunk z produktu, o który pyta pytanie, i 9 najlepiej ocenionych chunków innych "
                   "produktów. Dla danego pytania te same chunki na każdej pozycji, więc porównanie jest sparowane. "
                   "U-kształt (Liu et al. 2023) wymaga, by obie krawędzie (1 i 10) były lepsze od środka. "
                   "Pula kandydatów: top-30; gdy produktu źródłowego tam nie ma, jego najlepszy chunk jest dobierany "
                   "tym samym zapytaniem zawężonym do produktu (jedna reguła dla wszystkich pytań; dotyczy tylko "
                   "q_0044, ranga 36, dodanego 30.12.2026). To kontrolowany kontekst, nie wynik wyszukiwarki.")

        st.subheader("Istotność: pozycja − pozycja brzegowa")
        significance_block("E4.2", "Pozycja B − krawędź A (95% CI)")

        st.subheader("Odmowy i błędy")
        rows = {labels[r]: refusal_breakdown(pq[r], 10) for r in e42["run_name"] if r in pq}
        st.dataframe(
            pd.DataFrame(rows).T.rename(columns={
                "refusals": "odmowy", "refusals_source_in_context": "odmowy mimo odpowiedzi w kontekście",
                "correctness_answered": "correctness (bez odmów)", "correctness_all": "correctness (wszystkie)"})
            .style.format(precision=3),
            width="stretch",
        )

# ── E4.3 ─────────────────────────────────────────────────────────────────────
with tab_43:
    if "e4.3" not in res:
        st.info("Brak runów E4.3. Ustaw `RQ4_LLM_TOP_K` w .env i uruchom: `... run_experiment.py --experiment e4.3`")
    else:
        e43 = res["e4.3"].set_index("run_name").reindex([LLM_RUN(m) for m in LLM_MODELS]).dropna(how="all")
        e43 = e43.reset_index()
        k = int(e43["top_k"].iloc[0])
        st.caption(f"top-k = {k} · Claude: thinking wyłączony, bez parametru temperatury · bez fallbacku po odmowie. "
                   "Sędzia gpt-4o-mini może łagodniej oceniać modele OpenAI (self-preference).")

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Jakość vs koszt")
            fig = px.scatter(e43, x="cost_per_query_usd", y="answer_correctness", color="label", text="label",
                             log_x=True, size="avg_generation_latency_ms", size_max=28,
                             category_orders={"label": LLM_MODELS}, color_discrete_map=LLM_COLORS,
                             hover_data={"avg_generation_latency_ms": ":.0f", "label": False},
                             labels={"cost_per_query_usd": "Koszt serwowania na zapytanie ($, skala log)",
                                     "answer_correctness": "Answer correctness", "label": "Model",
                                     "avg_generation_latency_ms": "generacja (ms)"})
            fig.update_traces(textposition="top center", marker=dict(line=dict(width=2, color="white")))
            st.plotly_chart(style(fig, height=420), width="stretch")
            st.caption("Rozmiar punktu = średnia latencja generacji.")
        with c2:
            st.subheader("Wszystkie metryki")
            long = e43.melt(id_vars=["label"], value_vars=QUALITY, var_name="metric", value_name="score")
            long["metric"] = long["metric"].map(METRIC_LABELS)
            fig = px.scatter(long, x="score", y="metric", color="label", category_orders={"label": LLM_MODELS},
                             color_discrete_map=LLM_COLORS, labels={"score": "Wynik", "metric": "", "label": "Model"})
            fig.update_traces(marker=dict(size=12, line=dict(width=2, color="white")))
            st.plotly_chart(style(fig, height=420), width="stretch")

        st.subheader("Istotność: model B − model A")
        significance_block("E4.3", "Pary modeli (95% CI)")

        st.subheader("Ostrożność czy błąd?")
        rows = {m: refusal_breakdown(pq[LLM_RUN(m)], k) for m in LLM_MODELS if LLM_RUN(m) in pq}
        st.dataframe(
            pd.DataFrame(rows).T.rename(columns={
                "refusals": "odmowy", "refusals_source_in_context": "odmowy mimo produktu w kontekście",
                "correctness_answered": "correctness (bez odmów)", "correctness_all": "correctness (wszystkie)"})
            .style.format(precision=3),
            width="stretch",
        )
        st.caption("Answer correctness liczy odmowę jako błąd. Correctness bez odmów oddziela ostrożny model "
                   "od mylącego się.")

        st.subheader("Długość odpowiedzi a answer relevance")
        both = pd.concat([pq[LLM_RUN(m)].assign(model=m) for m in LLM_MODELS if LLM_RUN(m) in pq])
        fig = px.box(both, x="model", y="output_tokens", color="model", category_orders={"model": LLM_MODELS},
                     color_discrete_map=LLM_COLORS, labels={"model": "", "output_tokens": "Tokeny odpowiedzi"})
        st.plotly_chart(style(fig, height=340), width="stretch")
        st.caption("RAGAS answer relevance generuje pytania z odpowiedzi i porównuje je z pytaniem, więc dodatkowe "
                   "szczegóły w długiej odpowiedzi obniżają wynik, nawet gdy odpowiedź jest poprawna.")

        st.subheader("Tabela")
        t = e43[["label", *QUALITY, "refusal_rate", "avg_input_tokens", "avg_output_tokens",
                 "avg_generation_latency_ms", "cost_per_query_usd"]].copy()
        t["cost_per_query_usd"] *= 1000
        st.dataframe(
            t.rename(columns={"label": "model", **METRIC_LABELS, "avg_input_tokens": "tokeny wej./zap.",
                              "avg_output_tokens": "tokeny wyj./zap.", "avg_generation_latency_ms": "generacja (ms)",
                              "cost_per_query_usd": "$ / 1000 zapytań"})
            .style.format(precision=3),
            hide_index=True, width="stretch",
        )
        tok = e43.set_index("label")["avg_input_tokens"]
        if {"gpt-4o-mini", "claude-haiku-5-5"} <= set(tok.index):
            st.caption(f"Tokenizery są różne: ten sam prompt to u Claude "
                       f"{tok['claude-haiku-5-5'] / tok['gpt-4o-mini']:.2f}× więcej tokenów wejściowych, dlatego koszt "
                       "liczony jest z liczników zwróconych przez każde API.")
