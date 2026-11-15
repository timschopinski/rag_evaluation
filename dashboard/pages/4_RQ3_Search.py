import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "dashboard"))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from experiments.rq3_search.analysis_spec import (
    BM25,
    HYDE,
    RRF,
    VECTOR,
    add_labels,
    e2e_family,
    hybrid_linear,
    planned_families,
    question_features,
    rerank_base_run,
)
from shared.results_io import load_final_results, load_per_query, per_query_runs
from shared.stats import significance_table
from theme import (
    BASELINE,
    METRIC_COLORS,
    METRIC_LABELS,
    NOT_SIGNIFICANT_COLOR,
    RAGAS_METRICS,
    RETRIEVAL_METRIC_COLORS,
    SERIES,
    SIGNIFICANT_COLOR,
    STRATEGY_COLORS,
    STRATEGY_FAMILIES,
    style,
)

RESULTS_DIR = ROOT / "results" / "rq3_search"
RETRIEVAL_DIR = RESULTS_DIR / "retrieval"
E2E_DIR = RESULTS_DIR / "end_to_end"
QA_PATH = ROOT / "data" / "qa_dataset" / "in_scope_qa.jsonl"
RANK_KS = [1, 3, 5, 10]
SWEEP_METRICS = ["recall@5", "mrr@10"]
CSV_COLUMN = {"recall@5": "recall_at_5", "recall@10": "recall_at_10", "mrr@10": "mrr_at_10", "ndcg@10": "ndcg_at_10"}
LATENCY_STAGES = {
    "avg_query_embedding_latency_ms": "Embedding pytania",
    "avg_dense_search_latency_ms": "Wyszukiwanie wektorowe",
    "avg_bm25_latency_ms": "BM25",
    "avg_rerank_latency_ms": "Reranking",
    "avg_hyde_generation_latency_ms": "Generacja HyDE",
    # Sub-millisecond; takes the neutral slot so the palette stays at five hues
    "avg_fusion_latency_ms": "Fuzja",
}

st.set_page_config(page_title="RQ3 — Strategie wyszukiwania", layout="wide")
st.title("RQ3: Wpływ strategii wyszukiwania na jakość RAG")

if not (RETRIEVAL_DIR / "results.csv").exists():
    st.warning("Brak wyników. Uruchom najpierw: `python experiments/rq3_search/run_experiment.py --no-generate`")
    st.stop()


def file_mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_data
def load(results_dir: Path, mtime: float) -> pd.DataFrame:
    return add_labels(load_final_results(results_dir))


@st.cache_data
def per_query(results_dir: Path, run_name: str, mtime: float) -> pd.DataFrame | None:
    return load_per_query(results_dir, run_name)


@st.cache_data
def load_qa_features(path: Path, mtime: float) -> pd.DataFrame | None:
    if not path.exists():
        return None
    with path.open() as f:
        return question_features(pd.DataFrame([json.loads(line) for line in f]))


def load_all_per_query(results_dir: Path) -> dict[str, pd.DataFrame]:
    return {r: per_query(results_dir, r, file_mtime(results_dir / "per_query" / f"{r}.csv"))
            for r in per_query_runs(results_dir)}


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


def sig_table_view(table: pd.DataFrame) -> None:
    st.dataframe(
        table[["Porównanie", "n", "mean_A", "mean_B", "diff", "ci_low", "ci_high", "p", "p_holm"]]
        .rename(columns={"mean_A": "A", "mean_B": "B", "diff": "Różnica B − A", "ci_low": "CI dolne",
                         "ci_high": "CI górne", "p": "p (Wilcoxon)", "p_holm": "p (Holm)"})
        .style.format({"A": "{:.3f}", "B": "{:.3f}", "Różnica B − A": "{:+.4f}", "CI dolne": "{:+.4f}",
                       "CI górne": "{:+.4f}", "p (Wilcoxon)": "{:.4f}", "p (Holm)": "{:.4f}"}),
        hide_index=True, width="stretch",
    )


def significance_block(pq: dict[str, pd.DataFrame], pairs: list[tuple[str, str]], metrics: list[str],
                       labels: dict[str, str], title: str) -> None:
    pairs = [(a, b) for a, b in pairs if a in pq and b in pq]
    if not pairs:
        return
    table = significance_table(pq, pairs, metrics)
    if table.empty:
        return
    table["Porównanie"] = (table["B"].map(labels) + " − " + table["A"].map(labels) + " · "
                           + table["metric"].map(lambda m: METRIC_LABELS.get(m, m)))
    st.plotly_chart(forest(table, title, 120 + 32 * len(table)), width="stretch")
    sig_table_view(table)
    st.caption(f"Korekta Holma w rodzinie {len(table)} testów ({len(pairs)} par × {len(metrics)} metryk).")


def strategy_dots(df: pd.DataFrame, metrics: list[str], height: int) -> go.Figure:
    long = df.rename(columns={v: k for k, v in CSV_COLUMN.items()}).melt(
        id_vars=["label"], value_vars=metrics, var_name="metric", value_name="score")
    fig = px.scatter(long, x="score", y="label", color="metric",
                     category_orders={"label": df.sort_values("mrr_at_10")["label"].tolist()},
                     color_discrete_map=RETRIEVAL_METRIC_COLORS,
                     labels={"score": "Wynik", "label": "", "metric": "Metryka"})
    fig.for_each_trace(lambda t: t.update(name=METRIC_LABELS.get(t.name, t.name)))
    fig.update_traces(marker=dict(size=11, line=dict(width=2, color="white")))
    return style(fig, height=height)


ret = load(RETRIEVAL_DIR, file_mtime(RETRIEVAL_DIR / "results.csv"))
labels = dict(zip(ret["run_name"], ret["label"]))
runs = set(ret["run_name"])
has_e2e = (E2E_DIR / "results.csv").exists()
e2e = load(E2E_DIR, file_mtime(E2E_DIR / "results.csv")) if has_e2e else pd.DataFrame()
pq_ret = load_all_per_query(RETRIEVAL_DIR)
families = planned_families(ret)

st.caption(
    f"n = {int(ret['eval_sample'].max())} pytań · embedding: {ret['embedding_model'].iloc[0]} · chunking: "
    f"fixed-size {int(ret['chunk_size'].iloc[0])} tokenów, overlap {int(ret['overlap_pct'].iloc[0])}% · "
    f"top-k = {int(ret['top_k'].iloc[0])} · LLM: {ret['llm_model'].iloc[0]} · "
    "trafienie = chunk z produktu, z którego powstało pytanie"
)

best = ret.sort_values("mrr_at_10", ascending=False).iloc[0]
cols = st.columns(4)
cols[0].metric("Najlepszy ranking (MRR@10)", best["label"], f"{best['mrr_at_10']:.3f}", delta_color="off")
if VECTOR in runs:
    vec = ret.set_index("run_name").loc[VECTOR]
    cols[1].metric("Vector search (MRR@10)", f"{vec['mrr_at_10']:.3f}")
    cols[2].metric("Zysk najlepszej strategii vs vector", f"{best['mrr_at_10'] - vec['mrr_at_10']:+.3f}")
cols[3].metric("Recall@5 — rozpiętość", f"{ret['recall_at_5'].min():.3f}–{ret['recall_at_5'].max():.3f}")

tab_all, tab_31, tab_32, tab_33, tab_34, tab_e2e = st.tabs(
    ["Przegląd", "E3.1 Vector vs BM25", "E3.2 Hybrid (α)", "E3.3 Reranking", "E3.4 HyDE", "End-to-end"])

# ── Overview ─────────────────────────────────────────────────────────────────
with tab_all:
    st.subheader("Wszystkie strategie — ranking i pokrycie")
    st.plotly_chart(strategy_dots(ret, ["recall@5", "mrr@10", "ndcg@10"], 120 + 34 * len(ret)), width="stretch")
    st.caption("Oś nie zaczyna się od zera — wykres punktowy, nie słupkowy.")

    st.subheader("Jakość vs latencja retrievalu")
    fig = px.scatter(ret, x="avg_retrieval_latency_ms", y="mrr_at_10", color="family", text="label", log_x=True,
                     category_orders={"family": STRATEGY_FAMILIES}, color_discrete_map=STRATEGY_COLORS,
                     hover_data={"p95_retrieval_latency_ms": ":.0f", "cost_retrieval_usd": ":.4f", "label": False},
                     labels={"avg_retrieval_latency_ms": "Średnia latencja retrievalu (ms, skala log)",
                             "mrr_at_10": "MRR@10", "family": "Strategia",
                             "p95_retrieval_latency_ms": "p95 (ms)", "cost_retrieval_usd": "koszt retrievalu ($)"})
    fig.update_traces(textposition="top center", marker=dict(size=11, line=dict(width=2, color="white")))
    st.plotly_chart(style(fig, height=440), width="stretch")
    st.caption("Latencja obejmuje embedding pytania (bge-m3 na CPU), a dla HyDE i rerankerów API — round-trip sieciowy.")

    stages = [c for c in LATENCY_STAGES if c in ret.columns]
    if stages:
        st.subheader("Z czego składa się latencja")
        lat = ret[["label", *stages]].fillna(0).melt(id_vars="label", var_name="stage", value_name="ms")
        lat["stage"] = lat["stage"].map(LATENCY_STAGES)
        fig = px.bar(lat, x="ms", y="label", color="stage", orientation="h",
                     category_orders={"label": ret.sort_values("avg_retrieval_latency_ms")["label"].tolist(),
                                      "stage": list(LATENCY_STAGES.values())},
                     color_discrete_sequence=[*SERIES, NOT_SIGNIFICANT_COLOR],
                     labels={"ms": "Średni czas (ms)", "label": "", "stage": "Etap"})
        fig.update_traces(marker_line_width=2, marker_line_color="white")
        st.plotly_chart(style(fig, height=120 + 30 * len(ret)), width="stretch")

    st.subheader("Tabela")
    st.dataframe(
        ret[["label", "family", *[f"recall_at_{k}" for k in RANK_KS], "mrr_at_10", "ndcg_at_10",
             "avg_retrieval_latency_ms", "p95_retrieval_latency_ms", "cost_retrieval_usd", "cost_per_query_usd"]]
        .assign(cost_per_query_usd=lambda d: d["cost_per_query_usd"] * 1000)
        .rename(columns={"label": "config", "family": "strategia", "mrr_at_10": "MRR@10", "ndcg_at_10": "nDCG@10",
                         "avg_retrieval_latency_ms": "latencja (ms)", "p95_retrieval_latency_ms": "p95 (ms)",
                         "cost_retrieval_usd": "koszt retrievalu ($)", "cost_per_query_usd": "$ / 1000 zapytań"})
        .sort_values("MRR@10", ascending=False).style.format(precision=3),
        hide_index=True, width="stretch",
    )

# ── E3.1 ─────────────────────────────────────────────────────────────────────
with tab_31:
    if not {VECTOR, BM25} <= runs:
        st.info("Brak runów E3.1. Uruchom: `... run_experiment.py --no-generate --experiment e3.1`")
    else:
        pair = ret[ret["run_name"].isin([VECTOR, BM25])]
        long = pair.melt(id_vars=["family"], value_vars=[f"recall_at_{k}" for k in RANK_KS],
                         var_name="k", value_name="recall")
        long["k"] = long["k"].str.removeprefix("recall_at_")
        fig = px.line(long, x="k", y="recall", color="family", markers=True,
                      category_orders={"family": STRATEGY_FAMILIES, "k": [str(k) for k in RANK_KS]},
                      color_discrete_map=STRATEGY_COLORS, labels={"k": "k", "recall": "Recall@k", "family": "Strategia"})
        fig.update_traces(line=dict(width=2), marker=dict(size=9, line=dict(width=2, color="white")))
        st.plotly_chart(style(fig, height=360), width="stretch")

        qa = load_qa_features(QA_PATH, file_mtime(QA_PATH))
        if qa is not None and VECTOR in pq_ret and BM25 in pq_ret:
            st.subheader("Gdzie wygrywa każda metoda")
            d = pq_ret[BM25]["mrr@10"] - pq_ret[VECTOR]["mrr@10"]
            joined = qa.join(d.rename("diff"), how="inner")
            rows = []
            for group, mask in [("wszystkie", joined.index == joined.index),
                                ("z numerem modelu", joined["has_model_number"]),
                                ("z nazwą własną", joined["has_proper_noun"]),
                                ("bez słów kluczowych", ~joined["keyword_question"]),
                                *[(f"typ: {t}", joined["question_type"] == t)
                                  for t in sorted(joined["question_type"].dropna().unique())]]:
                part = joined.loc[mask, "diff"]
                rows.append({"grupa pytań": group, "n": len(part), "BM25 lepszy": int((part > 0).sum()),
                             "Vector lepszy": int((part < 0).sum()), "remis": int((part == 0).sum()),
                             "Δ MRR@10 (BM25 − Vector)": part.mean()})
            st.dataframe(pd.DataFrame(rows).style.format({"Δ MRR@10 (BM25 − Vector)": "{:+.3f}"}),
                         hide_index=True, width="stretch")
            st.caption("„Słowa kluczowe” to heurystyka: token z literami i cyframi (numer modelu, 64GB) "
                       "albo wielka litera w środku zdania (marka). Opis: experiments/rq3_search/analysis_spec.py.")

        if "E3.1" in families:
            st.subheader("Istotność różnic")
            significance_block(pq_ret, *families["E3.1"], labels, "BM25 − Vector (95% bootstrapowy CI)")

# ── E3.2 ─────────────────────────────────────────────────────────────────────
with tab_32:
    hyb = hybrid_linear(ret)
    if hyb.empty:
        st.info("Brak runów E3.2. Uruchom: `... run_experiment.py --no-generate --experiment e3.2`")
    else:
        # alpha = 0 is BM25 and alpha = 1 is vector search, so the single methods close the sweep
        ends = ret[ret["run_name"].isin([BM25, VECTOR])].assign(
            alpha=lambda d: d["run_name"].map({BM25: 0.0, VECTOR: 1.0}))
        sweep = pd.concat([ends, hyb]).sort_values("alpha").rename(columns={v: k for k, v in CSV_COLUMN.items()})
        long = sweep.melt(id_vars=["alpha", "label"], value_vars=SWEEP_METRICS, var_name="metric", value_name="score")
        fig = px.line(long, x="alpha", y="score", color="metric", markers=True, hover_data={"label": True},
                      color_discrete_map=RETRIEVAL_METRIC_COLORS,
                      labels={"alpha": "α (0 = BM25, 1 = vector)", "score": "Wynik", "metric": "Metryka"})
        fig.for_each_trace(lambda t: t.update(name=METRIC_LABELS.get(t.name, t.name)))
        fig.update_traces(line=dict(width=2), marker=dict(size=9, line=dict(width=2, color="white")))
        if RRF in runs:
            rrf = ret.set_index("run_name").loc[RRF]
            for m in SWEEP_METRICS:
                fig.add_hline(y=rrf[CSV_COLUMN[m]], line_dash="dot", line_color=BASELINE,
                              annotation_text=f"RRF · {METRIC_LABELS[m]}", annotation_position="top left")
        fig.update_xaxes(tickvals=[0, 0.3, 0.5, 0.7, 1])
        st.plotly_chart(style(fig, height=400), width="stretch")
        st.caption("Fuzja liniowa na znormalizowanych (min-max) wynikach z puli 50 kandydatów z każdej listy. "
                   "Linie kropkowane: RRF (k = 60), metoda bez wag — punkt odniesienia.")
        if "E3.2" in families:
            st.subheader("Czy hybrid jest lepszy od obu metod?")
            significance_block(pq_ret, *families["E3.2"], labels, "Hybrid − metoda pojedyncza (95% CI)")

# ── E3.3 ─────────────────────────────────────────────────────────────────────
with tab_33:
    rr = ret[ret["retrieval_strategy"] == "hybrid_rerank"]
    base = rerank_base_run(ret)
    if rr.empty:
        st.info("Brak runów E3.3. Uruchom: `... run_experiment.py --no-generate --experiment e3.3`")
    else:
        view = pd.concat([ret[ret["run_name"] == base], rr]) if base else rr
        st.caption(f"Reranker przestawia top-{int(rr['rerank_candidate_k'].iloc[0])} kandydatów z hybrid "
                   f"α = {rr['alpha'].iloc[0]} ({labels.get(base, 'brak runu bazowego')}).")
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Jakość")
            st.plotly_chart(strategy_dots(view, ["recall@5", "mrr@10", "ndcg@10"], 140 + 40 * len(view)), width="stretch")
        with c2:
            st.subheader("Jakość vs latencja i koszt")
            fig = px.scatter(view, x="avg_retrieval_latency_ms", y="mrr_at_10", color="family", text="label",
                             size=view["cost_per_query_usd"] * 1000 + 0.05, size_max=30,
                             category_orders={"family": STRATEGY_FAMILIES}, color_discrete_map=STRATEGY_COLORS,
                             hover_data={"cost_retrieval_usd": ":.4f", "label": False},
                             labels={"avg_retrieval_latency_ms": "Latencja retrievalu (ms)", "mrr_at_10": "MRR@10",
                                     "family": "Strategia", "cost_retrieval_usd": "koszt retrievalu ($)"})
            fig.update_traces(textposition="top center", marker=dict(line=dict(width=2, color="white")))
            st.plotly_chart(style(fig, height=140 + 40 * len(view)), width="stretch")
            st.caption("Rozmiar punktu = koszt na 1000 zapytań. Rerankery lokalne liczone na CPU.")
        if "E3.3" in families:
            st.subheader("Istotność: reranker − hybrid bazowy")
            significance_block(pq_ret, *families["E3.3"], labels, "Reranker − hybrid (95% CI)")

# ── E3.4 ─────────────────────────────────────────────────────────────────────
with tab_34:
    if not {VECTOR, HYDE} <= runs:
        st.info("Brak runów E3.4. Uruchom: `... run_experiment.py --no-generate --experiment e3.4`")
    else:
        pair = ret.set_index("run_name").loc[[VECTOR, HYDE]]
        c = st.columns(4)
        c[0].metric("Recall@5 HyDE", f"{pair.loc[HYDE, 'recall_at_5']:.3f}",
                    f"{pair.loc[HYDE, 'recall_at_5'] - pair.loc[VECTOR, 'recall_at_5']:+.3f} vs vector")
        c[1].metric("Recall@10 HyDE", f"{pair.loc[HYDE, 'recall_at_10']:.3f}",
                    f"{pair.loc[HYDE, 'recall_at_10'] - pair.loc[VECTOR, 'recall_at_10']:+.3f} vs vector")
        c[2].metric("Latencja retrievalu", f"{pair.loc[HYDE, 'avg_retrieval_latency_ms']:.0f} ms",
                    f"{pair.loc[HYDE, 'avg_retrieval_latency_ms'] - pair.loc[VECTOR, 'avg_retrieval_latency_ms']:+.0f} ms",
                    delta_color="inverse")
        c[3].metric("Koszt HyDE / 1000 zapytań", f"${pair.loc[HYDE, 'cost_retrieval_usd'] / pair.loc[HYDE, 'eval_pairs'] * 1000:.3f}")
        long = pair.reset_index().melt(id_vars=["family"], value_vars=[f"recall_at_{k}" for k in RANK_KS],
                                       var_name="k", value_name="recall")
        long["k"] = long["k"].str.removeprefix("recall_at_")
        fig = px.line(long, x="k", y="recall", color="family", markers=True,
                      category_orders={"family": STRATEGY_FAMILIES, "k": [str(k) for k in RANK_KS]},
                      color_discrete_map=STRATEGY_COLORS, labels={"recall": "Recall@k", "family": "Strategia"})
        fig.update_traces(line=dict(width=2), marker=dict(size=9, line=dict(width=2, color="white")))
        st.plotly_chart(style(fig, height=340), width="stretch")
        if "E3.4" in families:
            significance_block(pq_ret, *families["E3.4"], labels, "HyDE − Vector (95% CI)")

# ── End-to-end ───────────────────────────────────────────────────────────────
with tab_e2e:
    if not has_e2e:
        st.info("Brak wyników end-to-end. Uruchom: `python experiments/rq3_search/run_experiment.py --config <run names>`")
    else:
        st.subheader("Metryki RAGAS per strategia")
        e_long = e2e.melt(id_vars=["label", "family"], value_vars=RAGAS_METRICS, var_name="metric", value_name="score")
        e_long["metric"] = e_long["metric"].map(METRIC_LABELS)
        fig = px.bar(e_long, x="metric", y="score", color="label", barmode="group",
                     color_discrete_map={l: STRATEGY_COLORS[f] for l, f in zip(e2e["label"], e2e["family"])},
                     category_orders={"label": e2e.sort_values("family", key=lambda c: c.map(STRATEGY_FAMILIES.index))["label"].tolist()},
                     labels={"metric": "", "score": "Wynik", "label": "Strategia"})
        fig.update_traces(marker_line_width=2, marker_line_color="white")
        fig.update_yaxes(range=[0, 1])
        st.plotly_chart(style(fig, height=400), width="stretch")
        st.caption("Kolor = rodzina strategii. Słupki od zera — różnice są małe; ich istotność poniżej.")

        st.subheader("Jakość vs koszt na zapytanie")
        fig = px.scatter(e2e, x="cost_per_query_usd", y="faithfulness", color="family", text="label",
                         category_orders={"family": STRATEGY_FAMILIES}, color_discrete_map=STRATEGY_COLORS,
                         labels={"cost_per_query_usd": "Koszt serwowania na zapytanie ($)",
                                 "faithfulness": "Faithfulness", "family": "Strategia"})
        fig.update_traces(textposition="top center", marker=dict(size=11, line=dict(width=2, color="white")))
        st.plotly_chart(style(fig, height=380), width="stretch")
        st.caption("Koszt serwowania = embedding pytania + HyDE / reranker API + generacja; bez sędziego RAGAS.")

        pq_e2e = load_all_per_query(E2E_DIR)
        pairs, metrics = e2e_family(e2e, RAGAS_METRICS)
        e_labels = dict(zip(e2e["run_name"], e2e["label"]))
        if pairs:
            st.subheader("Istotność: strategia − vector search")
            significance_block(pq_e2e, pairs, metrics, e_labels, "Różnice sparowane vs vector (95% CI)")

        st.subheader("Wszystkie wyniki")
        st.dataframe(
            e2e[["label", *RAGAS_METRICS, "recall_at_5", "mrr_at_10", "total_latency_ms", "cost_per_query_usd", "cost_usd"]]
            .assign(cost_per_query_usd=lambda d: d["cost_per_query_usd"] * 1000)
            .rename(columns={"label": "config", **METRIC_LABELS, "recall_at_5": "Recall@5", "mrr_at_10": "MRR@10",
                             "total_latency_ms": "latencja (ms)", "cost_per_query_usd": "$ / 1000 zapytań",
                             "cost_usd": "$ run"})
            .sort_values("Faithfulness", ascending=False).style.format(precision=3),
            hide_index=True, width="stretch",
        )
