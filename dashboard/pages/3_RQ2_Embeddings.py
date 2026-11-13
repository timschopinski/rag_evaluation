import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "dashboard"))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from shared.results_io import load_final_results, load_per_query, per_query_runs
from shared.stats import significance_table
from theme import (
    EMBEDDING_MODELS,
    METRIC_COLORS,
    METRIC_LABELS,
    MODEL_COLORS,
    NOT_SIGNIFICANT_COLOR,
    RAGAS_METRICS,
    RETRIEVAL_METRIC_COLORS,
    RETRIEVAL_METRICS,
    SIGNIFICANT_COLOR,
    style,
)

RESULTS_DIR = ROOT / "results" / "rq2_embeddings"
RETRIEVAL_DIR = RESULTS_DIR / "retrieval"
E2E_DIR = RESULTS_DIR / "end_to_end"
BASELINE_RUN = "rq2-embedding-text-embedding-3-small"
RANK_KS = [1, 3, 5, 10]
# results.csv columns use "_at_", per-query files use "@"
CSV_COLUMN = {"recall@5": "recall_at_5", "mrr@10": "mrr_at_10", "ndcg@10": "ndcg_at_10"}

st.set_page_config(page_title="RQ2 — Embeddings", layout="wide")
st.title("RQ2: Wpływ modelu embeddingowego na jakość RAG")

if not (RETRIEVAL_DIR / "results.csv").exists():
    st.warning("Brak wyników. Uruchom najpierw: `python experiments/rq2_embeddings/run_experiment.py --no-generate`")
    st.stop()


def file_mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_data
def load(results_dir: Path, mtime: float) -> pd.DataFrame:
    df = load_final_results(results_dir)
    df["label"] = df["run_name"].str.removeprefix("rq2-embedding-").str.removeprefix("rq2-")
    return df


@st.cache_data
def per_query(results_dir: Path, run_name: str, mtime: float) -> pd.DataFrame | None:
    return load_per_query(results_dir, run_name)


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
            x=part["diff"], y=part["Metryka"], mode="markers", name=name,
            marker=dict(size=11, color=color, line=dict(width=2, color="white")),
            error_x=dict(type="data", symmetric=False, color=color, thickness=2,
                         array=part["ci_high"] - part["diff"], arrayminus=part["diff"] - part["ci_low"]),
            customdata=part[["ci_low", "ci_high", "p", "p_holm"]],
            hovertemplate="%{y}: %{x:+.4f}<br>95% CI [%{customdata[0]:+.4f}, %{customdata[1]:+.4f}]"
                          "<br>p = %{customdata[2]:.4f} · p Holm = %{customdata[3]:.4f}<extra></extra>",
        ))
    fig.add_vline(x=0, line_dash="dash", line_color="#52514e")
    fig.update_layout(title=title, xaxis_title="Różnica średnich", yaxis=dict(autorange="reversed"))
    return style(fig, height=height)


def sig_table_view(table: pd.DataFrame) -> None:
    st.dataframe(
        table[["Metryka", "n", "mean_A", "mean_B", "diff", "ci_low", "ci_high", "p", "p_holm"]]
        .rename(columns={"mean_A": "A", "mean_B": "B", "diff": "Różnica B − A", "ci_low": "CI dolne",
                         "ci_high": "CI górne", "p": "p (Wilcoxon)", "p_holm": "p (Holm)"})
        .style.format({"A": "{:.3f}", "B": "{:.3f}", "Różnica B − A": "{:+.4f}", "CI dolne": "{:+.4f}",
                       "CI górne": "{:+.4f}", "p (Wilcoxon)": "{:.4f}", "p (Holm)": "{:.4f}"}),
        hide_index=True, width="stretch",
    )


ret = load(RETRIEVAL_DIR, file_mtime(RETRIEVAL_DIR / "results.csv"))
models = ret[ret["truncate_dim"].astype(str) == "none"]
matryoshka = ret[ret["embedding_model"] == "Qwen/Qwen3-Embedding-0.6B"].assign(
    dims=lambda d: d["embedding_dims"].astype(int)).sort_values("dims")
has_e2e = (E2E_DIR / "results.csv").exists()
e2e = load(E2E_DIR, file_mtime(E2E_DIR / "results.csv")) if has_e2e else pd.DataFrame()

st.caption(
    f"n = {int(ret['eval_sample'].max())} pytań · chunking: fixed-size {int(ret['chunk_size'].iloc[0])} tokenów, "
    f"overlap {int(ret['overlap_pct'].iloc[0])}% · top-k = {int(ret['top_k'].iloc[0])} · "
    f"LLM: {ret['llm_model'].iloc[0]} · trafienie = chunk z produktu, z którego powstało pytanie"
)

best = models.sort_values("mrr_at_10", ascending=False).iloc[0]
cols = st.columns(4)
cols[0].metric("Najlepszy ranking (MRR@10)", best["label"], f"{best['mrr_at_10']:.3f}", delta_color="off")
cols[1].metric("Recall@5 — rozpiętość", f"{models['recall_at_5'].min():.3f}–{models['recall_at_5'].max():.3f}")
if has_e2e:
    e_best = e2e.sort_values("context_precision", ascending=False).iloc[0]
    cols[2].metric("Najlepszy context precision", e_best["label"], f"{e_best['context_precision']:.3f}",
                   delta_color="off")
    cols[3].metric("Faithfulness — rozpiętość", f"{e2e['faithfulness'].min():.3f}–{e2e['faithfulness'].max():.3f}")

tab_ret, tab_mat, tab_e2e = st.tabs(["E2.1 Retrieval", "E2.3 Matryoshka", "E2.2 End-to-end"])

# ── E2.1 ─────────────────────────────────────────────────────────────────────
with tab_ret:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Recall@k")
        long = models.melt(id_vars=["embedding_model"], value_vars=[f"recall_at_{k}" for k in RANK_KS],
                           var_name="k", value_name="recall")
        long["k"] = long["k"].str.removeprefix("recall_at_")
        fig = px.line(long, x="k", y="recall", color="embedding_model", markers=True,
                      category_orders={"embedding_model": EMBEDDING_MODELS, "k": [str(k) for k in RANK_KS]},
                      color_discrete_map=MODEL_COLORS,
                      labels={"k": "k", "recall": "Recall@k", "embedding_model": "Model"})
        fig.update_traces(line=dict(width=2), marker=dict(size=9, line=dict(width=2, color="white")))
        st.plotly_chart(style(fig, height=380), width="stretch")
        st.caption("LLM dostaje top-5. Od k = 5 wszystkie modele mają recall ≥ 0.96 — różnice są w kolejności, nie w pokryciu.")
    with col2:
        st.subheader("Pokrycie vs ranking")
        rank_long = models.rename(columns={v: k for k, v in CSV_COLUMN.items()}).melt(
            id_vars=["label"], value_vars=RETRIEVAL_METRICS, var_name="metric", value_name="score")
        fig = px.scatter(rank_long, x="score", y="label", color="metric",
                         category_orders={"label": models.sort_values("mrr_at_10")["label"].tolist()},
                         color_discrete_map=RETRIEVAL_METRIC_COLORS,
                         labels={"score": "Wynik", "label": "", "metric": "Metryka"})
        fig.for_each_trace(lambda t: t.update(name=METRIC_LABELS.get(t.name, t.name)))
        fig.update_traces(marker=dict(size=11, line=dict(width=2, color="white")))
        st.plotly_chart(style(fig, height=380), width="stretch")
        st.caption("Oś nie zaczyna się od zera — wykres punktowy, nie słupkowy.")

    st.subheader("Latencja vs jakość")
    fig = px.scatter(models, x="avg_retrieval_latency_ms", y="mrr_at_10", color="embedding_model", text="label",
                     size="index_size_mb", size_max=30, category_orders={"embedding_model": EMBEDDING_MODELS},
                     color_discrete_map=MODEL_COLORS,
                     hover_data={"index_size_mb": ":.1f", "embedding_dims": True, "label": False},
                     labels={"avg_retrieval_latency_ms": "Latencja zapytania (ms)", "mrr_at_10": "MRR@10",
                             "embedding_model": "Model", "index_size_mb": "Indeks (MB)"})
    fig.update_traces(textposition="top center", marker=dict(line=dict(width=2, color="white")))
    st.plotly_chart(style(fig, height=400), width="stretch")
    st.caption("Latencja obejmuje embedding pytania: round-trip API albo inferencję na CPU. Rozmiar punktu = rozmiar indeksu.")

    st.subheader("Istotność różnic (test sparowany)")
    pq_ret = load_all_per_query(RETRIEVAL_DIR)
    names = [r for r in models["run_name"] if r in pq_ret]
    if len(names) >= 2:
        family = significance_table(pq_ret, [(a, b) for i, a in enumerate(names) for b in names[i + 1:]],
                                    ["recall@5", "mrr@10"])
        c1, c2 = st.columns(2)
        labels = dict(zip(models["run_name"], models["label"]))
        a_run = c1.selectbox("Model A (odniesienie)", names, format_func=labels.get,
                             index=names.index(BASELINE_RUN) if BASELINE_RUN in names else 0, key="rq2_a")
        b_run = c2.selectbox("Model B", [n for n in names if n != a_run], format_func=labels.get, key="rq2_b")
        # The family is fixed (all pairs), so Holm p does not depend on what is selected
        pair = family[((family["A"] == a_run) & (family["B"] == b_run)) | ((family["A"] == b_run) & (family["B"] == a_run))].copy()
        flip = pair["A"] == b_run
        pair.loc[flip, ["mean_A", "mean_B"]] = pair.loc[flip, ["mean_B", "mean_A"]].to_numpy()
        pair.loc[flip, "diff"] = -pair.loc[flip, "diff"]
        pair.loc[flip, ["ci_low", "ci_high"]] = -pair.loc[flip, ["ci_high", "ci_low"]].to_numpy()
        pair["Metryka"] = pair["metric"].map(METRIC_LABELS)
        st.plotly_chart(forest(pair, f"{labels[b_run]} − {labels[a_run]} (95% bootstrapowy CI)", 260), width="stretch")
        sig_table_view(pair)
        st.caption(f"Korekta Holma w rodzinie {len(family)} testów: wszystkie pary modeli × {{recall@5, MRR@10}}.")

    st.subheader("Wszystkie modele")
    st.dataframe(
        models[["label", *[f"recall_at_{k}" for k in RANK_KS], "mrr_at_10", "ndcg_at_10", "embedding_dims",
                "index_size_mb", "avg_retrieval_latency_ms", "indexing_latency_ms", "cost_indexing_usd"]]
        .assign(indexing_latency_ms=lambda d: d["indexing_latency_ms"] / 60000)
        .rename(columns={"label": "model", "mrr_at_10": "MRR@10", "ndcg_at_10": "nDCG@10", "embedding_dims": "wymiary",
                         "index_size_mb": "indeks (MB)", "avg_retrieval_latency_ms": "latencja (ms)",
                         "indexing_latency_ms": "indeksowanie (min)", "cost_indexing_usd": "koszt indeksu ($)"})
        .sort_values("MRR@10", ascending=False).style.format(precision=3),
        hide_index=True, width="stretch",
    )

# ── E2.3 ─────────────────────────────────────────────────────────────────────
with tab_mat:
    st.subheader("Qwen3-Embedding-0.6B: jakość vs liczba wymiarów")
    if len(matryoshka) < 2:
        st.info("Brak runów Matryoshka.")
    else:
        q_long = matryoshka.rename(columns={v: k for k, v in CSV_COLUMN.items()}).melt(
            id_vars=["dims", "index_size_mb"], value_vars=RETRIEVAL_METRICS, var_name="metric", value_name="score")
        fig = px.line(q_long, x="dims", y="score", color="metric", markers=True, log_x=True,
                      color_discrete_map=RETRIEVAL_METRIC_COLORS, hover_data={"index_size_mb": ":.2f"},
                      labels={"dims": "Wymiary (skala log)", "score": "Wynik", "metric": "Metryka",
                              "index_size_mb": "Indeks (MB)"})
        fig.for_each_trace(lambda t: t.update(name=METRIC_LABELS.get(t.name, t.name)))
        fig.update_xaxes(tickvals=[128, 256, 512, 1024])
        fig.update_traces(line=dict(width=2), marker=dict(size=9, line=dict(width=2, color="white")))
        st.plotly_chart(style(fig, height=380), width="stretch")
        st.caption("Każdy krok w lewo to 2× mniejszy indeks. Wektory normalizowane po obcięciu.")

        pq_ret = load_all_per_query(RETRIEVAL_DIR)
        full = matryoshka.loc[matryoshka["dims"] == matryoshka["dims"].max(), "run_name"].iloc[0]
        cuts = [r for r in matryoshka["run_name"] if r != full and r in pq_ret]
        if full in pq_ret and cuts:
            family = significance_table(pq_ret, [(full, c) for c in cuts], ["recall@5", "mrr@10"])
            dims = dict(zip(matryoshka["run_name"], matryoshka["dims"]))
            family["Metryka"] = family["B"].map(dims).astype(str) + " wym. · " + family["metric"].map(METRIC_LABELS)
            st.plotly_chart(forest(family, "Obcięcie − pełne 1024 wymiary (95% bootstrapowy CI)", 360), width="stretch")
            sig_table_view(family)

# ── E2.2 ─────────────────────────────────────────────────────────────────────
with tab_e2e:
    if not has_e2e:
        st.info("Brak wyników end-to-end. Uruchom: `python experiments/rq2_embeddings/run_experiment.py --config <run names>`")
    else:
        st.subheader("Metryki RAGAS")
        e_long = e2e.melt(id_vars=["label"], value_vars=RAGAS_METRICS, var_name="metric", value_name="score")
        fig = px.scatter(e_long, x="score", y="label", color="metric", color_discrete_map=METRIC_COLORS,
                         category_orders={"label": e2e.sort_values("context_precision")["label"].tolist()},
                         labels={"score": "Wynik", "label": "", "metric": "Metryka"})
        fig.for_each_trace(lambda t: t.update(name=METRIC_LABELS.get(t.name, t.name)))
        fig.update_traces(marker=dict(size=11, line=dict(width=2, color="white")))
        st.plotly_chart(style(fig, height=280), width="stretch")
        st.caption("Lepszy ranking poprawia context precision (ważony pozycją). Faithfulness i answer relevance "
                   "się nie zmieniają: właściwy produkt jest w top-5 przy każdym modelu.")

        pq_e2e = load_all_per_query(E2E_DIR)
        e_names = [r for r in e2e["run_name"] if r in pq_e2e]
        if len(e_names) >= 2:
            family = significance_table(pq_e2e, [(a, b) for i, a in enumerate(e_names) for b in e_names[i + 1:]],
                                        RAGAS_METRICS)
            labels = dict(zip(e2e["run_name"], e2e["label"]))
            family["Metryka"] = (family["B"].map(labels) + " − " + family["A"].map(labels) + " · "
                                 + family["metric"].map(METRIC_LABELS))
            st.subheader("Istotność różnic")
            st.plotly_chart(forest(family, "Różnice sparowane (95% bootstrapowy CI)", 480), width="stretch")
            sig_table_view(family)
            st.caption(f"Korekta Holma w rodzinie {len(family)} testów (wszystkie pary × 4 metryki RAGAS). "
                       "Szum pomiaru: ten sam config w RQ1 i RQ2 różni się o ≤ 0.008 w każdej metryce (docs/RQ2_embeddings.md).")

        st.subheader("Wszystkie wyniki")
        st.dataframe(
            e2e[["label", *RAGAS_METRICS, "recall_at_5", "mrr_at_10", "cost_per_query_usd", "cost_usd", "timestamp"]]
            .assign(cost_per_query_usd=lambda d: d["cost_per_query_usd"] * 1000)
            .rename(columns={"label": "model", **METRIC_LABELS, "recall_at_5": "Recall@5", "mrr_at_10": "MRR@10",
                             "cost_per_query_usd": "$ / 1000 zapytań", "cost_usd": "$ run"})
            .sort_values("Context precision", ascending=False).style.format(precision=3),
            hide_index=True, width="stretch",
        )
