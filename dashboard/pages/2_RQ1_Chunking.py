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
from shared.stats import compare_paired
from theme import (
    METRIC_COLORS,
    METRIC_LABELS,
    NOT_SIGNIFICANT_COLOR,
    RAGAS_METRICS,
    SEQUENTIAL_SCALE,
    SIGNIFICANT_COLOR,
    style,
)

RESULTS_DIR = ROOT / "results" / "rq1_chunking"
BASELINE_RUN = "rq1-fixed-512-overlap0pct"

st.set_page_config(page_title="RQ1 — Chunking", layout="wide")
st.title("RQ1: Wpływ strategii chunkingu na jakość RAG")

if not (RESULTS_DIR / "results.csv").exists():
    st.warning("Brak wyników. Uruchom najpierw: `python experiments/rq1_chunking/run_experiment.py --eval-sample 300`")
    st.stop()


@st.cache_data
def load(mtime: float) -> pd.DataFrame:
    df = load_final_results(RESULTS_DIR)
    df["label"] = df["run_name"].str.removeprefix("rq1-")
    df["cost_per_1k_queries"] = df["cost_per_query_usd"] * 1000
    return df


@st.cache_data
def per_query(run_name: str, mtime: float) -> pd.DataFrame | None:
    return load_per_query(RESULTS_DIR, run_name)


def file_mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


df = load(file_mtime(RESULTS_DIR / "results.csv"))
# Late chunking is a controlled pair on a different embedder; mixing it into the
# main comparison would change two variables at once
baseline_embedding = df.loc[df["strategy"] == "fixed", "embedding_model"].iloc[0]
main_df = df[df["embedding_model"] == baseline_embedding]
pair_df = df[df["embedding_model"] != baseline_embedding]

with st.sidebar:
    st.header("Filtry")
    metric = st.selectbox(
        "Metryka (heatmapa, koszt)", RAGAS_METRICS, index=RAGAS_METRICS.index("context_precision"),
        format_func=METRIC_LABELS.get, key="rq1_metric",
    )
    shown_metrics = st.multiselect("Metryki na wykresie strategii", RAGAS_METRICS, default=RAGAS_METRICS,
                                   format_func=METRIC_LABELS.get)

n = int(df["eval_sample"].max())
st.caption(
    f"n = {n} pytań · embedding: {baseline_embedding} · LLM: {df['llm_model'].iloc[0]} · "
    f"top-k = {int(df['top_k'].iloc[0])} · sędzia RAGAS: {df['eval_llm_model'].iloc[0]}"
)

best = main_df.loc[main_df["run_name"] == BASELINE_RUN]
if not best.empty:
    b = best.iloc[0]
    st.success("**Konfiguracja przekazana do RQ2:** fixed-size, 512 tokenów, overlap 0%")
    cols = st.columns(5)
    for col, m in zip(cols, RAGAS_METRICS):
        col.metric(METRIC_LABELS[m], f"{b[m]:.3f}")
    cols[4].metric("Koszt / 1000 zapytań", f"${b['cost_per_1k_queries']:.2f}")

# ── Strategy comparison ──────────────────────────────────────────────────────
st.subheader("Porównanie konfiguracji")
st.caption("Różnice są rzędu 1–2 pp, więc oś nie zaczyna się od zera — to wykres punktowy, nie słupkowy.")
long = main_df.melt(id_vars=["label"], value_vars=shown_metrics, var_name="metric", value_name="score")
long["metric_label"] = long["metric"].map(METRIC_LABELS)
order = main_df.sort_values("context_precision")["label"].tolist()
fig = px.scatter(
    long, x="score", y="label", color="metric", category_orders={"label": order},
    color_discrete_map=METRIC_COLORS, labels={"score": "Wynik", "label": "", "metric": "Metryka"},
    hover_data={"metric": False, "metric_label": True, "score": ":.3f"},
)
fig.for_each_trace(lambda t: t.update(name=METRIC_LABELS.get(t.name, t.name)))
fig.update_traces(marker=dict(size=11, line=dict(width=2, color="white")))
st.plotly_chart(style(fig, height=380), width="stretch")

col1, col2 = st.columns(2)

# ── Heatmap chunk_size × overlap ─────────────────────────────────────────────
with col1:
    st.subheader("Fixed-size: rozmiar × overlap")
    fixed = main_df[main_df["strategy"] == "fixed"].copy()
    fixed["chunk_size"] = fixed["chunk_size"].astype(int)
    pivot = fixed.pivot_table(index="overlap_pct", columns="chunk_size", values=metric)
    heat = px.imshow(
        pivot, text_auto=".3f", color_continuous_scale=SEQUENTIAL_SCALE, aspect="auto",
        labels={"x": "Rozmiar chunka (tokeny)", "y": "Overlap (%)", "color": METRIC_LABELS[metric]},
    )
    heat.update_xaxes(type="category")
    heat.update_yaxes(type="category")
    st.plotly_chart(style(heat, height=340), width="stretch")
    st.caption("Puste pola nie były testowane: overlap badano tylko przy 512 tokenach (E1.2).")

# ── Cost vs quality ──────────────────────────────────────────────────────────
with col2:
    st.subheader("Koszt vs jakość")
    scatter = px.scatter(
        main_df, x="cost_per_1k_queries", y=metric, text="label",
        labels={"cost_per_1k_queries": "Koszt / 1000 zapytań ($)", metric: METRIC_LABELS[metric]},
        hover_data={"label": True, "num_chunks": True, "avg_chunk_tokens": ":.0f"},
    )
    scatter.update_traces(marker=dict(size=11, color=METRIC_COLORS[metric], line=dict(width=2, color="white")),
                          textposition="top center", textfont=dict(size=11))
    st.plotly_chart(style(scatter, height=340), width="stretch")
    st.caption("Koszt zapytania = embedding pytania + generacja. Bez jednorazowego indeksowania i oceny RAGAS.")

# ── Significance ─────────────────────────────────────────────────────────────
st.subheader("Istotność różnic (test sparowany)")
available = per_query_runs(RESULTS_DIR)
if len(available) < 2:
    st.info("Do testu potrzeba wyników per pytanie dla co najmniej dwóch configów "
            "(`results/rq1_chunking/per_query/`). Powstają przy runach po dodaniu zapisu per pytanie.")
else:
    labels = {r: r.removeprefix("rq1-") for r in available}
    c1, c2 = st.columns(2)
    a_run = c1.selectbox("Config A (odniesienie)", available, format_func=labels.get,
                         index=available.index(BASELINE_RUN) if BASELINE_RUN in available else 0)
    others = [r for r in available if r != a_run]
    b_run = c2.selectbox("Config B", others, format_func=labels.get, key="rq1_b")

    a_df = per_query(a_run, file_mtime(RESULTS_DIR / "per_query" / f"{a_run}.csv"))
    b_df = per_query(b_run, file_mtime(RESULTS_DIR / "per_query" / f"{b_run}.csv"))
    a_emb = df.loc[df["run_name"] == a_run, "embedding_model"]
    b_emb = df.loc[df["run_name"] == b_run, "embedding_model"]
    if not a_emb.empty and not b_emb.empty and a_emb.iloc[0] != b_emb.iloc[0]:
        st.warning(f"Configi używają różnych embeddingów ({a_emb.iloc[0]} vs {b_emb.iloc[0]}) — "
                   "różnica nie wynika wyłącznie z chunkingu.")

    common = a_df.index.intersection(b_df.index)
    rows = []
    for m in [*RAGAS_METRICS, "recall@5", "mrr"]:
        if m in a_df.columns and m in b_df.columns:
            r = compare_paired(a_df.loc[common, m].to_numpy(), b_df.loc[common, m].to_numpy())
            rows.append({"metric": m, "Metryka": METRIC_LABELS[m], "n": r.n, "A": r.mean_a, "B": r.mean_b,
                         "Różnica B − A": r.diff, "CI dolne": r.ci_low, "CI górne": r.ci_high,
                         "p (Wilcoxon)": r.p_value, "Istotna": r.significant})
    sig = pd.DataFrame(rows)

    forest = go.Figure()
    for significant, color, name in [(True, SIGNIFICANT_COLOR, "Istotna (CI bez 0)"),
                                     (False, NOT_SIGNIFICANT_COLOR, "Nieistotna")]:
        part = sig[sig["Istotna"] == significant]
        if part.empty:
            continue
        forest.add_trace(go.Scatter(
            x=part["Różnica B − A"], y=part["Metryka"], mode="markers", name=name,
            marker=dict(size=11, color=color, line=dict(width=2, color="white")),
            error_x=dict(type="data", symmetric=False, color=color, thickness=2,
                         array=part["CI górne"] - part["Różnica B − A"],
                         arrayminus=part["Różnica B − A"] - part["CI dolne"]),
            customdata=part[["CI dolne", "CI górne", "p (Wilcoxon)"]],
            hovertemplate="%{y}: %{x:+.4f}<br>95% CI [%{customdata[0]:+.4f}, %{customdata[1]:+.4f}]"
                          "<br>p = %{customdata[2]:.4f}<extra></extra>",
        ))
    forest.add_vline(x=0, line_dash="dash", line_color="#52514e")
    forest.update_layout(title=f"{labels[b_run]} − {labels[a_run]} (95% bootstrapowy CI)",
                         xaxis_title="Różnica średnich", yaxis=dict(autorange="reversed"))
    st.plotly_chart(style(forest, height=360), width="stretch")

    st.dataframe(
        sig.drop(columns="metric").style.format(
            {"A": "{:.3f}", "B": "{:.3f}", "Różnica B − A": "{:+.4f}", "CI dolne": "{:+.4f}",
             "CI górne": "{:+.4f}", "p (Wilcoxon)": "{:.4f}"}),
        hide_index=True, width="stretch",
    )
    st.caption(f"Porównano {len(rows)} metryk — przy wielu porównaniach pojedyncze p ≈ 0.03 "
               "może być przypadkowe (zob. korekta Holma w docs/RQ1_chunking.md).")

# ── Late chunking pair ───────────────────────────────────────────────────────
if not pair_df.empty:
    st.subheader(f"Late chunking — para kontrolowana ({pair_df['embedding_model'].iloc[0]})")
    st.caption("Ten sam model i te same granice chunków; różni się tylko sposób liczenia embeddingów.")
    pair_long = pair_df.melt(id_vars=["label"], value_vars=RAGAS_METRICS, var_name="metric", value_name="score")
    pair_fig = px.scatter(pair_long, x="score", y="label", color="metric", color_discrete_map=METRIC_COLORS,
                          labels={"score": "Wynik", "label": "", "metric": "Metryka"})
    pair_fig.for_each_trace(lambda t: t.update(name=METRIC_LABELS.get(t.name, t.name)))
    pair_fig.update_traces(marker=dict(size=11, line=dict(width=2, color="white")))
    st.plotly_chart(style(pair_fig, height=240), width="stretch")

# ── Table view ───────────────────────────────────────────────────────────────
st.subheader("Wszystkie wyniki")
table_cols = ["label", "embedding_model", "num_chunks", "avg_chunk_tokens", *RAGAS_METRICS,
              "recall_at_5", "mrr", "cost_per_1k_queries", "cost_usd", "timestamp"]
st.dataframe(
    df[table_cols].rename(columns={"label": "config", **METRIC_LABELS,
                                   "cost_per_1k_queries": "$ / 1000 zapytań", "cost_usd": "$ run"})
    .sort_values("Context precision", ascending=False)
    .style.format(precision=3),
    hide_index=True, width="stretch",
)
