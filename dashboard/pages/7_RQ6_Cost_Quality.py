import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "dashboard"))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from experiments.rq6_cost_quality.analysis_spec import (
    COMPOSITE_METRICS,
    COMPOSITE_STAGES,
    CORRECTNESS_STAGES,
    COST_COMPONENTS,
    QUALITY_THRESHOLD,
    cheapest_matching_best,
    frontier_probability,
    label,
    load_runs,
    pareto_mask,
    per_query_scores,
)
from shared.config import Config
from theme import INK_SECONDARY, RQ_COLORS, SERIES, style

RESULTS = ROOT / "results"
PER_1K = 1000
VIEWS = {
    "Composite RAGAS (RQ1–RQ4)": ("composite", COMPOSITE_STAGES, COMPOSITE_METRICS),
    "Answer correctness (RQ4–RQ5)": ("answer_correctness", CORRECTNESS_STAGES, ["answer_correctness"]),
}

st.set_page_config(page_title="RQ6 — Koszt vs jakość", layout="wide")
st.title("RQ6: Trade-off jakość vs koszt w konfiguracjach z RQ1–RQ5")
config = Config.load()


def mtime(stages: dict[str, str]) -> float:
    return max((RESULTS / s / "results.csv").stat().st_mtime for s in stages.values()
               if (RESULTS / s / "results.csv").exists())


@st.cache_data
def runs_for(view: str, amortized: int, _mtime: float) -> pd.DataFrame:
    _, stages, _ = VIEWS[view]
    runs = load_runs(RESULTS, stages, amortized)
    runs["label"] = runs.apply(label, axis=1)
    runs["rq_group"] = runs["rq"].str.split().str[0]
    return runs


@st.cache_data
def scores_for(view: str, run_names: tuple[str, ...], _runs: pd.DataFrame, _mtime: float) -> dict[str, pd.DataFrame]:
    return per_query_scores(RESULTS, _runs[_runs["run_name"].isin(run_names)], VIEWS[view][2])


@st.cache_data
def p_front(view: str, run_names: tuple[str, ...], amortized: int, _runs: pd.DataFrame,
            _scores: dict[str, pd.DataFrame]) -> pd.Series:
    quality, _, metrics = VIEWS[view]
    return frontier_probability(_runs, _scores, quality, "cost_total_query_usd", metrics)


c1, c2, c3 = st.columns([2, 2, 3])
view = c1.radio("Metryka jakości", list(VIEWS), horizontal=False)
quality, stages, metrics = VIEWS[view]
amortized = c2.select_slider("Amortyzacja indeksowania (liczba zapytań)",
                             options=[1_000, 10_000, 100_000, 1_000_000], value=config.rq6_amortized_queries,
                             format_func=lambda v: f"{v:,}".replace(",", " "))
runs = runs_for(view, amortized, mtime(stages))
groups = sorted(runs["rq_group"].unique())
chosen = c3.multiselect("RQ", groups, default=groups)
show_replicates = c3.toggle("Pokaż powtórzenia tej samej konfiguracji", value=False)

main = runs[~runs["is_replicate"] & runs["rq_group"].isin(chosen)].reset_index(drop=True)
if len(main) < 2:
    st.warning("Wybierz co najmniej dwie konfiguracje.")
    st.stop()
main["pareto"] = pareto_mask(main["cost_total_query_usd"], main[quality])
names = tuple(main["run_name"])
scores = scores_for(view, names, main, mtime(stages))
main["p_front"] = p_front(view, names, amortized, main, scores).values
vs_best = cheapest_matching_best(main, scores, quality, "cost_total_query_usd", metrics)

st.caption(
    "Koszt = koszt systemu na zapytanie (embedding zapytania + retrieval + generacja) plus indeksowanie rozłożone na "
    "wybraną liczbę zapytań. Sędzia (koszt ewaluacji) nie wchodzi do kosztu. Modele lokalne kosztują $0 w API, "
    "ich ceną jest latencja. Wszystkie runy: te same 300 pytań, ten sam sędzia (gpt-4o-mini)."
)

best = main.loc[main[quality].idxmax()]
priciest = main.loc[main["cost_total_query_usd"].idxmax()]
ninety = main[main[quality] >= QUALITY_THRESHOLD * best[quality]].sort_values("cost_total_query_usd").iloc[0]
# The refusal-free prompt matches the best in-scope but hallucinates on 12.7% of OOD questions
# (RQ5), so in-scope cost/quality alone must not recommend it
deployable = set(main.loc[main["prompt"] == "refusal", "run_name"])
tied_rows = vs_best[(vs_best["worse_than_best"] == False) & vs_best["run_name"].isin(deployable)]  # noqa: E712 — NaN must not count
tied = main.set_index("run_name").loc[tied_rows.iloc[0]["run_name"]] if not tied_rows.empty else best

cols = st.columns(4)
cols[0].metric("Najlepsza jakość", f"{best[quality]:.3f}", best["label"], delta_color="off")
cols[1].metric(f"Najtańsza z ≥ {QUALITY_THRESHOLD:.0%} najlepszej", f"${ninety['cost_total_query_usd'] * PER_1K:.3f} / 1000 zap.",
               f"{ninety['label']} · {ninety['cost_total_query_usd'] / priciest['cost_total_query_usd']:.1%} kosztu najdroższej",
               delta_color="off")
cols[2].metric("Najtańsza nieistotnie gorsza od najlepszej", f"${tied['cost_total_query_usd'] * PER_1K:.3f} / 1000 zap.",
               tied["label"], delta_color="off")
cols[3].metric("Najdroższa", f"${priciest['cost_total_query_usd'] * PER_1K:.3f} / 1000 zap.",
               f"{priciest['label']} · jakość {priciest[quality]:.3f}", delta_color="off")

with st.container(border=True):
    st.markdown(
        f"**Rekomendacja (best bang for buck):** {tied['label']} — jakość {tied[quality]:.3f} "
        f"({tied[quality] / best[quality]:.1%} najlepszej), ${tied['cost_total_query_usd'] * PER_1K:.3f} na 1000 zapytań, "
        f"średnio {tied['latency_ms']:.0f} ms. Najtańsza konfiguracja, której nie da się odróżnić od najlepszej "
        "(sparowany bootstrap na 300 pytaniach, 95% CI różnicy zawiera 0), z promptem z instrukcją odmowy: wariant "
        "bez niej jest równie dobry in-scope, ale w RQ5 halucynował na 12.7% pytań OOD."
    )

tab_pareto, tab_cost, tab_qpd, tab_lat, tab_table = st.tabs(
    ["Front Pareto", "Struktura kosztu", "Jakość na dolara", "Latencja vs jakość", "Tabela"])


def scatter(df: pd.DataFrame, x: str, x_title: str, front: pd.Series, title: str, x_scale: float = 1.0) -> go.Figure:
    fig = go.Figure()
    for g, part in df.groupby("rq_group"):
        fig.add_trace(go.Scatter(
            x=part[x] * x_scale, y=part[quality], mode="markers", name=g,
            marker=dict(size=11, color=RQ_COLORS[g], line=dict(width=2, color="white")),
            customdata=np.c_[part["label"], part["run_name"], part["p_front"], part["latency_ms"],
                             part["cost_total_query_usd"] * PER_1K],
            hovertemplate="%{customdata[0]}<br>%{customdata[1]}<br>$%{customdata[4]:.3f} / 1000 zap. · jakość %{y:.3f}"
                          "<br>P(front) = %{customdata[2]:.2f} · %{customdata[3]:.0f} ms<extra></extra>"))
    if show_replicates:
        rep = runs[runs["is_replicate"] & runs["rq_group"].isin(chosen)]
        fig.add_trace(go.Scatter(x=rep[x] * x_scale, y=rep[quality], mode="markers", name="powtórzenia",
                                 marker=dict(size=10, symbol="circle-open", color=INK_SECONDARY),
                                 customdata=np.c_[rep["run_name"], rep["replicate_of"]],
                                 hovertemplate="%{customdata[0]}<br>powtórzenie %{customdata[1]}<extra></extra>"))
    f = df[front].sort_values(x)
    fig.add_trace(go.Scatter(x=f[x] * x_scale, y=f[quality], mode="lines", name="front Pareto",
                             line=dict(color=INK_SECONDARY, width=2, dash="dot"), hoverinfo="skip"))
    fig.update_layout(title=title, xaxis=dict(type="log", title=x_title), yaxis_title=view.split(" (")[0])
    return style(fig, height=520)


with tab_pareto:
    st.plotly_chart(scatter(main, "cost_total_query_usd", "Koszt systemu, $ na 1000 zapytań (skala log)",
                            main["pareto"], "Jakość vs koszt", PER_1K), width="stretch")
    st.caption("P(front) = odsetek z 1000 resampli bootstrapowych pytań, w których konfiguracja leży na froncie. "
               "Konfiguracje w klastrze $0.19–0.24 różnią się kosztem o mniej niż 25%, więc ich kolejność na froncie "
               "zależy od szumu sędziego.")
    f = main[main["pareto"]].sort_values("cost_total_query_usd")
    marg = pd.DataFrame({"Od": f["label"].shift().values, "Do": f["label"].values,
                         "Δ jakość [pp]": 100 * f[quality].diff().values,
                         "Δ koszt [$ / 1000 zap.]": PER_1K * f["cost_total_query_usd"].diff().values}).dropna()
    marg["pp za $1 / 1000 zap."] = marg["Δ jakość [pp]"] / marg["Δ koszt [$ / 1000 zap.]"]
    st.subheader("Przyrost jakości wzdłuż frontu")
    st.dataframe(marg.style.format(precision=3), hide_index=True, width="stretch")

with tab_cost:
    b = main.assign(indexing=main["cost_one_off_usd"] / amortized).sort_values("cost_total_query_usd")
    log_axis = st.toggle("Skala logarytmiczna", value=False, help="gpt-4o i Claude Sonnet dominują skalę liniową")
    fig = go.Figure()
    for i, (col, name) in enumerate([*COST_COMPONENTS.items(), ("indexing", "indeksowanie (amortyzowane)")]):
        fig.add_trace(go.Bar(y=b["label"], x=b[col] * PER_1K, name=name, orientation="h", marker_color=SERIES[i],
                             hovertemplate="%{y}: $%{x:.4f} / 1000 zap.<extra>" + name + "</extra>"))
    fig.update_layout(barmode="stack", title="Koszt na 1000 zapytań wg składnika",
                      xaxis=dict(title="$ na 1000 zapytań", type="log" if log_axis else "linear"))
    st.plotly_chart(style(fig, height=140 + 26 * len(b)), width="stretch")
    if log_axis:
        st.caption("Na skali log słupki skumulowane zniekształcają udział składników. Dokładne wartości są w zakładce Tabela.")

with tab_qpd:
    q = main.assign(qpd=main[quality] / (main["cost_total_query_usd"] * PER_1K)).sort_values("qpd")
    fig = go.Figure(go.Bar(y=q["label"], x=q["qpd"], orientation="h",
                           marker_color=[RQ_COLORS[g] for g in q["rq_group"]],
                           hovertemplate="%{y}: %{x:.1f}<extra></extra>"))
    fig.update_layout(title="Jakość na $ (na 1000 zapytań)", xaxis=dict(type="log", title="Jakość / $ (skala log)"))
    st.plotly_chart(style(fig, height=140 + 26 * len(q)), width="stretch")
    st.caption("Przy jakości w wąskim przedziale (0.90–0.96) ten ranking to prawie dokładnie odwrotność kosztu.")

with tab_lat:
    lat_front = pd.Series(pareto_mask(main["latency_ms"], main[quality]), index=main.index)
    st.plotly_chart(scatter(main, "latency_ms", "Średnia latencja na zapytanie, ms (skala log)", lat_front,
                            "Jakość vs latencja"), width="stretch")
    st.caption("Runy z różnych dni na publicznych API: różnice rzędu kilkuset ms to wariancja API (pierwsza partia "
               "RQ1 z 1.11 jest ok. 250 ms szybsza). Lokalne rerankery i embeddingi liczone na CPU M1.")

with tab_table:
    t = main.merge(vs_best[["run_name", "diff_vs_best", "ci_low", "ci_high"]], on="run_name", how="left")
    cols_t = ["label", "rq", quality, *([m for m in COMPOSITE_METRICS] if quality == "composite" else []),
              "diff_vs_best", "ci_low", "ci_high", "cost_total_query_usd", "cost_one_off_usd", "latency_ms", "pareto", "p_front"]
    st.dataframe(
        t[cols_t].assign(cost_total_query_usd=t["cost_total_query_usd"] * PER_1K)
        .rename(columns={"label": "Konfiguracja", "diff_vs_best": "Δ vs najlepsza", "ci_low": "CI dolne",
                         "ci_high": "CI górne", "cost_total_query_usd": "$ / 1000 zap.",
                         "cost_one_off_usd": "Indeksowanie [$]", "latency_ms": "Latencja [ms]",
                         "pareto": "Front", "p_front": "P(front)"})
        .sort_values(quality, ascending=False).style.format(precision=3),
        hide_index=True, width="stretch",
    )
    st.caption("Δ vs najlepsza: sparowany bootstrap na 300 pytaniach. Brak wartości: pierwsza partia RQ1 nie zapisała "
               "wyników per pytanie.")
