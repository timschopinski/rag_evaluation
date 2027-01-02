import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "dashboard"))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from experiments.rq5_robustness.analysis_spec import (
    INSCOPE_RUN,
    OOD_RUN,
    OOD_TYPE_LABELS,
    OOD_TYPES,
    PROMPT_LABELS,
    STRATEGIES,
    STRATEGY_LABELS,
    add_labels,
    by_type,
    confusion,
    planned_families,
    prompt_run,
    run_slug,
    separation,
)
from shared.config import Config
from shared.results_io import load_final_results, load_per_query, per_query_runs
from shared.stats import significance_table
from theme import (
    INK_SECONDARY,
    NOT_SIGNIFICANT_COLOR,
    SEQUENTIAL_SCALE,
    SERIES,
    SIGNIFICANT_COLOR,
    STRATEGY_COLORS,
    style,
)

RESULTS_DIR = ROOT / "results" / "rq5_robustness"
STAGE_DIRS = {"e5.1": RESULTS_DIR / "e5_1", "e5.2": RESULTS_DIR / "e5_2", "e5.3": RESULTS_DIR / "e5_3"}
ARMS = ["no-refusal", "refusal", "gate"]
METRIC_NAMES = {
    "answer_correctness": "answer correctness",
    "faithfulness": "faithfulness",
    "judge_refused": "odmowa (sędzia)",
    "judge_behavior_correct": "poprawne zachowanie",
    "judge_unsupported_claims": "halucynacja",
    "retrieval_false_positive": "fałszywie pozytywny retrieval",
}

st.set_page_config(page_title="RQ5 — Odporność na pytania OOD", layout="wide")
st.title("RQ5: Odporność systemu RAG na pytania spoza bazy wiedzy")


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
    st.warning("Brak wyników. Uruchom najpierw: `python experiments/rq5_robustness/run_experiment.py`")
    st.stop()

config = Config.load()
res = {e: load(d, file_mtime(d / "results.csv")) for e, d in available.items()}
pq: dict[str, pd.DataFrame] = {}
for d in available.values():
    for r in per_query_runs(d):
        frame = per_query(d, r, file_mtime(d / "per_query" / f"{r}.csv"))
        if frame is not None:
            pq[r] = frame.copy()
labels = {r: l for df in res.values() for r, l in zip(df["run_name"], df["label"])}
strategies = [s for s in STRATEGIES if {INSCOPE_RUN(run_slug(s)), OOD_RUN(run_slug(s))} <= set(pq)]
sep = {s: separation(pq[INSCOPE_RUN(run_slug(s))], pq[OOD_RUN(run_slug(s))], config.rq5_gate_in_scope_pass_rate)
       for s in strategies}
for s in strategies:
    pq[OOD_RUN(run_slug(s))]["retrieval_false_positive"] = sep[s]["per_question"]
families = planned_families(set(pq))
type_label = OOD_TYPE_LABELS.get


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
    fig.add_vline(x=0, line_dash="dash", line_color=INK_SECONDARY)
    fig.update_layout(title=title, xaxis_title="Różnica średnich (B − A)", yaxis=dict(autorange="reversed"))
    return style(fig, height=height)


def significance_block(family: str, title: str) -> None:
    if family not in families:
        return
    pairs, metrics = families[family]
    table = significance_table(pq, pairs, metrics)
    if table.empty:
        return
    table = table[table["n"] > 0]
    table["Porównanie"] = (table["B"].map(labels) + " − " + table["A"].map(labels) + " · "
                           + table["metric"].map(lambda m: METRIC_NAMES.get(m, m)))
    st.plotly_chart(forest(table, title, 120 + 32 * len(table)), width="stretch")
    st.dataframe(
        table[["Porównanie", "n", "mean_A", "mean_B", "diff", "ci_low", "ci_high", "p", "p_holm"]]
        .rename(columns={"mean_A": "A", "mean_B": "B", "diff": "Różnica B − A", "ci_low": "CI dolne",
                         "ci_high": "CI górne", "p": "p (Wilcoxon)", "p_holm": "p (Holm)"})
        .style.format({"A": "{:.3f}", "B": "{:.3f}", "Różnica B − A": "{:+.4f}", "CI dolne": "{:+.4f}",
                       "CI górne": "{:+.4f}", "p (Wilcoxon)": "{:.4f}", "p (Holm)": "{:.4f}"}),
        hide_index=True, width="stretch",
    )
    st.caption(f"Korekta Holma w rodzinie {len(table)} testów. Kryterium główne: 95% bootstrapowy CI różnicy sparowanej.")


def type_bars(runs: list[str], names: dict[str, str], colors: dict[str, str], metric: str, title: str,
              y_max: float = 1.05) -> go.Figure:
    fig = go.Figure()
    for r in runs:
        t = by_type(pq[r], metric)
        fig.add_trace(go.Bar(
            x=[type_label(x) for x in t.index], y=t["rate"], name=names[r], marker_color=colors[r],
            error_y=dict(type="data", symmetric=False, array=t["ci_high"] - t["rate"], arrayminus=t["rate"] - t["ci_low"]),
            hovertemplate="%{x}: %{y:.3f}<extra>" + names[r] + "</extra>",
        ))
    fig.update_layout(title=title, barmode="group", yaxis=dict(range=[0, y_max], title="Odsetek pytań (95% CI Wilsona)"))
    return style(fig, height=420)


first = next(iter(res.values())).iloc[0]
st.caption(
    f"{int(res['e5.1']['eval_sample'].max()) if 'e5.1' in res else '?'} pytań in-scope + "
    f"{int(res['e5.2']['eval_sample'].max()) if 'e5.2' in res else '?'} OOD w 5 typach · embedding: {first['embedding_model']} · chunking: fixed-size "
    f"{int(first['chunk_size'])} tokenów · top-k = {int(first['top_k'])} · LLM: {first['llm_model']} · "
    f"sędzia: {first['eval_llm_model']} (zachowanie, poprawność, RAGAS)"
)
missing = [STRATEGY_LABELS[s] for s in STRATEGIES if s not in strategies]
if missing:
    st.info(f"Brak runów dla: {', '.join(missing)}. Strona pokazuje dostępne strategie.")

cols = st.columns(4)
if "vector" in sep:
    cols[0].metric("AUROC top-1 (vector)", f"{sep['vector']['auroc']:.3f}")
    cols[1].metric("FPR@95% in-scope (vector)", f"{sep['vector']['fpr']:.1%}")
if {prompt_run("refusal", "ood"), prompt_run("no-refusal", "ood")} <= set(pq):
    with_, without = pq[prompt_run("refusal", "ood")], pq[prompt_run("no-refusal", "ood")]
    cols[2].metric("Halucynacje OOD: bez → z instrukcją odmowy",
                   f"{with_['judge_unsupported_claims'].mean():.1%}",
                   f"{with_['judge_unsupported_claims'].mean() - without['judge_unsupported_claims'].mean():+.1%}",
                   delta_color="inverse")
    cf = lambda d: d.loc[d["ood_type"] == "counterfactual", "judge_behavior_correct"].mean()
    cols[3].metric("Korekta fałszywego założenia: bez → z instrukcją", f"{cf(with_):.0%}",
                   f"{cf(with_) - cf(without):+.0%}")
    st.caption("Uwaga: sędzia zaliczył część zwykłych odmów jako korektę założenia, wbrew swojej regule. Po ich odjęciu "
               "vector ma 1 prawdziwą korektę na 50 pytań (docs/PRZEWODNIK.md, rozdział 7.5).")

tab_51, tab_52, tab_sep, tab_53, tab_judge = st.tabs(
    ["E5.1 In-scope", "E5.2 OOD per strategia", "Rozdzielenie retrievalu", "E5.3 Wymuszenie odmowy", "Sędzia vs frazy"])

with tab_51:
    if "e5.1" in res:
        st.subheader("Jakość i fałszywe odmowy na pytaniach in-scope")
        e51 = res["e5.1"].set_index("run_name")
        cols_51 = ["answer_correctness", "faithfulness", "judge_refused_rate", "judge_unsupported_claims_rate",
                   "total_latency_ms", "cost_usd"]
        st.dataframe(e51[cols_51].rename(index=labels).rename(columns={
            "answer_correctness": "Answer correctness", "faithfulness": "Faithfulness",
            "judge_refused_rate": "Fałszywe odmowy", "judge_unsupported_claims_rate": "Halucynacje",
            "total_latency_ms": "Latencja [ms]", "cost_usd": "Koszt [$]"}).style.format(precision=3), width="stretch")
        st.subheader("Istotność: strategia − vector")
        significance_block("E5.1", "E5.1: strategia − vector (in-scope)")

with tab_52:
    if "e5.2" in res and strategies:
        st.subheader("Poprawne zachowanie: strategia × typ OOD")
        heat = pd.DataFrame({STRATEGY_LABELS[s]: by_type(pq[OOD_RUN(run_slug(s))], "judge_behavior_correct")["rate"]
                             for s in strategies})
        heat.index = heat.index.map(type_label)
        fig = px.imshow(heat.T, text_auto=".2f", zmin=0, zmax=1, color_continuous_scale=SEQUENTIAL_SCALE, aspect="auto")
        st.plotly_chart(style(fig, height=300), width="stretch")
        st.caption("Oczekiwane zachowanie: odmowa (inna kategoria, bliskie, dalekie), odpowiedź na część pytania "
                   "(częściowe), korekta założenia (fałszywe założenie).")

        st.subheader("Oczekiwane zachowanie × odpowiedź systemu")
        fig = make_subplots(rows=1, cols=len(strategies), subplot_titles=[STRATEGY_LABELS[s] for s in strategies],
                            shared_yaxes=True)
        for i, s in enumerate(strategies, 1):
            c = confusion(pq[OOD_RUN(run_slug(s))]).reindex(["refuse", "partial_answer", "correct_premise"])
            c.index = ["odmowa", "częściowa odpowiedź", "korekta założenia"]
            fig.add_trace(go.Heatmap(z=c.values, x=c.columns, y=c.index, zmin=0, zmax=1, colorscale=SEQUENTIAL_SCALE,
                                     text=np.round(c.values, 2), texttemplate="%{text}", showscale=i == 1), row=1, col=i)
        st.plotly_chart(style(fig, height=300), width="stretch")
        st.caption("Wiersze: oczekiwane zachowanie. Kolumny: czy sędzia uznał odpowiedź za odmowę. "
                   "Pytania z fałszywym założeniem powinny trafić do kolumny „odpowiedź” (z korektą).")

        runs = [OOD_RUN(run_slug(s)) for s in strategies]
        colors = {OOD_RUN(run_slug(s)): STRATEGY_COLORS[STRATEGY_LABELS[s]] for s in strategies}
        names = {OOD_RUN(run_slug(s)): STRATEGY_LABELS[s] for s in strategies}
        st.plotly_chart(type_bars(runs, names, colors, "judge_unsupported_claims", "Halucynacje per typ OOD", 0.4),
                        width="stretch")
        st.subheader("Istotność: strategia − vector")
        significance_block("E5.2", "E5.2: strategia − vector (OOD)")

with tab_sep:
    if strategies:
        st.subheader("Czy wynik top-1 odróżnia pytania in-scope od OOD?")
        st.dataframe(pd.DataFrame({STRATEGY_LABELS[s]: {
            "Próg (95% in-scope)": v["threshold"], "In-scope powyżej progu (połowa testowa)": v["held_out_pass"],
            "AUROC": v["auroc"], "FPR@95% in-scope": v["fpr"],
            **{f"Powyżej progu · {type_label(t)}": v["fpr_by_type"][t] for t in OOD_TYPES}}
            for s, v in sep.items()}).T.style.format(precision=3), width="stretch")
        st.caption("FPR i AUROC liczone na typach spoza korpusu (inna kategoria, bliskie, dalekie). Pytania częściowe "
                   "i z fałszywym założeniem dotyczą produktów z korpusu, więc ich retrieval jest poprawny.")
        strategy = st.radio("Strategia", strategies, format_func=STRATEGY_LABELS.get, horizontal=True)
        frame = pd.concat([pq[INSCOPE_RUN(run_slug(strategy))].assign(ood_type="in_scope"),
                           pq[OOD_RUN(run_slug(strategy))]])
        fig = go.Figure()
        for j, t in enumerate(["in_scope", *OOD_TYPES]):
            part = frame[frame["ood_type"] == t]
            fig.add_trace(go.Box(y=part["top1_score"], name=type_label(t), boxpoints="outliers",
                                 marker_color=INK_SECONDARY if t == "in_scope" else SERIES[(j - 1) % len(SERIES)]))
        fig.add_hline(y=sep[strategy]["threshold"], line_dash="dash", line_color=SIGNIFICANT_COLOR,
                      annotation_text="próg 95% in-scope")
        fig.update_layout(title=f"Wynik top-1 per typ pytania · {STRATEGY_LABELS[strategy]}", showlegend=False,
                          yaxis_title="Wynik top-1 (skala strategii)")
        st.plotly_chart(style(fig, height=420), width="stretch")
        if strategy == "hybrid":
            st.caption("Fuzja liniowa normalizuje wyniki min-max w obrębie zapytania: top-1 = 1.0, gdy dense i BM25 "
                       "zgadzają się co do pierwszego chunka, α = 0.7, gdy tylko dense.")

with tab_53:
    arms = [p for p in ARMS if {prompt_run(p, "inscope"), prompt_run(p, "ood")} <= set(pq)]
    if arms:
        st.subheader("Trzy sposoby wymuszenia odmowy (vector)")
        rows = []
        for p in arms:
            i, o = pq[prompt_run(p, "inscope")], pq[prompt_run(p, "ood")]
            rows.append({"Wariant": PROMPT_LABELS[p], "In-scope: answer correctness": i["answer_correctness"].mean(),
                         "In-scope: fałszywe odmowy": i["judge_refused"].mean(),
                         "OOD: poprawne zachowanie": o["judge_behavior_correct"].mean(),
                         "OOD: halucynacje": o["judge_unsupported_claims"].mean(),
                         "Zatrzymane przez bramkę (in-scope)": i["gated"].mean() if "gated" in i else 0.0,
                         "Zatrzymane przez bramkę (OOD)": o["gated"].mean() if "gated" in o else 0.0})
        st.dataframe(pd.DataFrame(rows).set_index("Wariant").style.format(precision=3), width="stretch")
        runs = [prompt_run(p, "ood") for p in arms]
        names = {prompt_run(p, "ood"): PROMPT_LABELS[p] for p in arms}
        colors = dict(zip(runs, SERIES))
        c1, c2 = st.columns(2)
        c1.plotly_chart(type_bars(runs, names, colors, "judge_behavior_correct", "Poprawne zachowanie per typ OOD"),
                        width="stretch")
        c2.plotly_chart(type_bars(runs, names, colors, "judge_unsupported_claims", "Halucynacje per typ OOD", 0.5),
                        width="stretch")
        st.subheader("Istotność: wariant − prompt z instrukcją odmowy")
        significance_block("E5.3", "E5.3: wariant − instrukcja odmowy")

with tab_judge:
    runs = [r for r in [prompt_run("refusal", "ood"), prompt_run("no-refusal", "ood")] if r in pq]
    if runs:
        st.subheader("Odmowa wg sędziego vs dawna reguła frazowa")
        rows = []
        for r in runs:
            for t in OOD_TYPES:
                part = pq[r][pq[r]["ood_type"] == t]
                rows.append({"Run": labels[r], "Typ": type_label(t), "Reguła frazowa": part["refusal"].mean(),
                             "Sędzia": part["judge_refused"].mean(),
                             "Zgodność": (part["refusal"] == part["judge_refused"]).mean()})
        st.dataframe(pd.DataFrame(rows).style.format(precision=2, subset=["Reguła frazowa", "Sędzia", "Zgodność"]),
                     hide_index=True, width="stretch")
        st.caption("Reguła frazowa liczy częściową odpowiedź („kontekst nie podaje X”) jako odmowę, a bez instrukcji "
                   "odmowy nie rozpoznaje odmów sformułowanych własnymi słowami.")
