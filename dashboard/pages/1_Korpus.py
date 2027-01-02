import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "dashboard"))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from theme import SERIES, style

STATS = ROOT / "results" / "corpus" / "corpus_stats.json"
PER_PRODUCT = ROOT / "results" / "corpus" / "per_product.csv"

st.set_page_config(page_title="Korpus — karty produktowe", layout="wide")
st.title("Korpus: 800 kart produktowych (Amazon Reviews 2023, Electronics)")

if not STATS.exists():
    st.warning("Brak statystyk. Uruchom: `python data/analyze_corpus.py`")
    st.stop()


@st.cache_data
def load(mtime: float) -> tuple[dict, pd.DataFrame]:
    return json.loads(STATS.read_text()), pd.read_csv(PER_PRODUCT)


stats, df = load(STATS.stat().st_mtime)
t, f, s = stats["tokens"], stats["fixed_512"], stats["sections"]

st.caption("Scenariusz: wielomarkowy sklep z elektroniką, który ma tylko karty produktowe (tytuł, lista cech, opis, "
           "specyfikacja), a nie pełną dokumentację techniczną. Tokeny: `cl100k_base`, jak w chunkerze.")

cols = st.columns(5)
cols[0].metric("Produkty", stats["products"])
cols[1].metric("Wartości pola store", stats["store"]["unique_raw"])
cols[2].metric("Mediana długości karty", f"{t['median']:.1f} tok.")
cols[3].metric("Bez sekcji opisu", f"{s['no_description_pct']:.1f}%")
cols[4].metric("Chunki fixed-512", f["chunks_total"])

st.subheader("Długość kart produktowych")
fig = go.Figure(go.Histogram(x=df["tokens"], xbins=dict(start=0, end=3000, size=50), marker_color=SERIES[0],
                             name="produkty"))
for x, name, color, dash in [(t["mean"], f"średnia {t['mean']:.1f}", SERIES[1], "solid"),
                             (t["median"], f"mediana {t['median']:.1f}", SERIES[2], "dash")]:
    fig.add_vline(x=x, line_color=color, line_dash=dash, annotation_text=name, annotation_position="top right")
for x in (256, 512, 1024):
    fig.add_vline(x=x, line_color="#52514e", line_dash="dot")
fig.update_xaxes(title="Długość karty [tokeny]")
fig.update_yaxes(title="Liczba produktów")
st.plotly_chart(style(fig, height=380), width="stretch")

c1, c2 = st.columns(2)
with c1:
    st.subheader("Cała karta w jednym fragmencie")
    rows = [{"rozmiar fragmentu": k, "mieści się w całości": v["count"],
             "odsetek": f"{v['pct']:.1f}%"} for k, v in stats["fits_whole"].items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(f"Przy 512 tokenach {f['fits_512_tokens']} kart mieści się w całości, ale {f['one_chunk']} produktów ma "
               f"jeden chunk: chunker pomija końcówkę krótszą niż 20 tokenów ({f['products_with_dropped_tail']} "
               f"produktów, {f['dropped_tokens']} tokenów = {f['dropped_tokens_pct']:.3f}% korpusu).")
with c2:
    st.subheader("Fragmenty na produkt (fixed-512, overlap 0%)")
    per = f["chunks_per_product"]
    fig = go.Figure(go.Bar(x=[str(k) for k in per], y=list(per.values()), marker_color=SERIES[0],
                           text=list(per.values()), textposition="outside"))
    fig.update_xaxes(title="Liczba fragmentów")
    fig.update_yaxes(title="Liczba produktów")
    st.plotly_chart(style(fig, height=320), width="stretch")

st.subheader("Kompletność kart")
st.dataframe(pd.DataFrame([{"kombinacja (zawsze z tytułem)": k, "produkty": v, "odsetek": f"{v / stats['products']:.1%}"}
                           for k, v in s["combinations"].items()]), hide_index=True, width="stretch")
st.caption(f"Opis jest w {s['description']} kartach, ale w {s['description_repeats_title']} powtarza tylko tytuł, "
           f"a w {s['description_under_50_tokens']} ma mniej niż 50 tokenów. Cena: {s['price_present']} kart.")

st.subheader("Kategorie (1. poziom)")
cats = pd.Series(stats["categories"]["level1_counts"]).sort_values()
fig = go.Figure(go.Bar(x=cats.values, y=cats.index, orientation="h", marker_color=SERIES[0]))
fig.update_xaxes(title="Liczba produktów")
st.plotly_chart(style(fig, height=520), width="stretch")
st.caption(f"{stats['categories']['level1_unique']} kategorii 1. poziomu, {stats['categories']['leaf_unique']} "
           "liściowych. Pole `store` to nazwa sklepu/marki, pod którą wystawiono ofertę na Amazonie, a nie "
           "identyfikator sprzedawcy ani zweryfikowany producent.")
