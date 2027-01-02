"""
Thesis figures describing the product-card corpus (Polish labels, white background).

Reads results/corpus/per_product.csv (python data/analyze_corpus.py) and writes each figure
as PNG (300 DPI) and SVG (editable text) to docs/img/korpus/. Colours are the project's
validated categorical palette (dashboard/theme.py), so the figures match the dashboard.

Run: python docs/build_corpus_figures.py
"""

import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, MultipleLocator, PercentFormatter

from dashboard.theme import BASELINE, GRID, INK_SECONDARY, SERIES

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DATA = ROOT / "results" / "corpus" / "per_product.csv"
OUTPUT_DIR = ROOT / "docs" / "img" / "korpus"
DPI = 300
MIN_TAIL_TOKENS = 20  # shared/chunkers._fixed_chunker
BLUE, ORANGE, GREEN, AMBER, PINK = SERIES
INK = "#1f1e1c"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.edgecolor": BASELINE,
    "axes.labelcolor": INK,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.titlecolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "xtick.color": INK_SECONDARY,
    "ytick.color": INK_SECONDARY,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "svg.fonttype": "none",
})


def _pl(x: float, decimals: int = 1) -> str:
    """Polish decimal comma."""
    return f"{x:.{decimals}f}".replace(".", ",")


def _save(fig: plt.Figure, name: str) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(OUTPUT_DIR / f"{name}.{ext}", dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info(f"Zapisano {OUTPUT_DIR / name}.{{png,svg}}")


def histogram(df: pd.DataFrame) -> None:
    t = df["tokens"]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.hist(t, bins=np.arange(0, 3000 + 50, 50), color=BLUE, edgecolor="white", linewidth=0.5)
    ax.set_xlim(0, 3000)
    top = ax.get_ylim()[1] * 1.18
    ax.set_ylim(0, top)
    for x in (256, 512, 1024):
        ax.axvline(x, color=INK_SECONDARY, linestyle=":", linewidth=1)
        ax.text(x, top * 0.995, f"{x}", va="bottom", ha="center", fontsize=8, color=INK_SECONDARY)
    ax.plot([], [], color=INK_SECONDARY, linestyle=":", linewidth=1, label="rozmiar fragmentu 256 / 512 / 1024")
    ax.axvline(t.mean(), color=ORANGE, linewidth=1.6, label=f"średnia = {_pl(t.mean())}")
    ax.axvline(t.median(), color=GREEN, linewidth=1.6, linestyle="--", label=f"mediana = {_pl(t.median())}")
    ax.set_xlabel("Długość karty produktowej [tokeny cl100k_base]")
    ax.set_ylabel("Liczba produktów")
    ax.xaxis.set_major_locator(MultipleLocator(250))
    ax.legend(loc="center right")
    ax.grid(axis="x", visible=False)
    _save(fig, "korpus-histogram-dlugosci")


def fit_by_chunk_size(df: pd.DataFrame) -> None:
    sizes = [128, 256, 512, 1024]
    n = len(df)
    fits = [(df["tokens"] <= s).sum() / n * 100 for s in sizes]
    # The fixed chunker drops a final window shorter than MIN_TAIL_TOKENS, so a card up to
    # size + 19 tokens still ends up as one chunk (with its last tokens cut off)
    one_chunk = [(df["tokens"] < s + MIN_TAIL_TOKENS).sum() / n * 100 for s in sizes]
    x = np.arange(len(sizes))
    w = 0.38
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    b1 = ax.bar(x - w / 2, fits, w, color=BLUE, label="cała karta mieści się w jednym fragmencie")
    b2 = ax.bar(x + w / 2, one_chunk, w, color=ORANGE,
                label=f"jeden fragment po pominięciu końcówki < {MIN_TAIL_TOKENS} tokenów")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{_pl(b.get_height())}%",
                    ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(x, [f"{s}" for s in sizes])
    ax.set_xlabel("Rozmiar fragmentu (fixed-size, bez nakładki) [tokeny]")
    ax.set_ylabel("Odsetek produktów [%]")
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)
    for t in ax.texts:
        t.set_clip_on(False)
    ax.grid(axis="x", visible=False)
    _save(fig, "korpus-jeden-fragment")


def completeness(df: pd.DataFrame) -> None:
    n = len(df)
    sections = [
        ("Tytuł", df["has_title"].sum()),
        ("Lista cech (features)", df["has_features"].sum()),
        ("Opis (description)", df["has_description"].sum()),
        ("Specyfikacja (details)", df["has_specifications"].sum()),
        ("Cena", df["has_price"].sum()),
    ]
    combo = (df["has_features"].astype(int).astype(str) + df["has_description"].astype(int).astype(str)
             + df["has_specifications"].astype(int).astype(str))
    labels = {"111": "cechy + opis + specyfikacja", "101": "cechy + specyfikacja", "011": "opis + specyfikacja",
              "100": "cechy", "110": "cechy + opis", "001": "specyfikacja", "010": "opis",
              "000": "(brak sekcji)"}
    counts = combo.value_counts()

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 3.8), gridspec_kw={"width_ratios": [1, 1.05]})
    names, vals = zip(*sections)
    pct = np.array(vals) / n * 100
    y = np.arange(len(names))[::-1]
    a1.barh(y, pct, color=[BLUE, BLUE, ORANGE, BLUE, BLUE], height=0.6)
    for yi, p, v in zip(y, pct, vals):
        a1.text(p + 1.5, yi, f"{_pl(p)}% ({v})", va="center", fontsize=8.5, color=INK)
    a1.set_yticks(y, names)
    a1.set_xlim(0, 125)
    a1.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    a1.set_xticks([0, 25, 50, 75, 100])
    a1.set_xlabel("Odsetek kart zawierających element [%]")
    a1.set_title("(a) Dostępność elementów karty", loc="left")
    a1.grid(axis="y", visible=False)

    order = [k for k in counts.index]
    y2 = np.arange(len(order))[::-1]
    c2 = [counts[k] / n * 100 for k in order]
    a2.barh(y2, c2, color=GREEN, height=0.6)
    for yi, p, k in zip(y2, c2, order):
        a2.text(p + 1.5, yi, f"{_pl(p)}% ({counts[k]})", va="center", fontsize=8.5, color=INK)
    a2.set_yticks(y2, [f"tytuł + {labels[k]}" for k in order])
    a2.set_xlim(0, 75)
    a2.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    a2.set_xlabel("Odsetek produktów [%]")
    a2.set_title("(b) Kombinacje sekcji tekstowych", loc="left")
    a2.grid(axis="y", visible=False)
    fig.tight_layout(w_pad=3)
    _save(fig, "korpus-kompletnosc-kart")


def chunks_per_product(df: pd.DataFrame) -> None:
    counts = df["chunks_512"].value_counts().sort_index()
    full = range(1, int(counts.index.max()) + 1)
    vals = [int(counts.get(k, 0)) for k in full]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    bars = ax.bar([str(k) for k in full], vals, color=BLUE, width=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 6, f"{v}\n({_pl(v / len(df) * 100)}%)", ha="center",
                va="bottom", fontsize=8.5, color=INK)
    ax.set_xlabel("Liczba fragmentów na produkt (fixed-size 512 tokenów, nakładka 0%)")
    ax.set_ylabel("Liczba produktów")
    ax.set_ylim(0, max(vals) * 1.22)
    ax.grid(axis="x", visible=False)
    ax.text(0.98, 0.95, f"razem {int(df['chunks_512'].sum())} fragmentów\n"
                        f"średnio {_pl(df['chunks_512'].mean(), 2)} na produkt",
            transform=ax.transAxes, ha="right", va="top", fontsize=9, color=INK_SECONDARY)
    _save(fig, "korpus-fragmenty-na-produkt")


def categories(df: pd.DataFrame, top: int = 10) -> None:
    counts = df["category_l1"].value_counts()
    head = counts.head(top)
    rest = counts.iloc[top:]
    labels = [c if c != "(brak)" else "(brak kategorii)" for c in head.index]
    vals = list(head.values)
    if len(rest):
        labels.append(f"pozostałe ({len(rest)} kategorii)")
        vals.append(int(rest.sum()))
    y = np.arange(len(labels))[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.barh(y, vals, color=BLUE, height=0.65)
    for yi, v in zip(y, vals):
        ax.text(v + 4, yi, f"{v} ({_pl(v / len(df) * 100)}%)", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, labels)
    ax.set_xlabel("Liczba produktów")
    ax.set_xlim(0, max(vals) * 1.25)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
    ax.grid(axis="y", visible=False)
    ax.text(0.98, 0.04, f"{df['category_l1'].nunique()} kategorii 1. poziomu, "
                        f"{df['category_leaf'].nunique()} kategorii liściowych",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5, color=INK_SECONDARY)
    _save(fig, "korpus-kategorie")


def main() -> None:
    df = pd.read_csv(DATA)
    histogram(df)
    fit_by_chunk_size(df)
    completeness(df)
    chunks_per_product(df)
    categories(df)


if __name__ == "__main__":
    main()
