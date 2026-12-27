import logging
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "dashboard"))

import plotly.graph_objects as go
import plotly.io as pio
from streamlit.testing.v1 import AppTest

from guide.drawing import titled
from guide.registry import SECTIONS

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logging.getLogger("choreographer").setLevel(logging.WARNING)
logging.getLogger("kaleido").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

OUTPUT_DIR = ROOT / "docs" / "img" / "przewodnik"
FIGURE_WIDTH = 920
PIXEL_SCALE = 1.5
PAGE_TIMEOUT_S = 90


@dataclass(frozen=True)
class DashboardChart:
    slug: str
    index: int
    title: str
    height: int = 420
    legend_rows: int = 1
    x_title: str | None = None


DASHBOARD_CHARTS: dict[str, list[DashboardChart]] = {
    "2_RQ1_Chunking.py": [
        DashboardChart("rq1-konfiguracje", 0, "RQ1: metryki RAGAS według sposobu podziału"),
        DashboardChart("rq1-istotnosc", 3, "RQ1: fixed-1024 minus fixed-512 (95% CI)", 380),
    ],
    "3_RQ2_Embeddings.py": [
        DashboardChart("rq2-recall-k", 0, "RQ2: recall@k dla pięciu modeli", 420, 2),
        DashboardChart("rq2-modele", 1, "RQ2: pokrycie i ranking według modelu", 380),
        DashboardChart("rq2-matryoshka", 4, "RQ2: obcinanie wymiarów Qwen3 (Matryoshka)", 380),
    ],
    "4_RQ3_Search.py": [
        DashboardChart("rq3-strategie", 0, "RQ3: wszystkie warianty wyszukiwania", 460),
        DashboardChart("rq3-alpha", 5, "RQ3: waga α w hybrid search", 400),
        DashboardChart("rq3-istotnosc", 14, "RQ3: różnica względem vector search (95% CI)", 560),
    ],
    "5_RQ4_TopK_LLM.py": [
        DashboardChart("rq4-lost-in-the-middle", 2, "RQ4: jakość według pozycji właściwego chunka", 420),
        DashboardChart("rq4-modele", 5, "RQ4: cztery modele LLM przy k = 3", 400),
        DashboardChart("rq4-istotnosc-modeli", 6, "RQ4: różnice między modelami (95% CI)", 640),
    ],
    "6_RQ5_Robustness.py": [
        DashboardChart("rq5-zachowanie", 1, "RQ5: odsetek poprawnych zachowań (werdykt sędziego)", 340, 0, "Typ pytania"),
        DashboardChart("rq5-wynik-top1", 5, "RQ5: wynik top-1 według typu pytania (vector)", 420, 0),
        DashboardChart("rq5-prompt-halucynacje", 7, "RQ5: halucynacje według wariantu promptu", 440),
    ],
    "7_RQ6_Cost_Quality.py": [
        DashboardChart("rq6-skladniki-kosztu", 1, "RQ6: z czego składa się koszt zapytania", 640, 2),
    ],
}


def guide_figures() -> Iterator[tuple[str, go.Figure]]:
    for figures in SECTIONS.values():
        for figure in figures:
            yield figure.slug, figure.build()


def dashboard_figures(page: str, charts: list[DashboardChart]) -> Iterator[tuple[str, go.Figure]]:
    app = AppTest.from_file(str(ROOT / "dashboard" / "pages" / page), default_timeout=PAGE_TIMEOUT_S).run()
    if app.exception:
        raise RuntimeError(f"Strona {page} zgłosiła wyjątek: {app.exception[0].message}")
    rendered = app.get("plotly_chart")
    for chart in charts:
        fig = pio.from_json(rendered[chart.index].proto.spec)
        titled(fig, chart.title, chart.height, chart.legend_rows)
        if chart.x_title is not None:
            fig.update_xaxes(title=chart.x_title)
        yield chart.slug, fig


def export(named: list[tuple[str, go.Figure]]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pio.write_images([fig for _, fig in named], [OUTPUT_DIR / f"{slug}.png" for slug, _ in named],
                     width=FIGURE_WIDTH, scale=PIXEL_SCALE)
    logger.info(f"Zapisano {len(named)} wykresów do {OUTPUT_DIR}")


def main(selected: list[str]) -> None:
    named = [] if selected and "guide" not in selected else list(guide_figures())
    for page, charts in DASHBOARD_CHARTS.items():
        if not selected or page in selected:
            named += dashboard_figures(page, charts)
    export(named)


if __name__ == "__main__":
    main(sys.argv[1:])
