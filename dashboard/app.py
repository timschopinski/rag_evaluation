import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import streamlit as st

from shared.config import Config
from shared.results_io import load_final_results

st.set_page_config(page_title="RAG Evaluation", layout="wide")

# (code, research question, results subdir, page file)
RESEARCH_QUESTIONS = [
    ("RQ1", "Strategie chunkingu", "rq1_chunking", "pages/2_RQ1_Chunking.py"),
    ("RQ2", "Modele embeddingowe", "rq2_embeddings/retrieval", "pages/3_RQ2_Embeddings.py"),
    ("RQ3", "Strategie wyszukiwania", "rq3_search/retrieval", "pages/4_RQ3_Search.py"),
    ("RQ4", "Top-k i porównanie LLM", "rq4_topk_llm/e4_1", "pages/5_RQ4_TopK_LLM.py"),
    ("RQ5", "Odporność na pytania OOD", "rq5_robustness/e5_2", "pages/6_RQ5_Robustness.py"),
    ("RQ6", "Koszt vs jakość (Pareto)", None, "pages/7_RQ6_Cost_Quality.py"),
]

st.title("Wpływ strategii przetwarzania i wyszukiwania informacji na jakość systemów RAG")
st.caption("Korpus: Amazon Reviews 2023 — Electronics, 800 produktów · ewaluacja: RAGAS")
st.page_link("pages/1_Korpus.py", label="Korpus: statystyki kart produktowych", icon=":material/inventory_2:")

config = Config.load()

st.subheader("Postęp eksperymentów")
for code, title, subdir, page in RESEARCH_QUESTIONS:
    col_name, col_status, col_link = st.columns([3, 3, 2])
    col_name.markdown(f"**{code}** — {title}")
    if subdir is None:
        # Cross-RQ analysis: no runs of its own, it reads the results of RQ1–RQ5
        col_status.markdown(":material/insights: analiza przekrojowa runów z RQ1–RQ5")
        col_link.page_link(page, label="Otwórz", icon=":material/arrow_forward:")
        continue
    results_dir = ROOT / "results" / subdir
    has_results = (results_dir / "results.csv").exists()
    if has_results:
        df = load_final_results(results_dir)
        col_status.markdown(f":material/check_circle: {len(df)} konfiguracji · n={int(df['eval_sample'].max())} pytań")
    else:
        col_status.markdown(":material/schedule: brak wyników")
    if page and has_results:
        col_link.page_link(page, label="Otwórz", icon=":material/arrow_forward:")

st.subheader("Bieżący baseline")
st.caption("Każdy RQ zmienia jedną zmienną; pozostałe są ustawione na najlepszej konfiguracji z poprzednich RQ.")
baseline = {
    "Chunking": f"fixed-size, {config.default_chunk_size} tokenów, overlap {config.default_chunk_overlap:.0%}",
    "Embedding": config.default_embedding_model,
    "LLM": config.default_llm_model,
    "Top-k": str(config.default_top_k),
    "Sędzia RAGAS": config.eval_llm_model,
}
st.table({"Komponent": list(baseline), "Wartość": list(baseline.values())})
