# Uruchom lub rozszerz dashboard Streamlit

Uruchom dashboard wizualizacyjny lub dodaj nową stronę dla konkretnego RQ.

## Uruchomienie dashboardu

```bash
streamlit run dashboard/app.py --server.port 8501
```

Otwórz: http://localhost:8501

## Struktura dashboardu

```
dashboard/
├── app.py                  ← główna strona (overview wszystkich RQ)
└── pages/
    ├── 1_Overview.py       ← composite metrics heatmap
    ├── 2_RQ1_Chunking.py
    ├── 3_RQ2_Embeddings.py
    ├── 4_RQ3_Search.py
    ├── 5_RQ4_TopK_LLM.py
    ├── 6_RQ5_Robustness.py
    └── 7_RQ6_Cost_Quality.py
```

## Dodawanie nowej strony

Gdy użytkownik prosi o dodanie wizualizacji dla konkretnego RQ:

1. Sprawdź `results/rqN_*/` — jakie pliki CSV są dostępne
2. Sprawdź `docs/RQN_*.md` — jakie wykresy są zaplanowane
3. Utwórz `dashboard/pages/N_RQN_Name.py` zgodnie z wzorcem:

```python
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

st.set_page_config(page_title="RQN — Name", layout="wide")
st.title("RQN: [Pełna nazwa pytania badawczego]")

# Wczytaj wyniki
results_dir = Path("results/rqN_name")
if not results_dir.exists() or not list(results_dir.glob("*.csv")):
    st.warning("Brak wyników. Uruchom najpierw: `python experiments/rqN_name/run_experiment.py`")
    st.stop()

df = pd.concat([pd.read_csv(f) for f in results_dir.glob("*.csv")])

# Filtry w sidebarze
with st.sidebar:
    st.header("Filtry")
    # ...

# Wykresy
col1, col2 = st.columns(2)
with col1:
    # Główny wykres
    pass
with col2:
    # Pomocniczy wykres
    pass
```

## Typy wykresów per RQ (wg docs/)

- RQ1: `px.imshow` (heatmapa), `px.bar` (porównanie strategii)
- RQ2: `px.bar` (precision@k per model), `px.scatter` (latency vs quality)
- RQ3: `px.bar` grouped (4 strategie × metryki), `px.scatter` (latency vs faithfulness)
- RQ4: `px.line` (top-k vs faithfulness), `go.Figure` dual-axis (quality + cost), heatmapa lost-in-middle
- RQ5: `px.bar` (hallucination rate per strategy), `px.scatter` (false positive rate)
- RQ6: `px.scatter` Pareto (cost vs quality), `px.bar` stacked cost breakdown

## Uwagi

- Zawsze obsługuj przypadek gdy `results/` jest pusty (st.warning + st.stop)
- Używaj `st.cache_data` dla wczytywania CSV
- Kolory: używaj `px.colors.qualitative.Set2` dla spójności między stronami
- Każdy wykres powinien mieć tytuł, opisy osi i legendę w języku polskim lub angielskim (konsekwentnie)
