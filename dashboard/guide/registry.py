from collections.abc import Callable
from dataclasses import dataclass

import plotly.graph_objects as go

from guide import classification, datasets, judging, outcomes, retrieval, statistics


@dataclass(frozen=True)
class GuideFigure:
    slug: str
    build: Callable[[], go.Figure]
    needs_corpus: bool = False


SECTIONS: dict[str, list[GuideFigure]] = {
    "Dane": [
        GuideFigure("dane-pochodzenie-pytan", datasets.corpus_to_questions, True),
        GuideFigure("dane-dlugosc-opisow", datasets.corpus_lengths, True),
        GuideFigure("dane-kategorie", datasets.corpus_categories, True),
        GuideFigure("dane-pytanie-in-scope", datasets.in_scope_recipe),
        GuideFigure("dane-pytania-podchwytliwe", datasets.verified_recipe),
        GuideFigure("dane-typy-pytan", datasets.question_mix),
    ],
    "Metryki retrievalu": [
        GuideFigure("retrieval-przyklad-rankingu", retrieval.ranking_example),
        GuideFigure("retrieval-kara-za-pozycje", retrieval.rank_discount),
        GuideFigure("retrieval-pozycje-trafien", retrieval.first_hit_positions),
        GuideFigure("retrieval-precision-recall-k", retrieval.precision_recall_at_k, True),
        GuideFigure("retrieval-macierz-chunkow", retrieval.chunk_confusions, True),
    ],
    "Macierze pomyłek": [
        GuideFigure("macierz-anatomia", classification.confusion_anatomy),
        GuideFigure("macierz-prog", classification.score_threshold),
        GuideFigure("macierz-strategie", classification.gate_confusions),
        GuideFigure("macierz-kompromis-progu", classification.threshold_tradeoff),
        GuideFigure("macierz-roc", classification.roc_curves),
        GuideFigure("macierz-odmowy", classification.refusal_confusions),
        GuideFigure("macierz-frazy-vs-sedzia", classification.phrase_rule_confusions),
    ],
    "RAGAS i sędziowie": [
        GuideFigure("ragas-wejscia-metryk", judging.metric_inputs),
        GuideFigure("ragas-context-precision", judging.context_precision_flow),
        GuideFigure("ragas-kolejnosc-chunkow", judging.context_precision_orderings),
        GuideFigure("ragas-context-recall", judging.context_recall_flow),
        GuideFigure("ragas-faithfulness", judging.faithfulness_flow),
        GuideFigure("ragas-answer-relevance", judging.answer_relevance_flow),
        GuideFigure("ragas-dlugosc-odpowiedzi", judging.relevance_by_length),
        GuideFigure("ragas-rozklad-wynikow", judging.metric_shares),
        GuideFigure("ragas-pozycja-trafienia", judging.scores_by_hit_position),
        GuideFigure("sedzia-faithfulness-correctness", judging.faithfulness_vs_correctness),
        GuideFigure("sedzia-zachowania", judging.judge_flow),
        GuideFigure("sedzia-niespojnosc", judging.identical_refusal_verdicts),
    ],
    "Statystyka": [
        GuideFigure("statystyka-pary", statistics.paired_outcomes),
        GuideFigure("statystyka-parowanie", statistics.paired_vs_unpaired),
        GuideFigure("statystyka-bootstrap", statistics.bootstrap_distribution),
        GuideFigure("statystyka-wilcoxon", statistics.wilcoxon_ranks),
        GuideFigure("statystyka-ryzyko-rodziny", statistics.family_error),
        GuideFigure("statystyka-holm", statistics.holm_staircase),
        GuideFigure("statystyka-liczba-istotnych", statistics.correction_counts),
        GuideFigure("statystyka-powtorzenia", judging.repeated_runs),
        GuideFigure("statystyka-wilson", statistics.wilson_vs_normal),
    ],
    "Wyniki": [
        GuideFigure("rq4-topk", outcomes.top_k_quality_and_cost),
        GuideFigure("rq6-pareto", outcomes.pareto_front),
    ],
}
