"""QA произнесения: аудио + ожидаемый текст → метаданные и два контура вердикта.

Строгий ``summary.overall`` сравнивает свободное декодирование с текстом буква в
букву; аддитивные ``summary.phonetic``/``summary.stress``/``summary.verdicts``
терпимы к редукции и судят ударение и по forced-свидетельствам. Публичный вход —
:class:`QaEngine`; ядро без torch — :meth:`QaEngine.analyze_log_probs`.
Критерии не зависят от источника аудио; ``meta.source`` не читается.
"""

from .engine import QaEngine
from .report import dumps, report_to_dict, validate_report, write
from .types import (
    MANIFEST_VERSION,
    SCHEMA_VERSION,
    ExpectedWord,
    PhoneticReport,
    PhoneticSummary,
    QaItem,
    QaOptions,
    QaReport,
    QaSummary,
    StressSummary,
    WordReport,
)

__all__ = [
    "MANIFEST_VERSION",
    "SCHEMA_VERSION",
    "ExpectedWord",
    "PhoneticReport",
    "PhoneticSummary",
    "QaEngine",
    "QaItem",
    "QaOptions",
    "QaReport",
    "QaSummary",
    "StressSummary",
    "WordReport",
    "dumps",
    "report_to_dict",
    "validate_report",
    "write",
]
