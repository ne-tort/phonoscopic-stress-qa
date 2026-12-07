"""QA произнесения: аудио + ожидаемый текст → метаданные и строгий вердикт.

Публичный вход — :class:`QaEngine`; ядро без torch — :meth:`QaEngine.analyze_log_probs`.
Критерии не зависят от источника аудио; ``meta.source`` не читается.
"""

from .engine import QaEngine
from .report import dumps, report_to_dict, validate_report, write
from .types import (
    MANIFEST_VERSION,
    SCHEMA_VERSION,
    ExpectedWord,
    QaItem,
    QaOptions,
    QaReport,
    QaSummary,
    WordReport,
)

__all__ = [
    "MANIFEST_VERSION",
    "SCHEMA_VERSION",
    "ExpectedWord",
    "QaEngine",
    "QaItem",
    "QaOptions",
    "QaReport",
    "QaSummary",
    "WordReport",
    "dumps",
    "report_to_dict",
    "validate_report",
    "write",
]
