"""Проверка произношения по известному тексту: публичный фасад и схема отчёта."""

from ..mobile.encoder import AudioTooLongError
from .engine import Analysis, PronunciationQa, Timings
from .options import ChunkedOptions, QaOptions
from .report import SCHEMA_VERSION, dumps, validate_report, write

__all__ = [
    "Analysis",
    "AudioTooLongError",
    "ChunkedOptions",
    "PronunciationQa",
    "QaOptions",
    "SCHEMA_VERSION",
    "Timings",
    "dumps",
    "validate_report",
    "write",
]
