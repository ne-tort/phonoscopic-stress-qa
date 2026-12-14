"""Настройки фасада проверки произношения.

Пути по умолчанию ведут в ``models/m10-ft-token/`` относительно корня проекта.
Артефакты модели (чекпойнт, лексикон и словарь) в git не входят — их кладёт
туда ``scripts/download-model.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "m10-ft-token"
DEFAULT_CONFIG = MODEL_DIR / "config.yaml"
DEFAULT_CHECKPOINT = MODEL_DIR / "best.pt"
DEFAULT_LEXICON = MODEL_DIR / "pronunciation-lexicon.jsonl"
DEFAULT_TEACHER = MODEL_DIR / "teacher"


@dataclass(frozen=True)
class ChunkedOptions:
    """Блочный прогон «история | блок | будущий контекст».

    Это не потоковая реализация с состоянием: каждый блок считается отдельным
    forward'ом по окну, а CMVN берётся по всему файлу. Задержка выхода не
    меньше ``context_ms``.
    """

    block_ms: int = 640
    context_ms: int = 640
    left_frames: int = 32

    def __post_init__(self) -> None:
        if self.block_ms <= 0 or self.context_ms <= 0:
            raise ValueError("block_ms и context_ms должны быть положительными")
        if self.left_frames < 0:
            raise ValueError("left_frames не может быть отрицательным")


@dataclass(frozen=True)
class QaOptions:
    """Полные настройки одного экземпляра :class:`PronunciationQa`."""

    config: Path = DEFAULT_CONFIG
    checkpoint: Path = DEFAULT_CHECKPOINT
    lexicon: Path = DEFAULT_LEXICON
    teacher: Path = DEFAULT_TEACHER
    device: str = "cpu"
    threads: int | None = None
    skip_penalty: float = 6.0
    extra_insertion_run: int = 2
    strip_brackets: bool = True
    ffmpeg: str = "ffmpeg"
    chunked: ChunkedOptions | None = None
    include_raw: bool = False
    model_name: str = "m10-ft-token"
    # OOV-слова оцениваются rule-based G2P (вендоренный russian_g2p, MIT):
    # запись не становится UNKNOWN из-за одного имени, но ошибки на таких
    # словах остаются предупреждениями. Отключается для чистого лексикона.
    g2p_oov: bool = True

    def __post_init__(self) -> None:
        if self.device not in ("cpu", "cuda", "auto"):
            raise ValueError("device: cpu | cuda | auto")
        if self.threads is not None and self.threads <= 0:
            raise ValueError("threads должен быть положительным или None")
        if self.skip_penalty <= 0:
            raise ValueError("skip_penalty должен быть положительным")
        if self.extra_insertion_run < 1:
            raise ValueError("extra_insertion_run должен быть >= 1")

    def as_paths(self) -> dict[str, str]:
        """Пути для отчёта — абсолютные, чтобы отчёт не зависел от cwd."""
        return {
            "config": str(Path(self.config).resolve()),
            "checkpoint": str(Path(self.checkpoint).resolve()),
            "lexicon": str(Path(self.lexicon).resolve()),
            "teacher": str(Path(self.teacher).resolve()),
        }
