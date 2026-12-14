"""Вендоренная rule-based G2P из nsu-ai/russian_g2p (MIT).

Скопированы только правила письмо→фонема; Accentor, Transcription и
Preprocessor не нужны и не включены. См. UPSTREAM.md и LICENSE.
"""
from .Grapheme2Phoneme import Grapheme2Phoneme

__all__ = ["Grapheme2Phoneme"]
