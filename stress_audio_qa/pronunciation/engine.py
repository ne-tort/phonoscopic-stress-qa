"""Фасад проверки произношения: тёплая модель, файл/волна, отчёт ``pronunciation-qa/1``.

Один экземпляр :class:`PronunciationQa` держит модель, лексикон и мел-фронтенд
в памяти: повторные вызовы не платят за загрузку. Вызовы одного экземпляра
предполагаются последовательными (``--serve`` тоже сериализован); параллельные
forward'ы не запрещены torch, но лексикон/тайминги не рассчитаны на гонки.

Пайплайн переиспользует готовые слои: ``mobile.lexicon`` (текст → телефоны),
``mobile.cache``/``mobile.probabilities`` (мел и модель), ``mobile.assessment``
(skip-DP, замены, полнота, ударение). Фасад добавляет очистку разметки,
override-ударения, агрегат вердикта, свободные фонемы с таймкодами и тайминги.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from stress_audio_qa.evaluation import Segment, segments
from stress_audio_qa.inference import load_vocab
from stress_audio_qa.mobile import lexicon as pronunciation_lexicon
from stress_audio_qa.mobile.assessment import ExpectedPhone, ExpectedWord, assess
from stress_audio_qa.mobile.cache import log_mel, make_mel_transform
from stress_audio_qa.mobile.config import load_config
from stress_audio_qa.mobile.encoder import AudioTooLongError
from stress_audio_qa.mobile.probabilities import (
    frame_ms_for,
    infer_mel,
    load_checkpoint,
    softmax,
)
from stress_audio_qa.mobile.skip_align import BLANK_ID
from stress_audio_qa.pronunciation.audio import SAMPLE_RATE, load_audio
from stress_audio_qa.pronunciation.chunked import block_inference, normalize_mel
from stress_audio_qa.pronunciation.options import QaOptions
from stress_audio_qa.pronunciation.report import build_report
from stress_audio_qa.pronunciation.text import (
    apply_stress_overrides,
    clean_text,
    stressed_words,
)


@dataclass(frozen=True)
class Timings:
    decode_ms: float = 0.0
    mel_ms: float = 0.0
    model_ms: float = 0.0
    post_ms: float = 0.0

    @property
    def total_ms(self) -> float:
        return self.decode_ms + self.mel_ms + self.model_ms + self.post_ms

    def as_dict(self) -> dict[str, float]:
        return {
            "decodeMs": round(self.decode_ms, 3),
            "melMs": round(self.mel_ms, 3),
            "modelMs": round(self.model_ms, 3),
            "postMs": round(self.post_ms, 3),
            "totalMs": round(self.total_ms, 3),
        }


@dataclass
class Analysis:
    """Результат одного анализа: фасадный отчёт, mobile-отчёт и тайминги."""

    report: dict[str, Any]
    mobile: dict[str, Any]
    timings: Timings
    warnings: list[str]
    free_segments: list[Segment]
    raw: dict[str, np.ndarray] | None = None

    @property
    def status(self) -> str:
        return str(self.report.get("verdict", {}).get("status", "unknown"))

    def raw_npz(self, path: str | Path) -> Path:
        """Сохранить сырые массивы (mel/logits/stress) для диагностики."""
        if self.raw is None:
            raise ValueError("Сырые массивы не собирались: включите QaOptions(include_raw=True)")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, **self.raw)
        return target


class PronunciationQa:
    """Тёплый фасад: загрузка один раз, затем ``analyze_*``."""

    def __init__(self, options: QaOptions | None = None) -> None:
        self.options = options or QaOptions()
        started = time.perf_counter()
        if self.options.threads:
            import torch

            torch.set_num_threads(self.options.threads)
        self.config = load_config(self.options.config)
        device = self.options.device
        if device == "auto":
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.model = load_checkpoint(self.options.checkpoint, self.config, device=device)
        self.lexicon = pronunciation_lexicon.PronunciationLexicon.load(self.options.lexicon)
        vocab = load_vocab(self.options.teacher)
        self.id_to_token = {int(index): token for index, token in vocab.items() if int(index) < 91}
        self.token_to_id = {token: index for index, token in self.id_to_token.items()}
        frontend = self.config.frontend
        self.transform = make_mel_transform(
            frontend.sample_rate, frontend.n_mels, frontend.n_fft,
            frontend.win_length, frontend.hop_length, frontend.f_min, frontend.f_max,
        )
        self.subsampling = int(self.config.encoder.subsampling)
        self.frame_ms = frame_ms_for(self.subsampling)
        self.load_ms = (time.perf_counter() - started) * 1000.0

    @property
    def max_audio_seconds(self) -> float | None:
        """Предел длительности записи целиком, с; ``None`` — в блочном режиме предела нет.

        Таблица позиций кодировщика рассчитана на ``max_frames`` кадров после
        subsampling, более длинная запись целиком не проходит.
        """
        if self.options.chunked is not None:
            return None
        return self.model.encoder.max_frames * self.frame_ms / 1000.0

    def warmup(self) -> float:
        """Прогреть ядра/аллокации одним коротким прогоном; вернуть миллисекунды."""
        started = time.perf_counter()
        wave = np.zeros(SAMPLE_RATE // 2, dtype=np.float32)
        mel = log_mel(wave, self.transform)
        self._infer(mel)
        return (time.perf_counter() - started) * 1000.0

    def analyze_wave(
        self,
        wave: np.ndarray,
        text: str,
        *,
        stress: Sequence[int | None] | None = None,
        item_id: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> Analysis:
        """Проверить моно 16 кГц сигнал по известному тексту."""
        values = np.asarray(wave, dtype=np.float32)
        if values.ndim != 1 or len(values) == 0:
            raise ValueError("wave должен быть непустым моно-сигналом 16 кГц")
        if not np.isfinite(values).all():
            raise ValueError("В wave есть NaN/Inf")
        audio = {
            "path": None,
            "durationMs": round(len(values) / SAMPLE_RATE * 1000.0, 1),
            "sampleRate": SAMPLE_RATE,
            "decoded": "memory",
        }
        return self._analyze(values, text, audio=audio, stress=stress, item_id=item_id, meta=meta)

    def analyze_file(
        self,
        audio: str | Path,
        text: str,
        *,
        stress: Sequence[int | None] | None = None,
        item_id: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> Analysis:
        """Проверить WAV/MP3/… (не-WAV декодируется FFmpeg в mono 16 кГц)."""
        started = time.perf_counter()
        wave, audio_info = load_audio(audio, ffmpeg=self.options.ffmpeg)
        decode_ms = (time.perf_counter() - started) * 1000.0
        return self._analyze(
            wave, text, audio=audio_info, stress=stress,
            item_id=item_id, meta=meta, decode_ms=decode_ms,
        )

    def analyze_many(self, items: Iterable[Mapping[str, Any] | tuple[str | Path, str]]) -> Iterable[Analysis]:
        """Последовательный пакет: словари ``{id,audio,text,stress?,meta?}`` или пары."""
        for item in items:
            if isinstance(item, Mapping):
                yield self.analyze_file(
                    item["audio"], str(item["text"]),
                    stress=item.get("stress"),
                    item_id=item.get("id"),
                    meta=item.get("meta"),
                )
            else:
                audio, text = item
                yield self.analyze_file(audio, text)

    def _infer(self, mel: np.ndarray):
        if self.options.chunked is None:
            return infer_mel(self.model, mel)
        context_frames = max(1, int(round(self.options.chunked.context_ms / self.frame_ms)))
        logits, stress = block_inference(
            self.model, normalize_mel(mel), self.subsampling,
            context_frames, self.options.chunked.left_frames, self._torch_device(),
        )
        if logits is None:
            raise ValueError("Аудио слишком короткое для chunked-режима")
        return logits, stress

    def _torch_device(self):
        import torch

        return torch.device(self.device)

    def _analyze(
        self,
        wave: np.ndarray,
        text: str,
        *,
        audio: dict[str, Any],
        stress: Sequence[int | None] | None,
        item_id: str | None,
        meta: dict[str, Any] | None,
        decode_ms: float = 0.0,
    ) -> Analysis:
        started = time.perf_counter()
        # Предел проверяется до прогона модели: иначе клиент получает сообщение
        # о кадрах вместо понятного отказа по длительности.
        limit = self.max_audio_seconds
        seconds = len(wave) / SAMPLE_RATE
        if limit is not None and seconds > limit:
            raise AudioTooLongError(
                f"Аудио {seconds:.1f} с длиннее предела {limit:g} с: целиком модель принимает "
                f"не больше {self.model.encoder.max_frames} кадров по {self.frame_ms:g} мс. "
                "Разбейте запись на фрагменты покороче."
            )
        cleaned, ignored, clean_warnings = clean_text(text, strip_brackets=self.options.strip_brackets)
        parsed, stressed_per_word, stressed_display, unmarked = stressed_words(cleaned, self.lexicon, stress)

        phones, expected_words, unknown, g2p_words = pronunciation_lexicon.text_to_expected_ex(
            cleaned, self.lexicon, self.token_to_id,
            oov_g2p=self.options.g2p_oov,
        )
        if len(expected_words) != len(parsed):
            raise RuntimeError("Разбор текста для ударения и для телефонов дал разное число слов")
        phones, overrides_applied = apply_stress_overrides(phones, expected_words, stress)

        warnings: list[str] = []
        if ignored:
            warnings.append(f"tags_stripped:{len(ignored)}")
        if unknown:
            warnings.append(f"oov_words:{len(unknown)}")
        if g2p_words:
            warnings.append(f"g2p_fallback:{len(g2p_words)}")
        if unmarked:
            warnings.append(f"no_stress_mark:{len(unmarked)}")
        if overrides_applied:
            warnings.append(f"stress_overrides:{overrides_applied}")
        warnings.extend(clean_warnings)
        if self.options.chunked is not None:
            warnings.append("chunked_approximation")

        mel_started = time.perf_counter()
        mel = log_mel(wave, self.transform)
        mel_ms = (time.perf_counter() - mel_started) * 1000.0

        model_started = time.perf_counter()
        logits, stress_logits = self._infer(mel)
        model_ms = (time.perf_counter() - model_started) * 1000.0

        post_started = time.perf_counter()
        posteriors = softmax(logits)
        log_probs = np.log(np.maximum(posteriors, 1e-12))
        free_segments = segments(log_probs, BLANK_ID)
        mobile = assess(
            posteriors, log_probs, phones, expected_words,
            frame_ms=self.frame_ms,
            stress_probabilities=stress_logits,
            free_segments=free_segments,
            id_to_token=self.id_to_token,
            text=cleaned,
            blank_id=BLANK_ID,
            skip_penalty=self.options.skip_penalty,
            extra_insertion_run=self.options.extra_insertion_run,
            unknown_words=unknown,
        )
        coverage = None
        if expected_words:
            coverage = round((len(expected_words) - len(unknown)) / len(expected_words), 6)
        text_info = {
            "raw": text,
            "cleaned": cleaned,
            "ignoredTags": ignored,
            "coverage": coverage,
            "oovWords": [expected_words[index].text for index in unknown],
            "g2pWords": [expected_words[index].text for index in g2p_words],
            "stressed": stressed_display,
        }
        post_ms = (time.perf_counter() - post_started) * 1000.0

        timings = Timings(decode_ms=decode_ms, mel_ms=mel_ms, model_ms=model_ms, post_ms=post_ms)
        paths = self.options.as_paths()
        model_info = {
            "name": self.options.model_name,
            "checkpoint": paths["checkpoint"],
            "config": paths["config"],
            "lexicon": paths["lexicon"],
            "teacher": paths["teacher"],
            "device": self.device,
            "threads": self._threads(),
            "precision": "fp32",
            "oovFallback": "g2p" if self.options.g2p_oov else "none",
        }
        streaming = None
        if self.options.chunked is not None:
            streaming = {
                "mode": "chunked",
                "blockMs": self.options.chunked.block_ms,
                "contextMs": self.options.chunked.context_ms,
                "leftFrames": self.options.chunked.left_frames,
                "approximation": True,
                "causal": False,
            }
        report = build_report(
            mobile=mobile,
            model=model_info,
            audio=audio,
            text=text_info,
            expected_phones=phones,
            expected_words=expected_words,
            stressed_words=stressed_per_word,
            free_segments=free_segments,
            id_to_token=self.id_to_token,
            frame_ms=self.frame_ms,
            performance=timings.as_dict(),
            warnings=warnings,
            streaming=streaming,
            item_id=item_id,
            meta=meta,
        )
        raw = None
        if self.options.include_raw:
            raw = {
                "mel": mel,
                "logits": logits,
                "stressLogits": stress_logits,
            }
        return Analysis(
            report=report,
            mobile=mobile,
            timings=timings,
            warnings=warnings,
            free_segments=free_segments,
            raw=raw,
        )

    def _threads(self) -> int:
        import torch

        return int(torch.get_num_threads())
