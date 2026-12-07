"""Инференс CTC-модели: нормировка входа, батчевые log_probs с attention_mask, greedy-декодирование.

Нормировка повторяет ``Wav2Vec2FeatureExtractor`` (``do_normalize=True``):
нулевое среднее и единичная дисперсия на реплику. В батче паддинг обнуляется
маской на входе энкодера, число кадров не меняется — поэтому логиты каждой
реплики срезаются до её собственной длины.

Для дообученной модели с двумя головами — :func:`transcribe_waves`: фонемы, текст
с ударениями и свидетельства ударения каждой гласной слова от обеих голов, решения
(:func:`word_decision`) и уверенность двухгласного слова (:func:`word_confidence`).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from stress_audio_qa import evaluation, inventory
from stress_audio_qa.text_stress import VOWELS

EPS = 1e-7
ALIGN_TOLERANCE_FRAMES = 10.0  # пропуск гласной стоит столько же, сколько 10 кадров (200 мс) расхождения


@dataclass
class CtcModel:
    model: object  # transformers.Wav2Vec2ForCTC или расширенная модель с тем же forward
    device: str
    id_to_token: dict[int, str]
    blank_id: int

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    def frame_lengths(self, sample_lengths: list[int]) -> list[int]:
        import torch

        return self.model._get_feat_extract_output_lengths(torch.tensor(sample_lengths, dtype=torch.long)).tolist()


def reference_math() -> None:
    """Эталонная арифметика: fp32 без TF32 — для псевдоразметки, оценки и обучения.

    Модель чувствительна к точности: на 16 репликах RUSLAN расхождение log-probs
    «батч против одиночного прогона» составило 3,4e-4 в fp32 без TF32, 2,3e-1 с
    cudnn TF32 (включён в torch по умолчанию) и 6,3 в bf16-autocast, где greedy
    изменился на 3 репликах из 16.
    """
    import torch

    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


CACHE_MARGIN_GB = 1.0


def trim_cache(margin_gb: float = CACHE_MARGIN_GB) -> bool:
    """Вернуть драйверу неиспользуемые закэшированные блоки, если фрагментация превысила ``margin_gb``.

    Батчи разной формы (число реплик × длина) фрагментируют кэш аллокатора CUDA:
    занято 1,2 ГБ, а зарезервирована вся видеопамять, после чего прогон замедляется
    кратно. Порог — исторический пик занятого плюс запас: больше крупнейшего рабочего
    множества держать нет смысла, а повторяющиеся формы кэш сохраняют.
    Возвращает, была ли очистка; без CUDA ничего не делает.
    """
    import torch

    if not torch.cuda.is_initialized() or torch.cuda.memory_reserved() - torch.cuda.max_memory_allocated() <= margin_gb * 2**30:
        return False
    torch.cuda.empty_cache()
    return True


def load_vocab(model_dir: str | Path) -> dict[int, str]:
    """id → токен из vocab.json и added_tokens.json (у Phonoscopic ``<s>``/``</s>`` лежат отдельно)."""
    model_dir = Path(model_dir)
    id_to_token: dict[int, str] = {}
    for name in ("vocab.json", "added_tokens.json"):
        path = model_dir / name
        if path.exists():
            for token, index in json.loads(path.read_text(encoding="utf-8")).items():
                id_to_token[int(index)] = token
    if sorted(id_to_token) != list(range(len(id_to_token))):
        raise ValueError(f"Идентификаторы словаря не образуют 0..N-1: {model_dir}")
    return id_to_token


def load_ctc_model(model_dir: str | Path, device: str = "auto") -> CtcModel:
    """Загрузить локальную модель только из файлов (без сети) в режиме eval."""
    import torch
    import transformers
    from transformers import Wav2Vec2ForCTC

    transformers.logging.set_verbosity_error()
    model_dir = Path(model_dir)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Wav2Vec2ForCTC.from_pretrained(model_dir, local_files_only=True)
    model.to(device).eval()
    id_to_token = load_vocab(model_dir)
    config = model.config
    pad = getattr(config, "pad_token_id", None)
    tokens = [id_to_token[index] for index in range(len(id_to_token))]  # по порядку id: порядок ключей в vocab.json другой
    blank_id = tokens.index("[PAD]") if "[PAD]" in tokens else pad
    if blank_id is None or config.vocab_size != len(id_to_token):
        raise ValueError(f"config.vocab_size={config.vocab_size} не совпадает со словарём из {len(id_to_token)} токенов")
    return CtcModel(model, device, id_to_token, int(blank_id))


def normalize(samples: np.ndarray) -> np.ndarray:
    values = np.asarray(samples, dtype=np.float32)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("Ожидается непустой одномерный сигнал")
    return (values - values.mean()) / np.sqrt(values.var() + EPS)


def make_batches(lengths: list[int], max_batch_size: int = 32, max_batch_frames: int = 14_000) -> list[list[int]]:
    """Разбить индексы на батчи по числу кадров; внутри батча сортирует по длине."""
    order = sorted(range(len(lengths)), key=lambda index: lengths[index])
    batches: list[list[int]] = []
    current: list[int] = []
    current_max = 0
    for index in order:
        longest = max(current_max, lengths[index])
        if current and (len(current) >= max_batch_size or longest * (len(current) + 1) > max_batch_frames):
            batches.append(current)
            current, current_max = [], 0
            longest = lengths[index]
        current.append(index)
        current_max = longest
    if current:
        batches.append(current)
    return batches


def _pad_batch(waves: list[np.ndarray], device: Any) -> tuple[Any, Any, list[int]]:
    """Нормировка на реплику и паддинг до самой длинной: вход, маска сигнала и длины реплик."""
    import torch

    features = [normalize(wave) for wave in waves]
    lengths = [len(feature) for feature in features]
    max_length = max(lengths)
    batch = np.zeros((len(features), max_length), dtype=np.float32)
    for row, feature in enumerate(features):
        batch[row, : len(feature)] = feature
    inputs = torch.from_numpy(batch).to(device)
    mask = torch.arange(max_length, device=device)[None] < torch.tensor(lengths, device=device)[:, None]
    return inputs, mask, lengths


def _own_frames(log_probs: np.ndarray, frames: Sequence[int]) -> list[np.ndarray]:
    return [log_probs[row, : frames[row]] for row in range(len(frames))]


def batch_log_probs(ctc: CtcModel, waves: list[np.ndarray], autocast: bool = False) -> list[np.ndarray]:
    """log-softmax [T_i, V] float32 для каждой реплики (только её собственные кадры).

    По умолчанию — fp32 (эталон, см. :func:`reference_math`); ``autocast=True`` включает
    bf16 и годится только для оценок скорости.
    """
    import torch

    inputs, mask, lengths = _pad_batch(waves, ctc.device)
    frames = ctc.frame_lengths(lengths)
    with torch.inference_mode():
        if autocast and ctc.device.startswith("cuda"):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = ctc.model(inputs, attention_mask=mask).logits
        else:
            logits = ctc.model(inputs, attention_mask=mask).logits
        log_probs = torch.log_softmax(logits.float(), dim=-1).cpu().numpy()
    return _own_frames(log_probs, frames)


def greedy_tokens(log_probs: np.ndarray, blank_id: int) -> list[int]:
    """Схлопнуть повторы CTC и убрать blank (тот же результат, что и ctc.greedy_segments)."""
    return [token_id for token_id, _ in greedy_tokens_with_scores(log_probs, blank_id)]


def greedy_tokens_with_scores(log_probs: np.ndarray, blank_id: int) -> list[tuple[int, float]]:
    """Схлопнуть повторы CTC: ``(token_id, log-prob на первом кадре сегмента)``."""
    values = np.asarray(log_probs)
    best = values.argmax(axis=1)
    kept: list[tuple[int, float]] = []
    previous = None
    for frame, token_id in enumerate(best.tolist()):
        if token_id != previous and token_id != blank_id:
            kept.append((token_id, float(values[frame, token_id])))
        previous = token_id
    return kept


def token_string(ids: list[int], id_to_token: dict[int, str], separator: str = " ") -> str:
    return separator.join(id_to_token.get(int(token_id), f"[ID:{token_id}]") for token_id in ids)


def batch_head_log_probs(model: Any, waves: list[np.ndarray]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """log-softmax обеих голов [T_i, V] float32 по репликам (fp32, только свои кадры).

    ``model`` — :class:`stress_audio_qa.model_ext.MultiTaskCTC`: головы делят кадры
    одного энкодера, поэтому их сегменты выравниваются по времени.
    """
    import torch

    inputs, mask, lengths = _pad_batch(waves, model.device)
    frames = model.frame_lengths(lengths).tolist()
    with torch.inference_mode():
        output = model(inputs, attention_mask=mask, frame_lengths=model.frame_lengths(lengths))
        phone = torch.log_softmax(output["phone_logits"].float(), dim=-1).cpu().numpy()
        letter = torch.log_softmax(output["letter_logits"].float(), dim=-1).cpu().numpy()
    return _own_frames(phone, frames), _own_frames(letter, frames)


@dataclass(frozen=True)
class _Token:
    """Сегмент жадного вывода одной головы с свидетельствами ударения."""

    token: str
    center: float  # середина сегмента в кадрах
    first_lp: float
    stressed: bool
    margin: float | None
    acute: float | None


def _tokens(log_probs: np.ndarray, blank_id: int, id_to_token: dict[int, str]) -> list[_Token]:
    """Те же свидетельства, что в :func:`evaluation.output_from_log_probs`, плюс положение сегмента."""
    twin_of_full, bare_of_stressed = evaluation.twin_maps(id_to_token)
    stressed_ids = sorted(twin_of_full.values())
    result: list[_Token] = []
    for segment in evaluation.segments(log_probs, blank_id):
        frames = log_probs[segment.start : segment.end]
        result.append(_Token(
            id_to_token[segment.token_id],
            (segment.start + segment.end) / 2,
            float(frames[0, segment.token_id]),
            segment.token_id in bare_of_stressed,
            evaluation.segment_margin(frames, segment.token_id, twin_of_full, bare_of_stressed),
            evaluation.acute_margin(frames, stressed_ids) if stressed_ids else None,
        ))
    return result


@dataclass(frozen=True)
class Vowel:
    """Гласная буква слова (без знака ударения) и свидетельства ударения от обеих голов.

    ``*_margin`` — максимум по кадрам сегмента разности log-prob ударного и безударного
    двойника; None, если двойника нет (``ё``, редуцированные гласные). ``*_acute`` —
    максимум по кадрам сегмента log-шансы ударного токена (определены и для редуцированных).
    ``phone_*`` — None, если в своих кадрах гласного токена не оказалось.
    """

    letter: str
    letter_stressed: bool
    letter_margin: float | None
    letter_first_lp: float
    phone_token: str | None  # базовая форма, как ``evaluation.WordScore.vowel_tokens``
    phone_stressed: bool | None
    phone_margin: float | None
    phone_first_lp: float | None
    letter_acute: float | None = None
    phone_acute: float | None = None


@dataclass(frozen=True)
class Word:
    letters: str  # слово без знаков ударения — годится для словаря
    vowels: list[Vowel]


@dataclass(frozen=True)
class Transcription:
    """Выход обеих голов на реплике; ``words`` — слова с ≥2 гласными, кандидаты на решение об ударении."""

    phones: tuple[str, ...]
    text: str
    words: tuple[Word, ...]


def align_by_time(letter_centers: Sequence[float], phone_centers: Sequence[float], tolerance: float = ALIGN_TOLERANCE_FRAMES) -> list[tuple[int | None, int | None]]:
    """Монотонные пары «гласная буква ↔ гласный токен» по положению в кадрах; None — без пары.

    Цена пары — расстояние по кадрам, пропуск элемента — ``tolerance``: гласную без
    двойника в ближайших кадрах дешевле пропустить, чем стянуть с дальней. При равенстве
    цен — совпадение, затем пропуск токена, затем пропуск буквы.
    """
    if tolerance <= 0:
        raise ValueError("tolerance должен быть положительным")
    rows, cols = len(letter_centers) + 1, len(phone_centers) + 1
    cost = [[0.0] * cols for _ in range(rows)]
    for row in range(1, rows):
        cost[row][0] = row * tolerance
    for col in range(1, cols):
        cost[0][col] = col * tolerance
    for row in range(1, rows):
        for col in range(1, cols):
            cost[row][col] = min(
                cost[row - 1][col - 1] + abs(letter_centers[row - 1] - phone_centers[col - 1]),
                cost[row - 1][col] + tolerance,
                cost[row][col - 1] + tolerance,
            )
    pairs: list[tuple[int | None, int | None]] = []
    row, col = rows - 1, cols - 1
    while row or col:
        if row and col and cost[row][col] == cost[row - 1][col - 1] + abs(letter_centers[row - 1] - phone_centers[col - 1]):
            pairs.append((row - 1, col - 1))
            row, col = row - 1, col - 1
        elif row and cost[row][col] == cost[row - 1][col] + tolerance:
            pairs.append((row - 1, None))
            row -= 1
        else:
            pairs.append((None, col - 1))
            col -= 1
    return pairs[::-1]


def transcribe_stress(vocab: Any, phone_log_probs: np.ndarray, letter_log_probs: np.ndarray) -> Transcription:
    """Разобрать выход обеих голов на реплике.

    Гласная буква получает свидетельство телефонной головы, если в тех же кадрах выдан
    гласный токен, иначе ``phone_token=None``. ``vocab`` — объект с ``extended_id_to_token``,
    ``phone_blank`` и ``letter_blank`` (``MultiTaskCTC``); буквенный словарь всегда
    :func:`inventory.letter_vocab`.
    """
    phone = _tokens(phone_log_probs, vocab.phone_blank, vocab.extended_id_to_token)
    letter = _tokens(letter_log_probs, vocab.letter_blank, inventory.letter_vocab())
    phone_vowels = [token for token in phone if inventory.base_form(token.token) in inventory.BASE_VOWELS]
    words: list[list[_Token]] = [[]]
    letter_vowels: list[tuple[int, _Token]] = []  # (номер слова, гласная буква)
    for token in letter:
        if token.token == inventory.WORD_BOUNDARY:
            words.append([])
        else:
            words[-1].append(token)
            if inventory.base_form(token.token) in VOWELS:
                letter_vowels.append((len(words) - 1, token))
    pairs = align_by_time([token.center for _, token in letter_vowels], [token.center for token in phone_vowels])
    vowels: list[list[Vowel]] = [[] for _ in words]
    for letter_index, phone_index in pairs:
        if letter_index is None:  # лишний токен телефонной головы остаётся без буквы
            continue
        which, token = letter_vowels[letter_index]
        other = phone_vowels[phone_index] if phone_index is not None else None
        vowels[which].append(Vowel(
            inventory.base_form(token.token),
            token.stressed,
            token.margin,
            token.first_lp,
            inventory.base_form(other.token) if other else None,
            other.stressed if other else None,
            other.margin if other else None,
            other.first_lp if other else None,
            token.acute,
            other.acute if other else None,
        ))
    text = " ".join("".join(token.token for token in word) for word in words if word)
    return Transcription(
        tuple(token.token for token in phone),
        text,
        tuple(Word("".join(inventory.base_form(token.token) for token in word), vowels[index]) for index, word in enumerate(words) if len(vowels[index]) >= 2),
    )


def word_decision(word: Word, head: str, strict: bool = False) -> int | None:
    """Номер ударной гласной в слове по одной голове (``phone`` | ``letter``) либо отказ.

    То же правило, что в оценке (:func:`evaluation.decide_stress`): строгое решение —
    единственный ударный токен, принудительное — гласная с наибольшим запасом ударения.
    """
    if head == "phone":
        evidence = [(vowel.phone_stressed, vowel.phone_first_lp, vowel.phone_margin) for vowel in word.vowels]
    elif head == "letter":
        evidence = [(vowel.letter_stressed, vowel.letter_first_lp, vowel.letter_margin) for vowel in word.vowels]
    else:
        raise ValueError(f"Неизвестная голова: {head!r}")
    return evaluation.decide_stress(*zip(*evidence), strict=strict) if evidence else None


def word_confidence(word: Word, head: str = "phone") -> float | None:
    """Разность log-шансов ударного токена первой и второй гласной двухгласного слова либо ``None``.

    Положительная — первая гласная ударная, отрицательная — вторая. Это оценка ``acute``
    из отчёта ``eval_stress_ctc.py``: к ней применим откалиброванный там порог. ``None`` —
    у слова не две гласные с токенами этой головы или в словаре нет ударных токенов.
    """
    if head not in ("phone", "letter"):
        raise ValueError(f"Неизвестная голова: {head!r}")
    values = [getattr(vowel, f"{head}_acute") for vowel in word.vowels]
    if len(values) != 2 or any(value is None for value in values):
        return None
    return values[0] - values[1]


def transcribe_waves(model: Any, waves: list[np.ndarray]) -> list[Transcription]:
    """Транскрипция реплик одним батчем: обе головы на общих кадрах энкодера."""
    phone, letter = batch_head_log_probs(model, waves)
    return [transcribe_stress(model, one, two) for one, two in zip(phone, letter)]
