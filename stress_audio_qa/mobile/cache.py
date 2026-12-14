"""Кэш дистилляции: log-probs учителя, log-mel и выравнивание целей.

Кэш хранится в родном темпе учителя (50 кадров/с, 20 мс). Студент с
``subsampling: 4`` усредняет пары кадров при загрузке, студент с ``subsampling: 2``
читает кадры как есть. Поэтому кэш не привязан к одной архитектуре.

Раскладка: шарды по 250–500 реплик, массивы ``.npy`` + ``manifest.jsonl``.
Учительские вероятности сжаты в базовый словарь 91: ударные дубликаты
складываются в базовую гласную, служебные ``<s>``/``</s>`` отбрасываются.
Сырые log-mel лежат отдельно: CMVN и SpecAugment применяются при обучении,
а не при сборке, поэтому кэш переиспользуется разными студентами.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from stress_audio_qa import inventory
from stress_audio_qa.inference import batch_log_probs, load_ctc_model, load_vocab, make_batches, trim_cache
from stress_audio_qa.store import SAMPLE_RATE, StoreReader, Utterance

BASE_SIZE = 91
BLANK_ID = 90
UNK_ID = 89
TEACHER_FRAME_SECONDS = 0.02
SHARD_PREFIX = "shard"
MANIFEST_NAME = "manifest.jsonl"
META_NAME = "meta.json"


@dataclass(frozen=True)
class CacheItem:
    id: str
    corpus: str
    split: str
    length: int
    phone: tuple[int, ...] | None
    utterance: Utterance
    stress_mask: tuple[int, ...] | None = None  # 0 — ударение токена игнорировать (маскированная цель)


@dataclass
class Alignment:
    spans: list[tuple[int, int]]
    score: float
    coverage: float


def load_selection(
    store_dir: str | Path,
    targets_dir: str | Path,
    selections: Sequence[tuple[str, str]],
    include_unlabeled: bool = False,
) -> list[CacheItem]:
    """Реплики выбранных сплитов; по умолчанию только с телефонной целью.

    ``test`` разрешён: это данные для оценки, а не цикл обучения. Обучение
    отбирает сплиты отдельно и в ``test`` не заходит.
    """
    store_dir, targets_dir = Path(store_dir), Path(targets_dir)
    readers: dict[str, StoreReader] = {}
    items: list[CacheItem] = []
    seen: set[str] = set()
    try:
        for corpus, split in selections:
            if corpus not in readers:
                readers[corpus] = StoreReader(store_dir, corpus)
            by_id = {utterance.id: utterance for utterance in readers[corpus].utterances}
            splits = json.loads((targets_dir / f"{corpus}.splits.json").read_text(encoding="utf-8"))["assignment"]
            with (targets_dir / f"{corpus}.jsonl").open("r", encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    if splits.get(record["id"]) != split:
                        continue
                    phone = record.get("phone")
                    if phone is None and not include_unlabeled:
                        continue
                    if record["id"] in seen:
                        raise ValueError(f"Реплика {record['id']} повторяется в выборе")
                    utterance = by_id.get(record["id"])
                    if utterance is None:
                        raise ValueError(f"Цель {record['id']} отсутствует в хранилище {corpus}")
                    seen.add(record["id"])
                    mask = record.get("stress_mask")
                    stress_mask = tuple(int(value) for value in mask) if phone and mask else None
                    items.append(CacheItem(record["id"], corpus, split, utterance.length, tuple(phone) if phone else None, utterance, stress_mask))
    finally:
        for reader in readers.values():
            reader.close()
    return items


def teacher_stressed_mapping(teacher_dir: str | Path) -> dict[int, int]:
    """id ударного токена учителя → id базовой гласной в словаре 91.

    Словарь учителя содержит базовые токены, ``<s>``/``</s>`` и ударные гласные.
    Отображение строится из словаря, а не из захардкоженных чисел: при смене
    учителя оно проверяется и падает, если раскладка другая.
    """
    id_to_token = load_vocab(teacher_dir)
    if len(id_to_token) < BASE_SIZE:
        raise ValueError(f"Словарь учителя короче {BASE_SIZE} токенов")
    base = {index: token for index, token in id_to_token.items() if index < BASE_SIZE}
    expected = {index: token for index, token in base.items()}
    token_to_id = {token: index for index, token in expected.items()}
    if len(token_to_id) != BASE_SIZE:
        raise ValueError("В базовой части словаря учителя есть повторы")
    mapping: dict[int, int] = {}
    for index, token in id_to_token.items():
        if inventory.is_stressed(token):
            bare = inventory.base_form(token)
            if bare not in token_to_id:
                raise ValueError(f"Ударный токен {token!r} не имеет базовой гласной в словаре")
            mapping[index] = token_to_id[bare]
    return mapping


def map_teacher_log_probs(raw: np.ndarray, stressed: dict[int, int]) -> tuple[np.ndarray, dict[str, float]]:
    """``[T, teacher_vocab]`` → ``[T, 91]``; ударные дубликаты складываются, специальные отбрасываются.

    Возвращает log-prob и диагностику: долю массы специальных токенов и
    минимальную сумму отображённого распределения (должна быть ~1).
    """
    values = np.asarray(raw, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < BASE_SIZE:
        raise ValueError("Ожидается матрица [T, >=91]")
    probabilities = np.exp(values)
    mapped = probabilities[:, :BASE_SIZE].copy()
    for teacher_id, base_id in stressed.items():
        if teacher_id >= probabilities.shape[1]:
            raise ValueError(f"Учительский id {teacher_id} вне матрицы {probabilities.shape[1]}")
        mapped[:, base_id] += probabilities[:, teacher_id]
    total = mapped.sum(axis=1, keepdims=True)
    if not np.isfinite(total).all() or float(total.min()) <= 0:
        raise ValueError("Нулевая или нечисловая масса после отображения")
    # Служебные — только те id вне базы, которые не являются ударными дубликатами.
    special_ids = [index for index in range(BASE_SIZE, probabilities.shape[1]) if index not in stressed]
    special_mass = probabilities[:, special_ids].sum(axis=1) if special_ids else np.zeros(probabilities.shape[0])
    normalized = mapped / total
    return np.log(normalized).astype(np.float32), {
        "special_mass_mean": float(special_mass.mean()),
        "mapped_mass_min": float(total.min()),
    }


def teacher_frame_quality(log_probs: np.ndarray, blank_id: int = BLANK_ID) -> dict[str, float]:
    """Сводка по кадрам: уверенность, энтропия, доля UNK и blank."""
    values = np.asarray(log_probs, dtype=np.float64)
    probabilities = np.exp(values)
    confidence = probabilities.max(axis=1)
    entropy = -(probabilities * values).sum(axis=1)
    best = values.argmax(axis=1)
    return {
        "frame_conf_mean": float(confidence.mean()),
        "frame_conf_p10": float(np.percentile(confidence, 10)),
        "frame_entropy_mean": float(entropy.mean()),
        "unk_fraction": float((best == UNK_ID).mean()),
        "blank_fraction": float((best == blank_id).mean()),
        "frames": int(values.shape[0]),
    }


def align_targets(log_probs: np.ndarray, target_ids: Sequence[int], blank_id: int = BLANK_ID) -> Alignment:
    """CTC Viterbi через ``torchaudio.forced_align``; интервалы — по прогонам токенов.

    ``torchaudio`` держит батч только из одной реплики, зато реализация на C++
    на порядки быстрее посостоятельного Python-цикла. Для повторяющегося токена
    путь содержит blank между прогонами, поэтому интервалы восстанавливаются
    последовательным проходом, а не поиском всех кадров с данным id.
    """
    import torch
    from torchaudio.functional import forced_align

    tokens = [int(value) for value in target_ids]
    if not tokens:
        return Alignment(spans=[], score=0.0, coverage=0.0)
    if any(token < 0 or token >= BASE_SIZE or token == blank_id for token in tokens):
        raise ValueError("Цель содержит blank или токен вне базового словаря")
    if log_probs.shape[0] == 0:
        raise ValueError("Пустая матрица кадров")
    emissions = torch.from_numpy(np.asarray(log_probs, dtype=np.float32)).unsqueeze(0)
    targets = torch.tensor(tokens, dtype=torch.long).unsqueeze(0)
    try:
        with torch.no_grad():
            path, scores = forced_align(emissions, targets, blank=blank_id)
    except RuntimeError as error:
        raise ValueError(f"Выравнивание невозможно: {error}") from error
    path_values = path[0].tolist()
    spans: list[tuple[int, int]] = []
    position = 0
    index = 0
    while position < len(path_values):
        token = path_values[position]
        if token == blank_id:
            position += 1
            continue
        if index >= len(tokens) or token != tokens[index]:
            raise ValueError(f"Путь не совпал с целью: кадр {position}, токен {token}, ожидался {tokens[index] if index < len(tokens) else 'конец'}")
        start = position
        while position < len(path_values) and path_values[position] == token:
            position += 1
        spans.append((start, position))
        index += 1
    if index != len(tokens):
        raise ValueError(f"В пути {index} токенов, в цели {len(tokens)}")
    covered = sum(1 for start, end in spans if end > start)
    return Alignment(spans=spans, score=float(scores[0].mean()), coverage=covered / len(tokens))


def apply_stress_mask(stress: Sequence[int], mask: Sequence[int]) -> list[int]:
    """Обнулить метку ударения там, где ``mask=0``; согласные уже помечены -1.

    Маска приходит из целей с маской ударения и имеет ту же длину, что и последовательность
    базовых токенов. Ненулевая метка гласной без достоверного ударения
    превращается в ``-1`` и не участвует в BCE студента.
    """
    if len(stress) != len(mask):
        raise ValueError(f"Длина маски {len(mask)} не совпадает с метками {len(stress)}")
    return [(-1 if bit == 0 and value >= 0 else int(value)) for value, bit in zip(stress, mask)]


def map_phone_target(phone: Sequence[int], id_to_token: dict[int, str]) -> tuple[list[int], list[int]]:
    """Расширенные id учителя → базовые id и метки ударения (-1 — не гласная)."""
    base_ids = {token: index for index, token in id_to_token.items() if index < BASE_SIZE}
    tokens: list[int] = []
    stress: list[int] = []
    for value in phone:
        token = id_to_token.get(int(value))
        if token is None:
            raise ValueError(f"id {value} отсутствует в словаре учителя")
        base = inventory.base_form(token)
        if base not in base_ids:
            raise ValueError(f"Токен {token!r} не отображается в базовый словарь")
        if base == inventory.PAD or base == inventory.UNK:
            raise ValueError(f"Служебный токен {token!r} в телефонной цели")
        tokens.append(base_ids[base])
        if base in inventory.BASE_VOWELS:
            stress.append(1 if inventory.is_stressed(token) else 0)
        else:
            stress.append(-1)
    return tokens, stress


def log_mel(wave: np.ndarray, transform: object) -> np.ndarray:
    """Сырой log-mel ``[T, 80]`` float32; CMVN здесь не применяется."""
    import torch

    if wave.ndim != 1 or len(wave) == 0:
        raise ValueError("Ожидается непустой моно-сигнал")
    with torch.no_grad():
        mel = transform(torch.from_numpy(np.asarray(wave, dtype=np.float32)))
        values = torch.log(mel + 1e-6)
    return values.transpose(0, 1).cpu().numpy().astype(np.float32)


def make_mel_transform(sample_rate: int, n_mels: int, n_fft: int, win_length: int, hop_length: int, f_min: float, f_max: float) -> object:
    import torchaudio

    return torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=n_fft,
        win_length=win_length,
        hop_length=hop_length,
        f_min=f_min,
        f_max=f_max,
        n_mels=n_mels,
        center=True,
        power=2.0,
        norm=None,
        mel_scale="htk",
    )


def _save(path: Path, array: np.ndarray) -> None:
    """Атомарная запись ``.npy``: временный файл рядом, затем замена."""
    temporary = path.with_suffix(path.suffix + ".part")
    with temporary.open("wb") as handle:
        np.save(handle, array)
    os.replace(temporary, path)


class ShardWriter:
    """Накопитель шарда: массивы в памяти, запись только при ``flush``."""

    def __init__(self, directory: Path, index: int) -> None:
        self.directory = directory
        self.index = index
        self.log_probs: list[np.ndarray] = []
        self.mels: list[np.ndarray] = []
        self.tokens: list[np.ndarray] = []
        self.stress: list[np.ndarray] = []
        self.spans: list[np.ndarray] = []
        self.records: list[dict] = []

    @property
    def size(self) -> int:
        return len(self.records)

    def add(
        self,
        item: CacheItem,
        log_probs: np.ndarray,
        mel: np.ndarray,
        tokens: np.ndarray,
        stress: np.ndarray,
        spans: np.ndarray,
        quality: dict,
        alignment_ok: bool,
    ) -> None:
        frame_offset = sum(array.shape[0] for array in self.log_probs)
        mel_offset = sum(array.shape[0] for array in self.mels)
        token_offset = sum(array.shape[0] for array in self.tokens)
        self.log_probs.append(log_probs.astype(np.float16))
        self.mels.append(mel.astype(np.float16))
        self.tokens.append(tokens.astype(np.int16))
        self.stress.append(stress.astype(np.int8))
        # Пустое выравнивание приходит как (0,), а не (0, 2) — приводим к парам,
        # иначе общий np.concatenate на шарде падает на разной размерности.
        self.spans.append(np.asarray(spans, dtype=np.int32).reshape(-1, 2))
        self.records.append({
            "id": item.id,
            "corpus": item.corpus,
            "split": item.split,
            "teacher_file": None,
            "frame_offset": int(frame_offset),
            "frames": int(log_probs.shape[0]),
            "mel_file": None,
            "mel_offset": int(mel_offset),
            "mel_frames": int(mel.shape[0]),
            "token_offset": int(token_offset),
            "tokens": int(tokens.shape[0]),
            "quality": quality,
            "alignment_ok": bool(alignment_ok),
        })

    def flush(self, manifest) -> bool:
        if not self.records:
            return False
        name = f"{SHARD_PREFIX}-{self.index:05d}"
        teacher_file = f"{name}-teacher.npy"
        mel_file = f"{name}-mel.npy"
        token_file = f"{name}-tokens.npy"
        stress_file = f"{name}-stress.npy"
        span_file = f"{name}-spans.npy"
        log_probs = np.concatenate(self.log_probs, axis=0) if self.log_probs else np.empty((0, BASE_SIZE), dtype=np.float16)
        mels = np.concatenate(self.mels, axis=0) if self.mels else np.empty((0, 80), dtype=np.float16)
        tokens = np.concatenate(self.tokens, axis=0) if self.tokens else np.empty((0,), dtype=np.int16)
        stress = np.concatenate(self.stress, axis=0) if self.stress else np.empty((0,), dtype=np.int8)
        spans = np.concatenate(self.spans, axis=0) if self.spans else np.empty((0, 2), dtype=np.int32)
        _save(self.directory / teacher_file, log_probs)
        _save(self.directory / mel_file, mels)
        _save(self.directory / token_file, tokens)
        _save(self.directory / stress_file, stress)
        _save(self.directory / span_file, spans)
        for record in self.records:
            record["teacher_file"] = teacher_file
            record["mel_file"] = mel_file
            record["token_file"] = token_file
            record["stress_file"] = stress_file
            record["span_file"] = span_file
            manifest.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        manifest.flush()
        return True


def existing_ids(cache_dir: Path) -> set[str]:
    manifest = cache_dir / MANIFEST_NAME
    if not manifest.exists():
        return set()
    result: set[str] = set()
    with manifest.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                result.add(json.loads(line)["id"])
    return result


def next_shard_index(cache_dir: Path) -> int:
    indices = []
    for path in cache_dir.glob(f"{SHARD_PREFIX}-*-teacher.npy"):
        try:
            indices.append(int(path.name.split("-")[1]))
        except (IndexError, ValueError):
            continue
    return max(indices, default=-1) + 1


def _teacher_fingerprint(teacher_dir: Path) -> dict:
    config = teacher_dir / "config.json"
    model = teacher_dir / "model.safetensors"
    if not config.exists() or not model.exists():
        raise ValueError(f"В {teacher_dir} нет config.json/model.safetensors")
    stat = model.stat()
    return {
        "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "model_size": int(stat.st_size),
        "model_mtime_ns": int(stat.st_mtime_ns),
    }


def build_cache(
    cache_dir: str | Path,
    store_dir: str | Path,
    targets_dir: str | Path,
    teacher_dir: str | Path,
    selections: Sequence[tuple[str, str]],
    shard_size: int = 250,
    device: str = "auto",
    max_seconds: float = 60.0,
    max_count: int = 16,
    include_unlabeled: bool = False,
    limit: int = 0,
) -> dict:
    """Собрать кэш; поддерживает возобновление по ``manifest.jsonl``."""
    from stress_audio_qa.mobile.config import FrontendConfig

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    frontend = FrontendConfig()
    teacher_dir = Path(teacher_dir)
    fingerprint = _teacher_fingerprint(teacher_dir)
    meta_path = cache_dir / META_NAME
    if meta_path.exists():
        previous = json.loads(meta_path.read_text(encoding="utf-8"))
        if previous.get("teacher") != fingerprint and existing_ids(cache_dir):
            raise ValueError("Кэш собран другим учителем; укажите новый каталог или удалите существующий")
    meta = {
        "status": "building",
        "teacher": fingerprint,
        "selections": [f"{corpus}:{split}" for corpus, split in selections],
        "frontend": {
            "sample_rate": frontend.sample_rate,
            "n_mels": frontend.n_mels,
            "n_fft": frontend.n_fft,
            "win_length": frontend.win_length,
            "hop_length": frontend.hop_length,
            "f_min": frontend.f_min,
            "f_max": frontend.f_max,
        },
        "teacher_frame_seconds": TEACHER_FRAME_SECONDS,
        "base_size": BASE_SIZE,
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    items = load_selection(store_dir, targets_dir, selections, include_unlabeled=include_unlabeled)
    if limit > 0:
        items = items[:limit]
    done = existing_ids(cache_dir)
    pending = [item for item in items if item.id not in done]
    total_hours = sum(item.length for item in pending) / SAMPLE_RATE / 3600
    print(f"кэш: {len(items)} реплик в выборе, уже готово {len(done)}, в работе {len(pending)} ({total_hours:.2f} ч)")

    id_to_token = load_vocab(teacher_dir)
    stressed = teacher_stressed_mapping(teacher_dir)
    transform = make_mel_transform(
        frontend.sample_rate, frontend.n_mels, frontend.n_fft, frontend.win_length,
        frontend.hop_length, frontend.f_min, frontend.f_max,
    )
    teacher = load_ctc_model(teacher_dir, device)
    readers: dict[str, StoreReader] = {}
    batches = make_batches([item.length for item in pending], max_batch_size=max_count, max_batch_frames=int(max_seconds * SAMPLE_RATE))
    shard = ShardWriter(cache_dir, next_shard_index(cache_dir))
    manifest = (cache_dir / MANIFEST_NAME).open("a", encoding="utf-8", newline="\n")
    started = time.time()
    processed = 0
    processed_samples = 0
    failed = 0
    try:
        for batch_number, indices in enumerate(batches, 1):
            batch = [pending[index] for index in indices]
            waves = []
            for item in batch:
                if item.corpus not in readers:
                    readers[item.corpus] = StoreReader(store_dir, item.corpus)
                waves.append(readers[item.corpus].read(item.utterance))
            try:
                log_probs = batch_log_probs(teacher, waves)
            except RuntimeError as error:
                if "out of memory" not in str(error).lower():
                    raise
                trim_cache(margin_gb=0)
                log_probs = []
                for wave in waves:
                    log_probs.extend(batch_log_probs(teacher, [wave]))
            for item, wave, raw in zip(batch, waves, log_probs):
                mapped, mapping_stats = map_teacher_log_probs(raw, stressed)
                quality = teacher_frame_quality(mapped)
                quality.update(mapping_stats)
                quality["duration_s"] = round(item.length / SAMPLE_RATE, 3)
                tokens, stress, spans, alignment_ok, alignment = [], [], [], False, None
                if item.phone:
                    tokens, stress = map_phone_target(item.phone, id_to_token)
                    if item.stress_mask is not None:
                        stress = apply_stress_mask(stress, item.stress_mask)
                        quality["stress_masked"] = sum(1 for bit in item.stress_mask if bit == 0)
                    try:
                        alignment = align_targets(mapped, tokens)
                        spans, alignment_ok = alignment.spans, True
                        quality["alignment_score"] = round(alignment.score, 6)
                        quality["alignment_coverage"] = round(alignment.coverage, 6)
                    except ValueError as error:
                        quality["alignment_error"] = str(error)[:200]
                quality["stress_tokens"] = sum(1 for value in stress if value >= 0)
                quality["stress_positive"] = sum(1 for value in stress if value == 1)
                mel = log_mel(wave, transform)
                shard.add(
                    item,
                    mapped,
                    mel,
                    np.asarray(tokens, dtype=np.int16),
                    np.asarray(stress, dtype=np.int8),
                    np.asarray(spans, dtype=np.int32),
                    quality,
                    alignment_ok,
                )
                processed += 1
                processed_samples += item.length
                if not alignment_ok and item.phone:
                    failed += 1
            if shard.size >= shard_size:
                shard.flush(manifest)
                shard = ShardWriter(cache_dir, shard.index + 1)
                trim_cache()
            elapsed = time.time() - started
            hours = processed_samples / SAMPLE_RATE / 3600
            rate = hours / elapsed if elapsed > 0 else 0.0
            eta = (total_hours - hours) / rate if rate > 0 else float("inf")
            print(
                f"  батч {batch_number}/{len(batches)}: {processed}/{len(pending)} реплик, "
                f"{hours:.2f}/{total_hours:.2f} ч, {rate:.2f}× realtime, ETA {eta/60:.1f} мин, "
                f"сбой выравнивания {failed}",
                flush=True,
            )
        shard.flush(manifest)
    finally:
        manifest.close()
        for reader in readers.values():
            reader.close()
    meta.update({"status": "ready", "utterances": len(done) + processed, "failed_alignment": failed})
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta


def parse_selection(value: str) -> list[tuple[str, str]]:
    selections = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(f"Ожидается corpus:split, получено {part!r}")
        corpus, split = part.split(":", 1)
        if split not in ("train", "dev", "calibration", "test"):
            raise ValueError(f"Неизвестный сплит {split!r}")
        selections.append((corpus, split))
    if not selections:
        raise ValueError("Пустой выбор корпусов")
    return selections


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Собрать кэш дистилляции для компактной модели")
    parser.add_argument("--store", required=True, help="хранилище int16, собранное tools/corpus_prepare.py")
    parser.add_argument("--targets", required=True, help="цели обучения с маской ударения")
    parser.add_argument("--teacher", default="models/teacher")
    parser.add_argument("--out", default="artifacts/distill")
    parser.add_argument(
        "--splits",
        default="ruslan:train,betterset:train,ruslan:dev,betterset:dev,ruslan:test,betterset:test",
    )
    parser.add_argument("--shard-size", type=int, default=250)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-seconds", type=float, default=60.0)
    parser.add_argument("--max-count", type=int, default=16)
    parser.add_argument("--include-unlabeled", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="только первые N реплик — для дымовой проверки")
    arguments = parser.parse_args(argv)
    meta = build_cache(
        arguments.out,
        arguments.store,
        arguments.targets,
        arguments.teacher,
        parse_selection(arguments.splits),
        shard_size=arguments.shard_size,
        device=arguments.device,
        max_seconds=arguments.max_seconds,
        max_count=arguments.max_count,
        include_unlabeled=arguments.include_unlabeled,
        limit=arguments.limit,
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
