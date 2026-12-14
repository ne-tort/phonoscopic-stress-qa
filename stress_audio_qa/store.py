"""Хранилище аудиореплик: int16 16 кГц в одном memmap-файле + JSONL-манифест.

Раскладка — каталог на корпус: ``<корень>/<корпус>/{audio.int16, manifest.jsonl, meta.json}``;
имена файлов внутри одинаковые, поэтому один и тот же код читает любой корпус.
Строка манифеста пишется только после записи отсчётов, поэтому при возобновлении
«хвост» аудио без манифеста обрезается, а уже записанные реплики не повторяются.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16_000
SCALE = 32768.0
AUDIO_NAME = "audio.int16"
MANIFEST_NAME = "manifest.jsonl"
META_NAME = "meta.json"


@dataclass(frozen=True)
class Utterance:
    id: str
    corpus: str
    group: str  # ключ диктора/книги/шарда — по нему строится сплит
    offset: int  # в отсчётах от начала int16-файла
    length: int
    text: str  # исходный текст корпуса с его метками ударения
    meta: dict = field(default_factory=dict)


def pcm16(samples: np.ndarray) -> np.ndarray:
    """Масштабировать float-отсчёты в int16 с клиппированием на границах."""
    values = np.asarray(samples, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("В аудио есть NaN/Inf")
    return np.clip(np.round(values * SCALE), -32768, 32767).astype(np.int16)


def float32(samples: np.ndarray) -> np.ndarray:
    return np.asarray(samples, dtype=np.int16).astype(np.float32) / SCALE


def check_corpus_name(corpus: str) -> str:
    if not corpus or corpus in (".", "..") or any(symbol in corpus for symbol in "/\\:"):
        raise ValueError(f"Недопустимое имя корпуса {corpus!r}")
    return corpus


def _read_manifest(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_meta(directory: Path, meta: dict) -> None:
    """meta.json пишется через замену файла: читатель не увидит недописанный JSON."""
    temporary = directory / (META_NAME + ".tmp")
    temporary.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, directory / META_NAME)


class StoreWriter:
    def __init__(self, directory: str | Path, corpus: str) -> None:
        self.root = Path(directory)
        self.corpus = check_corpus_name(corpus)
        self.directory = self.root / self.corpus
        self.directory.mkdir(parents=True, exist_ok=True)
        self.audio_path = self.directory / AUDIO_NAME
        self.manifest_path = self.directory / MANIFEST_NAME
        meta_path = self.directory / META_NAME
        if meta_path.exists():
            previous = json.loads(meta_path.read_text(encoding="utf-8"))
            if previous.get("corpus") != self.corpus:
                raise ValueError(f"В {self.directory} лежит хранилище корпуса {previous.get('corpus')!r}, а не {self.corpus!r}")
        existing = _read_manifest(self.manifest_path)
        self.resumed = len(existing)
        self.total_length = sum(int(record["length"]) for record in existing)
        self.ids = {record["id"] for record in existing}
        if self.audio_path.exists():
            size = self.audio_path.stat().st_size
            if size < self.total_length * 2:
                raise ValueError(f"Аудио короче манифеста: {size} байт против {self.total_length * 2}")
            if size > self.total_length * 2:
                with self.audio_path.open("r+b") as handle:
                    handle.truncate(self.total_length * 2)
        self.audio = self.audio_path.open("r+b" if self.audio_path.exists() else "w+b")
        self.audio.seek(0, os.SEEK_END)
        self.manifest = self.manifest_path.open("a", encoding="utf-8", newline="\n")
        _write_meta(self.directory, {"corpus": self.corpus, "sample_rate": SAMPLE_RATE, "dtype": "int16"})

    def append(self, utterance: Utterance, samples: np.ndarray) -> None:
        if utterance.corpus != self.corpus:
            raise ValueError(f"Чужой корпус {utterance.corpus!r} в хранилище {self.corpus!r}")
        if utterance.id in self.ids:
            raise ValueError(f"Повторяющийся id {utterance.id!r}")
        data = np.asarray(samples)
        if data.dtype != np.int16 or data.ndim != 1:
            raise ValueError("Ожидается одномерный массив int16")
        if utterance.offset != self.total_length:
            raise ValueError(f"offset {utterance.offset} != конец файла {self.total_length} для {utterance.id}")
        if utterance.length != len(data):
            raise ValueError(f"length {utterance.length} != число отсчётов {len(data)} для {utterance.id}")
        self.audio.write(data.tobytes())
        record = {
            "id": utterance.id,
            "corpus": utterance.corpus,
            "group": utterance.group,
            "offset": utterance.offset,
            "length": utterance.length,
            "text": utterance.text,
            "meta": utterance.meta,
        }
        self.manifest.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        self.ids.add(utterance.id)
        self.total_length += len(data)

    def add(self, utterance_id: str, group: str, text: str, meta: dict, samples: np.ndarray) -> Utterance:
        """Записать реплику в конец хранилища, присвоив offset и length."""
        utterance = Utterance(utterance_id, self.corpus, group, self.total_length, len(samples), text, meta)
        self.append(utterance, samples)
        return utterance

    def flush(self) -> None:
        self.manifest.flush()
        self.audio.flush()

    def close(self) -> None:
        self.manifest.close()
        self.audio.close()

    def __enter__(self) -> "StoreWriter":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _resolve_directory(root: Path, corpus: str | None) -> Path:
    """Каталог корпуса: ``<root>/<corpus>``, сам ``root`` (если это каталог корпуса) или единственный вложенный."""
    if corpus:
        return root / check_corpus_name(corpus)
    if (root / META_NAME).is_file():
        return root
    candidates = sorted(path.parent for path in root.glob(f"*/{META_NAME}"))
    if len(candidates) != 1:
        names = ", ".join(str(path.parent.name) for path in candidates)
        raise ValueError(f"Ожидался ровно один корпус с {META_NAME} в {root}, найдено {len(candidates)}: {names}")
    return candidates[0]


class StoreReader:
    def __init__(self, directory: str | Path, corpus: str | None = None) -> None:
        self.root = Path(directory)
        self.directory = _resolve_directory(self.root, corpus)
        meta_path = self.directory / META_NAME
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None
        if not meta:
            raise ValueError(f"В {self.directory} нет хранилища ({META_NAME})")
        self.corpus = str(meta["corpus"])
        if corpus and self.corpus != corpus:
            raise ValueError(f"В {self.directory} лежит хранилище корпуса {self.corpus!r}, а не {corpus!r}")
        self.sample_rate = int(meta["sample_rate"])
        if self.sample_rate != SAMPLE_RATE or meta.get("dtype") != "int16":
            raise ValueError(f"Неподдерживаемый формат хранилища: {meta}")
        self.audio_path = self.directory / AUDIO_NAME
        self.audio_length = self.audio_path.stat().st_size // 2
        self.utterances = [
            Utterance(
                id=str(record["id"]),
                corpus=str(record["corpus"]),
                group=str(record["group"]),
                offset=int(record["offset"]),
                length=int(record["length"]),
                text=str(record["text"]),
                meta=dict(record.get("meta") or {}),
            )
            for record in _read_manifest(self.directory / MANIFEST_NAME)
        ]
        foreign = sorted({u.corpus for u in self.utterances if u.corpus != self.corpus})
        if foreign:
            raise ValueError(f"В манифесте {self.directory} чужие корпуса: {foreign}")
        bad = [u.id for u in self.utterances if u.offset + u.length > self.audio_length]
        if bad:
            raise ValueError(f"Манифест выходит за пределы аудио: {len(bad)} реплик, первая {bad[0]}")
        # Пустой файл mmap не открывает, а прочитать пустое хранилище (для отчёта) нужно.
        self.audio = np.memmap(self.audio_path, dtype=np.int16, mode="r", shape=(self.audio_length,)) if self.audio_length else np.empty(0, dtype=np.int16)

    def __len__(self) -> int:
        return len(self.utterances)

    def read(self, utterance: Utterance) -> np.ndarray:
        return float32(self.audio[utterance.offset : utterance.offset + utterance.length])

    def __enter__(self) -> "StoreReader":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        # memmap держит файл открытым: на Windows без закрытия каталог не удалить.
        mapping = getattr(self.audio, "_mmap", None)
        if mapping is not None:
            mapping.close()
