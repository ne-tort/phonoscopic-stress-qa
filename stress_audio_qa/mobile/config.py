"""Конфиг компактной модели: dataclasses, YAML/JSON, бюджет параметров, хеш.

Конфиг — единственный способ менять архитектуру. Все поля имеют значения по
умолчанию; неизвестное поле — ошибка, а не молчаливое игнорирование. Бюджет
проверяется после сборки модели, а не по формуле: формула нужна для планирования,
``sum(p.numel())`` — для ворот.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


class ConfigError(ValueError):
    """Конфиг не проходит валидацию."""


@dataclass(frozen=True)
class FrontendConfig:
    sample_rate: int = 16_000
    n_mels: int = 80
    n_fft: int = 512
    win_length: int = 400
    hop_length: int = 160
    f_min: float = 0.0
    f_max: float = 8_000.0
    cmvn: str = "utterance"  # utterance | none
    spec_freq_masks: int = 2
    spec_freq_width: int = 27
    spec_time_masks: int = 2
    spec_time_ratio: float = 0.05

    def validate(self) -> None:
        if self.sample_rate <= 0 or self.n_mels <= 0 or self.n_fft <= 0:
            raise ConfigError("Частота, число мел-каналов и n_fft должны быть положительными")
        if not 0 < self.win_length <= self.n_fft:
            raise ConfigError("win_length должен быть в (0, n_fft]")
        if not 0 < self.hop_length <= self.win_length:
            raise ConfigError("hop_length должен быть в (0, win_length]")
        if not 0 <= self.f_min < self.f_max <= self.sample_rate / 2:
            raise ConfigError("Нужно 0 <= f_min < f_max <= sample_rate/2")
        if self.cmvn not in ("utterance", "none"):
            raise ConfigError("cmvn: utterance | none")
        if self.spec_freq_masks < 0 or self.spec_time_masks < 0:
            raise ConfigError("Число масок SpecAugment не может быть отрицательным")
        if not 0 <= self.spec_time_ratio < 1:
            raise ConfigError("spec_time_ratio должен быть в [0, 1)")


@dataclass(frozen=True)
class EncoderConfig:
    type: str = "conformer"
    d_model: int = 256
    num_layers: int = 8
    num_heads: int = 4
    ffn_dim: int = 1024
    conv_kernel: int = 31
    dropout: float = 0.1
    stochastic_depth: float = 0.05
    subsampling: int = 4
    pos_encoding: str = "sinusoidal"  # sinusoidal | none

    def validate(self) -> None:
        if self.type != "conformer":
            raise ConfigError(f"Пока поддерживается только conformer, получено {self.type!r}")
        if self.d_model % self.num_heads:
            raise ConfigError("d_model должен делиться на num_heads")
        if self.d_model <= 0 or self.num_layers <= 0 or self.ffn_dim <= 0:
            raise ConfigError("Размерности энкодера должны быть положительными")
        if self.conv_kernel <= 0 or self.conv_kernel % 2 == 0:
            raise ConfigError("conv_kernel должен быть положительным и нечётным")
        if self.subsampling not in (2, 4):
            raise ConfigError("subsampling: 2 | 4")
        if not 0 <= self.dropout < 1 or not 0 <= self.stochastic_depth < 1:
            raise ConfigError("dropout и stochastic_depth должны быть в [0, 1)")
        if self.pos_encoding not in ("sinusoidal", "none"):
            raise ConfigError("pos_encoding: sinusoidal | none")


@dataclass(frozen=True)
class HeadsConfig:
    fine_vocab_size: int = 91
    fine_blank_id: int = 90
    stress: bool = True
    coarse_vocab_size: int | None = None
    coarse_blank_id: int | None = None

    def validate(self) -> None:
        if self.fine_vocab_size <= 1:
            raise ConfigError("fine_vocab_size должен быть > 1")
        if not 0 <= self.fine_blank_id < self.fine_vocab_size:
            raise ConfigError("fine_blank_id вне словаря")
        if self.coarse_vocab_size is not None:
            if self.coarse_vocab_size <= 1:
                raise ConfigError("coarse_vocab_size должен быть > 1")
            if self.coarse_blank_id is None or not 0 <= self.coarse_blank_id < self.coarse_vocab_size:
                raise ConfigError("Для coarse-головы нужен coarse_blank_id в словаре")


@dataclass(frozen=True)
class DistillConfig:
    teacher: str = ""
    temperature: float = 2.0
    weight: float = 0.5
    min_frame_conf: float = 0.3
    max_frame_entropy: float = 1.5
    min_utterance_conf: float = 0.5
    max_unk_fraction: float = 0.05
    require_alignment: bool = True

    def validate(self) -> None:
        if self.temperature <= 0:
            raise ConfigError("temperature должна быть положительной")
        if self.weight < 0:
            raise ConfigError("weight не может быть отрицательным")
        if not 0 <= self.min_frame_conf <= 1 or not 0 <= self.min_utterance_conf <= 1:
            raise ConfigError("Пороги уверенности должны быть в [0, 1]")
        if self.max_frame_entropy <= 0:
            raise ConfigError("max_frame_entropy должен быть положительным")
        if not 0 <= self.max_unk_fraction <= 1:
            raise ConfigError("max_unk_fraction должен быть в [0, 1]")


@dataclass(frozen=True)
class BudgetConfig:
    min_params: int = 10_000_000
    max_params: int = 15_000_000

    def validate(self) -> None:
        if self.min_params <= 0 or self.max_params < self.min_params:
            raise ConfigError("Некорректный бюджет параметров")


@dataclass(frozen=True)
class ModelConfig:
    name: str = "ru-phone"
    frontend: FrontendConfig = field(default_factory=FrontendConfig)
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    heads: HeadsConfig = field(default_factory=HeadsConfig)
    distill: DistillConfig = field(default_factory=DistillConfig)
    budget: BudgetConfig = field(default_factory=BudgetConfig)

    def validate(self) -> None:
        if not self.name:
            raise ConfigError("name не может быть пустым")
        self.frontend.validate()
        self.encoder.validate()
        self.heads.validate()
        self.distill.validate()
        self.budget.validate()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def canonical_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    def config_hash(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ModelConfig":
        """Собрать конфиг из словаря, отвергая неизвестные поля.

        Поддерживаются как вложенные объекты, так и плоские YAML-словари; вложенные
        поля валидируются теми же dataclasses.
        """
        if not isinstance(raw, dict):
            raise ConfigError("Корень конфига должен быть объектом")
        known = {"name", "frontend", "encoder", "heads", "distill", "budget"}
        unknown = set(raw) - known
        if unknown:
            raise ConfigError(f"Неизвестные поля конфига: {sorted(unknown)}")
        parts = {}
        for key, klass in (
            ("frontend", FrontendConfig),
            ("encoder", EncoderConfig),
            ("heads", HeadsConfig),
            ("distill", DistillConfig),
            ("budget", BudgetConfig),
        ):
            value = raw.get(key, {})
            if not isinstance(value, dict):
                raise ConfigError(f"{key} должен быть объектом")
            allowed = {field_name for field_name in klass.__dataclass_fields__}
            extra = set(value) - allowed
            if extra:
                raise ConfigError(f"Неизвестные поля {key}: {sorted(extra)}")
            parts[key] = klass(**value)
        config = cls(name=raw.get("name", "ru-phone"), **parts)
        config.validate()
        return config


def load_config(path: str | Path) -> ModelConfig:
    """Прочитать YAML или JSON; YAML — через PyYAML, без исполнения тегов."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        raw = json.loads(text)
    else:
        import yaml

        raw = yaml.safe_load(text)
    if not isinstance(raw, dict):
        raise ConfigError("Корень конфига должен быть объектом")
    # Документ допускает обёртку model: {...}; тренировочные поля не относятся к модели.
    if "model" in raw:
        raw = raw["model"]
    return ModelConfig.from_dict(raw)


def parameter_count(model: Any) -> int:
    """Число обучаемых и необучаемых параметров — как в манифесте, без сюрпризов."""
    return int(sum(parameter.numel() for parameter in model.parameters()))


def check_budget(config: ModelConfig, model: Any) -> int:
    """Проверить бюджет после сборки; вернуть точное число параметров."""
    count = parameter_count(model)
    if not config.budget.min_params <= count <= config.budget.max_params:
        raise ConfigError(
            f"Модель {config.name}: {count:,} параметров вне бюджета "
            f"[{config.budget.min_params:,}, {config.budget.max_params:,}]"
        )
    return count
