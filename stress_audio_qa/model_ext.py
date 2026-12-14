"""Расширенная модель: телефонная голова Phonoscopic с ударными гласными + буквенная голова.

Телефонная голова — это ``Wav2Vec2ForCTC`` базовой модели, у которой ``lm_head`` расширен
новыми строками (ударные версии полных гласных). Строки 0..N-1 и новые строки — копии
строк базовой модели, поэтому в момент инициализации логиты базовых токенов не меняются,
а вероятности пересчитываются с добавленной массой двойников: p' = p / (1 + M), где M —
суммарная вероятность гласных-двойников в кадре (для уверенной гласной — примерно пополам
между ней и её ударным двойником). Какой из двойников выберет argmax, решает float-шум
(копии строк расходятся на ~1e-6), поэтому эквивалентность базовой модели утверждается
для вывода после снятия знаков ударения; решающие правила при ничьей запасов
(меньше ``evaluation.MARGIN_TIE``) совпадают с эвристикой везде, кроме слов с близкими
по вероятности гласными.

Буквенная голова — новая ``Linear`` на тех же скрытых состояниях энкодера; обучается
на истинном тексте. Потери обеих голов — CTC (``blank`` телефонной головы = ``pad_token_id``
базовой модели, буквенной — :func:`inventory.letter_blank_id`).

Экспорт — обычный каталог transformers: телефонная модель загружается штатным
``Wav2Vec2ForCTC.from_pretrained`` (это тот же код, что для базовой модели), буквенная
голова и метаданные лежат рядом (``letter_head.pt``, ``stress_meta.json``).
"""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path
from typing import Any

import torch
import transformers
from torch import nn
from transformers import Wav2Vec2ForCTC

from stress_audio_qa import inventory
from stress_audio_qa.inference import load_vocab

META_FILE = "stress_meta.json"
LETTER_FILE = "letter_head.pt"
COPIED_FILES = ("added_tokens.json", "processor_config.json", "special_tokens_map.json", "preprocessor_config.json")


def extend_phone_head(phone: Wav2Vec2ForCTC, extended: dict[int, str], base: dict[int, str]) -> None:
    """Заменить ``lm_head`` расширенной: базовые строки и копии строк гласных — для ударных (полных и редуцированных)."""
    old = phone.lm_head
    if old.out_features != len(base) or phone.config.vocab_size != len(base):
        raise ValueError(f"Голова на {old.out_features} токенов (config {phone.config.vocab_size}), словарь — {len(base)}")
    if len(extended) <= len(base) or any(extended.get(index) != token for index, token in base.items()):
        raise ValueError("Расширенный словарь обязан начинаться с базового без изменений")
    new = nn.Linear(old.in_features, len(extended), bias=old.bias is not None)
    base_token_to_id = {token: index for index, token in base.items()}
    with torch.no_grad():
        new.weight[: len(base)].copy_(old.weight)
        if old.bias is not None:
            new.bias[: len(base)].copy_(old.bias)
        for index in range(len(base), len(extended)):
            token = extended[index]
            source_letter = inventory.base_form(token)
            if not inventory.is_stressed(token) or source_letter not in inventory.BASE_VOWELS or source_letter not in base_token_to_id:
                raise ValueError(f"Новый токен {token!r} — не ударная версия базовой гласной")
            source = base_token_to_id[source_letter]
            new.weight[index].copy_(old.weight[source])
            if old.bias is not None:
                new.bias[index].copy_(old.bias[source])
    phone.lm_head = new
    phone.config.vocab_size = len(extended)


def ctc_loss(
    logits: torch.Tensor,  # (N, T, V)
    frame_lengths: torch.Tensor,  # (N,)
    targets: torch.Tensor,  # (N, S), паддинг любым id
    target_lengths: torch.Tensor,  # (N,)
    blank: int,
    sample_weights: torch.Tensor | None = None,  # (N,), вес реплики в среднем
) -> torch.Tensor:
    """CTC-потеря по репликам с целью (``target_lengths == 0`` — реплики без цели — исключены).

    ``sample_weights`` — необязательные неотрицательные веса реплик: вместо обычного
    среднего считается ``Σ w·loss / Σ w``. Нулевой вес исключает реплику из потери.
    """
    if sample_weights is not None:
        if sample_weights.ndim != 1 or sample_weights.shape[0] != logits.shape[0]:
            raise ValueError(f"Веса должны быть вектором из {logits.shape[0]} значений, получено {tuple(sample_weights.shape)}")
        if not bool(torch.isfinite(sample_weights).all()) or bool((sample_weights < 0).any()):
            raise ValueError("Веса реплик должны быть конечными и неотрицательными")
    keep = target_lengths > 0
    log_probs = torch.log_softmax(logits[keep].float(), dim=-1).transpose(0, 1)  # (T, K, V)
    arguments = {
        "input_lengths": frame_lengths[keep],
        "target_lengths": target_lengths[keep],
        "blank": blank,
    }
    if sample_weights is None:
        # Без весов образца: среднее по всем токенам батча.
        return torch.nn.functional.ctc_loss(log_probs, targets[keep], **arguments, reduction="mean", zero_infinity=False)
    losses = torch.nn.functional.ctc_loss(log_probs, targets[keep], **arguments, reduction="none", zero_infinity=False)
    # reduction="none" возвращает сумму по цели; приводим к среднему по токену,
    # иначе weighted-путь штрафует длинные реплики сильнее.
    losses = losses / target_lengths[keep].to(losses.dtype).clamp_min(1)
    weights = sample_weights[keep].float()
    total = weights.sum()
    if float(total) <= 0:
        raise ValueError("Сумма весов реплик должна быть положительной")
    return (losses * weights).sum() / total


class MultiTaskCTC(nn.Module):
    """Телефонная и буквенная головы на одном энкодере; ``forward`` возвращает логиты и потери."""

    def __init__(self, phone: Wav2Vec2ForCTC, extended_id_to_token: dict[int, str]):
        super().__init__()
        self.phone = phone
        self.extended_id_to_token = extended_id_to_token
        self.phone_blank = int(phone.config.pad_token_id)
        self.letter_blank = inventory.letter_blank_id()
        self.letter_dropout = nn.Dropout(phone.config.final_dropout)
        self.letter_head = nn.Linear(phone.config.hidden_size, len(inventory.letter_vocab()))

    @property
    def device(self) -> torch.device:
        return self.letter_head.weight.device

    def frame_lengths(self, sample_lengths: list[int]) -> torch.Tensor:
        return self.phone._get_feat_extract_output_lengths(torch.tensor(sample_lengths, dtype=torch.long))

    def forward(
        self,
        input_values: torch.Tensor,  # (N, L)
        attention_mask: torch.Tensor | None = None,  # (N, L): 1 — сигнал, 0 — паддинг
        frame_lengths: torch.Tensor | None = None,  # (N,)
        phone_labels: torch.Tensor | None = None,  # (N, S), паддинг любым id
        phone_lengths: torch.Tensor | None = None,  # (N,)
        letter_labels: torch.Tensor | None = None,  # (N, S)
        letter_lengths: torch.Tensor | None = None,  # (N,)
        letter_weight: float = 1.0,
        phone_weights: torch.Tensor | None = None,  # (N,): вес реплики в phone-потере
    ) -> dict[str, Any]:
        if frame_lengths is None:  # без паддинга: длина кадров одинакова
            if attention_mask is not None:
                raise ValueError("С attention_mask нужны frame_lengths")
            frame_lengths = self.frame_lengths([input_values.shape[1]] * input_values.shape[0])
        hidden = self.phone.wav2vec2(input_values, attention_mask=attention_mask).last_hidden_state
        result: dict[str, Any] = {
            "phone_logits": self.phone.lm_head(self.phone.dropout(hidden)),
            "letter_logits": self.letter_head(self.letter_dropout(hidden)),
            "phone_loss": None,
            "letter_loss": None,
            "loss": None,
        }
        # Потеря головы считается только при наличии цели хотя бы у одной реплики батча.
        if phone_labels is not None and bool((phone_lengths > 0).any()):
            result["phone_loss"] = ctc_loss(result["phone_logits"], frame_lengths, phone_labels, phone_lengths, self.phone_blank, sample_weights=phone_weights)
        if letter_labels is not None and bool((letter_lengths > 0).any()):
            result["letter_loss"] = ctc_loss(result["letter_logits"], frame_lengths, letter_labels, letter_lengths, self.letter_blank)
        parts = []
        if result["phone_loss"] is not None:
            parts.append(result["phone_loss"])
        if result["letter_loss"] is not None:
            parts.append(letter_weight * result["letter_loss"])
        if parts:
            result["loss"] = sum(parts)
        return result


def build_multitask(model_dir: str | Path, device: str = "cpu", freeze_feature_encoder: bool = True) -> MultiTaskCTC:
    """Базовая модель из каталога + расширенная телефонная голова + новая буквенная."""
    transformers.logging.set_verbosity_error()
    transformers.logging.disable_progress_bar()
    model_dir = Path(model_dir)
    base_id_to_token = load_vocab(model_dir)
    phone = Wav2Vec2ForCTC.from_pretrained(model_dir, local_files_only=True)
    if phone.config.vocab_size != len(base_id_to_token):
        raise ValueError(f"config.vocab_size={phone.config.vocab_size} не совпадает со словарём из {len(base_id_to_token)} токенов")
    extended = inventory.extend_vocab(base_id_to_token)
    extend_phone_head(phone, extended, base_id_to_token)
    model = MultiTaskCTC(phone, extended)
    model.to(device)
    if freeze_feature_encoder:
        model.phone.freeze_feature_encoder()
    return model.eval()  # как from_pretrained: режим train включается явным вызовом train()


def trainable_parameters(model: MultiTaskCTC, head_lr: float, encoder_lr: float) -> list[dict[str, Any]]:
    """Две группы для AdamW: головы и энкодер (свёрточный экстрактор признаков заморожен)."""
    heads, encoder = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        (heads if name.startswith(("phone.lm_head.", "letter_head.")) else encoder).append(parameter)
    return [{"params": heads, "lr": head_lr}, {"params": encoder, "lr": encoder_lr}]


def save_checkpoint(path: str | Path, model: MultiTaskCTC, optimizer: torch.optim.Optimizer | None = None, step: int = 0, meta: dict | None = None) -> None:
    """Атомарно: во временный файл, затем переименование."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"model": model.state_dict(), "step": int(step), "meta": meta or {}}
    if optimizer is not None:
        data["optimizer"] = optimizer.state_dict()
    temporary = path.with_suffix(path.suffix + ".part")
    torch.save(data, temporary)
    temporary.replace(path)


def expand_head_state(state: dict[str, torch.Tensor], model: MultiTaskCTC) -> dict[str, torch.Tensor]:
    """Дополнить строки телефонной головы чекпоинта с меньшим словарём.

    Словарь расширяется только в конец, а ударный токен — копия своего базового:
    строки нового ударного токена берутся из строки базовой гласной **чекпоинта**
    (не случайной инициализации). Так чекпоинт с меньшим словарём расширяется до
    текущего без потери обученных весов; остальные тензоры обязаны совпасть по форме.
    """
    key, bias_key = "phone.lm_head.weight", "phone.lm_head.bias"
    if key not in state:
        return state
    saved = state[key]
    current = model.state_dict()[key]
    if saved.shape[0] == current.shape[0]:
        return state
    if saved.shape[0] > current.shape[0] or saved.shape[1] != current.shape[1]:
        raise ValueError(f"Голова чекпоинта {tuple(saved.shape)} не расширяется до {tuple(current.shape)}")
    tokens = model.extended_id_to_token
    ids = inventory.token_ids(tokens)
    expanded = saved.new_empty((current.shape[0], *saved.shape[1:]))
    expanded[: saved.shape[0]].copy_(saved)
    for index in range(saved.shape[0], current.shape[0]):
        token = tokens.get(index)
        bare = inventory.base_form(token) if token else None
        if token is None or not inventory.is_stressed(token) or bare not in ids or ids[bare] >= saved.shape[0]:
            raise ValueError(f"Новый токен {token!r} не является ударной версией базовой гласной чекпоинта")
        expanded[index] = saved[ids[bare]]
    result = dict(state)
    result[key] = expanded
    if bias_key in state:
        saved_bias = state[bias_key]
        current_bias = model.state_dict()[bias_key]
        if saved_bias.shape != current_bias.shape:
            expanded_bias = saved_bias.new_empty((current_bias.shape[0],))
            expanded_bias[: saved_bias.shape[0]].copy_(saved_bias)
            for index in range(saved_bias.shape[0], current_bias.shape[0]):
                expanded_bias[index] = saved_bias[ids[inventory.base_form(tokens[index])]]
            result[bias_key] = expanded_bias
    return result


def load_checkpoint(path: str | Path, model: MultiTaskCTC, optimizer: torch.optim.Optimizer | None = None) -> tuple[int, dict]:
    data = torch.load(Path(path), map_location="cpu", weights_only=True)
    state = data["model"]
    saved_rows = state["phone.lm_head.weight"].shape[0] if "phone.lm_head.weight" in state else None
    current_rows = model.phone.lm_head.out_features
    expanded = saved_rows is not None and saved_rows != current_rows
    if expanded and optimizer is not None:
        raise ValueError("Чекпоинт с другим словарём нельзя продолжить: состояние оптимизатора относится к старым строкам головы")
    model.load_state_dict(expand_head_state(state, model))
    if optimizer is not None:
        optimizer.load_state_dict(data["optimizer"])
    return int(data["step"]), dict(data.get("meta") or {})


def export_phone_model(model: MultiTaskCTC, directory: str | Path, source_dir: str | Path, meta: dict | None = None) -> dict[str, Any]:
    """Выгрузить телефонную модель как каталог transformers + буквенную голову и метаданные рядом."""
    directory, source_dir = Path(directory), Path(source_dir)
    directory.mkdir(parents=True, exist_ok=True)
    extended = model.extended_id_to_token
    base = load_vocab(source_dir)
    phone = copy.deepcopy(model.phone).to("cpu").eval()
    phone.config.vocab_size = len(extended)
    phone.save_pretrained(directory, safe_serialization=True)
    source_vocab = json.loads((source_dir / "vocab.json").read_text(encoding="utf-8")) if (source_dir / "vocab.json").exists() else {}
    new_tokens = {token: index for index, token in extended.items() if index >= len(base)}
    (directory / "vocab.json").write_text(json.dumps({**source_vocab, **new_tokens}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for name in COPIED_FILES:
        if (source_dir / name).exists():
            shutil.copy2(source_dir / name, directory / name)
    if (source_dir / "tokenizer_config.json").exists():
        config = json.loads((source_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
        decoder = config.setdefault("added_tokens_decoder", {})
        for token, index in new_tokens.items():
            decoder[str(index)] = {"content": token, "lstrip": True, "normalized": False, "rstrip": True, "single_word": False, "special": False}
        (directory / "tokenizer_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    letter_vocab = inventory.letter_vocab()
    torch.save(
        {
            "weight": model.letter_head.weight.detach().to("cpu"),
            "bias": model.letter_head.bias.detach().to("cpu"),
            "vocab": {token: index for index, token in letter_vocab.items()},
            "blank": model.letter_blank,
        },
        directory / LETTER_FILE,
    )
    stress_meta = {
        "base_model": source_dir.name,
        "vocab_size": len(extended),
        "phone_blank": model.phone_blank,
        "extended_tokens": [token for token, _ in sorted(new_tokens.items(), key=lambda pair: pair[1])],
        "letter_vocab": {token: index for index, token in letter_vocab.items()},
        "letter_blank": model.letter_blank,
        "train": meta or {},
    }
    (directory / META_FILE).write_text(json.dumps(stress_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return stress_meta


def load_letter_head(directory: str | Path) -> dict[str, Any]:
    return torch.load(Path(directory) / LETTER_FILE, map_location="cpu", weights_only=True)


def load_exported(directory: str | Path, device: str = "cpu") -> MultiTaskCTC:
    """Каталог из :func:`export_phone_model` → модель в режиме eval (для оценки и инференса)."""
    directory = Path(directory)
    id_to_token = load_vocab(directory)
    phone = Wav2Vec2ForCTC.from_pretrained(directory, local_files_only=True)
    if phone.config.vocab_size != len(id_to_token):
        raise ValueError(f"config.vocab_size={phone.config.vocab_size} не совпадает со словарём из {len(id_to_token)} токенов")
    model = MultiTaskCTC(phone, id_to_token)
    head = load_letter_head(directory)
    with torch.no_grad():
        model.letter_head.weight.copy_(head["weight"])
        model.letter_head.bias.copy_(head["bias"])
    return model.to(device).eval()
