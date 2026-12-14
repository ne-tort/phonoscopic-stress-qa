"""Вероятностный выход: постериоры телефонов, GOP, ударение и градуированный вердикт.

Ничего не бинаризуется до калибровки. Каждый телефон получает распределение
вероятностей, ``gop_raw``, энтропию, margin и ``stress_score``; итоговый статус
без калибровочного файла — ``UNKNOWN``, но рядом лежат сырые числа, чтобы
клиент мог показать «60/40» и «где послушать», а не только PASS/FAIL.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from stress_audio_qa.mobile.cache import Alignment, align_targets
from stress_audio_qa.mobile.config import ModelConfig, load_config

BLANK_ID = 90
FRAME_MS = 40.0  # subsampling 4; для subsampling 2 используйте frame_ms_for(2)


def frame_ms_for(subsampling: int) -> float:
    """Длительность кадра студента: 10 мс мел × subsampling.

    ``subsampling: 4`` — 40 мс, ``2`` — 20 мс. Ошибка в этом
    числе сдвигает все таймкоды вдвое, поэтому его нельзя писать «по памяти».
    """
    if subsampling not in (2, 4):
        raise ValueError("subsampling: 2 | 4")
    return 10.0 * subsampling


@dataclass(frozen=True)
class Calibration:
    fine_temperature: float = 1.0
    stress_temperature: float = 1.0
    good_posterior: float = 0.7
    bad_posterior: float = 0.4
    stress_threshold: float = 0.5

    @classmethod
    def load(cls, path: str | Path | None) -> "Calibration":
        if path is None:
            return cls()
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        allowed = set(cls.__dataclass_fields__)
        unknown = set(raw) - allowed
        if unknown:
            raise ValueError(f"Неизвестные поля калибровки: {sorted(unknown)}")
        return cls(**raw)


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    if temperature <= 0:
        raise ValueError("temperature должна быть положительной")
    values = np.asarray(logits, dtype=np.float64) / temperature
    values = values - values.max(axis=-1, keepdims=True)
    probabilities = np.exp(values)
    return probabilities / probabilities.sum(axis=-1, keepdims=True)


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(values, dtype=np.float64)))


def greedy_tokens(posteriors: np.ndarray, blank_id: int = BLANK_ID) -> list[int]:
    best = posteriors.argmax(axis=1).tolist()
    result, previous = [], None
    for token in best:
        if token != previous and token != blank_id:
            result.append(int(token))
        previous = token
    return result


def _alignment(log_probs: np.ndarray, tokens: Sequence[int]) -> tuple[list[tuple[int, int]] | None, float]:
    try:
        result: Alignment = align_targets(log_probs, tokens)
        return result.spans, result.coverage
    except ValueError:
        return None, 0.0


def phone_evidence(
    posteriors: np.ndarray,
    log_probs: np.ndarray,
    spans: Sequence[tuple[int, int]],
    tokens: Sequence[int],
    stress_probabilities: np.ndarray,
    stress_labels: Sequence[int],
    frame_ms: float = FRAME_MS,
) -> list[dict[str, Any]]:
    """Свидетельства по каждому ожидаемому телефону; интервалы — кадры студента.

    ``frame_ms`` — длительность кадра студента: 40 мс при subsampling 4, 20 мс при 2.
    """
    result = []
    for (start, end), token, label in zip(spans, tokens, stress_labels):
        block = posteriors[start:end]
        log_block = log_probs[start:end]
        if len(block) == 0:
            continue
        expected = float(block[:, token].mean())
        top_per_frame = block.max(axis=1)
        top_id = int(block.mean(axis=0).argmax())
        top_probability = float(top_per_frame.mean())
        log_max = log_block.max(axis=1)
        gop = float((log_block[:, token] - log_max).mean())
        entropy = float((-(block * np.log(np.maximum(block, 1e-12))).sum(axis=1)).mean())
        sorted_block = np.sort(block, axis=1)
        margin = float((sorted_block[:, -1] - sorted_block[:, -2]).mean()) if block.shape[1] > 1 else 0.0
        stress = None
        if label >= 0:
            values = sigmoid(stress_probabilities[start:end])
            stress = {
                "score": float(values.mean()),
                "std": float(values.std()),
                "expected": int(label),
                "predicted": int(values.mean() >= 0.5),
                "uncertainty": float(-(values.mean() * np.log(max(values.mean(), 1e-8)) + (1 - values.mean()) * np.log(max(1 - values.mean(), 1e-8)))),
            }
        result.append({
            "token_id": int(token),
            "start_ms": round(start * frame_ms, 1),
            "end_ms": round(end * frame_ms, 1),
            "frames": int(end - start),
            "posterior": round(expected, 6),
            "posterior_std": round(float(block[:, token].std()), 6),
            "top1_id": top_id,
            "top1_probability": round(top_probability, 6),
            "gop_raw": round(gop, 6),
            "entropy": round(entropy, 6),
            "margin": round(margin, 6),
            "stress": stress,
        })
    return result


def utterance_analysis(
    fine_logits: np.ndarray,
    stress_logits: np.ndarray,
    tokens: Sequence[int],
    stress_labels: Sequence[int] | None = None,
    calibration: Calibration | None = None,
    id_to_token: dict[int, str] | None = None,
    frame_ms: float = FRAME_MS,
) -> dict[str, Any]:
    """Полный разбор одной реплики: постериоры, выравнивание, GOP, ударение, вердикт.

    ``fine_logits`` — ``[T, 91]``, ``stress_logits`` — ``[T]`` или ``[T, 1]``.
    Если выравнивание не удалось, ``phones`` пуст, а ``alignment`` = None:
    это честный UNKNOWN, а не пустой PASS.
    """
    calibration = calibration or Calibration()
    logits = np.asarray(fine_logits, dtype=np.float32)
    stress_values = np.asarray(stress_logits, dtype=np.float32).reshape(-1)
    posteriors = softmax(logits, calibration.fine_temperature)
    log_probs = np.log(np.maximum(posteriors, 1e-12))
    spans, coverage = _alignment(log_probs, tokens)
    evidence = []
    if spans is not None:
        evidence = phone_evidence(
            posteriors, log_probs, spans, tokens, stress_values, stress_labels or [], frame_ms=frame_ms,
        )
    if id_to_token:
        for item in evidence:
            item["token"] = id_to_token.get(item["token_id"], f"[ID:{item['token_id']}]")
            if item.get("top1_id") is not None:
                item["top1"] = id_to_token.get(item["top1_id"], f"[ID:{item['top1_id']}]")
    posteriors_of_expected = [item["posterior"] for item in evidence]
    gops = [item["gop_raw"] for item in evidence]
    entropies = [item["entropy"] for item in evidence]
    overall = {
        "phones": len(evidence),
        "coverage": round(coverage, 6),
        "posterior_mean": round(float(np.mean(posteriors_of_expected)), 6) if evidence else None,
        "gop_raw_mean": round(float(np.mean(gops)), 6) if evidence else None,
        "entropy_mean": round(float(np.mean(entropies)), 6) if evidence else None,
    }
    if not evidence:
        verdict = {"status": "UNKNOWN", "reason": "alignment_failed"}
    else:
        good = sum(1 for item in evidence if item["posterior"] >= calibration.good_posterior)
        bad = sum(1 for item in evidence if item["posterior"] <= calibration.bad_posterior)
        if bad / len(evidence) > 0.5:
            status = "FAIL"
        elif good / len(evidence) >= 0.8:
            status = "PASS"
        else:
            status = "UNKNOWN"
        verdict = {
            "status": status,
            "reason": "calibrated" if calibration.fine_temperature != 1.0 else "provisional_thresholds",
            "good_fraction": round(good / len(evidence), 6),
            "bad_fraction": round(bad / len(evidence), 6),
            "calibrated": calibration.fine_temperature != 1.0,
        }
    return {
        "posteriors": posteriors,
        "log_probs": log_probs,
        "phones": evidence,
        "overall": overall,
        "verdict": verdict,
        "free_tokens": greedy_tokens(posteriors),
        "stress_scores": sigmoid(stress_values),
    }


def load_checkpoint(path: str | Path, config: ModelConfig, device: str = "auto") -> torch.nn.Module:
    from stress_audio_qa.mobile.model import build_model

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(config).to(device)
    data = torch.load(path, map_location=device, weights_only=False)
    state = data.get("model", data)
    model.load_state_dict(state)
    model.eval()
    return model


def infer_mel(
    model: torch.nn.Module,
    mel: np.ndarray,
    global_mean: np.ndarray | None = None,
    global_std: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Сырой log-mel ``[T, 80]`` (10 мс) → fine logits ``[T', 91]`` и stress logits ``[T']``.

    CMVN — как в ``data.collate``: по реплике, если кадров не меньше 50, иначе
    по переданным глобальным статистикам. Модель — в режиме eval.
    """
    values = np.asarray(mel, dtype=np.float32)
    if values.ndim != 2 or values.shape[0] == 0:
        raise ValueError("mel должен быть непустым [frames, mels]")
    if values.shape[0] >= 50 or global_mean is None:
        mean = values.mean(axis=0)
        std = values.std(axis=0) + 1e-5
    else:
        mean = np.asarray(global_mean, dtype=np.float32)
        std = np.asarray(global_std, dtype=np.float32)
    normalized = ((values - mean) / std).astype(np.float32)
    device = next(model.parameters()).device
    tensor = torch.from_numpy(normalized[None]).to(device)
    with torch.no_grad():
        output = model(tensor, torch.tensor([len(values)], dtype=torch.long, device=device))
    return (
        output.fine_logits[0].float().cpu().numpy(),
        output.stress_logits[0].squeeze(-1).float().cpu().numpy(),
    )


def load_for_inference(checkpoint: str | Path, config_path: str | Path, device: str = "auto") -> tuple[torch.nn.Module, ModelConfig]:
    config = load_config(config_path)
    return load_checkpoint(checkpoint, config, device), config
