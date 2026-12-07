"""Общие фикстуры тестов: крошечная ``Wav2Vec2ForCTC`` с раскладкой файлов Phonoscopic и случайный сигнал."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

BASE_VOCAB = {"a": 0, "b": 1, "o": 2, "|": 3, "[UNK]": 4, "[PAD]": 5}
PROCESSOR_CONFIG = {
    "feature_extractor": {
        "do_normalize": True,
        "feature_extractor_type": "Wav2Vec2FeatureExtractor",
        "feature_size": 1,
        "padding_side": "right",
        "padding_value": 0.0,
        "return_attention_mask": False,
        "sampling_rate": 16000,
    },
    "processor_class": "Wav2Vec2Processor",
}


def added_token(content: str, special: bool = False) -> dict:
    return {"content": content, "lstrip": not special, "normalized": False, "rstrip": not special, "single_word": False, "special": special}


def tiny_base(root: Path) -> Path:
    """Крошечная модель с раскладкой файлов Phonoscopic: словарь без <s>/</s>, они — в added_tokens и декодере."""
    import torch
    from transformers import Wav2Vec2Config, Wav2Vec2ForCTC

    config = Wav2Vec2Config(
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=32,
        conv_dim=(16, 16, 16, 16, 16),
        conv_stride=(5, 2, 2, 2, 2),
        conv_kernel=(10, 3, 3, 3, 3),
        feat_extract_norm="layer",
        vocab_size=8,  # как у Phonoscopic: словарь (0–5, blank = [PAD]) + <s>/</s> в added_tokens
        pad_token_id=5,
        apply_spec_augment=False,
        layerdrop=0.0,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        feat_proj_dropout=0.0,
    )
    directory = root / "tiny-base"
    torch.manual_seed(0)
    Wav2Vec2ForCTC(config).save_pretrained(directory)
    (directory / "vocab.json").write_text(json.dumps(BASE_VOCAB), encoding="utf-8")
    (directory / "added_tokens.json").write_text(json.dumps({"<s>": 6, "</s>": 7}), encoding="utf-8")
    (directory / "processor_config.json").write_text(json.dumps(PROCESSOR_CONFIG), encoding="utf-8")
    (directory / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "Wav2Vec2CTCTokenizer",
                "unk_token": "[UNK]",
                "pad_token": "[PAD]",
                "bos_token": "<s>",
                "eos_token": "</s>",
                "word_delimiter_token": "|",
                "added_tokens_decoder": {"6": added_token("<s>", special=True), "7": added_token("</s>", special=True)},
            }
        ),
        encoding="utf-8",
    )
    return directory


def wave(samples: int = 4000, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=samples).astype(np.float32) * 0.1
