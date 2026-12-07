"""Тесты расширенной модели: эквивалентность инициализации, обучение обеих голов, чекпоинт, экспорт.

На крошечной случайной ``Wav2Vec2Config`` (2 слоя, hidden 16) — без загрузки весов Phonoscopic.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from stress_audio_qa import inventory, model_ext  # noqa: E402
from stress_audio_qa.inference import batch_log_probs, greedy_tokens, load_ctc_model, load_vocab, normalize  # noqa: E402
from tiny_model import tiny_base, wave  # noqa: E402


class ModelExtTest(unittest.TestCase):
    def setUp(self):
        import torch

        self.torch = torch
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.base = tiny_base(self.root)
        self.base_id_to_token = load_vocab(self.base)  # 8 токенов: словарь + <s>/</s>
        self.extended = inventory.extend_vocab(self.base_id_to_token)
        self.letter_ids = inventory.token_ids(inventory.letter_vocab())

    def tearDown(self):
        self._tmp.cleanup()

    def test_extended_head_starts_equivalent_to_base(self):
        torch = self.torch
        model = model_ext.build_multitask(self.base, device="cpu")
        self.assertFalse(model.training)  # from_pretrained возвращает eval; обёртка обязана быть в том же режиме
        reference = load_ctc_model(self.base, device="cpu")
        audio = torch.from_numpy(normalize(wave()))[None]
        with torch.no_grad():
            logits = model(input_values=audio)["phone_logits"][0]
            base_logits = reference.model(input_values=audio).logits[0]
        self.assertEqual(tuple(logits.shape), (reference.frame_lengths([audio.shape[1]])[0], 10))
        # Логиты базовых токенов не меняются; ударный токен стартует с логита своей гласной
        # (вероятность гласной делится пополам — «эквивалентности вероятностей» нет и быть не может).
        torch.testing.assert_close(logits[:, :8], base_logits, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(logits[:, 8], base_logits[:, 0])
        torch.testing.assert_close(logits[:, 9], base_logits[:, 2])
        # Greedy после снятия знаков ударения — как у базовой модели; какой из двойников выберет
        # argmax на реальных весах, решает float-шум, поэтому тест сравнивает именно stripped-вывод.
        log_probs = torch.log_softmax(logits, dim=-1).numpy()
        stripped = [inventory.base_form(self.extended[index]) for index in greedy_tokens(log_probs, blank_id=5)]
        self.assertEqual(stripped, [self.base_id_to_token[index] for index in greedy_tokens(batch_log_probs(reference, [wave()])[0], blank_id=5)])
        self.assertEqual(model.phone.config.vocab_size, 10)
        self.assertEqual(model.letter_head.out_features, 44)

    def test_training_moves_both_heads(self):
        torch = self.torch
        model = model_ext.build_multitask(self.base, device="cpu")
        model.train()
        audio = torch.from_numpy(normalize(wave()))[None]
        extended_ids = inventory.token_ids(self.extended)

        def target_id(index: int) -> int:
            token = self.extended[index]
            return extended_ids[inventory.stressed(token)] if token in inventory.FULL_VOWELS else index

        with torch.no_grad():
            greedy = greedy_tokens(torch.log_softmax(model(input_values=audio)["phone_logits"][0], dim=-1).numpy(), blank_id=5)
        # Цель — собственный greedy-вывод, где гласные помечены ударением.
        phone = [target_id(index) for index in greedy]
        letter = [self.letter_ids[token] for token in ("а́", "|", "б", "о́", "|", "о")]
        optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)
        frames = model.frame_lengths([audio.shape[1]])
        losses = []
        for _ in range(80):
            optimizer.zero_grad()
            outputs = model(
                input_values=audio,
                frame_lengths=frames,
                phone_labels=torch.tensor([phone]),
                phone_lengths=torch.tensor([len(phone)]),
                letter_labels=torch.tensor([letter]),
                letter_lengths=torch.tensor([len(letter)]),
            )
            outputs["loss"].backward()
            optimizer.step()
            losses.append((outputs["phone_loss"].item(), outputs["letter_loss"].item()))
        self.assertLess(losses[-1][0], losses[0][0] - 0.3, f"phone: {losses[0]} → {losses[-1]}")
        self.assertLess(losses[-1][1], losses[0][1] - 0.3, f"letter: {losses[0]} → {losses[-1]}")
        # Голова букв обучилась, а телефоны — нет: градиент течёт только в letter_head.
        for name, parameter in model.named_parameters():
            parameter.grad = None
        model(input_values=audio, frame_lengths=frames, letter_labels=torch.tensor([letter]), letter_lengths=torch.tensor([len(letter)]))["loss"].backward()
        self.assertIsNone(model.phone.lm_head.weight.grad)
        self.assertIsNotNone(model.letter_head.weight.grad)

    def test_unweighted_phone_loss_matches_mean_reduction(self):
        torch = self.torch
        model = model_ext.build_multitask(self.base, device="cpu")
        model.eval()
        audio = torch.from_numpy(normalize(wave()))[None]
        frames = model.frame_lengths([audio.shape[1]])
        labels = torch.tensor([[3, 3, 2]])
        lengths = torch.tensor([3])
        with torch.no_grad():
            logits = model(input_values=audio, frame_lengths=frames)["phone_logits"]
            reference = torch.nn.functional.ctc_loss(
                torch.log_softmax(logits.float(), dim=-1).transpose(0, 1),
                labels,
                input_lengths=frames,
                target_lengths=lengths,
                blank=model.phone_blank,
                reduction="mean",
            )
            actual = model(input_values=audio, frame_lengths=frames, phone_labels=labels, phone_lengths=lengths)["phone_loss"]
        torch.testing.assert_close(actual, reference)

    def test_weighted_phone_loss_is_weighted_mean_of_samples(self):
        torch = self.torch
        model = model_ext.build_multitask(self.base, device="cpu")
        model.eval()
        audio = torch.from_numpy(np.stack([normalize(wave()), normalize(wave(seed=1))]))
        frames = model.frame_lengths([audio.shape[1], audio.shape[1]])
        labels = torch.tensor([[3, 3, 2], [2, 2, 0]])
        lengths = torch.tensor([3, 2])
        with torch.no_grad():
            together = model(
                input_values=audio,
                frame_lengths=frames,
                phone_labels=labels,
                phone_lengths=lengths,
                phone_weights=torch.tensor([1.0, 3.0]),
            )["phone_loss"]
            first = model(input_values=audio[:1], frame_lengths=frames[:1], phone_labels=labels[:1], phone_lengths=lengths[:1])["phone_loss"]
            second = model(input_values=audio[1:], frame_lengths=frames[1:], phone_labels=labels[1:], phone_lengths=lengths[1:])["phone_loss"]
            excluded = model(
                input_values=audio,
                frame_lengths=frames,
                phone_labels=labels,
                phone_lengths=lengths,
                phone_weights=torch.tensor([1.0, 0.0]),
            )["phone_loss"]
        torch.testing.assert_close(together, (first + 3 * second) / 4)
        torch.testing.assert_close(excluded, first)

    def test_negative_phone_weight_rejected(self):
        torch = self.torch
        model = model_ext.build_multitask(self.base, device="cpu")
        audio = torch.from_numpy(normalize(wave()))[None]
        frames = model.frame_lengths([audio.shape[1]])
        with self.assertRaises(ValueError):
            model(
                input_values=audio,
                frame_lengths=frames,
                phone_labels=torch.tensor([[3, 3, 2]]),
                phone_lengths=torch.tensor([3]),
                phone_weights=torch.tensor([-1.0]),
            )

    def test_items_without_phone_target_do_not_affect_phone_loss(self):
        torch = self.torch
        model = model_ext.build_multitask(self.base, device="cpu")
        model.eval()
        audio = torch.from_numpy(np.stack([normalize(wave()), normalize(wave(seed=1))]))
        frames = model.frame_lengths([audio.shape[1], audio.shape[1]])
        labels = torch.tensor([[3, 3], [0, 0]])  # вторая реплика без телефонной цели
        with torch.no_grad():
            both = model(input_values=audio, frame_lengths=frames, phone_labels=labels, phone_lengths=torch.tensor([2, 0]))  # цель [3, 3]: два одинаковых токена, между ними blank
            only = model(input_values=audio[:1], frame_lengths=frames[:1], phone_labels=labels[:1], phone_lengths=torch.tensor([2]))
            missing = model(input_values=audio, frame_lengths=frames)
        torch.testing.assert_close(both["phone_loss"], only["phone_loss"])
        self.assertTrue(torch.isfinite(both["phone_loss"]))
        self.assertIsNone(missing["phone_loss"])
        self.assertIsNone(missing["loss"])

    def test_batch_without_letter_target_has_no_letter_loss(self):
        torch = self.torch
        model = model_ext.build_multitask(self.base, device="cpu")
        audio = torch.from_numpy(normalize(wave()))[None]
        frames = model.frame_lengths([audio.shape[1]])
        outputs = model(input_values=audio, frame_lengths=frames, phone_labels=torch.tensor([[3, 0]]), phone_lengths=torch.tensor([2]), letter_labels=torch.zeros((1, 1), dtype=torch.long), letter_lengths=torch.tensor([0]))
        self.assertIsNone(outputs["letter_loss"])
        torch.testing.assert_close(outputs["loss"], outputs["phone_loss"])

    def test_letter_weight_scales_only_letter_part(self):
        torch = self.torch
        model = model_ext.build_multitask(self.base, device="cpu")
        audio = torch.from_numpy(normalize(wave()))[None]
        frames = model.frame_lengths([audio.shape[1]])
        labels = torch.tensor([[3, 0]])
        outputs = model(input_values=audio, frame_lengths=frames, phone_labels=labels, phone_lengths=torch.tensor([2]), letter_labels=labels, letter_lengths=torch.tensor([2]), letter_weight=0.5)
        torch.testing.assert_close(outputs["loss"], outputs["phone_loss"] + 0.5 * outputs["letter_loss"])

    def test_checkpoint_with_old_head_expands_from_base_rows(self):
        # Старый чекпоинт без ударных токенов-редукций: строки новых токенов берутся
        # из строк базовых гласных чекпоинта, а не из случайной инициализации.
        torch = self.torch
        model = model_ext.build_multitask(self.base, device="cpu")
        state = dict(model.state_dict())
        old = dict(state)
        old["phone.lm_head.weight"] = state["phone.lm_head.weight"][:8].clone()
        old["phone.lm_head.bias"] = state["phone.lm_head.bias"][:8].clone()
        path = self.root / "old.pt"
        torch.save({"model": old, "step": 7, "meta": {}}, path)
        restored = model_ext.build_multitask(self.base, device="cpu")
        step, _ = model_ext.load_checkpoint(path, restored, optimizer=None)
        self.assertEqual(step, 7)
        self.assertEqual(restored.phone.lm_head.out_features, 10)
        torch.testing.assert_close(restored.phone.lm_head.weight[8], state["phone.lm_head.weight"][0])
        torch.testing.assert_close(restored.phone.lm_head.weight[9], state["phone.lm_head.weight"][2])
        torch.testing.assert_close(restored.phone.lm_head.bias[8], state["phone.lm_head.bias"][0])

    def test_checkpoint_roundtrip_and_export(self):
        torch = self.torch
        model = model_ext.build_multitask(self.base, device="cpu")
        model.train()
        audio = torch.from_numpy(normalize(wave()))[None]
        labels = torch.tensor([[3, 3]])
        frames = model.frame_lengths([audio.shape[1]])
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
        for _ in range(5):
            optimizer.zero_grad()
            outputs = model(input_values=audio, frame_lengths=frames, phone_labels=labels, phone_lengths=torch.tensor([2]), letter_labels=labels, letter_lengths=torch.tensor([2]))
            outputs["loss"].backward()
            optimizer.step()
        path = self.root / "checkpoint.pt"
        model_ext.save_checkpoint(path, model, optimizer=optimizer, step=5, meta={"seed": 1})
        restored = model_ext.build_multitask(self.base, device="cpu")
        restored_optimizer = torch.optim.Adam(restored.parameters(), lr=1e-2)
        loaded_step, loaded_meta = model_ext.load_checkpoint(path, restored, optimizer=restored_optimizer)
        self.assertEqual((loaded_step, loaded_meta), (5, {"seed": 1}))
        self.assertEqual(len(restored_optimizer.state), len(optimizer.state))
        self.assertGreater(len(restored_optimizer.state), 0)  # состояние оптимизатора восстановлено, а не пустое
        model.eval()
        restored.eval()
        with torch.no_grad():
            before = model(input_values=audio)
            after = restored(input_values=audio)
        torch.testing.assert_close(before["phone_logits"], after["phone_logits"], rtol=0, atol=0)
        torch.testing.assert_close(before["letter_logits"], after["letter_logits"], rtol=0, atol=0)

        exported = self.root / "exported"
        model_ext.export_phone_model(model, exported, source_dir=self.base, meta={"seed": 1})
        loaded = load_ctc_model(exported, device="cpu")
        self.assertEqual(loaded.vocab_size, 10)
        self.assertEqual(loaded.blank_id, 5)
        self.assertEqual(loaded.id_to_token, self.extended)
        exported_log_probs = batch_log_probs(loaded, [wave()])[0]
        with torch.no_grad():
            own = torch.log_softmax(model(input_values=torch.from_numpy(normalize(wave()))[None])["phone_logits"][0], dim=-1).numpy()
        np.testing.assert_allclose(exported_log_probs, own, rtol=1e-4, atol=1e-5)
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(exported, local_files_only=True)
        self.assertEqual(len(processor.tokenizer), 10)
        # Токены — «гласная + U+0301» (не precomposed): проверка через конструктор, без литералов.
        self.assertEqual(processor.tokenizer.convert_ids_to_tokens([8, 9]), [inventory.stressed("a"), inventory.stressed("o")])
        # decode у CTC-токенайзера склеивает токены (пробел — только «|»)
        self.assertEqual(processor.tokenizer.decode([8, 1, 9]), f"{inventory.stressed('a')}b{inventory.stressed('o')}")
        meta = json.loads((exported / "stress_meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["letter_vocab"]["а́"], self.letter_ids["а́"])
        self.assertEqual(meta["train"], {"seed": 1})
        self.assertEqual(meta["extended_tokens"], [inventory.stressed("a"), inventory.stressed("o")])
        head = model_ext.load_letter_head(exported)
        self.assertEqual(head["blank"], inventory.letter_blank_id())
        torch.testing.assert_close(head["weight"], model.letter_head.weight)


if __name__ == "__main__":
    unittest.main()
