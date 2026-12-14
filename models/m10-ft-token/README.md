# Модель `m10-ft-token`

Каталог содержит конфиг модели. Остальные артефакты (чекпойнт, лексикон,
словарь и `manifest.json`) в git не входят — их скачивает и проверяет
`scripts/download-model.py`:

```bash
python scripts/download-model.py --model m10
```

| Файл | Содержимое |
|---|---|
| `config.yaml` | Архитектура: 80-мел фронтенд, Conformer 8×320, subsampling 2, CTC-голова 91 токен, stress-голова |
| `best.pt` | Чекпойнт, 76 294 445 байт |
| `pronunciation-lexicon.jsonl` | Лексикон произношения, 97 541 словоформа с вариантами и ударением |
| `teacher/vocab.json`, `teacher/added_tokens.json` | Словарь учителя: инвентарь телефонов (модель использует базовые 91 токен) |
| `manifest.json` | Размеры и SHA256 перечисленных файлов |

Архитектура, данные, результаты и ограничения — [model-card-m10.md](../../docs/model-card-m10.md).
Лицензия весов и лексикона — CC BY-NC 4.0, см. [LICENSE-MODEL.txt](../../LICENSE-MODEL.txt).
