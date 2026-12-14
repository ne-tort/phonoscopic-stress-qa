# Вендоренный G2P: происхождение и правки

Источник: [nsu-ai/russian_g2p](https://github.com/nsu-ai/russian_g2p),
commit `20305523bfe4ccb632c7538e9a5e925bde54b52e`. Лицензия — MIT
(`LICENSE` в этой папке, Copyright 2018 NSU-AI).

Скопировано:

- `Grapheme2Phoneme.py` — правила письмо→фонема;
- `RulesForGraphemes.py` — таблицы правил;
- `modes/` — режимы `Modern`, `Classic`, `Phonetics`;
- `data/Phonetic_Exclusions.txt` — исключения;
- `LICENSE`.

Не скопированы `Accentor`, `Transcription`, `Preprocessor`: ударение берётся
из текста, а не предсказывается.

Правки при вендоринге: абсолютные импорты заменены на относительные, чтобы
пакет работал внутри `stress_audio_qa.mobile.g2p_vendor` без установки.
Файлы правил и данных не изменялись.

Обёртка `../oov_g2p.py` переводит внутренние токены G2P в инвентарь учителя
(91 телефон), добавляет `+` после гласных для полных/редуцированных вариантов
и возвращает позицию ударной гласной.

Обновление: сверить upstream-коммит, скопировать перечисленные файлы,
повторить замену импортов и прогнать
`python -X utf8 -m unittest discover -s tests -p "test_mobile_oov_g2p.py"`.
