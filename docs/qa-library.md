# QA произнесения: метаданные и строгая проверка

Прототип библиотеки `stress_audio_qa.qa` и CLI `tools/qa_audio.py`. На вход — аудио и
ожидаемый текст, на выход — JSON `audio-qa/1` с таймкодами слов, букв, телефонов,
гласных и слогов, паузами, решениями об ударении и вердиктом `PASS`/`FAIL`/`UNKNOWN`.
Критерии одинаковы для синтеза и живой речи: `meta.source` нигде не читается.

Это не production-сервис: библиотека работает поверх локальной модели `MultiTaskCTC`.
Схема фиксирована, но API и критерии — прототип, а не обещание акустической истины.

## Что проверяется

1. **Слова.** Свободное greedy-декодирование буквенной головы сравнивается с ожидаемыми
   словами после lower-case и снятия меток ударения. Замена хотя бы одной буквы —
   `substituted`, а не «похоже». Пропуск, лишнее слово и замена — `FAIL`.
2. **Границы.** Склейка двух ожидаемых слов в одно (`boundary_merged`) и разрез одного
   слова на два (`boundary_split`) при точном совпадении букв — `PASS` с предупреждением:
   это разница токенизации дефиса/пробела, а не искажение произнесения.
3. **Гласные.** Жёстко проверяется наличие хотя бы одного гласного телефона в слове и
   пара «ударная гласная буква ↔ гласный телефон». Пропажа безударной гласной — нормальная
   редукция: предупреждение, не `FAIL`.
4. **Ударение.** Только для exact-слов с известной ожидаемой позицией и ≥2 гласными:
   обе головы (телефонная и буквенная) должны дать одно и то же решение. Совпали с
   ожиданием — `PASS`, обе дали другую позицию — `FAIL`, отказ или расхождение голов —
   `UNKNOWN`. Это согласие двух голов, а не калиброванная вероятность:
   `basis="both_heads_agree"`, `calibrated=false`.
5. **Согласные.** В v1 проверка мягкая и экспериментальная: семейство телефона сравнивается
   с буквой, `ok`/`mismatch`/`missing` попадают в отчёт, но общий вердикт не гейтят — G2P нет.
6. **Паузы и слоги.** Метаданные без вердикта: паузы по энергии самой записи, слоги по
   гласным буквам.

Неподдерживаемые слова (цифры, латиница) получают `unsupported`/`UNKNOWN` и не участвуют
в выравнивании слов. Если других провалов нет, общий вердикт — `UNKNOWN`, а не `PASS`.

## Быстрый старт

```python
from stress_audio_qa.qa import QaEngine, QaItem, QaOptions, dumps, write

engine = QaEngine.load("models/phonoscopic-stress-v3", device="auto")
report = engine.analyze_file("take-17.wav", "Приве́т, мир")
print(report.summary.overall.value)  # PASS / FAIL / UNKNOWN
write(report, "take-17.json")

# 16 кГц mono float32; передискретизация — снаружи
report = engine.analyze_wave(samples, "Приве́т, мир", sample_rate=16_000)

# Пакет: audio — путь к WAV или массив samples
reports = engine.analyze_many([
    QaItem("take-17", "take-17.wav", text, {"source": "drama3"}),
])
```

`QaEngine.load(..., device="auto")` сам выбирает CUDA/CPU до загрузки модели. Ядро без
torch — `engine.analyze_log_probs(phone_lp, letter_lp, duration_ms, text, samples=...)`:
ему можно передать уже посчитанные матрицы `[кадры, классы]` и (необязательно) сигнал
для VAD.

### `QaOptions`

| Поле | По умолчанию | Смысл |
|---|---|---|
| `strip_brackets` | `True` | Вырезать `[…]` и `{…}` вместе с содержимым |
| `min_pause_ms` | `100` | Минимальная длина паузы |
| `silence_below_speech_db` | `30` | Порог тишины ниже медианы речи, дБ |
| `merge_pauses_ms` | `100` | Склеивать разрывы тишины короче этого |
| `max_frames` | `60 000` | Верхний предел кадров; иначе `audio_too_long` |
| `max_viterbi_cells` | `20 000 000` | Предохранитель forced-Viterbi; иначе `too_long` |
| `min_samples` | `400` | Короче — `audio_too_short` |
| `sample_rate` | `16 000` | Частота входа |
| `canonical` | `None` | Таблица канонических телефонов; по умолчанию встроенная |
| `dictionary` | `None` | Объект с `lookup(letters)` для слов без метки (CLI — RUAccent) |

## CLI

Один файл:

```bash
python tools/qa_audio.py \
  --audio take-17.wav --text-file take-17.txt \
  --model models/phonoscopic-stress-v3 \
  --output take-17.json --force
```

Манифест (`audio-qa-manifest/1`):

```json
{
  "schemaVersion": "audio-qa-manifest/1",
  "items": [
    {"id": "take-17", "audio": "audio/take-17.wav", "text": "Я молчал…"},
    {"id": "take-18", "audio": "audio/take-18.wav", "textPath": "texts/take-18.txt"}
  ]
}
```

```bash
python tools/qa_audio.py \
  --manifest qa-manifest.json \
  --model models/phonoscopic-stress-v3 \
  --output qa-reports --force
```

Для manifest `--output` — каталог: `<id>.json` на элемент плюс `summary.json` со сводкой
и ошибками self-check. Без `--force` непустой каталог или существующий файл не
перезаписываются. Пути в манифесте разрешаются относительно самого манифеста.

| Флаг | Назначение |
|---|---|
| `--model` | Каталог экспортированной модели; env `STRESS_QA_MODEL`, по умолчанию v3 |
| `--device` | `auto`/`cuda`/`cpu` |
| `--dictionary` | Каталог RUAccent; словарь загружается только для нужных словоформ |
| `--canonical` | JSON аудита с таблицей `canonical` |
| `--ffmpeg` | Внешний FFmpeg для MP3/других форматов; env `FFMPEG` |
| `--limit` | Первые N элементов манифеста |
| `--keep-brackets` | Не вырезать содержимое `[…]` (считать его речью) |
| `--no-self-check` | Не валидировать структуру; строгий JSON всё равно проверяется |

WAV читается библиотекой. MP3/прочее декодируются внешним FFmpeg во временный WAV
16 кГц mono, временный файл удаляется. Если `ffmpeg` не в `PATH`, путь передаётся
явно: `--ffmpeg /path/to/ffmpeg`.

Коды выхода: `0` — все отчёты `PASS`; `1` — есть `FAIL`; `2` — `FAIL` нет, но есть
`UNKNOWN`; `3` — ошибка входа, модели или self-check.

## Текст и ударение

- `<emphasis>…</emphasis>`: тег вырезается, содержимое остаётся речью;
- `[…]` и `{…}`: вырезаются вместе с содержимым (режиссёрская ремарка/SFX); `--keep-brackets`
  сохраняет содержимое `[…]`;
- слова режутся по небуквенным символам, дефис — граница; цифры и латиница — `foreign`;
- `ё` всегда ударная; явная метка `U+0301` (или `+` перед гласной) сильнее словаря;
- без метки и без `ё` у слова с ≥2 гласными ударение берётся из переданного словаря;
  несколько меток/вариантов или плохая метка — `ambiguous`/`bad_mark`, то есть
  `not_provided`, а не догадка;
- `ё` не складывается с `е`, знаки ударения при сравнении слов снимаются.

## Схема отчёта `audio-qa/1`

Верхний уровень:

| Поле | Содержимое |
|---|---|
| `schemaVersion` | `"audio-qa/1"` |
| `model` | `path`, `device`, `canonical`, `dictionary` |
| `audio` | `durationMs`, `sampleRate`, `decoded`, `path` |
| `text` | `raw`, `cleaned`, `ignoredTags`, `words` (число), `warnings` |
| `timing` | `frames`, `frameMs`, `durationMs`, `forced`, `viterbiScore`, `phoneSegments`, `vad` |
| `words` | Слова и лишние распознанные сегменты, в порядке времени |
| `pauses` | `wordBefore`, `wordAfter`, `startMs`, `endMs`, `durationMs` |
| `summary` | Счётчики, `overall`, `reasons` |
| `warnings` | Общие предупреждения |
| `meta` | Пользовательские данные; CLI добавляет `id` и `sourcePath` |

`timing.vad` — `speechDb`, `silenceThresholdDb`, `windowMs`, `hopMs`; `null`, если сигнал
не передан. `timing.forced` — `ok`, `no_letters`, `unsupported_char`, `too_long` или
`alignment_failed`.

Слово:

| Поле | Содержимое |
|---|---|
| `index` | Индекс ожидаемого слова; `null` у лишнего распознанного |
| `text` | Ожидаемое слово; у лишнего — распознанное |
| `startMs`/`endMs`, `spanSource` | Спан и его источник: `recognized`, `forced`, `boundary`, `none` |
| `pauseBeforeMs`/`pauseAfterMs` | Длительность паузы до/после слова |
| `letters[]` | `token`, `base`, кадры, `startMs`/`endMs`, `firstLp`, `margin`, `acute` |
| `phones[]` | `token`, `base`, `stressed`, кадры, `startMs`/`endMs`, `segmentStartMs`/`segmentEndMs`, `peakMs`, `firstLp`, `margin`, `acute`, `wordIndex` |
| `vowels[]` | Буква, её время, телефон и его время, `phoneMargin`/`phoneAcute`/`phoneFirstLp`/`phoneStressed`, `letterMargin`/`letterAcute`/`letterFirstLp`/`letterStressed`, `expectedStress`, `verdict`, `reason` |
| `syllables[]` | `startMs`/`endMs`, `vowel`, `phone`, `stressed`, `phones` |
| `syllablesComplete` | Совпало ли число слогов с числом гласных букв |
| `match` | `status`, `verdict`, `recognized`, `distance`, `ops`, `warning` |
| `stress` | `expected`, `expectedSource`, `phone`, `letter`, `confidence`, `confidenceKind`, `verdict`, `status`, `basis`, `calibrated` |
| `sound` | `vowelsVerdict`, `consonantsVerdict`, `experimental`, `consonants[]`, `warnings` |
| `warnings` | Предупреждения слова |

`match.status`: `exact`, `substituted`, `missing`, `extra`, `boundary_merged`,
`boundary_split`, `unsupported`, а для отчёта без анализа — статус причины
(`audio_too_short`, `audio_too_long`, `audio_invalid`, `no_text`, `analysis_failed`).
`match.ops` — пооперационный дифф букв: `equal`, `substitute`, `delete`, `insert`.

`stress.status`: `pass`, `fail`, `unknown`, `not_applicable` (одна гласная),
`not_provided` (ожидание неизвестно), `skipped_word` (слово не exact),
`skipped_vowel` (нет пары гласной). `stress.confidence` — сырой log-шанс или запас,
`confidenceKind` — `acute_delta`/`margin_gap`/`null`; это не калиброванная вероятность.

`summary`: `words`, `recognizedWords`, `exact`, `substituted`, `missing`, `extra`,
`boundary`, `unsupported`, `vowelFails`, `stressPass`, `stressFail`, `stressUnknown`,
`overall`, `reasons`. `reasons[].code`: `word_*`, `vowel_fail`, `stress_*`,
`unsupported_text`, `forced_*` и коды пустых отчётов.

Округление: миллисекунды — 0.1, log-шансы и запасы — 0.001; `NaN`/`Infinity`
сериализуются как `null`, `json.dumps(..., allow_nan=False)`.

## Общий вердикт

- `FAIL` — любой `match.verdict=FAIL` (substituted/missing/extra), `vowelFails>0` или
  `stressFail>0`;
- иначе `UNKNOWN` — есть `unsupported`, `stressUnknown>0`, forced-статус не
  `ok`/`no_letters`, либо в тексте нет ни одного поддерживаемого слова;
- иначе `PASS`.

Пустой/битый вход не даёт молчаливый `PASS`: отчёт получает `UNKNOWN` и причину в
`summary.reasons`/`warnings`.

## Инварианты и self-check

`validate_report(report_to_dict(report))` проверяет структуру, а не «правильность по
числам»: кадры и миллисекунды монотонны и не инвертированы, `start <= end`, буквы
совпадают с текстом по длине, счётчики `summary` совпадают со словами, `PASS` не
прячет `FAIL`/`UNKNOWN`, у пауз корректные ссылки на слова. Self-check включён в CLI по
умолчанию; ошибка даёт код `3`. Тесты сериализации дополнительно требуют строгий JSON
без `NaN`.

## Результаты прототипа

### take-17: паритет с прототипом

Модель v3 (по умолчанию) и v2 на одной записи. v2 — предыдущий чекпоинт,
в этот релиз не входит; сравнение оставлено как история.

| Метрика | v3 | v2 |
|---|---:|---:|
| Ожидаемых слов | 63 | 63 |
| `exact` | 51 | 47 |
| `substituted` | 9 | 12 |
| `missing` | 3 | 4 |
| `extra` | 0 | 0 |
| Букв / телефонов / пауз | 296 / 290 / 11 | 296 / 290 / 11 |
| Ударение `pass` / `fail` / `unknown` | 19 / 0 / 0 | 18 / 0 / 0 |
| `skipped_word` | 4 | 5 |
| `vowelFails` | 0 | 0 |
| Общий вердикт | `FAIL` | `FAIL` |

Числа слов, букв, телефонов и пауз совпали с локальным прототипом
`take17-timings-full.json` (63/296/290/11; в репозиторий не входит). Прототип
судил ударение в 22 словах и все 22 считал верными; строгий QA на v2 воспроизвёл 18 из
них как `PASS`, а 4 слова стали `skipped_word`, потому что свободное декодирование
увидело в них замену. Слово «тяжёлый» прототип не судил (не использовал `ё`), QA судит
его через `ё` — отсюда 19 против 18 на v3. Это не расхождение критериев: у прототипа
был forced-разбор, у QA — свободный.

Повторный прогон take-17 даёт побайтно тот же JSON после удаления `audio.path` и
`meta`; вердикт не зависит от `meta.source` (`tts`/`human`) — это закреплено тестами.

### Пакет 41 Drama3-take

Локальный манифест 41 Drama3-take (в репозиторий не входит), модель v3:

| Метрика | Значение |
|---|---:|
| Отчётов | 41 |
| `PASS` / `FAIL` / `UNKNOWN` | 2 / 39 / 0 |
| Ошибок self-check | 0 |
| Ожидаемых слов | 622 |
| `exact` | 386 (62,06 %) |
| `substituted` | 171 |
| `missing` | 38 |
| `extra` | 4 |
| `boundary` (PASS + warning) | 30 |
| `vowelFails` | 1 |
| Ударение `pass` / `fail` / `unknown` | 142 / 2 / 2 |
| Буквенное расстояние / длина | 692 / 3237 (CER 21,38 %) |

`PASS` получили только take-84 и take-86. Низкая exact-доля — находка о качестве
свободной буквенной головы на Drama3, а не повод ослабить критерии: одна заменённая
буква действительно помечается `substituted`. Проверенные жёсткие флаги:

- take-105, слово `эй` — `exact`, но телефонная голова дала только `j` без гласного →
  `vowel_mismatch`, `FAIL`;
- take-22, `раздались` — обе головы дали ударение на гласной с индексом 2, ожидался
  индекс 1 → `stress.fail`;
- take-34, `добром` — обе головы дали индекс 0, ожидался индекс 1 → `stress.fail`;
- take-34, `тёмные` — конечная `е` редуцирована до нуля, пары для решения нет →
  `skipped_vowel`, `stressUnknown` (общий `FAIL` уже был из-за других слов).

Акустическая истина этих флагов не проверена вручную. Это результаты модели и QA, а не
доказанные ошибки произнесения.

## Ограничения

- **Свободная буквенная голова — свидетель, а не истина.** Если она ошиблась, QA честно
  фиксирует ошибку вывода; acoustic truth не устанавливается. Для проверки нужен
  независимый эталон/человек.
- **Forced-Viterbi всегда находит путь.** Поэтому он используется только для таймкодов
  и свидетельств; наличие слова доказывает только свободное декодирование.
- **Ударение не калибровано.** `PASS` означает согласие двух голов, а не доказанную
  правильность; на TTS-домене калибровка не доказана, поэтому `calibrated=false`.
- **Строгий текст.** `ё` и `е` не сливаются, цифры/латиница — `UNKNOWN`, дефис — граница
  слова. Ожидаемый текст надо готовить по тем же правилам.
- **VAD — энергия, не диаризация.** Музыка, шум и ровный фон могут скрыть паузы;
  паузы/слоги — метаданные, они не влияют на вердикт.
- **Телефонные интервалы — эвристика показа.** Внутри слова границы считаются по
  серединам между пиками; `segmentStartMs`/`segmentEndMs` — сырые кадры сегмента.
- **Согласные не гейтят.** В v1 нет G2P; `sound.consonantsVerdict` может быть `UNKNOWN`
  при `mismatch`/`missing`, общий вердикт от этого не падает.
- **Только WAV в библиотеке.** MP3/прочее — внешний FFmpeg в CLI; своих аудиозависимостей
  и новых пакетов нет.
- **Нет production-интеграции.** Нет сервиса, API, Docker и очередей; критерии не
  ветвятся по источнику и ничего не пишут во внешние хранилища.

## Воспроизведение

Из корня репозитория:

```bash
# Только QA-тесты
python -m unittest discover -s tests -p 'test_qa_*.py'

# Полный suite
python -m unittest discover -s tests

# Пакет 41 take — нужен локальный манифест и аудио, которых нет в репозитории
python tools/qa_audio.py \
  --manifest /path/to/qa-manifest.json \
  --model models/phonoscopic-stress-v3 \
  --output qa-batch-v3 --force
```

Веса скачиваются `scripts/download-model.py`; манифесты и отчёты прогонов в
репозиторий не входят. В репозитории — код, тесты, конфиги модели и документация.

## Что дальше (решает владелец)

- ручной эталон на выборке флагов, чтобы отделить ошибки модели от ошибок произнесения;
- решение, поднимать ли согласные в жёсткие после G2P;
- калибровка ударения на целевом домене — без неё `PASS` остаётся согласием голов;
- только после этого — внешняя интеграция (job/sidecar/UI), если она вообще нужна.
