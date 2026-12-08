# QA произнесения: метаданные, терпимая фонетика и строгая проверка

Прототип библиотеки `stress_audio_qa.qa` и CLI `tools/qa_audio.py`. На вход — аудио и
ожидаемый текст, на выход — JSON `audio-qa/1` с таймкодами слов, букв, телефонов,
гласных и слогов, паузами, решениями об ударении и вердиктом `PASS`/`FAIL`/`UNKNOWN`.
Критерии одинаковы для синтеза и живой речи: `meta.source` нигде не читается.

В отчёте два независимых контура:

- **строгий текст** — прежний `summary.overall`: свободное декодирование должно совпасть
  с ожидаемыми словами буква в букву;
- **терпимая фонетика + ударение** — аддитивные `summary.phonetic`, `summary.stress`
  и `summary.verdicts.combined`: нормальная редукция и замены букв не считаются
  искажением, но чужой текст и неверное ударение ловятся отдельно.

Поля только добавлены; `summary.overall` не менялся. Счётчики `stressPass`/`stressFail`/
`stressUnknown` теперь считают и `substituted`-слова (решения и `skipped_vowel` вместо
прежнего `skipped_word`), поэтому их числа выросли.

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
4. **Ударение.** Для слов с известной ожидаемой позицией и ≥2 гласными: обе головы
   (телефонная и буквенная) должны дать одно и то же решение. Совпали с ожиданием —
   `PASS`, обе дали другую позицию — `FAIL`, отказ или расхождение голов — `UNKNOWN`.
   Слово судится не только при точном совпадении: у `substituted`-слова буквенная
   голова использует forced-свидетельства (`basis="both_heads_agree_forced"`), а слишком
   низкий фонетический постериор закрывает суд (`status="phonetic_mismatch"`).
   Это согласие двух голов, а не калиброванная вероятность: `calibrated=false`.
5. **Фонетика.** Для каждой ожидаемой буквы forced-сегмент даёт вероятность её семейства
   (обычная + ударная форма). Среднее по буквам почти не падает от редукции, но падает,
   когда звучит другое слово. Три зоны: `PASS`, `UNKNOWN` (пограничная зона) и `FAIL`;
   слова короче 10 букв не судятся. Это отдельный контур, `summary.overall` он не меняет.
6. **Согласные.** В v1 проверка мягкая и экспериментальная: семейство телефона сравнивается
   с буквой, `ok`/`mismatch`/`missing` попадают в отчёт, но общий вердикт не гейтят — G2P нет.
7. **Паузы и слоги.** Метаданные без вердикта: паузы по энергии самой записи, слоги по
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
| `phonetic_pass_score` | `0.83` | Нижняя граница `PASS` фонетического контура |
| `phonetic_fail_score` | `0.50` | Ниже — `FAIL`; между порогами — `UNKNOWN` |
| `phonetic_min_letters` | `10` | Меньше букв в сумме — фонетика `UNKNOWN` |
| `stress_min_phonetic` | `0.60` | Ниже фонетического score слово не судится по ударению |
| `stress_min_coverage` | `0.80` | Ниже доли решённых слов сводка ударения — `UNKNOWN` |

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
и ошибками self-check. В `summary.json` поле `overall` — счётчики строгого текстового
контура (как раньше), `verdicts` — счётчики по каждому контуру (`text`, `phonetic`,
`stress`, `combined`), а каждый элемент `items[]` несёт `verdicts` и проценты
`phoneticPercent`/`stressAccuracyPercent`/`stressCoveragePercent`. Без `--force`
непустой каталог или существующий файл не перезаписываются. Пути в манифесте
разрешаются относительно самого манифеста.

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
| `--verdict` | Контур для кода выхода: `text`, `phonetic`, `stress`, `combined`; по умолчанию `combined` |

WAV читается библиотекой. MP3/прочее декодируются внешним FFmpeg во временный WAV
16 кГц mono, временный файл удаляется. Если `ffmpeg` не в `PATH`, путь передаётся
явно: `--ffmpeg /path/to/ffmpeg`.

Коды выхода: `0` — все отчёты `PASS`; `1` — есть `FAIL`; `2` — `FAIL` нет, но есть
`UNKNOWN`; `3` — ошибка входа, модели или self-check. Вердикт берётся из контура,
выбранного `--verdict` (по умолчанию `combined`); `--verdict text` возвращает прежнее
поведение строгого текста.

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
| `vowels[]` | Буква, её время, телефон и его время, `phoneMargin`/`phoneAcute`/`phoneFirstLp`/`phoneStressed`, `letterMargin`/`letterAcute`/`letterFirstLp`/`letterStressed`, `expectedStress`, `verdict`, `reason`, `phoneStressProbability`/`letterStressProbability` |
| `syllables[]` | `startMs`/`endMs`, `vowel`, `phone`, `stressed`, `phones` |
| `syllablesComplete` | Совпало ли число слогов с числом гласных букв |
| `match` | `status`, `verdict`, `recognized`, `distance`, `ops`, `warning` |
| `stress` | `expected`, `expectedSource`, `phone`, `letter`, `confidence`, `confidenceKind`, `verdict`, `status`, `basis`, `calibrated`, `phoneDistribution`/`letterDistribution`, `phoneTopProbability`/`letterTopProbability` |
| `phonetic` | `score`, `percent`, `top1`, `top1Percent`, `letters`, `verdict`, `status`, `reason` |
| `sound` | `vowelsVerdict`, `consonantsVerdict`, `experimental`, `consonants[]`, `warnings` |
| `warnings` | Предупреждения слова |

`match.status`: `exact`, `substituted`, `missing`, `extra`, `boundary_merged`,
`boundary_split`, `unsupported`, а для отчёта без анализа — статус причины
(`audio_too_short`, `audio_too_long`, `audio_invalid`, `no_text`, `analysis_failed`).
`match.ops` — пооперационный дифф букв: `equal`, `substitute`, `delete`, `insert`.

`stress.status`: `pass`, `fail`, `unknown`, `not_applicable` (одна гласная),
`not_provided` (ожидание неизвестно), `skipped_word` (слово не exact и нет
forced-свидетельств), `skipped_vowel` (нет пары гласной), `phonetic_mismatch`
(фонетический постериор ниже `stress_min_phonetic`). `stress.basis`:
`both_heads_agree`, `both_heads_agree_forced` (буквенная голова из forced-выравнивания)
или `phonetic_gate`. `stress.confidence` — сырой log-шанс или запас,
`confidenceKind` — `acute_delta`/`margin_gap`/`null`; это не калиброванная вероятность.
`phoneDistribution`/`letterDistribution` — softmax по `margin` гласных слова (доля
каждой гласной в решении головы), `phoneTopProbability`/`letterTopProbability` — их
максимум. Распределение головы — `null`, если хотя бы у одной гласной нет её `margin`.

`phonetic` — результат терпимого контура для слова: `score` (средний постериор
семейства ожидаемых букв), `top1` (доля кадров, где семейство оказалось лучшим классом),
`letters` (сколько букв оценивалось), `verdict`, `status` (`pass`/`fail`/`unknown`/
`not_scored`), `reason` (`low_phonetic_score`, `borderline_phonetic_score`,
`too_short_for_verdict`, `no_letters`). `percent`/`top1Percent` — те же числа в 0..100
для таблиц.

`summary`: `words`, `recognizedWords`, `exact`, `substituted`, `missing`, `extra`,
`boundary`, `unsupported`, `vowelFails`, `stressPass`, `stressFail`, `stressUnknown`,
`overall`, `reasons`, а также `phonetic`, `stress` и `verdicts`.
`reasons[].code`: `word_*`, `vowel_fail`, `stress_*`, `unsupported_text`, `forced_*`
и коды пустых отчётов.

`summary.phonetic`: `verdict`, `score`, `percent`, `top1`, `top1Percent`, `letters`,
`words`, `pass`/`fail`/`unknown`, `reason`. Оценка взвешена числом букв слов.

`summary.stress`: `verdict`, `accuracyPercent`, `coveragePercent`, `eligible`,
`decided`, `correct`, `wrong`, `unknown`, `reason`. `eligible` — слова с известной
ожидаемой позицией и ≥2 гласными; `decided` — из них получившие `pass`/`fail`.
Точность считается только по решённым, покрытие — отдельно.

`summary.verdicts`: `text` (равен `overall`), `phonetic`, `stress`, `combined`.
`combined` = `FAIL`, если `FAIL` есть в фонетике или ударении; иначе `UNKNOWN`, если
есть `UNKNOWN`; иначе `PASS`.

Округление: миллисекунды — 0.1, log-шансы и запасы — 0.001, вероятности и постериоры —
0.000001, проценты — 0.1; `NaN`/`Infinity` сериализуются как `null`,
`json.dumps(..., allow_nan=False)`.

## Строгий текстовый вердикт

`summary.overall` (`verdicts.text`) — прежний критерий, он не изменился:

- `FAIL` — любой `match.verdict=FAIL` (substituted/missing/extra), `vowelFails>0` или
  `stressFail>0`;
- иначе `UNKNOWN` — есть `unsupported`, `stressUnknown>0`, forced-статус не
  `ok`/`no_letters`, либо в тексте нет ни одного поддерживаемого слова;
- иначе `PASS`.

Пустой/битый вход не даёт молчаливый `PASS`: отчёт получает `UNKNOWN` и причину в
`summary.reasons`/`warnings`.

## Терпимая фонетика и ударение

Контур добавлен рядом, чтобы не путать «модель расслышала другой текст» с нормальной
редукцией. Формулы — это ровно то, что считает код; пороги не калиброваны.

### Фонетический score

Ожидаемые буквы принудительно посажены на кадры CTC-Viterbi. Для буквы `l` с кадрами
`[s, e)` и семейством `F(l)` (обычная и ударная формы, например `е` и `е́`):

```
p(l) = среднее по кадрам t∈[s,e) от Σ_{id∈F(l)} exp(letter_lp[t, id])
```

`score` слова — среднее `p(l)` по оценённым буквам, `top1` — доля кадров, где лучший
класс принадлежит `F(l)`. Семейство, а не конкретная буква, поэтому редукция гласной и
потеря ударной формы не топят score; другое слово — топят. Буквы без кадров и без
семейства не считаются; слова короче `phonetic_min_letters` не судятся.

`PASS` при `score >= 0.83`, `FAIL` при `score < 0.50`, между — `UNKNOWN`
(«пограничная зона»). Сводка `summary.phonetic` взвешивает score по числу букв и падает
в `FAIL`, если хотя бы одно слово получило `FAIL`; иначе действуют те же пороги.
Пороги стартовые: подобраны на 41 Drama3-take, а не откалиброваны на реальных
галлюцинациях TTS.

### Ударение

Для каждой гласной в отчёте есть две сырые парные вероятности из `margin`:
`phoneStressProbability` и `letterStressProbability` (`sigmoid(margin)`).
Распределение по гласным слова — softmax по `margin` внутри головы. Это относительный
сигнал: `calibrated=false`, абсолютные значения не доказывают ударение.

Решение по слову — по-прежнему согласие обеих голов. Отличия от прежнего строгого
контура:

- слово не обязано быть `exact`: если свободное декодирование увидело замену, но
  forced-выравнивание дало все гласные пары, буквенная голова судит по forced-свидетельствам
  (`basis="both_heads_agree_forced"`);
- если `phonetic.score < stress_min_phonetic`, слово не судится:
  `status="phonetic_mismatch"`, `basis="phonetic_gate"` — нельзя проверять ударение там,
  где, вероятно, звучит другое слово;
- точность (`correct / decided`) и покрытие (`decided / eligible`) считаются отдельно.
  `summary.stress.verdict` — `FAIL` при любой ошибке, иначе `UNKNOWN`, если решений нет
  или покрытие ниже `stress_min_coverage`, иначе `PASS`. Высокая точность на трёх словах
  не маскирует низкое покрытие.

`combined` сворачивает два контура: `FAIL` сильнее `UNKNOWN`, `UNKNOWN` сильнее `PASS`.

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
| Ударение `pass` / `fail` / `unknown` (исторические) | 19 / 0 / 0 | 18 / 0 / 0 |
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

Счётчики ударения в таблице — до расширения контура: сейчас `substituted`-слова тоже
судятся, поэтому свежий прогон даст другие числа при том же `overall`. Два прогона
одной версии дают побайтно тот же JSON после удаления `audio.path` и `meta`; вердикт
не зависит от `meta.source` (`tts`/`human`) — это закреплено тестами.

### Пакет 41 Drama3-take

Локальный манифест 41 Drama3-take (в репозиторий не входит), модель v3. Строгий
текстовый контур:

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
| Ударение `pass` / `fail` / `unknown` | 197 / 3 / 9 |
| Буквенное расстояние / длина | 692 / 3237 (CER 21,38 %) |

`PASS` получили только take-84 и take-86. Низкая exact-доля — находка о качестве
свободной буквенной головы на Drama3, а не повод ослабить критерии: одна заменённая
буква действительно помечается `substituted`. Побайтно по каждому take `overall`
совпал с прогоном до добавления нового контура (2/39/0). Счётчики ударения выросли
(142/2/2 → 197/3/9), потому что теперь судятся и `substituted`-слова.

Новый контур на том же прогоне:

| Метрика | Значение |
|---|---:|
| Фонетика `PASS` / `FAIL` / `UNKNOWN` | 38 / 0 / 3 |
| Фонетический score: среднее / медиана / min / max | 91,76 % / 92,40 % / 79,10 % / 99,40 % |
| Ударение `PASS` / `FAIL` / `UNKNOWN` (сводки) | 28 / 3 / 10 |
| Ударение: решено / подходящих слов | 200 / 209 |
| Точность по решённым / покрытие | 98,50 % / 95,69 % |
| `combined` `PASS` / `FAIL` / `UNKNOWN` | 27 / 3 / 11 |
| Ошибок self-check | 0 |

`combined=PASS` у 27 take при `text=FAIL` — это и есть смысл контура: замены букв и
редукция не доказывают, что звучит другое слово. Фонетических `FAIL` нет; три take
получили фонетический `UNKNOWN`: take-86 (1 слово, меньше 10 букв), take-105 (82,9 %,
пограничная зона), take-107 (79,1 %, пограничная зона).

`combined=FAIL` — ровно три take, все из-за ударения:

- take-22, `раздались` — `exact`, обе головы дали индекс 2, ожидался 1;
- take-34, `добром` — `exact`, обе головы дали индекс 0, ожидался 1;
- take-93, `принялись` — `substituted`, буквенная голова по forced-свидетельствам
  дала индекс 0, ожидался 2 (`basis="both_heads_agree_forced"`); это новый случай,
  который строгий контур раньше пропускал как `skipped_word`.

Остальные `combined=UNKNOWN` — нет решений по ударению (мало слов или низкое покрытие:
take-98 50 %, take-99 67 %, take-107 0 %) и/или пограничная фонетика. Проверенные
жёсткие флаги строгого контура:

- take-105, слово `эй` — `exact`, но телефонная голова дала только `j` без гласного →
  `vowel_mismatch`, `FAIL`;
- take-34, `тёмные` — конечная `е` редуцирована до нуля, пары для решения нет →
  `skipped_vowel`, `stressUnknown` (общий `FAIL` уже был из-за других слов).

Акустическая истина этих флагов не проверена вручную. Это результаты модели и QA, а не
доказанные ошибки произнесения. Пороги фонетики и ударения — стартовые и на ручном
эталоне не калиброваны.

## Ограничения

- **Свободная буквенная голова — свидетель, а не истина.** Если она ошиблась, QA честно
  фиксирует ошибку вывода; acoustic truth не устанавливается. Для проверки нужен
  независимый эталон/человек.
- **Forced-Viterbi всегда находит путь.** Поэтому он используется только для таймкодов
  и свидетельств; наличие слова доказывает только свободное декодирование.
- **Ударение не калибровано.** `PASS` означает согласие двух голов, а не доказанную
  правильность; на TTS-домене калибровка не доказана, поэтому `calibrated=false`.
  `phoneStressProbability`/`letterStressProbability` и распределения — сырые
  `sigmoid`/`softmax` по `margin`, не вероятность правильного ударения.
- **Пороги фонетики стартовые.** 0.83/0.50 и минимум 10 букв выбраны на 41 take, а не
  откалиброваны на ручном эталоне. Похожее по звучанию чужое слово может пройти;
  слова короче 10 букв не судятся вовсе.
- **`both_heads_agree_forced` слабее exact.** Для `substituted`-слова буквенная голова
  опирается на forced-выравнивание, которое всегда находит путь; `basis` это отмечает.
  Решение по-прежнему требует согласия телефонной головы, но независимость свидетельств
  ниже, чем у exact-слова.
- **Точность и покрытие — разные числа.** `summary.stress.accuracyPercent` считается
  только по решённым словам; смотреть на него без `coveragePercent` нельзя.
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
- калибровка порогов фонетики (`0.83`/`0.50`) и гейта ударения (`0.60`) на этом эталоне;
- калибровка ударения на целевом домене — без неё `PASS` остаётся согласием голов;
- решение, поднимать ли согласные в жёсткие после G2P;
- только после этого — внешняя интеграция (job/sidecar/UI), если она вообще нужна.
