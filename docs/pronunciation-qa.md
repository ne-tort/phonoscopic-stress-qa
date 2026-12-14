# Проверка произношения: лёгкий контур

Продуктовый слой поверх `m10-ft-token` (19,0 млн параметров, кадр 20 мс):
аудио + известный текст → телефоны и слова с таймкодами, ударение, вердикт
`ok | issues | unknown`, локализованные ошибки и сырые свидетельства. Модель
грузится один раз; CLI умеет одиночный файл, пакет и JSONL-`--serve`.

Это не общий ASR и не оценка «качества дикции»: проверяется только произношение
**известного** текста. Абсолютной L2-калибровки нет (`calibrated: false`),
вердикт относительный.

Слова вне лексикона по умолчанию оцениваются rule-based G2P-фолбэком
(вендоренный `russian_g2p`, MIT) и помечаются `source="g2p"`: запись не уходит в
`unknown` из-за одного имени, но ошибки на таком слове остаются
предупреждениями. Строгий режим — `QaOptions(g2p_oov=False)` или `--no-g2p-oov`.

## Быстрый старт

```python
from stress_audio_qa.pronunciation import PronunciationQa, QaOptions

qa = PronunciationQa(QaOptions(device="cpu", threads=4))   # холодная загрузка ~0,6–0,7 с
first = qa.analyze_file("take.wav", "Одних цифр здесь недостаточно.")
second = qa.analyze_file("take.mp3", "Ну как, снова…")     # тёплый вызов

first.report["verdict"]        # {status, pronunciation, completeness, stress, calibrated:false, reason}
first.report["words"]          # слова: текст, статус, время, ударение
first.report["phones"]         # ожидаемые телефоны: posterior, GOP, замена, время
first.report["freePhones"]     # свободный декод: токен + startMs/endMs
first.timings.as_dict()        # decodeMs/melMs/modelMs/postMs/totalMs
```

Один экземпляр предполагает последовательные вызовы: модель и лексикон
неизменяемы, но тайминги и буферы не рассчитаны на гонки. `--serve`
сериализован по построению. Сырые `mel/logits/stressLogits` собираются только
при `QaOptions(include_raw=True)` и сохраняются `analysis.raw_npz(path)`.

Текст можно передавать с разметкой: теги `<…>`, `[…]`, `{…}` вырезаются,
`U+0301`, `+` перед гласной и `ё` понимаются как метки ударения. Если метки нет,
слово ищется в лексиконе по однозначной позиции; омограф без метки даёт `unknown`
для слова, а не догадку. Слово вне лексикона оценивается G2P-фолбэком
(`source="g2p"`, ошибки — `warning`) либо, с `--no-g2p-oov`, остаётся `unknown`.
`stress=[0, None, 2]` перекрывает ударение по словам (длина обязана совпадать с
числом слов; OOV + override — ошибка).

## CLI

```bash
# один файл; --text или --text-file (ровно один)
python tools/pronunciation_qa.py \
  --audio take.wav --text "Одних цифр здесь недостаточно." --out report.json

# пакет: JSONL или JSON {items:[{id,audio,text,stress?,meta?}]}
python tools/pronunciation_qa.py --manifest items.jsonl --out reports.jsonl

# строгий режим без G2P: OOV-слова снова дают unknown
python tools/pronunciation_qa.py \
  --audio take.wav --text "…" --no-g2p-oov --out report.json

# тёплый процесс: строка stdin → строка stdout
python tools/pronunciation_qa.py --serve < requests.jsonl
```

Коды возврата: `0` — OK, `4` — ISSUES, `3` — UNKNOWN, `2` — ошибка аргументов,
`1` — ошибка выполнения. `--allow-issues` превращает `4` в `0` (для batch/serve
итоговый код считается по всем элементам). `--serve` держит модель в памяти:
плохой элемент не роняет процесс, ошибка локализуется в строке
`{"id": …, "error": {type, message}}`.

Не-WAV декодируется FFmpeg в mono 16 кГц. По умолчанию вызывается `ffmpeg` из
`PATH`; другой бинарник — `--ffmpeg /path/to/ffmpeg`.

## Схема `pronunciation-qa/1`

Верхний уровень: `schemaVersion`, `id`, `meta`, `model`, `audio`, `text`,
`verdict`, `counts`, `timecodes`, `words`, `phones`, `freePhones`, `issues`,
`performance`, `warnings`, `streaming` (только в chunked).

- `model`: имя, пути checkpoint/config/lexicon/teacher, `device`, `threads`,
  `frameMs=20`, `precision="fp32"`, `calibrated:false`, `oovFallback`
  (`g2p|none`).
- `audio`: путь, `durationMs`, `sampleRate`, `decoded` (`wav|ffmpeg|memory`).
- `text`: `raw`, `cleaned`, `ignoredTags`, `coverage`, `oovWords`, `g2pWords`,
  `stressed`.
- `verdict`: `status` — агрегат `pronunciation | completeness | stress`:
  `issues` побеждает `unknown`, `unknown` побеждает `ok`. Ударение входит в
  `status`, но гейтит только явную метку в тексте или расхождение с уверенностью
  stress-головы ≥ 0,95 (`STRESS_GATE_CONFIDENCE`); иначе расхождение остаётся
  `warning`. Одно слово без оценки (`stressCorrect=null`) не делает
  `stress=unknown`, если другие слова проверены: вердикт строится по проверенному.
- `words[]`: `index`, `text`, `stressed`, `status`
  (`ok|partial|missing|out_of_order|unknown`), `source` (`lexicon|g2p`),
  `startMs/endMs`, `estimated`, `coverage`, `matchedPhones/expectedPhones`,
  `stressExpectedVowel`, `stressObservedVowel`, `stressCorrect`, `stressScore`,
  `stressExplicit`, `stressSeverity`, `phones`.
- `phones[]`: `index`, `token`, `observed`, `startMs/endMs`, `posterior`,
  `blankPosterior`, `gopRaw`, `entropy`, `margin`, `status`
  (`ok|near|substitution|missing`), `reason`, `stress`, `word`.
- `freePhones[]`: свободный жадный декод с таймкодами; не используется для
  вердикта, но показывает, что модель услышала вне ожидаемого текста.
- `issues[]`: `type`, `word`, `text`, `phones`, `expected`, `observed`,
  `severity`, `source` (`g2p` у оценочных слов), `reason`, `startMs/endMs` —
  каждая ошибка локализована по времени.
- `counts`: помимо телефонов и слов — `substitutionsError/Warning`,
  `extraRunsError` (вставки при полном покрытии), `unknownWords`, `g2pWords`,
  `stressEvaluated/Mismatches/MismatchesError`; вердикт
  `pronunciation=issues` требует `substitutionsError > 0`. Одиночная
  внутриклассовая замена — `warning` (на чистой CV-речи их 3,72 % телефонов),
  `error` — переход класс↔класс или ≥2 замены в одном слове. `partialWordsError`
  считает только частичные слова с ≥2 пропущенными телефонами или
  `coverage < 0,5`; один пропуск — предупреждение. Для слов `source="g2p"`
  замены, частичные слова и лишняя речь остаются `warning`; `stress` при явной
  метке в тексте по-прежнему может быть `error`.
- `performance`: `decodeMs`, `melMs`, `modelMs`, `postMs`, `totalMs`, `rtf`.
- `warnings`: `tags_stripped:N`, `oov_words:N`, `g2p_fallback:N`,
  `no_stress_mark:N`, `stress_overrides:N`, `chunked_approximation`.

`validate_report(report)` проверяет структурные инварианты (монотонность
времени, ссылки `issues`, согласованность счётчиков, `calibrated:false`, JSON без
NaN/Infinity) и возвращает список ошибок. CLI прогоняет его перед выдачей отчёта.

## OOV и G2P-фолбэк

Слово, которого нет в лексиконе, оценивается rule-based G2P
(`stress_audio_qa/mobile/oov_g2p.py`): вендоренная MIT-версия
`nsu-ai/russian_g2p`, телефоны переводятся в инвентарь модели (`l→ɫ`, `DZH→ʐ`,
мягкие/долгие варианты). Ударение берётся из текста; у многосложного слова без
метки G2P получает все гласные полными, а `stress=-1` — ударение не оценивается.
Если G2P вернул телефон, которого нет в карте токенов, слово остаётся OOV.

Политика мягкого режима: `source="g2p"` в `words[]` и `issues[]`, а замены,
частичные слова и лишняя речь на таком слове — `warning` (`g2pWords` в
`counts`). Поэтому G2P не может сам по себе провалить запись, но и не
подтверждает её: `ok` означает «нет ошибок в покрытых лексиконом словах и нет
ошибок-предупреждений выше порога», а не «G2P-слово произнесено верно».

Замеры на одном forward (различие только в текстовой цепочке):

| Корпус | без G2P | с G2P | G2P + редкие входы |
|---|---|---|---|
| Чистые CV test, 200 | 145 ok / 28 issues / 27 unknown, OOV 24 | 156 / 28 / 16, OOV 1 | **156 / 28 / 16, OOV 1** |
| 41 синтезированная реплика | 29 / 5 / 7, OOV 72 | 34 / 6 / 1, OOV 0 | **37 / 3 / 1, OOV 0** |

На CV 11 записей перешли `unknown→ok`, новых `issues` нет. `--no-g2p-oov`
возвращает строгий режим; факт фолбэка виден в `warnings` (`g2p_fallback:N`) и
`model.oovFallback`.

Редкие входы (`count ≤ 2`) проверяются структурно: если согласный скелет
словарной цепочки расходится с G2P на ≥ 0,30 (или потеряно ≥ 2 гласных), слово
оценивается как G2P (`source="g2p"`).

## Замеры CPU

Корпус: 41 синтезированная реплика (8,25 с в среднем, максимум 40,1 с), `repeat=3`. Окружение:
Windows 10, 32 логических CPU, Python 3.12.10, torch 2.14.1, fp32 на CPU.

| threads | cold load, мс | latency p50, мс | latency p95, мс | RTF p50 | RTF p95 | p95 на 5-с реплику |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 713 | 96,8 | 896,0 | 0,0249 | 0,0329 | 164 мс |
| 2 | 625 | 57,8 | 500,7 | 0,0145 | 0,0199 | 100 мс |
| 4 | 567 | 39,6 | 340,8 | 0,0100 | 0,0149 | 75 мс |

Медианы стадий при 4 потоках: декод 0,28 мс, мел 0,53 мс, модель 33,2 мс,
постобработка 4,0 мс, итого 38,5 мс. p95 включает 40-секундную запись; RTF
нормирован по длительности. MP3-путь: запись 3,1 с, декод 24,1 мс, полный проход
62,1 мс, RTF 0,020, вердикт совпал с WAV. Это числа конкретной машины; на слабом
CPU ожидаемо медленнее.

## Chunked: измеренный отказ, а не стриминг

`--chunked` считает выход блоками `[32 кадра истории | блок | C мс будущего]`
отдельным forward'ом. Это приближение для **уже известного** аудио: CMVN берётся
по всему файлу, состояния между блоками нет, задержка выхода не меньше `C`.

| контекст | ошибок | токенов | ΔPER | согласие ударения | согласие слов | согласие вердиктов | compute p50 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 320 мс | 234 | 9 576 | **2,44 п.п.** | 99,79 % | 99,36 % | 95,12 % | 400,0 мс |
| 640 мс | 114 | 9 576 | **1,19 п.п.** | 99,79 % | 99,36 % | 100 % | 282,8 мс |

Ворота: 640 мс — ΔPER ≤ +0,5 п.п. (FAIL: 1,19), 320 мс — ≤ +1,0 п.п. (FAIL:
2,44). При этом словные статусы совпадают на 99,36 %, ударение — на 99,79 %, а
итоговые вердикты при 640 мс — на 100 %. Для проверки **известного** текста
640-мс приближение почти не меняет продуктовый ответ, хотя формальный PER-порог
провален. Режим остаётся инструментом замера, а не потоковым продуктом: у модели
двунаправленное внимание, симметричная свёртка с рецептивным полем порядка
620 мс, абсолютные позиции и utterance-level CMVN.

## HTTP-сервис

`tools/pronunciation_service.py` — тот же `PronunciationQa`, но как HTTP:
`GET /health` и `POST /analyze` в конверте `audio-qa-service/1`. Запрос —
base64-аудио и реплики `{id, text, spokenText?}`; ответ — `durationMs`, `words`,
`segments`, `mapping` и `report` (на слово: `match.status`, `stress`, без
`phonetic` и `sound`). Один процесс — один экземпляр модели, `threading.Lock`,
временные файлы удаляются. Лимиты: тело 48 МБ, 500 реплик, 200 000 знаков, аудио
до 80 с — длиннее `422 audio_too_long`, а `/health` называет предел в
`limits.maxAudioSeconds`.

```bash
python tools/pronunciation_service.py --device cpu --threads 2 \
  --host 127.0.0.1 --port 8190
```

## Ограничения

- **Запись целиком, до 80 с.** Таблица позиций кодировщика вмещает 4000 кадров
  по 20 мс: более длинная запись вызывает `AudioTooLongError` (подкласс
  `ValueError`) до прогона модели, предел называет `qa.max_audio_seconds`. В
  блочном режиме (`ChunkedOptions`) предела нет, но это приближение — см. выше.
  Резать длинное на фрагменты — забота вызывающего.
- **Нет абсолютной калибровки.** `calibrated:false`; `ok` означает «нет
  расхождений с ожидаемым текстом и ударением», а не оценку акцента. Пороги
  GOP/posterior не превращаются в проценты «правильности».
- **OOV.** Слово вне лексикона по умолчанию оценивается G2P-фолбэком (мягкий
  режим: ошибки — `warning`, `source="g2p"`); с `--no-g2p-oov` даёт `unknown` для
  слова и `warnings.oov_words`. Запись проверяется, если покрытие слов ≥ 0,8
  (`OOV_COVERAGE_FLOOR`), ниже — `completeness=unknown`. G2P — rule-based оценка:
  телефоны редкого имени могут быть неверны, поэтому запись с таким словом не
  проваливается, но и не подтверждается.
- **Только известный текст.** Свободный декод есть, но это не ASR и не оценка
  TTS-качества; TSE и акустика живой L2-речи не проверялись.
- **FFmpeg.** Для не-WAV нужен `ffmpeg` в `PATH` или `--ffmpeg`; ошибка декода
  возвращается как ошибка выполнения, а не молчаливый `ok`.
- **Один экземпляр — последовательные вызовы.** `--serve` сериализован;
  параллельные forward'ы не запрещены torch, но общий лексикон и тайминги не
  рассчитаны на гонки.
