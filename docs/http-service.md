# HTTP-сервис

Два сервиса отдают один и тот же конверт `audio-qa-service/1`: `GET /health` и
`POST /analyze`. Оба держат одну модель в памяти, сериализуют анализ блокировкой
и удаляют временные файлы. Разница — в наполнении `report`, в `capabilities` и в
том, какую длину записи каждый принимает целиком.

| | `tools/qa_service.py` | `tools/pronunciation_service.py` |
|---|---|---|
| Контур | полный QA | лёгкий QA |
| Модель | `phonoscopic-stress-v3` | `m10-ft-token` |
| `report` | полный отчёт `audio-qa/1` | подмножество `pronunciation-qa/1` |
| Устройство по умолчанию | `auto` | `cpu` |
| Запись целиком | до 600 с | до 80 с |

Сервис — синхронный процесс без очереди и без аутентификации: по умолчанию он
слушает `127.0.0.1`, а доступ снаружи закрывается обратным прокси.

## Запуск

```bash
# Полный QA
python tools/qa_service.py --model models/phonoscopic-stress-v3 \
  --device cpu --host 127.0.0.1 --port 8190

# Лёгкий QA
python tools/pronunciation_service.py --device cpu --threads 2 \
  --host 127.0.0.1 --port 8190
```

| Аргумент | Полный QA | Лёгкий QA |
|---|---|---|
| Модель | `--model` | `--config`, `--checkpoint`, `--lexicon`, `--teacher` |
| Устройство | `--device auto\|cuda\|cpu` | `--device auto\|cuda\|cpu` |
| Потоки | — | `--threads` (по умолчанию 2; 0 — не ограничивать) |
| Сеть | `--host`, `--port` (8190) | `--host`, `--port` (8190) |
| FFmpeg | `--ffmpeg`, `--ffmpeg-timeout` (90 с) | `--ffmpeg` |
| Лимит аудио | `--max-audio-seconds` (600) | `--max-audio-seconds` (600); выше предела модели — 80 с — не действует |
| Текст | `--keep-brackets` | `--keep-brackets`, `--no-g2p-oov` |
| Логи | `--log-level` | `--log-level` |

Пути модели по умолчанию — `models/` в корне проекта. Альтернативный бинарник
FFmpeg можно задать переменной окружения `FFMPEG_PATH`. `SIGTERM` и `SIGINT`
останавливают сервис штатно.

`--device cuda` в лёгком QA и `auto`/`cuda` в полном QA требуют сборку torch с
CUDA; `auto` выбирает CUDA, если она доступна, иначе CPU. На GPU сервис
занимает память устройства на всё время жизни процесса.

## `GET /health`

Не трогает модель и аудио — подходит для проверки готовности процесса.

```json
{
  "ok": true,
  "schema": "audio-qa-service/1",
  "model": {
    "path": "/opt/phonoscopic-stress-qa/models/phonoscopic-stress-v3",
    "device": "cpu",
    "preferForcedSpans": true
  },
  "capabilities": {"stress": true, "timings": true, "phonetic": true, "vowels": true, "pronunciation": false},
  "uptimeSeconds": 12.4,
  "requests": 0
}
```

У лёгкого QA `model` содержит `name`, `path`, `device`, `threads`, `schema`
(`pronunciation-qa/1`), а `capabilities` — `{stress: true, timings: true,
phonetic: false, vowels: false, pronunciation: true}`. `capabilities` честно
показывает, что сервис считает: `phonetic` и `vowels` — контуры полной модели,
`pronunciation` (статус произношения по известному тексту) — компактной.
Клиенту не следует ждать отсутствующих полей в `report`.

`requests` — счётчик обработанных запросов `/analyze` с момента старта.

У лёгкого QA есть ещё `limits` — `{"maxAudioSeconds": 80.0}`: предел, который
сработает на деле, то есть меньший из `--max-audio-seconds` и предела модели.
Модель считает запись только целиком, а таблица позиций кодировщика вмещает
4000 кадров по 20 мс.

## `POST /analyze`

Запрос — JSON-объект в UTF-8:

```json
{
  "audioBase64": "//uQZ…",
  "filename": "chapter-01.mp3",
  "segments": [
    {"id": "u1", "text": "Приве́т, мир"},
    {"id": "u2", "text": "Ну как, [пауза] снова…"}
  ]
}
```

- `audioBase64` — обязательное, строгий base64. Формат любой, который
  декодирует FFmpeg (WAV, MP3, M4A, OGG, FLAC, Opus); аудио приводится к mono
  16 кГц.
- `filename` — необязательное. Лёгкий QA берёт из него расширение, чтобы FFmpeg
  выбрал демуксер; без расширения MP3 распознаётся по заголовку ID3 или
  синхронизации MPEG.
- `segments` — обязательный непустой массив реплик в порядке следования в аудио:
  - `id` — непустая строка до 200 знаков, без повторов; клиенту она нужна,
    чтобы сопоставить ответ со своими репликами;
  - `text` — ожидаемый текст реплики; допускаются ударные метки (`U+0301`, `+`
    перед гласной, `ё`) и теги разметки;
  - `spokenText` — необязательная строка: что реально произнесено, если это
    отличается от написанного (числа, сокращения). Смещения `charStart`/`charEnd`
    считаются по `text`.

Весь файл разбирается как один текст: реплики склеиваются через перевод строки,
а слова отчёта раскладываются по репликам. Тег `<…>` и содержимое `[…]`, `{…}`
вырезаются и не считаются речью (`--keep-brackets` оставляет `[…]` речью).

Общие лимиты: тело 48 МБ, 500 реплик, 200 000 знаков текста. Длительность
разная: полный QA принимает до `--max-audio-seconds` (по умолчанию 600 с), лёгкий
QA — не дольше 80 с. Что происходит с более длинными файлами и как результат
зависит от длины — в разделе [Длинное аудио](#длинное-аудио).

### Успешный ответ — `200`

```json
{
  "ok": true,
  "schema": "audio-qa-service/1",
  "model": {"path": "…", "device": "cpu", "schema": "audio-qa/1", "preferForcedSpans": true},
  "durationMs": 16053.0,
  "decodeMs": 41.7,
  "analyzeMs": 1209.1,
  "segments": [
    {"id": "u1", "firstWord": 0, "lastWord": 1, "startMs": 120.0, "endMs": 940.5, "words": 2, "coverage": 1.0}
  ],
  "words": [
    {"index": 0, "word": "привет", "startMs": 120.0, "endMs": 520.0, "utteranceId": "u1", "indexInUtterance": 0, "charStart": 0, "charEnd": 6}
  ],
  "mapping": {"ok": true, "expectedWords": 2, "tokens": 2},
  "report": { … }
}
```

- `model` — модель, которая вернула ответ. У полного QA: `path`, `device`,
  `schema` (`audio-qa/1`), `preferForcedSpans`. У лёгкого QA — тот же блок, что
  в `/health`: `name`, `path`, `device`, `threads`, `schema`
  (`pronunciation-qa/1`). Схема отчёта в `model.schema` совпадает с
  `report.schemaVersion`.
- `durationMs` — длительность декодированного аудио; `decodeMs` — декод, включая
  FFmpeg; `analyzeMs` — декод плюс анализ.
- `words[]` — каждое ожидаемое слово с таймкодом, репликой и смещениями в
  исходной строке реплики. Интервалы монотонны, `endMs > startMs`; пропущенные
  границы интерполированы. `charStart`/`charEnd` равны `null`, если токенизация
  реплики не совпала со словом отчёта.
- `segments[]` — реплика с диапазоном слов и общим интервалом.
- `mapping.ok` — число слов в репликах совпало с числом слов отчёта. При
  `false` (`tokens ≠ expectedWords`) `words` пуст, а реплики остаются без
  таймкодов: клиент должен показать текст без подсветки, а не пользоваться
  чужими интервалами.
- `report` — результат модели. У полного QA это отчёт `audio-qa/1` целиком
  ([qa-library.md](qa-library.md)): `summary.overall` — `PASS` / `FAIL` /
  `UNKNOWN`, слова с `match`, `stress`, `phonetic`, `sound`. У лёгкого QA —
  подмножество `pronunciation-qa/1`: на слово `match.status`
  (`exact|substituted|missing|unsupported`), `stress`
  (`expected`, `phone`, `confidence`, `verdict` — `PASS` / `FAIL` / `UNKNOWN`,
  `status`, `basis: "mobile_stress_head"`, `calibrated: false`); полей
  `phonetic` и `sound` нет, сводного вердикта у отчёта тоже нет — вывод делает
  клиент по словам.
- В `report.words` полного QA могут быть лишние распознанные слова —
  `index: null`, `match.status: extra`. В `words[]` конверта их нет: конверт
  перечисляет только ожидаемые слова, отчёт — надмножество.

Статус `substituted` в лёгком QA означает частично произнесённое слово
(`partial` в схеме `pronunciation-qa/1`); полный QA ставит `substituted` при
замене хотя бы одной буквы.

### Ошибки

Тело ошибки — `{"ok": false, "error": "<код>", "message": "<текст>"}`.

| Статус | Полный QA | Лёгкий QA | Когда |
|---|---|---|---|
| 400 | `json_invalid` | `invalid_json` | Тело — не JSON-объект |
| 400 | `audio_required` | `audio_required` | Нет `audioBase64` |
| 400 | `audio_base64_invalid` | `invalid_audio` | Base64 не декодируется или пуст |
| 400 | `audio_empty` | — | Аудио после декода пустое |
| 400 | `segments_required` | `segments_required` | `segments` отсутствует или пуст |
| 400 | `segments_too_many` | `too_many_segments` | Больше 500 реплик |
| 400 | `segment_invalid` | `invalid_segment` | Реплика — не объект |
| 400 | `segment_id_invalid`, `segment_id_duplicate` | `invalid_segment_id`, `duplicate_segment_id` | `id` пуст, длиннее 200 знаков или повторяется |
| 400 | `segment_text_invalid` | `invalid_segment_text` | `text` — не строка (у лёгкого QA также пустой или из пробелов) |
| 400 | `segment_spoken_invalid`, `segment_spoken_mismatch` | `invalid_segment_text` | `spokenText` — не строка; у полного QA — другое число слов, чем в `text` |
| 400 | `text_too_long` | `text_too_long` | Суммарный текст длиннее 200 000 знаков |
| 400 | — | `invalid_filename` | `filename` — не строка |
| 400 | — | `invalid_length` | `Content-Length` — не число или отрицательный |
| 404 | `not_found` | `not_found` | Неизвестный маршрут |
| 411 | `length_required` | `length_required` | Нет `Content-Length` |
| 413 | `body_too_large` | `body_too_large` | Тело больше 48 МБ |
| 422 | `audio_decode_failed`, `audio_decode_timeout` | `analysis_failed` | FFmpeg не декодировал аудио (или не уложился в таймаут) |
| 422 | `audio_too_long` | `audio_too_long` | Аудио длиннее `--max-audio-seconds`; у лёгкого QA — также длиннее 80 с |
| 500 | `internal_error` | `internal_error` | Непредвиденная ошибка; процесс продолжает работать |

Полный QA обрезает аудио по `-t` до лимита и затем отклоняет файл, который
длиннее. Лёгкий QA декодирует файл целиком и отклоняет его до прогона модели,
если запись длиннее предела. Ошибка декода — это ошибка, а не молчаливый `PASS`.

## Длинное аудио

Оба сервиса разбирают файл целиком, без нарезки на части. Для коротких реплик
это незаметно, для длинных — нет.

**Лёгкий QA** принимает запись до 80 с включительно. Более длинная получает
`422 audio_too_long` с подсказкой разбить запись — до прогона модели, за доли
секунды. В пределах предела время растёт немного быстрее длины (CPU, два
потока):

| Аудио | Время | RTF | Пиковая память |
|---|---:|---:|---:|
| 17 с | 0,30 с | 0,018 | ≈0,8 ГБ |
| 67 с | 1,9 с | 0,029 | ≈1,1 ГБ |
| 80 с и длиннее | `422` | — | — |

**Полный QA** формально принимает до 600 с, но с длиной файла деградирует и
время, и сам результат. Замер на CPU: 16-секундная реплика, повторённая N раз
с паузами.

| Аудио | Время | RTF | Пиковая память | Слова с принудительным выравниванием | Ударение PASS / FAIL / UNKNOWN |
|---|---:|---:|---:|---:|---|
| 17 с | 1,2 с | 0,074 | ≈3,8 ГБ | 35 из 35 | 24 / 2 / 9 |
| 67 с | 5,1 с | 0,077 | ≈3,9 ГБ | 140 из 140 | 75 / 7 / 58 |
| 117 с | 10,4 с | 0,089 | — | 245 из 245 | 136 / 9 / 100 |
| 133 с | 12,1 с | 0,091 | — | 0 из 280 | 61 / 2 / 217 |
| 267 с | 33,3 с | 0,125 | ≈7,7 ГБ | 0 из 560 | 109 / 9 / 442 |
| 600 с | 126,6 с | 0,211 | ≈15 ГБ | 0 из 1260 | 243 / 14 / 1003 |

- Вердикт по ударению зависит от длины файла ещё до всяких пределов: одна и та
  же реплика даёт 26 % `UNKNOWN` отдельно и 41 % внутри файла на 67–117 с.
- Когда исчерпан бюджет принудительного выравнивания — `кадры × (2 · буквы + 1)`
  больше 20 млн ([qa-library.md](qa-library.md)), слова получают интервалы
  свободного декодирования, а `UNKNOWN` — около 80 %. На этом материале порог
  лежит между 117 и 133 с; для более быстрой речи он наступает раньше.
- Время растёт быстрее длины (RTF 0,074 → 0,211), память — примерно до 15 ГБ на
  10 минут аудио.

На GPU тот же материал считается быстрее — 0,6 с на 67 с и 16–17 с на 600 с
(RTF 0,027), — но память растёт так же: около 1,8 ГБ видеопамяти после
16-секундной записи и около 11 ГБ на 10 минутах, почти вся карта на 12 ГБ.
Распределение ударений от устройства не меняется: 600 с дают те же
243 / 14 / 1003.

Практическое правило для полного QA: присылать реплики или фрагменты до
минуты. Длинный файл не только считается медленнее — по нему больше слов
остаются без решения.

## Клиент

```bash
python - <<'PY'
import base64, json, urllib.request

audio = base64.b64encode(open("take.mp3", "rb").read()).decode("ascii")
request = urllib.request.Request(
    "http://127.0.0.1:8190/analyze",
    data=json.dumps({
        "audioBase64": audio,
        "filename": "take.mp3",
        "segments": [{"id": "u1", "text": "Приве́т, мир"}],
    }).encode("utf-8"),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(request, timeout=120) as response:
    result = json.loads(response.read())
print(result["mapping"], result["durationMs"], result["analyzeMs"])
PY
```

## Эксплуатация

- Один процесс — одна модель и один анализ за раз: запросы встают в очередь на
  блокировке. Масштабирование — несколько процессов на разных портах.
- 16-секундная запись на десктопе (16-ядерный CPU, GPU 12 ГБ): полный QA на CPU
  считает 1,2 с, на GPU — 0,35–0,5 с; лёгкий QA на CPU — 0,3 с при двух потоках,
  на GPU — 0,27 с при первом обращении и 0,08 с дальше. Это замеры на одной
  машине, а не гарантия; память и поведение на длинных файлах — в
  [deployment.md](deployment.md#ресурсы) и в разделе [Длинное аудио](#длинное-аудио).
- Сервис не пишет отчёты на диск: сохранение — забота клиента.
- systemd-юниты и установка — [deployment.md](deployment.md).
