# Phonoscopic Stress QA

Библиотека проверки произношения русского языка по известному тексту. На входе —
аудио и ожидаемый текст, на выходе — таймкоды, решения об ударении и отчёт с
вердиктом `PASS` / `FAIL` / `UNKNOWN`.

Две модели, одна установка:

| | `phonoscopic-stress-v3` | `m10-ft-token` |
|---|---|---|
| Назначение | полный QA: слова, фонетика, гласные, ударение | лёгкий QA: ударение и таймкоды |
| Параметры | 315,6 млн | 19,0 млн |
| Артефакты | 1,26 ГБ | 73 МБ + лексикон 13 МБ |
| Схема отчёта | `audio-qa/1` | `pronunciation-qa/1` |
| Устройство | CPU или CUDA | CPU, CUDA опционально |
| Запись целиком | до 600 с | до 80 с |
| HTTP-сервис | `tools/qa_service.py` | `tools/pronunciation_service.py` |

Обе модели отдают один и тот же HTTP-конверт `audio-qa-service/1`: `GET /health`
и `POST /analyze`. Разница — в наполнении `report` и в честных `capabilities`.

## Быстрый старт

Нужны Python 3.12+ (закреплённые зависимости под более старые версии не
ставятся), FFmpeg в `PATH` и один из наборов зависимостей.

```bash
deploy/install.sh                      # Linux или Git Bash на Windows: всё сразу

# Или вручную
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements-cpu.txt    # GPU: requirements-gpu.txt
pip install -e .
python scripts/download-model.py       # обе модели, проверка SHA256
```

Для GPU-варианта перед запуском проверьте, что torch видит устройство:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

### Полный QA (`phonoscopic-stress-v3`)

```python
from stress_audio_qa.qa import QaEngine, write

engine = QaEngine.load("models/phonoscopic-stress-v3", device="auto")
report = engine.analyze_file("take.wav", "Приве́т, мир")
print(report.summary.overall.value)  # PASS / FAIL / UNKNOWN
write(report, "take.json")
```

```bash
python tools/qa_audio.py \
  --audio take.wav --text "Приве́т, мир" \
  --model models/phonoscopic-stress-v3 \
  --output take.json --force
```

### Лёгкий QA (`m10-ft-token`)

```python
from stress_audio_qa.pronunciation import PronunciationQa, QaOptions

qa = PronunciationQa(QaOptions(device="cpu", threads=4))
analysis = qa.analyze_file("take.wav", "Приве́т, мир")
print(analysis.report["verdict"]["status"])  # ok / issues / unknown
print(analysis.report["words"])
```

```bash
python tools/pronunciation_qa.py \
  --audio take.wav --text "Приве́т, мир" --out take.json
```

## HTTP-сервис

Оба сервиса держат одну модель в памяти и сериализуют анализ блокировкой.

```bash
# Полный QA на CPU
python tools/qa_service.py --model models/phonoscopic-stress-v3 \
  --device cpu --host 127.0.0.1 --port 8190

# Полный QA на GPU
python tools/qa_service.py --model models/phonoscopic-stress-v3 \
  --device cuda:0 --host 127.0.0.1 --port 8190

# Лёгкий QA на CPU
python tools/pronunciation_service.py --device cpu --threads 2 \
  --host 127.0.0.1 --port 8191

# Лёгкий QA на GPU
python tools/pronunciation_service.py --device cuda --threads 2 \
  --host 127.0.0.1 --port 8191
```

```bash
curl -s http://127.0.0.1:8190/health
curl -s http://127.0.0.1:8190/analyze \
  -H 'Content-Type: application/json' \
  -d '{"audioBase64":"...","filename":"take.mp3","segments":[{"id":"u1","text":"Приве́т, мир"}]}'
```

Контракт, лимиты и схема ответа — [docs/http-service.md](docs/http-service.md).

## Развёртывание

Сервис — обычный хостовый процесс: venv, модели в `models/`, systemd-юнит
для работы в фоне.

```bash
deploy/install.sh                                  # venv, зависимости, модели
deploy/start.sh deploy/env/lite-cpu.env            # на переднем плане
sudo deploy/install-systemd.sh --config lite-cpu   # в фоне, автозапуск
```

Пошаговые команды для CPU и GPU, переменные окружения и проверки — в
[docs/deployment.md](docs/deployment.md).

| Вариант | Зависимости | Устройство | Модель |
|---|---|---|---|
| CPU, полный QA | `requirements-cpu.txt` | `--device cpu` | `phonoscopic-stress-v3` |
| GPU, полный QA | `requirements-gpu.txt` | `--device cuda:0` | `phonoscopic-stress-v3` |
| CPU, лёгкий QA | `requirements-cpu.txt` | `--device cpu` | `m10-ft-token` |
| GPU, лёгкий QA | `requirements-gpu.txt` | `--device cuda` | `m10-ft-token` |

Полный QA на CPU на 16-секундной записи считается за 1,2 с; на GPU — за
0,35–0,5 с. Лёгкий QA на CPU — 0,3 с при двух потоках. Это замеры на десктопе
(16-ядерный CPU, GPU 12 ГБ), а не гарантия для сервера. Оба сервиса разбирают
файл целиком: лёгкий QA не принимает записи длиннее 80 с, а полный QA на
длинных файлах замедляется и чаще отвечает `UNKNOWN` — см.
[Длинное аудио](docs/http-service.md#длинное-аудио).

## Что проверяет библиотека

### Полный QA

1. **Слова.** Свободное декодирование буквенной головы сравнивается с ожидаемым
   текстом после lower-case и снятия ударения. Замена хотя бы одной буквы —
   `substituted`, а не «похоже».
2. **Границы.** Склейка или разрез слова при точном совпадении букв — `PASS` с
   предупреждением.
3. **Гласные.** Наличие гласного телефона и пара «ударная буква ↔ телефон».
   Пропажа безударной гласной — предупреждение, не `FAIL`.
4. **Ударение.** Для слов с известной позицией и ≥2 гласными обе головы должны
   дать одно решение. Совпало с ожиданием — `PASS`, обе дали другую позицию —
   `FAIL`, отказ или расхождение — `UNKNOWN`. Судятся и `substituted`-слова по
   forced-свидетельствам.
5. **Фонетика.** Средний постериор семейств ожидаемых букв: терпим к редукции,
   ловит чужой текст. Отдельный контур, строгий вердикт не переписывает.
6. **Согласные.** Мягкая проверка без G2P; общий вердикт не гейтит.
7. **Паузы и слоги.** Метаданные по энергии записи и гласным буквам.

### Лёгкий QA

По известному тексту выдаёт таймкоды телефонов и слов, статус произношения,
ударение, локализованные ошибки и агрегат `ok` / `issues` / `unknown`. Слова вне
лексикона оцениваются rule-based G2P-фолбэком (MIT) в мягком режиме: ошибки на
таком слове остаются предупреждениями. Абсолютной калибровки нет —
`calibrated: false`. Модель считает запись только целиком и принимает не больше
80 с: более длинная вызывает `AudioTooLongError` (подкласс `ValueError`) до
прогона модели; предел называет `qa.max_audio_seconds`.

Подробности: [docs/qa-library.md](docs/qa-library.md),
[docs/pronunciation-qa.md](docs/pronunciation-qa.md).

## Модели

### `phonoscopic-stress-v3`

Wav2Vec2ForCTC, 24 слоя, hidden 1024. Телефонная голова — 107 токенов, включая
14 ударных гласных; буквенная — 44 токена. Обучена на RUSLAN (31 ч) и betterset
(39,6 ч), тест — удержанные пассажи, книги и дикторы.

| Проверка | strict | forced |
|---|---:|---:|
| RUSLAN test | 99,21 % | 98,92 % |
| betterset test | 99,02 % | 98,52 % |
| Объединённый test | 99,08 % | 98,64 % |

Метки корпусов — silver; человеческой слуховой приёмки не было.
Карточка модели — [docs/model-card.md](docs/model-card.md).

### `m10-ft-token`

Conformer 8×320, subsampling 2 (кадр 20 мс), 19,0 млн параметров. Дистиллирована
с CTC-модели; обучена на Common Voice ru и RuLS. Ударение — 97,9 % (CV test) и
98,7 % (RuLS test). Покрытие лексикона — 94,2 % и 88,1 %.

Замеры CPU: cold start 0,57–0,71 с, warm p95 RTF 0,015 при 4 потоках.
Карточка модели — [docs/model-card-m10.md](docs/model-card-m10.md).

## Тесты

```bash
python -m unittest discover -s tests
```

Ожидаемый результат: `Ran 547 tests ... OK`. Веса для тестов не нужны: модель
подменяется крошечной Wav2Vec2-фикстурой. Нужны установленные зависимости
(`requirements-cpu.txt`): часть тестов исполняет мел-спектрограмму и
выравнивание лёгкого QA по-настоящему.

## Лицензии и атрибуция

- **Код** — MIT, [LICENSE](LICENSE).
- **Веса и лексикон моделей** — CC BY-NC 4.0,
  [LICENSE-MODEL.txt](LICENSE-MODEL.txt). Некоммерческое ограничение связано с
  данными обучения и моделью-учителем.
- **Вендоренный G2P** — MIT, `stress_audio_qa/mobile/g2p_vendor/LICENSE`.
- Атрибуция базовой модели и датасетов — [NOTICE](NOTICE).

Модель не предназначена для медицинских, юридических и иных решений с высокой
ценой ошибки. Это инструмент проверки произношения, а не общая оценка дикции.

## Статус

- Оба контура работают end-to-end: CLI, Python API и HTTP-сервис.
- `PASS` по ударению — согласие двух голов, а не калиброванная вероятность.
- Пороги фонетики стартовые, на ручном эталоне не калиброваны.
- На синтезе автоматический вердикт «ударение поставлено правильно» не выдаётся.
