# Развёртывание

HTTP-сервис — обычный процесс на хосте: виртуальное окружение внутри каталога
репозитория, модели в `models/`, для работы в фоне — по одному экземпляру
systemd на каждую конфигурацию. Контракт самого сервиса — в
[http-service.md](http-service.md).

## Варианты

| Конфигурация | Контур | Зависимости | Устройство | Порт | Модель |
|---|---|---|---|---|---|
| `full-cpu` | полный QA | `requirements-cpu.txt` | `cpu` | 8190 | `phonoscopic-stress-v3` |
| `full-gpu` | полный QA | `requirements-gpu.txt` | `cuda:0` | 8190 | `phonoscopic-stress-v3` |
| `lite-cpu` | лёгкий QA | `requirements-cpu.txt` | `cpu` | 8191 | `m10-ft-token` |
| `lite-gpu` | лёгкий QA | `requirements-gpu.txt` | `cuda` | 8191 | `m10-ft-token` |

Нужны Python 3.12+ с модулем `venv` (в Debian и Ubuntu — пакет `python3-venv`)
и FFmpeg в `PATH`. Системный Python в Ubuntu 22.04 и Debian 12 старее —
установите интерпретатор 3.12+ и передайте его в `--python`. Для GPU — драйвер
NVIDIA с поддержкой CUDA 13.0: набор инструментов CUDA не требуется, среда
исполнения уже входит в wheels torch.

Порты в таблице — значения по умолчанию; `full-*` и `lite-*` можно держать на
одном хосте одновременно. Пары `full-cpu`/`full-gpu` и `lite-cpu`/`lite-gpu`
слушают один и тот же порт: второй экземпляр пары ставьте с `--port` (например,
8192 и 8193). Устройство `auto` выбирает CUDA, если она доступна,
иначе CPU. Указать конкретное устройство (`cuda:1`) может только полный QA:
`QaOptions` лёгкого QA принимает `cpu`, `cuda`, `auto`.

## Установка

```bash
git clone https://github.com/ne-tort/phonoscopic-stress-qa.git /opt/phonoscopic-stress-qa
cd /opt/phonoscopic-stress-qa

deploy/install.sh                              # CPU, обе модели
deploy/install.sh --variant gpu --models m10   # CUDA, только компактная модель
deploy/install.sh --variant cpu --with-tests   # CPU + прогон тестов
```

`deploy/install.sh` по шагам: создаёт `.venv` в каталоге репозитория (если его
нет), ставит `requirements-<variant>.txt` и сам пакет в режиме editable,
проверяет, что torch видит устройство (для `gpu` отсутствие CUDA — ошибка), и
скачивает модели через `scripts/download-model.py` с проверкой SHA256.

| Аргумент | Значение |
|---|---|
| `--variant cpu\|gpu` | какой набор зависимостей ставить (по умолчанию `cpu`) |
| `--python ИНТЕРПРЕТАТОР` | чем создать venv (по умолчанию `python3`), 3.12+; нужен, только пока venv нет |
| `--models all\|v3\|m10` | какие модели скачать (по умолчанию `all`) |
| `--v3-url`, `--m10-url` | зеркало весов: `https://` или `file://` |
| `--m10-sha256` | ожидаемый SHA256 архива, если загружается собственная сборка |
| `--with-tests` | после установки выполнить `python -m unittest discover -s tests` |

Повторный запуск безопасен: существующий venv используется, модели не
скачиваются заново, пока хеши совпадают. Сменить вариант после установки можно
тем же скриптом с другим `--variant`. `--python` при повторном запуске не
нужен: работает уже созданный venv, даже если системный `python3` старее 3.12.
Сменить интерпретатор venv можно, удалив `.venv` и передав новый `--python`.

Каталог для systemd-установки — вне `/home`, `/root` и `/run/user`: сервис
работает с `ProtectHome=yes` и не увидит оттуда файлы. Скрипт остановит
установку с подсказкой.

## Запуск

### На переднем плане

```bash
deploy/start.sh deploy/env/lite-cpu.env   # путь к файлу
deploy/start.sh lite-cpu                  # имя: /etc/phonoscopic-qa/lite-cpu.env
                                          #       или deploy/env/lite-cpu.env
curl -s http://127.0.0.1:8191/health
```

Скрипт не уходит в фон: `Ctrl+C` останавливает сервис. На Windows те же скрипты
запускаются из Git Bash, но только этим способом — systemd там нет.

### В фоне (Linux, systemd)

```bash
sudo deploy/install-systemd.sh --config lite-cpu
sudo deploy/install-systemd.sh --config full-gpu --port 8192
```

Скрипт создаёт системного пользователя `phonoscopic-qa`, ставит шаблон юнита
`phonoscopic-qa@.service`, копирует конфигурацию в `/etc/phonoscopic-qa/<имя>.env`,
включает автозапуск, перезапускает экземпляр и ждёт ответа `/health`. Для
экземпляров `*-gpu` добавляет drop-in, который снимает фильтр узлов устройств —
без него драйвер CUDA не открывает GPU.

| Аргумент | Значение |
|---|---|
| `--config ИМЯ` | `full-cpu`, `full-gpu`, `lite-cpu`, `lite-gpu` (обязательный) |
| `--repo КАТАЛОГ` | установленный репозиторий (по умолчанию — тот, из которого запущен скрипт) |
| `--port`, `--host` | переопределить порт и адрес прослушивания |
| `--device` | полный QA: `cpu`, `cuda`, `cuda:N`, `auto`; лёгкий QA: `cpu`, `cuda`, `auto` |
| `--threads N` | число потоков torch (только лёгкий QA) |
| `--no-start` | установить и включить, но не запускать |
| `--wait СЕКУНД` | сколько ждать `/health` (по умолчанию 180) |

Конфигурация копируется один раз: дальнейшие правки — в
`/etc/phonoscopic-qa/<имя>.env`, затем `systemctl restart`.

```bash
systemctl status phonoscopic-qa@lite-cpu
sudo journalctl -u phonoscopic-qa@lite-cpu -f
sudo systemctl restart phonoscopic-qa@lite-cpu
sudo systemctl disable --now phonoscopic-qa@lite-cpu   # остановить и снять автозапуск
```

## Конфигурация

Файл — строки `KEY=VALUE`. Подстановок команд и переменных нет, парные кавычки
вокруг значения снимаются, неизвестный ключ — ошибка при старте.

| Переменная | По умолчанию | Значение |
|---|---|---|
| `PHONOSCOPIC_SERVICE` | — | `full` или `lite` (обязательная) |
| `PHONOSCOPIC_DIR` | каталог репозитория | где лежат `tools/`, `models/`, `.venv/` |
| `PHONOSCOPIC_DEVICE` | `cpu` | `cpu`, `cuda`, `auto`; для полного QA ещё `cuda:N` |
| `PHONOSCOPIC_HOST` | `127.0.0.1` | адрес прослушивания |
| `PHONOSCOPIC_PORT` | `8190` | порт, 1–65535 |
| `PHONOSCOPIC_THREADS` | `2` | потоки torch; `0` — не ограничивать (только лёгкий QA) |
| `PHONOSCOPIC_FFMPEG` | `ffmpeg` | исполняемый файл FFmpeg |
| `PHONOSCOPIC_PYTHON` | `.venv` репозитория | интерпретатор |
| `PHONOSCOPIC_MODEL` | `models/phonoscopic-stress-v3` | каталог модели (только полный QA) |
| `PHONOSCOPIC_EXTRA_ARGS` | — | дополнительные аргументы сервиса через пробел |
| `OMP_NUM_THREADS` | не задаётся | потоки OpenMP; в `full-*.env` закомментировано |

`PHONOSCOPIC_EXTRA_ARGS` делится по пробелам, поэтому значения с пробелами
через него не передать. Допустимые аргументы — в таблице
[http-service.md](http-service.md#запуск).

Сервис слушает `127.0.0.1` и не проверяет подлинность клиента. Для доступа
снаружи нужен обратный прокси с аутентификацией; `PHONOSCOPIC_HOST=0.0.0.0`
открывает порт всем интерфейсам хоста.

## Ресурсы

Ориентир для планирования — замер на десктопе: 16-ядерный CPU (32 потока), GPU
12 ГБ, 64 ГБ RAM; старт сервиса и анализ 16-секундной записи MP3.

| Конфигурация | Старт | Анализ | Память после загрузки | Пиковая память |
|---|---:|---:|---:|---:|
| `full-cpu` | 4,3 с | 1,2 с | 1,9 ГБ | 4,0 ГБ |
| `full-gpu` | 4,5 с | 0,35–0,5 с | 2,0 ГБ | 3,3 ГБ |
| `lite-cpu` | 2,8 с | 0,3 с | 0,8 ГБ | 0,9 ГБ |
| `lite-gpu` | 2,8 с | 0,27 с, затем 0,08 с | 0,9 ГБ | 1,2 ГБ |

Память — RSS процесса по данным стенда замера, с запасом до 0,1 ГБ на сам
стенд; для `*-gpu` память видеокарты в таблицу не входит. Это не гарантия: на
сервере с одним-двумя ядрами числа будут другими.

Те же точки на Linux (Ubuntu 22.04, экземпляр systemd, то же железо):

| Конфигурация | Старт | Анализ 16 с | RSS после запросов | Видеопамять |
|---|---:|---:|---:|---:|
| `full-cpu` | 4 с | 1,2 с, затем 1,0 с | 1,9 ГБ | — |
| `full-gpu` | 5 с | 0,45 с, затем 0,14 с | 1,5 ГБ | +1,4 ГБ после загрузки, +1,8 ГБ после запроса |
| `lite-cpu` | 3 с | 0,35 с, затем 0,29 с | 0,7 ГБ | — |
| `lite-gpu` | 3 с | 0,4–0,7 с, затем 0,09 с | 1,4 ГБ | +0,3 ГБ после загрузки, +0,4 ГБ после запроса |

Старт — до первого ответа `/health` после `systemctl restart`. Видеопамять —
прирост занятости карты целиком (`nvidia-smi`), карта одна; RSS у `*-gpu` выше,
чем на CPU, из-за CUDA-библиотек torch.

Память и время зависят от длины записи. Лёгкий QA работает только с файлами до
80 с; полный QA на 10 минутах аудио занимает около 15 ГБ RAM и считает их около
130 с на CPU, на GPU — около 17 с и около 11 ГБ видеопамяти, то есть почти всю
карту на 12 ГБ. Детали в [http-service.md](http-service.md#длинное-аудио).
Под память сервера планируйте реальную длину фрагментов.

## Проверка

```bash
curl -s http://127.0.0.1:8191/health
```

`ok: true`, имя модели и устройство в `model`, `capabilities` без `phonetic` и
`vowels` у лёгкого QA. Запрос анализа — пример в
[http-service.md](http-service.md#клиент).

## Изоляция сервиса

Экземпляр systemd запускается от системного пользователя `phonoscopic-qa`:

* вся файловая система доступна только на чтение, запись — в
  `/var/lib/phonoscopic-qa` (кэши torch и transformers) и в частный `/tmp`
  (временные файлы аудио);
* `/home`, `/root` скрыты; устройства — только псевдоустройства; у экземпляров
  `*-gpu` drop-in `gpu.conf` снимает фильтр узлов устройств (`PrivateDevices`,
  `ProtectClock`), иначе драйвер CUDA не открывает устройство GPU;
* без прав суперпользователя, без capabilities, с запретом повышения привилегий
  (поэтому системные часы недоступны сервису и в экземплярах на GPU).

Пользователю `phonoscopic-qa` нужен доступ на чтение к каталогу репозитория
venv и весов. Если репозиторий клонировался с ограничительными правами:

```bash
sudo setfacl -R -m "u:phonoscopic-qa:rX" /opt/phonoscopic-stress-qa
```

Если GPU-экземпляр падает при старте с `Found no NVIDIA driver` в журнале,
проверьте, что CUDA видна от имени пользователя сервиса вне systemd:

```bash
sudo -u phonoscopic-qa /opt/phonoscopic-stress-qa/.venv/bin/python -c "import torch; print(torch.cuda.is_available())"
```

`False` — проблема в системе, а не в изоляции юнита. Устройства `/dev/nvidia*`
драйвер NVIDIA создаёт при первом обращении от имени привилегированного
процесса, а сервису повышение привилегий запрещено. Помогает демон
`nvidia-persistenced` или любой запуск CUDA от имени администратора после
загрузки. В WSL2 GPU доступен через `/dev/dxg`, узлов `/dev/nvidia*` там нет.

## Обновление

```bash
cd /opt/phonoscopic-stress-qa
git pull
deploy/install.sh --variant cpu            # тот же вариант, что при установке
sudo systemctl restart phonoscopic-qa@lite-cpu
```

`install.sh` дозагрузит недостающие модели и обновит пакет; конфигурация в
`/etc/phonoscopic-qa/` не трогается. `--python` не нужен — используется venv,
созданный при установке. Шаблон юнита обновится при повторном запуске
`install-systemd.sh` — сделайте это, если менялся `deploy/systemd/`.

## Удаление

```bash
sudo systemctl disable --now phonoscopic-qa@lite-cpu   # для каждого установленного экземпляра
sudo rm /etc/systemd/system/phonoscopic-qa@.service
sudo rm -r /etc/systemd/system/phonoscopic-qa@lite-gpu.service.d   # для каждого экземпляра на GPU
sudo rm -r /etc/phonoscopic-qa
sudo systemctl daemon-reload
sudo userdel phonoscopic-qa
sudo rm -r /var/lib/phonoscopic-qa
rm -r /opt/phonoscopic-stress-qa
```

Все экземпляры останавливаются до удаления шаблона. Каталог `.service.d` есть
только у экземпляров `*-gpu`. Последняя команда — от имени владельца каталога
репозитория.
