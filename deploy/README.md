# Развёртывание

Установка и запуск HTTP-сервиса на хосте. Полное описание —
[docs/deployment.md](../docs/deployment.md), контракт сервиса —
[docs/http-service.md](../docs/http-service.md).

| Файл | Назначение |
|---|---|
| `install.sh` | venv, зависимости (`--variant cpu\|gpu`), модели с проверкой SHA256 |
| `start.sh` | запуск сервиса на переднем плане по файлу конфигурации |
| `install-systemd.sh` | экземпляр systemd: пользователь, юнит, конфигурация, запуск |
| `env/full-cpu.env` | полный QA на CPU |
| `env/full-gpu.env` | полный QA на GPU |
| `env/lite-cpu.env` | лёгкий QA на CPU |
| `env/lite-gpu.env` | лёгкий QA на GPU |
| `systemd/phonoscopic-qa@.service` | шаблон юнита; `@REPO@` заменяет `install-systemd.sh` |
| `systemd/gpu.conf` | drop-in для экземпляров на GPU: снимает фильтр узлов устройств, который скрывает GPU |

```bash
deploy/install.sh                        # установка
deploy/start.sh deploy/env/lite-cpu.env  # на переднем плане, Ctrl+C — стоп
sudo deploy/install-systemd.sh --config lite-cpu   # в фоне, автозапуск
```
