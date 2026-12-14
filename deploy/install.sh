#!/usr/bin/env bash
# Установка на хост: venv, зависимости (CPU или CUDA) и модели.
#
#   deploy/install.sh                       # CPU, обе модели
#   deploy/install.sh --variant gpu         # сборка torch с CUDA
#   deploy/install.sh --models m10          # только компактная модель
#   deploy/install.sh --with-tests          # прогнать тесты после установки
#
# Скрипт можно запускать из любого каталога; venv создаётся в .venv/ внутри
# репозитория. Описание вариантов и запуск в фоне — docs/deployment.md.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VARIANT=cpu
PYTHON=python3
MODELS=all
RUN_TESTS=0
V3_URL=""
M10_URL=""

log() { printf '==> %s\n' "$*"; }
warn() { printf 'предупреждение: %s\n' "$*" >&2; }
die() { printf 'ошибка: %s\n' "$*" >&2; exit 1; }

usage() {
  cat <<EOF
Установка: venv, зависимости и модели.

  deploy/install.sh [--variant cpu|gpu] [--python ИНТЕРПРЕТАТОР]
                    [--models all|v3|m10] [--v3-url URL] [--m10-url URL]
                    [--with-tests]

  --variant     cpu — сборка torch без CUDA (по умолчанию);
                gpu  — сборка torch с CUDA 13.0
  --python      интерпретатор, которым создаётся venv (по умолчанию python3), 3.12+;
                при повторном запуске не нужен — используется существующий venv
  --models      какие модели скачать (по умолчанию all)
  --v3-url      зеркало весов phonoscopic-stress-v3 (по умолчанию GitHub Release)
  --m10-url     зеркало архива m10-ft-token (по умолчанию GitHub Release)
  --with-tests  прогнать python -m unittest discover -s tests
EOF
}

# --ключ=значение → --ключ значение
arguments=()
for argument in "$@"; do
  case "$argument" in
    --*=*) arguments+=("${argument%%=*}" "${argument#*=}") ;;
    *) arguments+=("$argument") ;;
  esac
done
set -- ${arguments+"${arguments[@]}"}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --variant|--python|--models|--v3-url|--m10-url)
      [[ $# -ge 2 ]] || die "у $1 нет значения"
      case "$1" in
        --variant) VARIANT="$2" ;;
        --python) PYTHON="$2" ;;
        --models) MODELS="$2" ;;
        --v3-url) V3_URL="$2" ;;
        --m10-url) M10_URL="$2" ;;
      esac
      shift 2
      ;;
    --with-tests) RUN_TESTS=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; die "неизвестный аргумент: $1" ;;
  esac
done
[[ "$VARIANT" == cpu || "$VARIANT" == gpu ]] || die "--variant: cpu или gpu"
[[ "$MODELS" == all || "$MODELS" == v3 || "$MODELS" == m10 ]] || die "--models: all, v3 или m10"

# --- venv -------------------------------------------------------------------

venv_python() {
  if [[ -x "$REPO/.venv/bin/python" ]]; then
    echo "$REPO/.venv/bin/python"
  elif [[ -f "$REPO/.venv/Scripts/python.exe" ]]; then
    echo "$REPO/.venv/Scripts/python.exe"
  fi
}

if [[ -z "$(venv_python)" ]]; then
  # --python нужен только здесь, чтобы создать venv. Проверки стоят до создания venv:
  # отказ понятнее стены текста от pip (закреплённые зависимости не ставятся на более
  # старых версиях — numpy 2.5 требует 3.12). При готовом venv интерпретатор --python
  # не запрашивается: на хосте со старым системным python3 повторный запуск проходит.
  command -v "$PYTHON" >/dev/null 2>&1 || die "интерпретатор не найден: $PYTHON (--python /путь/к/python3.12)"
  "$PYTHON" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)' 2>/dev/null \
    || die "нужен Python 3.12 или новее, закреплённые зависимости на более старых не ставятся; $PYTHON — $($PYTHON --version 2>&1)"
  log "Создаю venv: $REPO/.venv"
  "$PYTHON" -m venv "$REPO/.venv"
fi
PY="$(venv_python)"
[[ -n "$PY" ]] || die "venv создан, но интерпретатор в нём не найден"
log "Python: $PY ($("$PY" --version 2>&1))"

# --- зависимости ------------------------------------------------------------

log "Ставлю зависимости: requirements-$VARIANT.txt"
"$PY" -m pip install --quiet --upgrade pip || warn "pip не обновился, продолжаю с текущим"
"$PY" -m pip install -r "$REPO/requirements-$VARIANT.txt"
"$PY" -m pip install -e "$REPO"

if ! "$PY" - "$VARIANT" <<'PY'
import sys

import torch

variant = sys.argv[1]
available = torch.cuda.is_available()
line = f"torch {torch.__version__} | CUDA доступна: {available}"
if available:
    line += f" | {torch.cuda.get_device_name(0)}"
print(line)
sys.exit(1 if variant == "gpu" and not available else 0)
PY
then
  die "torch не видит CUDA. Для варианта gpu нужен драйвер NVIDIA с поддержкой CUDA 13.0;
без него устанавливайте --variant cpu."
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
  warn "FFmpeg не найден в PATH: HTTP-сервисы и форматы кроме WAV работать не будут.
       Ubuntu/Debian: sudo apt install ffmpeg"
fi

# --- модели -----------------------------------------------------------------

log "Скачиваю модели: $MODELS"
download_args=(--model "$MODELS")
[[ -n "$V3_URL" ]] && download_args+=(--v3-url "$V3_URL")
[[ -n "$M10_URL" ]] && download_args+=(--m10-url "$M10_URL")
"$PY" "$REPO/scripts/download-model.py" ${download_args+"${download_args[@]}"}

# --- тесты и итог ------------------------------------------------------------

if [[ "$RUN_TESTS" == 1 ]]; then
  log "Прогоняю тесты"
  (cd "$REPO" && "$PY" -m unittest discover -s tests)
fi

cat <<EOF
Готово: $REPO
  Python:  $PY
  Вариант: $VARIANT
  Модели:  $MODELS

Запуск вручную (Ctrl+C останавливает):
  $REPO/deploy/start.sh $REPO/deploy/env/lite-cpu.env

Проверка: curl -s http://127.0.0.1:8191/health
Работа в фоне (Linux, systemd): sudo $REPO/deploy/install-systemd.sh --config lite-cpu
EOF
