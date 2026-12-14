#!/usr/bin/env bash
# Запустить HTTP-сервис по файлу конфигурации.
#
#   deploy/start.sh deploy/env/lite-cpu.env   # путь к файлу
#   deploy/start.sh lite-cpu                   # имя: /etc/phonoscopic-qa/<имя>.env
#                                              #       или deploy/env/<имя>.env
#
# Файл — строки KEY=VALUE; подстановки команд и переменных в нём нет. Скрипт не
# уходит в фон: он либо работает на переднем плане, либо его запускает systemd
# (install-systemd.sh). Переменные перечислены в docs/deployment.md.
set -euo pipefail

DEPLOY="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_DIR="$(cd "$DEPLOY/.." && pwd)"

die() { printf 'ошибка: %s\n' "$*" >&2; exit 1; }

usage() {
  cat <<EOF
Запуск HTTP-сервиса по конфигурации:

  deploy/start.sh ФАЙЛ.env      файл конфигурации
  deploy/start.sh ИМЯ            /etc/phonoscopic-qa/ИМЯ.env или deploy/env/ИМЯ.env

Конфигурации: full-cpu, full-gpu, lite-cpu, lite-gpu.
EOF
  exit "${1:-0}"
}

NAME="${1:-}"
[[ -n "$NAME" ]] || usage 2

ENV_FILE=""
if [[ -f "$NAME" ]]; then
  ENV_FILE="$NAME"
else
  for base in /etc/phonoscopic-qa "$DEPLOY/env"; do
    if [[ -f "$base/$NAME.env" ]]; then
      ENV_FILE="$base/$NAME.env"
      break
    fi
  done
  [[ -n "$ENV_FILE" ]] || die "нет конфигурации «$NAME»: жду /etc/phonoscopic-qa/$NAME.env или deploy/env/$NAME.env"
fi

SERVICE=""
DIR=""
DEVICE=""
BIND_HOST=""
PORT=""
THREADS=""
FFMPEG=""
PYTHON=""
MODEL=""
OMP_THREADS=""
EXTRA_ARGS=""

line_number=0
while IFS= read -r line || [[ -n "$line" ]]; do
  line_number=$((line_number + 1))
  line="${line%$'\r'}"
  [[ -z "$line" || "$line" == \#* ]] && continue
  key="${line%%=*}"
  value="${line#*=}"
  [[ "$key" =~ ^[A-Z_][A-Z0-9_]*$ ]] || die "$ENV_FILE:$line_number: ожидаю KEY=VALUE"
  # Парные кавычки вокруг значения снимаются, содержимое не интерпретируется.
  if [[ ${#value} -ge 2 && "$value" == \"*\" ]]; then value="${value:1:${#value}-2}"; fi
  if [[ ${#value} -ge 2 && "$value" == \'*\' ]]; then value="${value:1:${#value}-2}"; fi
  case "$key" in
    PHONOSCOPIC_SERVICE) SERVICE="$value" ;;
    PHONOSCOPIC_DIR) DIR="$value" ;;
    PHONOSCOPIC_DEVICE) DEVICE="$value" ;;
    PHONOSCOPIC_HOST) BIND_HOST="$value" ;;
    PHONOSCOPIC_PORT) PORT="$value" ;;
    PHONOSCOPIC_THREADS) THREADS="$value" ;;
    PHONOSCOPIC_FFMPEG) FFMPEG="$value" ;;
    PHONOSCOPIC_PYTHON) PYTHON="$value" ;;
    PHONOSCOPIC_MODEL) MODEL="$value" ;;
    PHONOSCOPIC_EXTRA_ARGS) EXTRA_ARGS="$value" ;;
    OMP_NUM_THREADS) OMP_THREADS="$value" ;;
    *) die "$ENV_FILE:$line_number: неизвестная переменная $key" ;;
  esac
done < "$ENV_FILE"

DIR="${DIR:-$DEFAULT_DIR}"
DEVICE="${DEVICE:-cpu}"
BIND_HOST="${BIND_HOST:-127.0.0.1}"
PORT="${PORT:-8190}"
THREADS="${THREADS:-2}"
FFMPEG="${FFMPEG:-ffmpeg}"

if [[ "$SERVICE" == lite ]]; then
  [[ "$DEVICE" =~ ^(cpu|cuda|auto)$ ]] || die "для лёгкого QA PHONOSCOPIC_DEVICE: cpu | cuda | auto"
elif [[ "$SERVICE" == full ]]; then
  [[ "$DEVICE" =~ ^(auto|cpu|cuda|cuda:[0-9]+)$ ]] || die "для полного QA PHONOSCOPIC_DEVICE: auto | cpu | cuda | cuda:N"
else
  die "PHONOSCOPIC_SERVICE должен быть full или lite (сейчас: «$SERVICE»)"
fi
[[ "$PORT" =~ ^[0-9]+$ && "$PORT" -ge 1 && "$PORT" -le 65535 ]] || die "PHONOSCOPIC_PORT — число 1–65535"
[[ "$THREADS" =~ ^[0-9]+$ ]] || die "PHONOSCOPIC_THREADS — число (0 — не ограничивать)"
[[ -z "$OMP_THREADS" || "$OMP_THREADS" =~ ^[0-9]+$ ]] || die "OMP_NUM_THREADS — число"
[[ -d "$DIR" ]] || die "нет каталога $DIR (PHONOSCOPIC_DIR)"

if [[ -z "$PYTHON" ]]; then
  for candidate in "$DIR/.venv/bin/python" "$DIR/.venv/Scripts/python.exe"; do
    if [[ -f "$candidate" ]]; then
      PYTHON="$candidate"
      break
    fi
  done
fi
[[ -n "$PYTHON" ]] || die "в $DIR нет .venv — выполните deploy/install.sh или задайте PHONOSCOPIC_PYTHON"
[[ -f "$PYTHON" ]] || command -v "$PYTHON" >/dev/null 2>&1 || die "интерпретатор не найден: $PYTHON"

command -v "$FFMPEG" >/dev/null 2>&1 \
  || printf 'предупреждение: FFmpeg не найден (%s) — сервис не сможет декодировать аудио\n' "$FFMPEG" >&2

if [[ -n "$OMP_THREADS" ]]; then
  export OMP_NUM_THREADS="$OMP_THREADS"
fi

cd "$DIR"
export PYTHONUNBUFFERED=1 PYTHONUTF8=1

if [[ "$SERVICE" == full ]]; then
  MODEL="${MODEL:-$DIR/models/phonoscopic-stress-v3}"
  [[ -f "$MODEL/model.safetensors" ]] \
    || die "нет весов $MODEL/model.safetensors — выполните python scripts/download-model.py --model v3"
  cmd=("$PYTHON" tools/qa_service.py --model "$MODEL" --device "$DEVICE" \
    --host "$BIND_HOST" --port "$PORT" --ffmpeg "$FFMPEG")
else
  [[ -f "$DIR/models/m10-ft-token/best.pt" ]] \
    || die "нет весов $DIR/models/m10-ft-token/best.pt — выполните python scripts/download-model.py --model m10"
  cmd=("$PYTHON" tools/pronunciation_service.py --device "$DEVICE" --threads "$THREADS" \
    --host "$BIND_HOST" --port "$PORT" --ffmpeg "$FFMPEG")
fi

if [[ -n "$EXTRA_ARGS" ]]; then
  # Дополнительные аргументы сервиса, разделённые пробелами.
  read -r -a extra <<< "$EXTRA_ARGS"
  cmd+=(${extra+"${extra[@]}"})
fi

exec "${cmd[@]}"
