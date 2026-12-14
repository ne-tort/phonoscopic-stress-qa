#!/usr/bin/env bash
# Установить HTTP-сервис как экземпляр systemd и запустить его.
#
#   sudo deploy/install-systemd.sh --config lite-cpu
#   sudo deploy/install-systemd.sh --config full-gpu --port 8192
#
# Требует выполненный заранее deploy/install.sh в том же каталоге. Конфигурация
# копируется в /etc/phonoscopic-qa/<имя>.env один раз; дальнейшие правки —
# только в этот файл, затем sudo systemctl restart phonoscopic-qa@<имя>.
set -euo pipefail

USER_NAME="phonoscopic-qa"
UNIT="phonoscopic-qa@"
CONFIG=""
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OPT_PORT=""
OPT_DEVICE=""
OPT_HOST=""
OPT_THREADS=""
START=1
WAIT=180

log() { printf '==> %s\n' "$*"; }
die() { printf 'ошибка: %s\n' "$*" >&2; exit 1; }

usage() {
  cat <<EOF
Установка HTTP-сервиса как экземпляра systemd.

  sudo deploy/install-systemd.sh --config ИМЯ [--repo КАТАЛОГ]
                                 [--port N] [--device УСТРОЙСТВО] [--host АДРЕС]
                                 [--threads N] [--no-start] [--wait СЕКУНД]

  --config    full-cpu, full-gpu, lite-cpu или lite-gpu
  --repo      каталог с установленным репозиторием (по умолчанию — этот)
  --port      переопределить порт конфигурации (1–65535)
  --device    переопределить устройство: полный QA — cpu, cuda, cuda:N, auto;
              лёгкий QA — cpu, cuda, auto
  --host      переопределить адрес прослушивания (по умолчанию 127.0.0.1)
  --threads   переопределить число потоков (только лёгкий QA)
  --no-start  установить и включить, но не запускать
  --wait      сколько секунд ждать ответ /health (по умолчанию 180)
EOF
  exit "${1:-0}"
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
    --config|--repo|--port|--device|--host|--threads|--wait)
      [[ $# -ge 2 ]] || die "у $1 нет значения"
      case "$1" in
        --config) CONFIG="$2" ;;
        --repo) REPO="$2" ;;
        --port) OPT_PORT="$2" ;;
        --device) OPT_DEVICE="$2" ;;
        --host) OPT_HOST="$2" ;;
        --threads) OPT_THREADS="$2" ;;
        --wait) WAIT="$2" ;;
      esac
      shift 2
      ;;
    --no-start) START=0; shift ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; die "неизвестный аргумент: $1" ;;
  esac
done
[[ "$CONFIG" =~ ^(full|lite)-(cpu|gpu)$ ]] || { usage >&2; die "--config: full-cpu, full-gpu, lite-cpu или lite-gpu"; }
[[ "$WAIT" =~ ^[0-9]+$ ]] || die "--wait — число секунд"
[[ -z "$OPT_PORT" || ( "$OPT_PORT" =~ ^[0-9]+$ && "$OPT_PORT" -ge 1 && "$OPT_PORT" -le 65535 ) ]] \
  || die "--port — число 1–65535"
[[ -z "$OPT_THREADS" || "$OPT_THREADS" =~ ^[0-9]+$ ]] || die "--threads — число (0 — не ограничивать)"
[[ -z "$OPT_THREADS" || "$CONFIG" == lite-* ]] || die "--threads имеет смысл только для лёгкого QA"
if [[ -n "$OPT_DEVICE" ]]; then
  if [[ "$CONFIG" == lite-* ]]; then
    [[ "$OPT_DEVICE" =~ ^(cpu|cuda|auto)$ ]] || die "--device: для лёгкого QA cpu, cuda или auto"
  else
    [[ "$OPT_DEVICE" =~ ^(auto|cpu|cuda|cuda:[0-9]+)$ ]] || die "--device: для полного QA auto, cpu, cuda или cuda:N"
  fi
fi

[[ $EUID -eq 0 ]] || die "нужен root: sudo $0 --config $CONFIG"
[[ -d /run/systemd/system ]] || die "системой управляет не systemd; запустите сервис на переднем плане: deploy/start.sh"
for tool in systemctl useradd runuser install; do
  command -v "$tool" >/dev/null 2>&1 || die "нет команды $tool"
done

# --- репозиторий и пользователь ----------------------------------------------

REPO="$(cd "$REPO" && pwd)"
[[ "$REPO" =~ ^/[A-Za-z0-9._/-]+$ ]] || die "в пути репозитория есть пробелы или особые символы: $REPO"
case "$REPO" in
  /home/*|/root/*|/run/user/*)
    die "репозиторий в $REPO недоступен сервису (ProtectHome). Перенесите каталог, например в /opt/phonoscopic-stress-qa, и выполните там deploy/install.sh" ;;
esac
for required in deploy/start.sh "deploy/env/$CONFIG.env" "deploy/systemd/$UNIT.service"; do
  [[ -f "$REPO/$required" ]] || die "нет файла $REPO/$required"
done
[[ -x "$REPO/deploy/start.sh" ]] || die "$REPO/deploy/start.sh не исполняемый: chmod +x $REPO/deploy/start.sh"
if [[ "$CONFIG" == lite-* ]]; then
  WEIGHTS="models/m10-ft-token/best.pt"
else
  WEIGHTS="models/phonoscopic-stress-v3/model.safetensors"
fi
[[ -x "$REPO/.venv/bin/python" ]] || die "в $REPO нет venv — выполните deploy/install.sh"

if ! id -u "$USER_NAME" >/dev/null 2>&1; then
  NOLOGIN="$(command -v nologin || true)"
  useradd --system --user-group --home-dir /var/lib/phonoscopic-qa --shell "${NOLOGIN:-/usr/sbin/nologin}" "$USER_NAME"
  log "Создан системный пользователь $USER_NAME"
fi

for path in "$REPO/.venv/bin/python" "$REPO/deploy/start.sh" "$REPO/$WEIGHTS"; do
  if ! runuser -u "$USER_NAME" -- test -r "$path"; then
    die "пользователь $USER_NAME не может прочитать $path. Выдайте право чтения на репозиторий:
  setfacl -R -m \"u:$USER_NAME:rX\" \"$REPO\""
  fi
done

# --- юнит, конфигурация, drop-in ---------------------------------------------

sed "s|@REPO@|$REPO|g" "$REPO/deploy/systemd/$UNIT.service" > "/etc/systemd/system/$UNIT.service"
chmod 0644 "/etc/systemd/system/$UNIT.service"

install -d -m 0755 /etc/phonoscopic-qa
ENV_FILE="/etc/phonoscopic-qa/$CONFIG.env"
if [[ -f "$ENV_FILE" ]]; then
  log "Конфигурация уже есть, оставляю: $ENV_FILE"
else
  cp "$REPO/deploy/env/$CONFIG.env" "$ENV_FILE"
fi
override() {
  [[ -n "$2" ]] || return 0
  if grep -q "^$1=" "$ENV_FILE"; then
    sed -i "s|^$1=.*|$1=$2|" "$ENV_FILE"
  else
    printf '%s=%s\n' "$1" "$2" >> "$ENV_FILE"
  fi
}
override PHONOSCOPIC_PORT "$OPT_PORT"
override PHONOSCOPIC_DEVICE "$OPT_DEVICE"
override PHONOSCOPIC_HOST "$OPT_HOST"
override PHONOSCOPIC_THREADS "$OPT_THREADS"
chown "root:$USER_NAME" "$ENV_FILE"
chmod 0640 "$ENV_FILE"

INSTANCE="$UNIT$CONFIG"
DROP_IN="/etc/systemd/system/$INSTANCE.service.d/gpu.conf"
if [[ "$CONFIG" == *-gpu ]]; then
  install -D -m 0644 "$REPO/deploy/systemd/gpu.conf" "$DROP_IN"
else
  rm -f "$DROP_IN"
fi

systemctl daemon-reload
systemctl enable "$INSTANCE" >/dev/null
# Без секции [Install] в шаблоне enable молча ничего не делает — экземпляр остаётся static.
[[ "$(systemctl is-enabled "$INSTANCE")" == enabled ]] \
  || die "автозапуск $INSTANCE не включился (состояние: $(systemctl is-enabled "$INSTANCE" 2>&1)); проверьте секцию [Install] в deploy/systemd/$UNIT.service"

# --- запуск и проверка --------------------------------------------------------

health_url() {
  local host port
  host="$(sed -n 's/^PHONOSCOPIC_HOST=//p' "$ENV_FILE" | tail -n 1)"
  port="$(sed -n 's/^PHONOSCOPIC_PORT=//p' "$ENV_FILE" | tail -n 1)"
  host="${host:-127.0.0.1}"
  port="${port:-8190}"
  case "$host" in
    0.0.0.0) host="127.0.0.1" ;;
    ::) host="[::1]" ;;
  esac
  echo "http://$host:$port/health"
}

http_ok() {
  if command -v curl >/dev/null 2>&1; then
    curl --silent --fail --max-time 2 "$1" >/dev/null 2>&1
  else
    "$REPO/.venv/bin/python" - "$1" <<'PY'
import sys
import urllib.request

try:
    sys.exit(0 if urllib.request.urlopen(sys.argv[1], timeout=2).status == 200 else 1)
except OSError:
    sys.exit(1)
PY
  fi
}

if [[ "$START" == 1 ]]; then
  URL="$(health_url)"
  log "Запускаю $INSTANCE и жду ответ $URL (до $WAIT с)"
  systemctl restart "$INSTANCE"
  deadline=$((SECONDS + WAIT))
  while (( SECONDS < deadline )); do
    if http_ok "$URL"; then
      log "Сервис отвечает: $URL"
      if command -v curl >/dev/null 2>&1; then
        curl --silent --max-time 5 "$URL"
        echo
      fi
      break
    fi
    if [[ "$(systemctl show --property=NRestarts --value "$INSTANCE")" -ge 2 ]]; then
      break
    fi
    sleep 1
  done
  if ! http_ok "$URL"; then
    systemctl --no-pager --lines 0 status "$INSTANCE" || true
    journalctl --no-pager --lines 40 --unit "$INSTANCE" || true
    if [[ "$(systemctl show --property=NRestarts --value "$INSTANCE")" -ge 2 ]]; then
      die "сервис падает при старте (systemd уже перезапускал его) — причина в журнале выше"
    fi
    die "сервис не ответил на /health за $WAIT с — смотрите журнал выше"
  fi
fi

cat <<EOF
Готово: $INSTANCE — $(systemctl is-active "$INSTANCE")
  журнал:    sudo journalctl -u $INSTANCE -f
  перезапуск: sudo systemctl restart $INSTANCE
  остановка:  sudo systemctl disable --now $INSTANCE
  конфигурация: $ENV_FILE (после правки — перезапуск)
EOF
