#!/usr/bin/env bash
# Install the pi5-laser-spot stage, detector and units on the Pi.
#
# Runs as root ON the Pi from a staged copy of the project. Touches nothing
# outside deploy/allowlist.txt. Every pre-existing target is hashed and backed
# up to a timestamped directory with a JSON manifest before it is replaced, so
# deploy/rollback.sh can restore the exact previous state.
#
# Usage: sudo bash <stage>/deploy/deploy.sh
set -euo pipefail

STAGE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT=/opt/pi5-laser-spot
UNIT_DIR=/etc/systemd/system
MEDIAMTX_CONF=/etc/mediamtx.yml
MEDIAMTX_BIN=/usr/local/bin/mediamtx
RUN_USER=freddyfan
RUN_GROUP=freddyfan
TS="$(date -u +%Y%m%dT%H%M%SZ)"
BACKUP_DIR="$ROOT/backups/$TS"
MANIFEST="$BACKUP_DIR/manifest.json"

UNITS=(
  laser-simulator-web.service
  laser-simulator-kiosk.service
  laser-spot-detector.service
)

say() { printf '[deploy] %s\n' "$*"; }

if [[ "$(id -u)" != "0" ]]; then
  say "must run as root"
  exit 1
fi

# ---------------------------------------------------------------- allowlist
# Refuse to run if the staged allowlist is not the expected exact set.
EXPECTED_ALLOWLIST="$ROOT/
$UNIT_DIR/laser-simulator-web.service
$UNIT_DIR/laser-simulator-kiosk.service
$UNIT_DIR/laser-spot-detector.service
$MEDIAMTX_CONF"
ACTUAL_ALLOWLIST="$(grep -vE '^\s*(#|$)' "$STAGE/deploy/allowlist.txt")"
if [[ "$ACTUAL_ALLOWLIST" != "$EXPECTED_ALLOWLIST" ]]; then
  say "allowlist mismatch; refusing to deploy"
  diff <(printf '%s\n' "$EXPECTED_ALLOWLIST") <(printf '%s\n' "$ACTUAL_ALLOWLIST") || true
  exit 1
fi

# Presence of $ROOT must be judged BEFORE the backup dir (which lives inside
# it) is created, or a first deploy would record itself as PRESENT.
if [[ -e "$ROOT" ]]; then ROOT_PRE_EXISTING=1; else ROOT_PRE_EXISTING=0; fi
mkdir -p "$BACKUP_DIR"
chmod 0755 "$ROOT" "$ROOT/backups" "$BACKUP_DIR"

# ------------------------------------------------------------------ manifest
# One tab-separated row per allowlisted target: path, PRESENT/ABSENT, sha256,
# mode, owner, backup artifact. Converted to JSON below.
RECORDS="$BACKUP_DIR/manifest.tsv"
: > "$RECORDS"

record() {
  # record <target-path> <backup-artifact-name>
  local target="$1" name="$2" status sha mode owner backup exists
  sha="-"; mode="-"; owner="-"; backup="-"
  if [[ "$target" == "$ROOT" ]]; then
    exists="$ROOT_PRE_EXISTING"
  elif [[ -e "$target" ]]; then
    exists=1
  else
    exists=0
  fi
  if [[ "$exists" == "1" ]]; then
    status=PRESENT
    mode="$(stat -c '%a' "$target")"
    owner="$(stat -c '%U:%G' "$target")"
    if [[ -f "$target" ]]; then
      sha="$(sha256sum "$target" | awk '{print $1}')"
      cp -a "$target" "$BACKUP_DIR/$name"
      backup="$BACKUP_DIR/$name"
    elif [[ -d "$target" ]]; then
      tar -C "$(dirname "$target")" --exclude=backups -czf "$BACKUP_DIR/$name" "$(basename "$target")"
      sha="$(sha256sum "$BACKUP_DIR/$name" | awk '{print $1}')"
      backup="$BACKUP_DIR/$name"
    fi
  else
    status=ABSENT
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$target" "$status" "$sha" "$mode" "$owner" "$backup" >> "$RECORDS"
  say "$status $target"
}

record "$ROOT" "opt-pi5-laser-spot.tar.gz"
for unit in "${UNITS[@]}"; do
  record "$UNIT_DIR/$unit" "$unit"
done
record "$MEDIAMTX_CONF" "mediamtx.yml"

TS="$TS" BACKUP_DIR="$BACKUP_DIR" ROOT="$ROOT" RECORDS="$RECORDS" MANIFEST="$MANIFEST" \
python3 - <<'PY'
import json, os
rows = []
with open(os.environ["RECORDS"], encoding="utf-8") as handle:
    for line in handle:
        path, status, sha, mode, owner, backup = line.rstrip("\n").split("\t")
        none = lambda v: None if v == "-" else v
        rows.append({
            "path": path, "status": status, "sha256": none(sha),
            "mode": none(mode), "owner": none(owner), "backup": none(backup),
        })
backup_dir = os.environ["BACKUP_DIR"]
manifest = {
    "timestamp_utc": os.environ["TS"],
    "backup_dir": backup_dir,
    "rollback_command": f"sudo bash {os.environ['ROOT']}/deploy/rollback.sh {backup_dir}",
    "files": rows,
}
with open(os.environ["MANIFEST"], "w", encoding="utf-8") as handle:
    json.dump(manifest, handle, indent=2)
    handle.write("\n")
PY
say "manifest written to $MANIFEST"

# ------------------------------------------------- mediamtx exact path addition
CANDIDATE="$BACKUP_DIR/mediamtx.candidate.yml"
if grep -qE '^[[:space:]]+laser:' "$MEDIAMTX_CONF"; then
  say "mediamtx already declares the laser path; config unchanged"
  cp -a "$MEDIAMTX_CONF" "$CANDIDATE"
  MEDIAMTX_CHANGED=0
else
  cp -a "$MEDIAMTX_CONF" "$CANDIDATE"
  cat "$STAGE/deploy/mediamtx_laser_path.yml" >> "$CANDIDATE"
  MEDIAMTX_CHANGED=1
fi

say "validating candidate config with the installed binary"
if ! "$MEDIAMTX_BIN" --validate-conf="$CANDIDATE"; then
  say "candidate config rejected by $MEDIAMTX_BIN --validate-conf; aborting"
  exit 1
fi
say "candidate config validated"

# Prove the addition is exactly two lines and only adds the laser path.
if [[ "$MEDIAMTX_CHANGED" == "1" ]]; then
  CONF_DIFF="$(diff "$MEDIAMTX_CONF" "$CANDIDATE" || true)"
  CHANGED_LINES="$(printf '%s\n' "$CONF_DIFF" | grep -E '^[<>]' || true)"
  EXPECTED_ADD="$(printf '%s\n' "$CHANGED_LINES" | grep -cE '^>[[:space:]]+(laser:|source: publisher)$' || true)"
  if [[ "$EXPECTED_ADD" != "2" ]]; then
    say "unexpected diff against the live config; aborting"
    printf '%s\n' "$CONF_DIFF"
    exit 1
  fi
  ADDED="$(printf '%s\n' "$CHANGED_LINES" | grep -cE '^[<>]' || true)"
  if [[ "$ADDED" != "2" ]]; then
    say "config diff is $ADDED lines, expected exactly 2; aborting"
    exit 1
  fi
fi

# ------------------------------------------------------------------- payload
say "installing payload into $ROOT"
mkdir -p "$ROOT"/{web,detector,bin,config,deploy,systemd,chromium-home}
rsync -a --delete "$STAGE/web/"      "$ROOT/web/"
rsync -a --delete "$STAGE/detector/" "$ROOT/detector/"
rsync -a --delete "$STAGE/bin/"      "$ROOT/bin/"
rsync -a --delete "$STAGE/config/"   "$ROOT/config/"
# The unit sources are kept in the deployed root too: the Pi runs the test
# suite from here, and the artifact tests read systemd/*.service.
rsync -a --delete "$STAGE/systemd/"  "$ROOT/systemd/"
rsync -a "$STAGE/deploy/allowlist.txt" "$STAGE/deploy/mediamtx_laser_path.yml" \
         "$STAGE/deploy/deploy.sh" "$STAGE/deploy/rollback.sh" "$ROOT/deploy/"
rsync -a --delete "$STAGE/tests/"    "$ROOT/tests/"
install -m 0644 "$STAGE/README.md" "$ROOT/README.md"

chown -R root:root "$ROOT/web" "$ROOT/detector" "$ROOT/bin" "$ROOT/config" "$ROOT/deploy" "$ROOT/systemd" "$ROOT/tests"
find "$ROOT/web" "$ROOT/detector" "$ROOT/bin" "$ROOT/config" "$ROOT/systemd" "$ROOT/tests" -type f -exec chmod 0644 {} +
chmod 0755 "$ROOT/bin"/*.py "$ROOT/detector/laser_main.py" "$ROOT/deploy"/*.sh
# Only the kiosk profile is writable by the service user.
mkdir -p "$ROOT/chromium-home"/{config,cache,data,profile}
chown -R "$RUN_USER:$RUN_GROUP" "$ROOT/chromium-home"
chmod -R 0700 "$ROOT/chromium-home"

# --------------------------------------------------------------- mediamtx conf
if [[ "$MEDIAMTX_CHANGED" == "1" ]]; then
  CONF_MODE="$(stat -c '%a' "$MEDIAMTX_CONF")"
  CONF_OWNER="$(stat -c '%U:%G' "$MEDIAMTX_CONF")"
  install -m "$CONF_MODE" -o "${CONF_OWNER%%:*}" -g "${CONF_OWNER##*:}" "$CANDIDATE" "$MEDIAMTX_CONF"
  say "installed laser path into $MEDIAMTX_CONF (mode $CONF_MODE owner $CONF_OWNER)"
fi

# ------------------------------------------------------------------- units
for unit in "${UNITS[@]}"; do
  install -m 0644 -o root -g root "$STAGE/systemd/$unit" "$UNIT_DIR/$unit"
  say "installed $UNIT_DIR/$unit"
done
systemctl daemon-reload
for unit in "${UNITS[@]}"; do
  systemctl enable "$unit"
done

say "deploy complete; backup dir $BACKUP_DIR"
say "rollback with: sudo bash $ROOT/deploy/rollback.sh $BACKUP_DIR"
