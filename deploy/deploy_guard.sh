#!/usr/bin/env bash
# Install ONLY the Pi 5 power/load guard.
#
# Runs as root ON the Pi from a staged copy of the project. It writes exactly
# three paths and nothing else:
#
#   /opt/pi5-laser-spot/guard/pi5_power_load_guard.py
#   /etc/systemd/system/pi5-power-load-guard.service
#   /etc/systemd/system/multi-user.target.wants/pi5-power-load-guard.service
#
# It does not run the project's full install path, does not re-arm any
# optional load, and touches no stream server, publisher, display, network,
# log or accelerator configuration. Every pre-existing target is hashed and
# copied into a timestamped backup directory with a JSON manifest first, so
# rollback_guard.sh can restore the exact previous state.
#
# Usage: sudo bash <stage>/deploy/deploy_guard.sh
set -euo pipefail

STAGE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT=/opt/pi5-laser-spot
UNIT_DIR=/etc/systemd/system
UNIT_NAME=pi5-power-load-guard.service
GUARD_SRC="$STAGE/guard/pi5_power_load_guard.py"
UNIT_SRC="$STAGE/systemd/$UNIT_NAME"

TARGET_PY="$ROOT/guard/pi5_power_load_guard.py"
TARGET_UNIT="$UNIT_DIR/$UNIT_NAME"
TARGET_LINK="$UNIT_DIR/multi-user.target.wants/$UNIT_NAME"

TS="$(date -u +%Y%m%dT%H%M%SZ)"
BACKUP_DIR="$ROOT/backups/guard-$TS"
MANIFEST="$BACKUP_DIR/manifest.json"

say() { printf '[guard-deploy] %s\n' "$*"; }

if [[ "$(id -u)" != "0" ]]; then
  say "must run as root"
  exit 1
fi

for src in "$GUARD_SRC" "$UNIT_SRC"; do
  if [[ ! -f "$src" ]]; then
    say "missing staged source: $src"
    exit 1
  fi
done

# ------------------------------------------------------------ pre-flight
# Never install a guard that cannot even be parsed. Bytecode goes to a scratch
# cache that is removed on exit, so the stage is never polluted.
PYCACHE_DIR="$(mktemp -d /tmp/guard-pycache.XXXXXX)"
trap 'rm -rf "$PYCACHE_DIR"' EXIT
PYTHONPYCACHEPREFIX="$PYCACHE_DIR" python3 -m py_compile "$GUARD_SRC"
say "py_compile ok"

# The guard must be importable without third-party packages present. The module
# has to be registered in sys.modules *before* exec_module: @dataclass(frozen=True)
# resolves its own module through sys.modules, and on Python 3.11 (Pi OS
# Bookworm) an unregistered module makes dataclasses raise AttributeError.
PYTHONDONTWRITEBYTECODE=1 python3 - "$GUARD_SRC" <<'PREFLIGHT'
import importlib.util, sys
spec = importlib.util.spec_from_file_location("guard_preflight", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
try:
    spec.loader.exec_module(mod)
finally:
    del sys.modules[spec.name]
assert mod.PRODUCTION_INTERVAL_SECONDS == 5.0, "production interval must be 5 s"
assert mod.STATE_DIR.startswith("/run/"), "state must be runtime-only"
assert len(mod.OPTIONAL_SERVICES) == 2, "optional allowlist changed"
print("[guard-deploy] preflight import ok")
PREFLIGHT

# ------------------------------------------------------------- manifest
mkdir -p "$BACKUP_DIR"
chmod 0755 "$BACKUP_DIR"
RECORDS="$BACKUP_DIR/manifest.tsv"
: > "$RECORDS"

record() {
  # record <target-path> <backup-artifact-name>
  local target="$1" name="$2" status="ABSENT" sha="-" mode="-" owner="-" backup="-"
  if [[ -e "$target" || -L "$target" ]]; then
    status="PRESENT"
    mode="$(stat -c '%a' "$target")"
    owner="$(stat -c '%U:%G' "$target")"
    if [[ -L "$target" ]]; then
      sha="symlink:$(readlink "$target")"
      backup="$name.link"
      readlink "$target" > "$BACKUP_DIR/$backup"
    else
      sha="$(sha256sum "$target" | cut -d' ' -f1)"
      backup="$name"
      cp -p "$target" "$BACKUP_DIR/$backup"
    fi
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$target" "$status" "$sha" "$mode" "$owner" "$backup" \
    >> "$RECORDS"
}

record "$TARGET_PY"   guard.py
record "$TARGET_UNIT" unit.service
record "$TARGET_LINK" wants

{
  printf '{\n  "timestamp": "%s",\n  "scope": "pi5-power-load-guard",\n  "entries": [\n' "$TS"
  first=1
  while IFS=$'\t' read -r target status sha mode owner backup; do
    [[ $first -eq 1 ]] || printf ',\n'
    first=0
    printf '    {"path": "%s", "status": "%s", "sha256": "%s", "mode": "%s", "owner": "%s", "backup": "%s"}' \
      "$target" "$status" "$sha" "$mode" "$owner" "$backup"
  done < "$RECORDS"
  printf '\n  ]\n}\n'
} > "$MANIFEST"
say "backup + manifest at $BACKUP_DIR"

# -------------------------------------------------------------- install
# Stop only this unit, if an older copy of it is already running.
systemctl stop pi5-power-load-guard.service || true

install -d -m 0755 "$ROOT/guard"
install -m 0755 -o root -g root "$GUARD_SRC" "$TARGET_PY"
install -m 0644 -o root -g root "$UNIT_SRC" "$TARGET_UNIT"
say "installed $TARGET_PY and $TARGET_UNIT"

systemctl daemon-reload

# The wants symlink is created by hand rather than with an enable verb, so that
# no code path in this repository is able to arm any other unit.
install -d -m 0755 "$UNIT_DIR/multi-user.target.wants"
ln -sfn "$TARGET_UNIT" "$TARGET_LINK"
say "linked $TARGET_LINK"

# A dry-run cycle on the real host before anything is allowed to mutate state.
python3 "$TARGET_PY" --once --dry-run --interval 5 --state-dir /tmp || {
  say "dry-run cycle failed; unit left stopped. roll back with:"
  say "  sudo bash $STAGE/deploy/rollback_guard.sh $BACKUP_DIR"
  exit 1
}

systemctl start pi5-power-load-guard.service
say "started $UNIT_NAME"
say "rollback: sudo bash $STAGE/deploy/rollback_guard.sh $BACKUP_DIR"
say "evidence: journalctl -u $UNIT_NAME -o cat -n 50"
