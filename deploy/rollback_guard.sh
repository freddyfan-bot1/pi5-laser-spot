#!/usr/bin/env bash
# Undo one guard install, using the manifest written by deploy_guard.sh.
#
# Usage: sudo bash /opt/pi5-laser-spot/deploy/rollback_guard.sh \
#          /opt/pi5-laser-spot/backups/guard-<TS>
#
# PRESENT entries are restored from their backup artifact with their original
# mode and owner. ABSENT entries are removed again, so a rollback leaves no
# trace of files this guard install created. Only the three guard paths are
# ever touched; nothing else on the host is started, stopped or rewritten.
set -euo pipefail

BACKUP_DIR="${1:-}"
MANIFEST="$BACKUP_DIR/manifest.json"
RECORDS="$BACKUP_DIR/manifest.tsv"
UNIT_DIR=/etc/systemd/system
UNIT_NAME=pi5-power-load-guard.service

TARGET_PY=/opt/pi5-laser-spot/guard/pi5_power_load_guard.py
TARGET_UNIT=/etc/systemd/system/pi5-power-load-guard.service
TARGET_LINK=/etc/systemd/system/multi-user.target.wants/pi5-power-load-guard.service

say() { printf '[guard-rollback] %s\n' "$*"; }

if [[ "$(id -u)" != "0" ]]; then
  say "must run as root"
  exit 1
fi
if [[ -z "$BACKUP_DIR" || ! -f "$MANIFEST" || ! -f "$RECORDS" ]]; then
  say "usage: rollback_guard.sh <backup-dir containing manifest.json>"
  exit 1
fi

# Refuse a manifest that is not a guard manifest, so this can never be pointed
# at a backup directory written by another install path.
if ! grep -q '"scope": "pi5-power-load-guard"' "$MANIFEST"; then
  say "manifest is not a pi5-power-load-guard manifest; refusing"
  exit 1
fi

# Stop the guard first. This is the only unit this script ever acts on.
systemctl stop pi5-power-load-guard.service || true

restore() {
  local target="$1" status="$2" mode="$3" owner="$4" backup="$5"
  case "$target" in
    "$TARGET_PY"|"$TARGET_UNIT"|"$TARGET_LINK") ;;
    *) say "manifest entry outside the guard allowlist: $target; skipped"; return 0 ;;
  esac
  if [[ "$status" == "PRESENT" ]]; then
    if [[ "$backup" == *.link ]]; then
      ln -sfn "$(cat "$BACKUP_DIR/$backup")" "$target"
    else
      install -m "$mode" -o "${owner%%:*}" -g "${owner##*:}" \
        "$BACKUP_DIR/$backup" "$target"
    fi
    say "restored $target"
  else
    rm -f "$target"
    say "removed $target (was absent before install)"
  fi
}

while IFS=$'\t' read -r target status sha mode owner backup; do
  [[ -n "$target" ]] || continue
  restore "$target" "$status" "$mode" "$owner" "$backup"
done < "$RECORDS"

systemctl daemon-reload
say "done. no other unit was touched; optional loads were not changed."
say "state under /run/pi5-power-load-guard disappears on the next boot."
