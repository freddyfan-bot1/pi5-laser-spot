#!/usr/bin/env bash
# Restore the exact pre-deploy state recorded in a backup manifest.
#
# Usage: sudo bash /opt/pi5-laser-spot/deploy/rollback.sh /opt/pi5-laser-spot/backups/<TS>
#
# PRESENT entries are restored from their backup artifact and their original
# mode/owner reapplied. ABSENT entries are removed again, so a rollback leaves
# no trace of files this deployment created.
set -euo pipefail

BACKUP_DIR="${1:-}"
MANIFEST="$BACKUP_DIR/manifest.json"
UNITS=(
  laser-simulator-web.service
  laser-simulator-kiosk.service
  laser-spot-detector.service
)

say() { printf '[rollback] %s\n' "$*"; }

if [[ "$(id -u)" != "0" ]]; then
  say "must run as root"
  exit 1
fi
if [[ -z "$BACKUP_DIR" || ! -f "$MANIFEST" ]]; then
  say "usage: rollback.sh <backup-dir containing manifest.json>"
  exit 1
fi

say "stopping and disabling the laser services"
for unit in "${UNITS[@]}"; do
  systemctl disable --now "$unit" >/dev/null 2>&1 || true
done

# The project tree archive is restored last, so the manifest stays readable
# while the other entries are processed.
STAGE_MANIFEST="$(mktemp)"
cp -a "$MANIFEST" "$STAGE_MANIFEST"

MANIFEST="$STAGE_MANIFEST" python3 - <<'PY'
import json, os, shutil, subprocess, tarfile

with open(os.environ["MANIFEST"], encoding="utf-8") as handle:
    manifest = json.load(handle)

tree_entry = None
for entry in manifest["files"]:
    path, status, backup = entry["path"], entry["status"], entry["backup"]
    if path == "/opt/pi5-laser-spot":
        tree_entry = entry
        continue
    if status == "ABSENT":
        if os.path.exists(path):
            os.remove(path)
            print(f"[rollback] removed {path} (was ABSENT)")
        continue
    if not backup or not os.path.isfile(backup):
        print(f"[rollback] MISSING backup for {path}; left untouched")
        continue
    shutil.copy2(backup, path)
    if entry.get("mode"):
        os.chmod(path, int(entry["mode"], 8))
    if entry.get("owner"):
        subprocess.run(["chown", entry["owner"], path], check=True)
    print(f"[rollback] restored {path} from {backup}")

if tree_entry is not None:
    path = tree_entry["path"]
    if tree_entry["status"] == "ABSENT":
        print(f"[rollback] {path} was ABSENT before deploy; leaving the backup dir in place")
        for name in os.listdir(path):
            if name != "backups":
                target = os.path.join(path, name)
                shutil.rmtree(target) if os.path.isdir(target) else os.remove(target)
                print(f"[rollback] removed {target}")
    elif tree_entry["backup"] and os.path.isfile(tree_entry["backup"]):
        for name in os.listdir(path):
            if name != "backups":
                target = os.path.join(path, name)
                shutil.rmtree(target) if os.path.isdir(target) else os.remove(target)
        with tarfile.open(tree_entry["backup"], "r:gz") as tar:
            tar.extractall(os.path.dirname(path))
        print(f"[rollback] restored {path} from {tree_entry['backup']}")
PY
rm -f "$STAGE_MANIFEST"

systemctl daemon-reload
say "rollback complete; mediamtx config and units are back to their recorded state"
say "if the mediamtx config was restored, reload or restart mediamtx to apply it"
