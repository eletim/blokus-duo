#!/bin/bash
# Operator-only rollback; never replaces the current archive DB.
set -euo pipefail
cd /home/eletim/blokus-console
python3 - <<'PY'
import json,urllib.request
r=json.load(urllib.request.urlopen('http://100.95.30.96:8766/api/live'))
assert not r['active'], 'Stop the shared live match before rollback'
PY
cp artifacts/g10-main-switch/blokus-web.before.service /home/eletim/.config/systemd/user/blokus-web.service
cp artifacts/g10-main-switch/rollback-source/blokus/{console.py,live_console.py,live_worker.py,viewer.js} blokus/
systemctl --user daemon-reload
systemctl --user restart blokus-web.service blokus-console.service
