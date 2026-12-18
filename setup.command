#!/bin/bash
# One-time setup: create venv, install, run tests, register in Claude Desktop config.
cd "$(dirname "$0")"
exec > >(tee setup.log) 2>&1
export PATH="$HOME/.local/bin:$HOME/.homebrew/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
set -e
echo "== installing"
if command -v uv >/dev/null; then
  uv venv --python ">=3.10" .venv
  uv pip install --python .venv/bin/python -e ".[dev]"
else
  PY=""
  for c in python3.13 python3.12 python3.11 python3.10 python3; do
    if command -v $c >/dev/null && $c -c 'import sys; sys.exit(sys.version_info < (3,10))'; then PY=$c; break; fi
  done
  [ -n "$PY" ] || { echo "ERROR: need Python 3.10+ (brew install python or uv)"; exit 1; }
  $PY -m venv .venv
  .venv/bin/pip install -q -e ".[dev]"
fi
echo "== tests"
.venv/bin/pytest -q
echo "== registering in Claude Desktop config"
.venv/bin/python - <<'PY'
import json, pathlib, shutil, time
cfg = pathlib.Path.home() / "Library/Application Support/Claude/claude_desktop_config.json"
data = json.loads(cfg.read_text()) if cfg.exists() else {}
shutil.copy(cfg, cfg.with_suffix(f".json.bak-{int(time.time())}")) if cfg.exists() else None
servers = data.setdefault("mcpServers", {})
exe = str(pathlib.Path.cwd() / ".venv/bin/text-to-image-mcp")
old = servers.get("text-to-image", {})
env = old.get("env", {})
env.setdefault("OPENAI_API_KEY", "")
env.setdefault("T2I_DAILY_LIMIT", "50")
servers["text-to-image"] = {"command": exe, "env": env}
cfg.parent.mkdir(parents=True, exist_ok=True)
cfg.write_text(json.dumps(data, indent=2))
print("servers:", list(servers))
print("key set:", bool(env["OPENAI_API_KEY"]))
PY
echo "== DONE"
