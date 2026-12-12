#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
WITH_ROUTER=0
SKIP_PLUGIN=0

for arg in "$@"; do
  case "$arg" in
    --with-router) WITH_ROUTER=1 ;;
    --mcp-only|--skip-plugin) SKIP_PLUGIN=1 ;;
    -h|--help)
      echo "Usage: ./install.sh [--with-router] [--mcp-only]"
      echo "  --with-router   Also install drandyhaas/KiCadRoutingTools (Rust A* autorouter; prebuilt binary, or cargo build)"
      echo "  --mcp-only      Install the MCP server venv only (skip KiCad docked AI Chat plugin)"
      exit 0
      ;;
  esac
done

echo "==> Installing KiCad Pilot from: $REPO_DIR"

# 1. Create Python virtual environment and install dependencies
if [ ! -d "$REPO_DIR/.venv" ]; then
  echo "==> Creating Python virtualenv (.venv)..."
  "$PYTHON_BIN" -m venv "$REPO_DIR/.venv"
fi
VENV_PY="$REPO_DIR/.venv/bin/python"
"$VENV_PY" -m pip install --upgrade pip >/dev/null
echo "==> Installing Python dependencies..."
"$VENV_PY" -m pip install -r "$REPO_DIR/requirements.txt"

# 2. Verify MCP server loads cleanly
echo "==> Verifying MCP server..."
"$VENV_PY" -c "import sys; sys.path.insert(0, '$REPO_DIR'); import mcp_server; from tools import ALL_TOOLS; print(f'    Loaded kicad-pilot MCP server ({len(ALL_TOOLS)} tools)')"

# 3. Install native docked AI Chat plugin into KiCad 10.0 / 9.0 scripting/plugins
if [ "$SKIP_PLUGIN" -eq 0 ]; then
  # Write ~/.kicad-pilot/config.json so the plugin finds this install automatically (only the plugin reads it)
  mkdir -p "$HOME/.kicad-pilot"
  "$VENV_PY" -c "
import json, pathlib
cfg = {'install_dir': '$REPO_DIR', 'python': '$VENV_PY'}
pathlib.Path.home().joinpath('.kicad-pilot', 'config.json').write_text(json.dumps(cfg, indent=2))
"
  echo "==> Wrote $HOME/.kicad-pilot/config.json"

  PLUGIN_SRC="$REPO_DIR/plugin/kicad_ai_chat_plugin.py"
  INSTALLED_ANY=0
  if [ "$(uname -s)" = "Darwin" ]; then
    KICAD_CANDIDATES=(
      "$HOME/Documents/KiCad/10.0/scripting/plugins"
      "$HOME/Documents/KiCad/9.0/scripting/plugins"
    )
  else
    KICAD_CANDIDATES=(
      "$HOME/.local/share/kicad/10.0/scripting/plugins"
      "$HOME/.local/share/kicad/9.0/scripting/plugins"
    )
  fi

  for dir in "${KICAD_CANDIDATES[@]}"; do
    parent_dir="$(dirname "$(dirname "$dir")")"
    if [ -d "$parent_dir" ]; then
      mkdir -p "$dir"
      cp "$PLUGIN_SRC" "$dir/kicad_ai_chat_plugin.py"
      echo "==> Installed docked 'AI Chat' plugin -> $dir/kicad_ai_chat_plugin.py"
      INSTALLED_ANY=1
    fi
  done

  if [ "$INSTALLED_ANY" -eq 0 ]; then
    echo "NOTE: Could not find an existing KiCad 9.0/10.0 user folder."
    echo "      Copy $PLUGIN_SRC manually into your KiCad scripting/plugins/ folder."
  fi

  # On Linux, KiCad's system wxPython often omits wx.html2 unless the webview package is installed
  if [ "$(uname -s)" = "Linux" ]; then
    if ! "$PYTHON_BIN" -c "import wx.html2" >/dev/null 2>&1; then
      echo ""
      echo "WARN: System Python is missing 'wx.html2' (required for the docked AI Chat WebView panel)."
      if command -v apt-get >/dev/null 2>&1; then
        echo "      Install it on Debian/Ubuntu with:  sudo apt install python3-wxgtk-webview4.0"
      elif command -v dnf >/dev/null 2>&1; then
        echo "      Install it on Fedora with:         sudo dnf install python3-wxpython4-webview"
      else
        echo "      Install your distro's wxPython WebView package (wx.html2), then restart KiCad."
      fi
    fi
  fi
fi

# 4. Optional: Install KiCadRoutingTools for Rust A* & Dubins diff-pair autorouting
if [ "$WITH_ROUTER" -eq 1 ]; then
  KRT_DIR="$REPO_DIR/vendor/KiCadRoutingTools"
  KRT_LOCK="$REPO_DIR/router.lock"
  read_lock() { sed -n "s/^$1=//p" "$KRT_LOCK" | tr -d '\r[:space:]' | head -n1; }
  KRT_REPO="${KRT_REPO:-$(read_lock KRT_REPO)}"
  KRT_COMMIT="${KRT_COMMIT:-$(read_lock KRT_COMMIT)}"
  KRT_TAG="${KRT_TAG:-$(read_lock KRT_TAG)}"
  if ! [[ "$KRT_COMMIT" =~ ^[0-9a-f]{40}$ ]]; then
    echo "ERROR: router.lock must pin KRT_COMMIT to a full 40-char commit SHA (got: '${KRT_COMMIT}')." >&2
    echo "       Refusing to install an unpinned KiCadRoutingTools. See router.lock for how to set it." >&2
    exit 1
  fi

  mkdir -p "$REPO_DIR/vendor"
  if [ ! -d "$KRT_DIR/.git" ]; then
    if [ -e "$KRT_DIR" ]; then
      echo "ERROR: $KRT_DIR exists but is not a git checkout; remove it and re-run." >&2
      exit 1
    fi
    git init -q "$KRT_DIR"
  fi
  if [ "$(git -C "$KRT_DIR" rev-parse -q --verify HEAD || true)" != "$KRT_COMMIT" ]; then
    if [ -n "$(git -C "$KRT_DIR" status --porcelain --untracked-files=no 2>/dev/null)" ]; then
      echo "ERROR: $KRT_DIR has local modifications; refusing to switch it to the pinned commit." >&2
      exit 1
    fi
    echo "==> Fetching KiCadRoutingTools @ ${KRT_COMMIT:0:12} (pinned in router.lock)..."
    git -C "$KRT_DIR" fetch -q --depth 1 "$KRT_REPO" "$KRT_COMMIT"
    git -C "$KRT_DIR" -c advice.detachedHead=false checkout -q --detach FETCH_HEAD
  fi
  if [ "$(git -C "$KRT_DIR" rev-parse HEAD)" != "$KRT_COMMIT" ]; then
    echo "ERROR: KiCadRoutingTools checkout does not match pinned commit $KRT_COMMIT." >&2
    exit 1
  fi
  echo "==> KiCadRoutingTools pinned at $KRT_COMMIT"
  if [ -f "$KRT_DIR/requirements.txt" ]; then
    # ortools is only for the router's bus step (awx/), which Pilot never runs; it needs protobuf 6, kicad-python needs <6.
    "$VENV_PY" -m pip install -r <(grep -iv '^ortools' "$KRT_DIR/requirements.txt") || true
  fi
  # Downloads the prebuilt grid_router binary for KRT_TAG; falls back to cargo if no binary matches.
  echo "==> Installing KiCadRoutingTools Rust router module..."
  (cd "$KRT_DIR" && "$VENV_PY" build_router.py ${KRT_TAG:+--tag "$KRT_TAG"}) || \
    echo "WARN: Router module install failed; autoroute tools will not work until it succeeds (install Rust from https://rustup.rs and re-run)."
fi

cat <<EOF

====================================================================
  KiCad Pilot is ready!
====================================================================

1. In KiCad 9/10, enable the IPC API:
   Preferences -> Plugins -> [x] Enable KiCad API

2. To open the docked 'AI Chat' panel inside KiCad:
   PCB Editor -> Tools -> External Plugins -> AI Chat
   (It automatically docks in Schematic Editor too!)

3. Plug the 'kicad-pilot' MCP server into your AI agent:

   --- Claude Code CLI ---
   claude mcp add kicad-pilot -- "$VENV_PY" "$REPO_DIR/mcp_server.py"

   --- Cursor / Antigravity / MCP JSON ---
   {
     "mcpServers": {
       "kicad-pilot": {
         "command": "$VENV_PY",
         "args": ["$REPO_DIR/mcp_server.py"]
       }
     }
   }

   --- OpenAI Codex (~/.codex/config.toml) ---
   [mcp_servers.kicad-pilot]
   command = "$VENV_PY"
   args = ["$REPO_DIR/mcp_server.py"]

EOF
