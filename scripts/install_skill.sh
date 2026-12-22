#!/usr/bin/env bash
# Install the rea-audio CLI and link its skill into the agent folders you have. Safe to rerun.
# PYTHON_BIN=python3.12 bash scripts/install_skill.sh   # choose the interpreter
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

IS_WIN=0
case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) IS_WIN=1 ;; esac
PIP_ROOT="$ROOT"
VENV_BIN="bin"
if [ "$IS_WIN" -eq 1 ]; then
  PIP_ROOT="$(cygpath -w "$ROOT")"
  VENV_BIN="Scripts"
fi

if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
  echo "⚠ ffmpeg / ffprobe not found; rea-audio needs both. macOS: brew install ffmpeg · Ubuntu: sudo apt install ffmpeg · Windows: winget install Gyan.FFmpeg" >&2
fi

py_ok() { "$1" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; }
PY="${PYTHON_BIN:-}"
if [ -z "$PY" ]; then
  for c in python3 python3.14 python3.13 python3.12 python3.11 python3.10 python; do
    if command -v "$c" >/dev/null 2>&1 && py_ok "$c"; then PY="$c"; break; fi
  done
fi
if [ -z "$PY" ] || ! py_ok "$PY"; then
  echo "✗ rea-audio needs Python ≥ 3.10 (found: $("${PY:-python3}" --version 2>&1 || echo none))." >&2
  exit 1
fi
echo "Using $PY ($("$PY" --version 2>&1))"

# Installed from a plugin cache: do not point the CLI at a folder that upgrades replace.
EDITABLE="-e"
VENV="$ROOT/.venv"
PLUGIN_COPY=0
case "$ROOT" in
  */plugins/cache/*|*/plugins/marketplaces/*|*/.tmp/marketplaces/*)
    EDITABLE=""
    VENV="$HOME/.local/share/rea-audio/venv"
    PLUGIN_COPY=1
    ;;
esac

log="$(mktemp)"
trap 'rm -f "$log"' EXIT
if "$PY" -m pip install $EDITABLE "$PIP_ROOT" 2>&1 | tee "$log"; [ "${PIPESTATUS[0]}" -eq 0 ]; then
  :
elif grep -qi "externally-managed" "$log"; then
  echo "This Python does not allow pip installs (PEP 668); using an isolated environment." >&2
  if command -v pipx >/dev/null 2>&1; then
    pipx install --force --python "$PY" $EDITABLE "$PIP_ROOT"
  else
    mkdir -p "$(dirname "$VENV")"
    "$PY" -m venv "$VENV"
    "$VENV/$VENV_BIN/python" -m pip install $EDITABLE "$PIP_ROOT"
    mkdir -p "$HOME/.local/bin"
    ln -sfn "$VENV/$VENV_BIN/rea-audio" "$HOME/.local/bin/rea-audio"
    echo "Installed into $VENV; the command is linked at ~/.local/bin/rea-audio"
    case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *) echo "⚠ ~/.local/bin is not on PATH; add it to your shell profile." >&2 ;; esac
  fi
else
  echo "✗ Install failed; see the output above. Try another interpreter: PYTHON_BIN=python3.12 bash $0" >&2
  exit 1
fi

if [ "$PLUGIN_COPY" -eq 1 ]; then
  echo "Done. Try: rea-audio --help"
  exit 0
fi

targets=()
for home in "$HOME/.claude" "$HOME/.codex" "$HOME/.agents" "$HOME/.gemini"; do
  [ -d "$home" ] && targets+=("$home/skills")
done
[ ${#targets[@]} -eq 0 ] && targets=("$HOME/.claude/skills")
for dir in "${targets[@]}"; do
  mkdir -p "$dir"
  if [ "$IS_WIN" -eq 1 ]; then
    [ -e "$dir/rea-audio" ] || cmd //c mklink //J "$(cygpath -w "$dir/rea-audio")" "$(cygpath -w "$ROOT/skills/rea-audio")" >/dev/null
  else
    ln -sfn "$ROOT/skills/rea-audio" "$dir/rea-audio"
  fi
  echo "Linked skill into $dir/rea-audio"
done
echo "Done. Try: rea-audio --help"
