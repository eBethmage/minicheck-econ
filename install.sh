#!/bin/bash
# MiniCheck Local: installer for macOS on Apple Silicon (M1 or newer).
#
# Everything is downloaded into this folder; nothing is installed system-wide:
#   .tools/      uv (package manager), a private Python, PyTorch and friends
#   models/      the MiniCheck model(s), converted to safetensors
#   nltk_data/   data for the sentence splitter
# Afterwards it runs fully offline. To uninstall, delete the folder.
#
# Usage:
#   bash install.sh                                  # asks which model to install, with pros and cons;
#                                                    # Enter = flan-t5-large (3.2 GB, 10-30 min)
#   bash install.sh --models flan-t5-large           # the same without the question
#   bash install.sh --models all                     # the three small models (6.5 GB)
#   bash install.sh --models deberta-v3-large,roberta-large
#   bash install.sh --models bespoke-7b              # Bespoke-MiniCheck-7B (15.5 GB, non-commercial license)
#   bash install.sh --models bespoke-7b-8bit         # the same with 8-bit weights (8.2 GB; downloads 15.5 GB)
#
# Running it again is safe: finished steps are skipped, and once a model is installed
# it does not ask again. Run it again after moving the folder, so the Python and R
# clients learn the new location. Add a model later with --models <name>.
set -euo pipefail

UV_VERSION="0.13.14"
# SHA-256 of uv-aarch64-apple-darwin.tar.gz from the uv GitHub release above.
UV_SHA256="698daab0890891db80485b6f400c1952b322c651f0a2a0213ce933da91e6a368"
PYTHON_VERSION="3.12"
MODELS="flan-t5-large"
MODELS_GIVEN=0

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
TOOLS="$ROOT/.tools"

bold() { printf '\n\033[1m%s\033[0m\n' "$*"; }
die() { printf '\n\033[31mERROR:\033[0m %s\n' "$*" >&2; exit 1; }
# Quote a path for the shell only when it needs it: plain paths are easier to copy and paste.
shq() { case "$1" in *[!A-Za-z0-9_./+-]*) printf "'%s'" "$(printf '%s' "$1" | sed "s/'/'\\\\''/g")" ;; *) printf '%s' "$1" ;; esac; }
trap 'die "install stopped at line $LINENO. Fix the problem above and run install.sh again; finished steps are skipped."' ERR

while [ $# -gt 0 ]; do
  case "$1" in
    --models) MODELS="${2:?--models needs a value}"; MODELS_GIVEN=1; shift 2 ;;
    --models=*) MODELS="${1#*=}"; MODELS_GIVEN=1; shift ;;
    -h|--help) sed -n '2,21p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown option '$1' (see: bash install.sh --help)" ;;
  esac
done
[ "$MODELS" = "all" ] && MODELS="flan-t5-large,deberta-v3-large,roberta-large"

# --- checks -------------------------------------------------------------------
[ "$(uname -s)" = "Darwin" ] || die "this installer is for macOS"
[ "$(sysctl -n hw.optional.arm64 2>/dev/null || echo 0)" = "1" ] \
  || die "this needs a Mac with Apple Silicon (M1 or newer); PyTorch no longer supports Intel Macs"
if [ "$(uname -m)" != "arm64" ]; then
  # The terminal runs under Rosetta: start again as a native arm64 process.
  [ "$MODELS_GIVEN" = 1 ] && exec arch -arm64 /bin/bash "$0" --models "$MODELS"
  exec arch -arm64 /bin/bash "$0"
fi

# --- which model -------------------------------------------------------------------
installed_models() {
  local d names=""
  for d in "$ROOT"/models/*/; do
    if [ -f "$d.installed.json" ]; then names="${names:+$names,}$(basename "$d")"; fi
  done
  printf '%s' "$names"
}

ask_models() {
  local mem_gb free choice
  mem_gb=$(( $(sysctl -n hw.memsize) / 1024 / 1024 / 1024 ))
  free=$(df -Pk "$ROOT" | awk 'NR==2 { print int($4 / 1024 / 1024) }')
  cat <<MENU

Which model should be installed?   (this Mac: $mem_gb GB memory, $free GB free disk)

  1) flan-t5-large     3.2 GB                                          [default]
       + small, installs in minutes, fast on any Mac
       + free for any use (MIT license); matches the official MiniCheck code exactly
       - not the model behind the paper: its scores differ from the paper's
       - cuts long texts into pieces of about 500 words

  2) bespoke-7b        15.5 GB
       + the model behind the paper: gives the paper's scores
       + the most accurate MiniCheck model; reads a whole article at once
       - large download (often 30 minutes or more)
       - slow on Macs with less than about 26 GB of memory
       - non-commercial use only (license CC BY-NC 4.0)

  3) bespoke-7b-8bit   8.2 GB on disk (downloads 15.5 GB and converts it)
       + half the disk space of bespoke-7b, nearly the same scores
       - a little less exact than bespoke-7b, and not faster
       - non-commercial use only (license CC BY-NC 4.0)

  4) 1 and 2           18.7 GB
       + flan-t5-large for quick checks, bespoke-7b to match the paper

  You can add a model later: bash install.sh --models <name>  (see --help)

MENU
  while true; do
    printf 'Your choice [1]: '
    read -r choice || choice=1
    case "${choice:-1}" in
      1) MODELS="flan-t5-large"; return ;;
      2) MODELS="bespoke-7b"; return ;;
      3) MODELS="bespoke-7b-8bit"; return ;;
      4) MODELS="flan-t5-large,bespoke-7b"; return ;;
      *) echo "  Please type 1, 2, 3 or 4, or press Enter for 1." ;;
    esac
  done
}

if [ "$MODELS_GIVEN" = 0 ]; then
  have="$(installed_models)"
  if [ -n "$have" ]; then
    # A second run (for example after moving the folder): keep what is there, ask nothing.
    MODELS="$have"
    printf '\nInstalled model(s): %s. To add another: bash install.sh --models <name>\n' "$have"
  elif [ -t 0 ]; then
    ask_models
  fi
fi

need_gb=2
for m in ${MODELS//,/ }; do
  case "$m" in
    flan-t5-large) gb=7 ;;
    deberta-v3-large) gb=4 ;;
    roberta-large) gb=3 ;;
    bespoke-7b) gb=16 ;;
    bespoke-7b-8bit) gb=$([ -f "$ROOT/models/bespoke-7b/.installed.json" ] && echo 9 || echo 25) ;;
    *) die "unknown model '$m'. Choose from: flan-t5-large, deberta-v3-large, roberta-large, all, bespoke-7b, bespoke-7b-8bit" ;;
  esac
  [ -f "$ROOT/models/$m/.installed.json" ] || need_gb=$((need_gb + gb))
done
free_gb=$(df -Pk "$ROOT" | awk 'NR==2 { print int($4 / 1024 / 1024) }')
[ "$free_gb" -ge "$need_gb" ] || die "about $need_gb GB of free disk space are needed during the install, only $free_gb GB are free"

# Files from a downloaded zip carry the quarantine flag; it is not needed here.
xattr -dr com.apple.quarantine "$ROOT" 2>/dev/null || true
chmod +x "$ROOT/bin/minicheck" "$ROOT/bin/python"

# uv: keep its Python, cache and settings inside .tools, ignore any user config.
export UV_PYTHON_INSTALL_DIR="$TOOLS/python"
export UV_PYTHON_BIN_DIR="$TOOLS/python-bin"
export UV_CACHE_DIR="$TOOLS/cache"
export UV_PYTHON_PREFERENCE=only-managed
export UV_NO_CONFIG=1
export UV_NO_PROGRESS=1
export UV_HTTP_RETRIES=8
export UV_HTTP_TIMEOUT=120

# --- 1. uv ----------------------------------------------------------------------
bold "1/4  uv $UV_VERSION (package manager)"
UV="$TOOLS/uv/uv"
if [ -x "$UV" ] && [ "$("$UV" --version | awk '{print $2}')" = "$UV_VERSION" ]; then
  echo "    already there"
else
  # The release archive at a fixed version, checked against its known SHA-256 before use.
  archive="$TOOLS/uv-$UV_VERSION.tar.gz"
  mkdir -p "$TOOLS/uv"
  curl -fsSL -o "$archive" \
    "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-aarch64-apple-darwin.tar.gz" \
    || die "could not download uv. Is the Mac online?"
  echo "$UV_SHA256  $archive" | shasum -a 256 -c - >/dev/null \
    || { rm -f "$archive"; die "the uv download does not have the expected checksum; nothing was run"; }
  tar -xzf "$archive" -C "$TOOLS/uv" --strip-components 1
  rm -f "$archive"
  [ -x "$UV" ] || die "uv was unpacked but $UV is missing"
  echo "    done (checksum verified)"
fi

# --- 2. Python -----------------------------------------------------------------------
bold "2/4  Python $PYTHON_VERSION (private copy, does not touch any other Python)"
"$UV" python install "$PYTHON_VERSION" --no-bin --quiet
PY_REAL="$("$UV" python find "$PYTHON_VERSION")"
# uv's short-name directory (cpython-3.12-...) is an absolute symlink; resolve it to the real
# directory, so the link below stays inside this folder and survives moving the folder.
PY_REAL="$(cd "$(dirname "$PY_REAL")" && pwd -P)/$(basename "$PY_REAL")"
case "$PY_REAL" in "$TOOLS"/*) ;; *) die "uv picked a Python outside this folder: $PY_REAL" ;; esac
ln -sfn "${PY_REAL#"$TOOLS"/}" "$TOOLS/python3"
echo "    $("$TOOLS/python3" -I -c 'import platform; print(platform.python_version())')"

# --- 3. packages -------------------------------------------------------------------
bold "3/4  PyTorch, transformers, pandas, nltk (about 0.9 GB, pinned versions)"
"$UV" pip install --quiet --python "$TOOLS/python3" --target "$TOOLS/site-packages" \
  -r "$ROOT/engine/requirements.txt"
# Let the private Python (bin/python) see these packages and the client. Relative paths,
# so this still works after the folder is moved.
"$TOOLS/python3" -I - "$ROOT" <<'PYEOF'
import os, sys, sysconfig
root = sys.argv[1]
site_dir = sysconfig.get_paths()["purelib"]
os.makedirs(site_dir, exist_ok=True)
paths = [os.path.join(root, ".tools", "site-packages"), os.path.join(root, "python")]
with open(os.path.join(site_dir, "minicheck-econ.pth"), "w") as f:
    f.write("".join(os.path.relpath(p, site_dir) + "\n" for p in paths))
PYEOF
echo "    done"

# --- 4. models + data ------------------------------------------------------------------
bold "4/4  Model(s): $MODELS"
"$ROOT/bin/minicheck" setup --models "$MODELS"

bold "Self-test (the example from the MiniCheck paper)"
"$ROOT/bin/minicheck" selftest || die "self-test failed"

# The download cache is only needed while installing.
rm -rf "$TOOLS/cache"

PY_CMD="$(shq "$ROOT/bin/python")"
cat <<EOF

$(printf '\033[1;32m')MiniCheck Local is installed.$(printf '\033[0m')

  Try it:        $PY_CMD $(shq "$ROOT/examples/example.py")
  Python:        $PY_CMD your_script.py   (pandas and minicheck_local included)
                 or in your own Python: import sys; sys.path.insert(0, "$ROOT/python")
                 then: import minicheck_local as mc; mc.score("claim", "text")
  Command line:  $(shq "$ROOT/bin/minicheck") score --claim "..." --text "..."
  R:             source("$ROOT/r/minicheck_local.R")
                 minicheck_score("claim", "text")

  More in README.md.
EOF
