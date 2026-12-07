#!/usr/bin/env bash
#
# setup_persona_sens.sh
#
# Prepares a self-contained, non-iCloud working copy for the persona-conditioned
# decoding sensitivity run, with its own virtualenv.
#
# Why copy at all: the repo lives in iCloud Drive. Running an overnight job from
# there is a bad idea -- iCloud evicts files that have not been touched recently
# (we hit exactly that in this project), sync can rewrite files mid-run, and a
# venv inside iCloud will sync thousands of small files for no reason.
#
# Run this in Terminal on the Mac itself. Ollama listens on localhost, so the
# generation cannot run anywhere else.
#
# Usage:
#   bash setup_persona_sens.sh            # copy only what the run needs (~135 MB)
#   bash setup_persona_sens.sh --full     # copy the whole repo (~1.0 GB)
#
set -euo pipefail

SRC="${SRC:-$(cd "$(dirname "$0")" && pwd)}"   # default: the repository this script sits in
DEST="${DEST:-$HOME/persona_sens_run}"
FULL=0
[[ "${1:-}" == "--full" ]] && FULL=1

say()  { printf '\n\033[1m%s\033[0m\n' "$*"; }
ok()   { printf '  \033[32m✓\033[0m %s\n' "$*"; }
warn() { printf '  \033[33m!\033[0m %s\n' "$*"; }
die()  { printf '  \033[31m✗\033[0m %s\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------- checks
say "1. Checking prerequisites"

[[ -d "$SRC" ]] || die "Source not found: $SRC
     Override with:  SRC='/path/to/llm-climate-opinion-techis' bash $0"
ok "source repo found"

command -v python3 >/dev/null || die "python3 not on PATH"
PYV=$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])')
ok "python3 $PYV"
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3,9) else 1)' \
  || die "Python 3.9+ required (found $PYV)"

if command -v ollama >/dev/null; then
  ok "ollama installed"
  MISSING=""
  for m in llama3 gemma3 phi4 mistral; do
    ollama list 2>/dev/null | awk '{print $1}' | grep -q "^${m}" || MISSING="$MISSING $m"
  done
  if [[ -n "$MISSING" ]]; then
    warn "missing ollama models:$MISSING"
    warn "pull them with:  for m in$MISSING; do ollama pull \$m; done"
  else
    ok "all four local models present"
  fi
else
  warn "ollama not on PATH -- the four local models will fail"
fi

# ---------------------------------------------------------------- copy
say "2. Copying to $DEST"

if [[ -e "$DEST" ]]; then
  warn "$DEST already exists"
  read -r -p "  Overwrite its code and config (data files are kept)? [y/N] " a
  [[ "$a" =~ ^[Yy]$ ]] || die "aborted"
fi

mkdir -p "$DEST"

# iCloud may have evicted the large files; copying forces them to download and
# can take a few minutes on first run.
#
# Directories are copied as "$src/." into an existing "$dst/" -- plain
# `cp -R src dst/src` would nest into dst/src/src whenever dst/src already
# exists, which it does on a re-run.
copy() {
  local rel="$1"
  local src="$SRC/$rel" dst="$DEST/$rel"
  if [[ -d "$src" ]]; then
    mkdir -p "$dst"
    cp -R "$src/." "$dst/"
    ok "$rel/"
  elif [[ -f "$src" ]]; then
    mkdir -p "$(dirname "$dst")"
    cp "$src" "$dst"
    ok "$rel"
  else
    warn "missing in source: $rel"
  fi
}

if [[ $FULL -eq 1 ]]; then
  warn "full copy: about 1.0 GB, mostly results/ files this run does not read"
  rsync -a --exclude '.git' --exclude '__pycache__' --exclude '.DS_Store' \
        "$SRC/" "$DEST/"
  ok "full repo copied (excluding .git)"
else
  copy "src"
  copy "config"
  copy "requirements.txt"
  copy "api_keys.example.yaml"
  copy "data/climate_survey_sample.csv"
  # Required: the stratified subset is drawn from the published persona results,
  # so that every persona in it has a baseline to compare against.
  say "   copying results/all_persona.csv (129 MB, may take a minute)"
  copy "results/all_persona.csv"
fi

find "$DEST" -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null || true
find "$DEST" -name '.DS_Store' -delete 2>/dev/null || true

# ---------------------------------------------------------------- venv
say "3. Building the virtualenv"

cd "$DEST"
python3 -m venv .venv
# `set -u` and venv's activate script disagree on some Python builds -- activate
# reads PS1 and similar variables that may be unset in a non-interactive shell.
# Relax nounset just for the source, then restore it.
set +u
# shellcheck disable=SC1091
source .venv/bin/activate
set -u
python -m pip install --quiet --upgrade pip

# requirements.txt omits tqdm, which base.py imports at module level -- a venv
# built from it alone fails with ModuleNotFoundError on the first run. The list
# below is what this script actually needs; the heavier optional packages in
# requirements.txt (anthropic, google-generativeai, matplotlib, plotly, seaborn)
# are not imported by any code path used here.
cat > requirements-run.txt <<'REQ'
pandas>=1.5.0
numpy>=1.23.0
pyyaml>=6.0
jinja2>=3.1.0
aiohttp>=3.8.0
nest-asyncio>=1.5.0
openai>=1.0.0
requests>=2.28.0
tqdm>=4.64.0
REQ

python -m pip install --quiet -r requirements-run.txt
ok "dependencies installed (tqdm included -- requirements.txt omits it)"

python - <<'PY'
import importlib.util, sys          # `import importlib` alone does not bind .util
missing = [m for m in ("pandas","numpy","yaml","jinja2","aiohttp","openai","tqdm")
           if importlib.util.find_spec(m) is None]
if missing:
    print("  \033[31m✗\033[0m import check failed:", missing); sys.exit(1)
print("  \033[32m✓\033[0m all imports resolve")
PY

# ---------------------------------------------------------------- api keys
say "4. API keys"

if [[ -f api_keys.yaml ]]; then
  ok "api_keys.yaml already present"
else
  cp api_keys.example.yaml api_keys.yaml
  warn "created api_keys.yaml from the template"
  warn "edit it and replace the openai api_key before running:"
  printf '        %s\n' "$DEST/api_keys.yaml"
fi

# ---------------------------------------------------------------- verify
say "5. Verifying the working copy"

python - <<'PY'
from pathlib import Path
need = ["src/__init__.py",          # required for `python -m src.…` to resolve
        "src/run_persona_sensitivity.py", "src/base.py", "src/llm_configs.py",
        "config/questions.yaml", "config/personas.yaml", "config/llm_models.yaml",
        "data/climate_survey_sample.csv",
        "results/all_persona.csv"]
bad = [p for p in need if not Path(p).exists()]
for p in need:
    mark = "\033[31m✗\033[0m" if p in bad else "\033[32m✓\033[0m"
    size = f"{Path(p).stat().st_size/1e6:8.1f} MB" if Path(p).exists() else ""
    print(f"  {mark} {p:52s}{size}")
raise SystemExit(1 if bad else 0)
PY

say "Ready"
cat <<EOF

  cd "$DEST"
  source .venv/bin/activate

  # 1. Measure throughput first (a few minutes, writes to results/_probe/)
  python -m src.run_persona_sensitivity --probe --data data/climate_survey_sample.csv

  # 2. Then the full run. Use caffeinate so a closed lid does not kill it:
  caffeinate -is python -m src.run_persona_sensitivity \\
      --data data/climate_survey_sample.csv 2>&1 | tee run.log

  Outputs land in results/persona_sensitivity/.
  The run resumes where it stopped, so re-running after an interruption is safe.

EOF
