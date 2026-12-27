#!/bin/zsh
# Merge helper: run the full test suite and commit only when it passes.
#   scripts/dev/green_commit.sh "message" [paths...]
# The suite log goes to data/logs/suite_last.txt.
cd "$(dirname "$0")/../.." || exit 2
mkdir -p data/logs
OUT=data/logs/suite_last.txt
.venv/bin/python -m pytest -q -p no:cacheprovider > "$OUT" 2>&1
RC=$?
tail -1 "$OUT"; grep "^FAILED" "$OUT" | head -20
if [ $RC -ne 0 ]; then echo "NOT COMMITTED (pytest exit $RC)"; exit 1; fi
msg=$1; shift
git add -A ${@:-.} && git commit -qm "$msg" && git log --oneline -1
