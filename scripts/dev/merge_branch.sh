#!/bin/zsh
# Overseer merge: merge an agent branch without committing, then commit only if the full suite passes.
#   scripts/dev/merge_branch.sh <branch> "message"
# On conflicts it stops and lists them; resolve, then run scripts/dev/green_commit.sh "message".
cd "$(dirname "$0")/../.." || exit 2
git merge --no-ff --no-commit "$1" || { echo "CONFLICTS:"; git diff --name-only --diff-filter=U; exit 1; }
exec scripts/dev/green_commit.sh "$2"
