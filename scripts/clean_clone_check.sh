#!/usr/bin/env bash
# Fresh-clone check: clone, new virtual environment, install, tests, train, predict.
# Usage: bash scripts/clean_clone_check.sh <repository-url> [branch]
set -e
REPO_URL="${1:?usage: clean_clone_check.sh <repository-url> [branch]}"
BRANCH="${2:-main}"
unset PYTHONPATH          # avoid picking up unrelated packages (for example ROS plugins)
WORK="$(mktemp -d)"
git clone --branch "$BRANCH" "$REPO_URL" "$WORK/project"
cd "$WORK/project"
git log -1 --format="commit under test: %H"
python3 -m venv .venv
. .venv/bin/activate
pip install -q -r requirements.txt
python -m pytest -q
python main.py train --task classification
python main.py predict --task classification --input examples/classification_booking.json
echo "CLEAN CLONE CHECK PASSED in $WORK/project"