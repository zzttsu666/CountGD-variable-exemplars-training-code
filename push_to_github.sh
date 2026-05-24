#!/usr/bin/env bash
# Push CountGD variable-exemplars code to GitHub.
# Usage:
#   export GITHUB_USER=your_github_username
#   export REPO_NAME=CountGD-variable-exemplars   # optional
#   bash push_to_github.sh

set -euo pipefail

GITHUB_USER="${GITHUB_USER:?Set GITHUB_USER to your GitHub username}"
REPO_NAME="${REPO_NAME:-CountGD-variable-exemplars}"
REPO_DIR="/tmp/countgd-var-exemplars"

if [[ ! -d "$REPO_DIR/.git" ]]; then
  echo "Run the setup from the project maintainer first (repo at $REPO_DIR)."
  exit 1
fi

cd "$REPO_DIR"

if ! git remote get-url origin &>/dev/null; then
  git remote add origin "https://github.com/${GITHUB_USER}/${REPO_NAME}.git"
fi

echo "Create an empty repo on GitHub if needed:"
echo "  https://github.com/new  -> name: ${REPO_NAME}"
echo ""
read -r -p "Press Enter after the empty repo exists..."

git push -u origin main

echo "Done: https://github.com/${GITHUB_USER}/${REPO_NAME}"
