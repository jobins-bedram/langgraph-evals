#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: ./release.sh <version>  (e.g. ./release.sh 0.7.0)" >&2
  exit 1
fi

VERSION="${1#v}"
TAG="v${VERSION}"

if [[ ! "$VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+([.-][0-9A-Za-z.-]+)?$ ]]; then
  echo "Invalid semver version: $1" >&2
  exit 1
fi

if [[ -n "$(git status --porcelain)" ]]; then
  echo "Working tree is not clean. Commit or stash changes first." >&2
  exit 1
fi

BRANCH="$(git rev-parse --abbrev-ref HEAD)"
if [[ "$BRANCH" != "main" ]]; then
  echo "Releases must be cut from main (current branch: $BRANCH)." >&2
  exit 1
fi

git fetch origin main --tags

LOCAL_SHA="$(git rev-parse HEAD)"
REMOTE_SHA="$(git rev-parse origin/main)"
if [[ "$LOCAL_SHA" != "$REMOTE_SHA" ]]; then
  echo "Local main ($LOCAL_SHA) is out of sync with origin/main ($REMOTE_SHA)." >&2
  exit 1
fi

if git rev-parse "$TAG" >/dev/null 2>&1; then
  echo "Tag $TAG already exists." >&2
  exit 1
fi

echo "Running checks before releasing $TAG..."
uv run ruff format --check src tests
uv run ruff check src tests
uv run basedpyright
uv run pytest

python3 - "$VERSION" <<'PY'
import re
import sys
from pathlib import Path

version = sys.argv[1]
path = Path("pyproject.toml")
text = path.read_text(encoding="utf-8")
updated, count = re.subn(r'^version = ".*"$', f'version = "{version}"', text, count=1, flags=re.MULTILINE)
if count != 1:
    raise SystemExit("Could not find version field in pyproject.toml")
path.write_text(updated, encoding="utf-8")
PY

uv lock

git add pyproject.toml uv.lock
git commit -m "chore: release ${TAG}"
git tag -a "$TAG" -m "Release ${TAG}"
git push origin main "$TAG"

gh release create "$TAG" --title "$TAG" --generate-notes

echo "Released $TAG successfully."
