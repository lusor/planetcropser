#!/usr/bin/env bash
set -euo pipefail

version="${1:?usage: ./release.sh X.Y.Z (no leading v)}"
[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "version must look like 0.2.0"; exit 1; }
tag="v$version"
cd "$(git rev-parse --show-toplevel)"

# untracked files (sample media) are fine; modified or staged tracked files are not
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "tracked files have changes"; exit 1; }
git rev-parse -q --verify "refs/tags/$tag" >/dev/null && { echo "tag $tag exists"; exit 1; }

py=$(scripts/dev-env --check) || { echo "no development environment; run scripts/dev-env first"; exit 1; }
"$py" -m pytest

sed -i -E "s/^__version__ = \".*\"/__version__ = \"$version\"/" src/planetcropser/__init__.py
sed -i -E "s#/refs/tags/v[0-9]+\.[0-9]+\.[0-9]+\.tar\.gz#/refs/tags/$tag.tar.gz#" README.md

git add src/planetcropser/__init__.py README.md
git commit --allow-empty -m "chore: release $version"
git tag -a "$tag" -m "$tag"

cat <<EOF
Committed and tagged $tag locally. Nothing has been pushed.

Next steps:
  git push origin HEAD --follow-tags
  Then create a release on GitHub for tag $tag and describe the user-visible changes.
EOF
