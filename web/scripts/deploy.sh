#!/bin/sh
# Builds the landing page and publishes it on the gh-pages branch.
set -eu
cd "$(dirname "$0")/.."
npm run build
folder=$(mktemp -d)
trap 'git worktree remove --force "$folder"' EXIT
git worktree add --force --detach "$folder" >/dev/null
source=$(git rev-parse --short HEAD)
if git fetch -q origin +gh-pages:refs/remotes/origin/gh-pages 2>/dev/null; then
  git -C "$folder" checkout -q -B gh-pages origin/gh-pages
else
  git -C "$folder" checkout -q --orphan gh-pages
fi
git -C "$folder" rm -rfq --ignore-unmatch .
cp -R dist/. "$folder"
touch "$folder/.nojekyll"
# Vercel builds the page from main, so it should ignore this branch.
echo '{ "git": { "deploymentEnabled": false } }' > "$folder/vercel.json"
git -C "$folder" add --all
git -C "$folder" commit -q -m "deploy: landing page from $source"
git -C "$folder" push origin gh-pages
