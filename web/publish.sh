#!/usr/bin/env bash
# Copy the static site into a checkout of the scogold/scottgoldin.com Pages repo, under vocaldetector/,
# which GitHub Pages serves at https://scottgoldin.com/vocaldetector/. Only that folder is touched.
#   web/publish.sh <path to scottgoldin.com checkout>
# Then commit and push in that checkout.
set -euo pipefail
site="${1:?usage: web/publish.sh <scottgoldin.com checkout>}"
here="$(cd "$(dirname "$0")" && pwd)"
[ -f "$site/CNAME" ] || { echo "$site doesn't look like the Pages repo (no CNAME)"; exit 1; }
rm -rf "$site/vocaldetector"
mkdir -p "$site/vocaldetector"
cp -r "$here/site/." "$site/vocaldetector/"
find "$site/vocaldetector" -name '*.mp4' -delete
echo "copied to $site/vocaldetector:"
ls -R "$site/vocaldetector"
