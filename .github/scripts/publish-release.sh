#!/usr/bin/env bash
# Put SHA256SUMS and every file it lists on the tag's GitHub release, and make
# the release public once they are all there. A rerun finishes the draft an
# earlier try left behind. A release that is already public, or a draft that
# somebody made by hand, has its files replaced and is otherwise left as it is.
#
# usage: publish-release.sh <tag> <notes-file> <dist-directory>
# needs GH_TOKEN, GITHUB_REPOSITORY and GITHUB_SHA
set -euo pipefail

tag=$1
notes=$2
dist=$3
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
bot='github-actions[bot]'

# The tag may have moved or gone since the bundles were built.
require_tag() {
  local live
  live=$(gh api "repos/${GITHUB_REPOSITORY}/commits/refs/tags/${tag}" --jq .sha)
  if [ "$live" != "$GITHUB_SHA" ]; then
    echo "::error::${tag} now names ${live}, not ${GITHUB_SHA}"
    exit 1
  fi
}

# `gh release view` can answer "release not found" when a lookup fails, which
# would start a second release. The list holds drafts too, and fails when it
# cannot be read.
list_releases() {
  gh api --paginate "repos/${GITHUB_REPOSITORY}/releases?per_page=100" > "$work/releases"
}

list_uploaded() {
  gh release view "$tag" --json assets --jq \
    '.assets[] | select(.state == "uploaded" and .digest != null) | "\(.digest | ltrimstr("sha256:"))  \(.name)"' \
    > "$work/unsorted"
  LC_ALL=C sort "$work/unsorted" > "$work/uploaded"
}

# Some connections to GitHub's upload host crawl at 3 MB/s while others reach
# 100, so an upload that has not sent a quarter in 20 seconds gets a new one.
upload() {
  local file=$1 size sent pid
  size=$(stat -c %s "$file") || return
  for _ in 1 2 3 4 5; do
    gh release upload "$tag" "$file" --clobber &
    pid=$!
    for _ in {1..20}; do
      sleep 1
      kill -0 "$pid" 2> /dev/null || {
        wait "$pid"
        return
      }
    done
    sent=$(awk '/^rchar/ { print $2 }' "/proc/$pid/io" 2> /dev/null || echo "$size")
    if [ $((sent * 4)) -ge "$size" ]; then
      wait "$pid"
      return
    fi
    kill "$pid" 2> /dev/null || true
    wait "$pid" || true
    echo "${file##*/}: slow upload, trying a new connection" >&2
  done
  gh release upload "$tag" "$file" --clobber
}

require_tag
list_releases
release=$(jq -r --arg tag "$tag" \
  '.[] | select(.tag_name == $tag) | "\(.draft) \(.author.login)"' "$work/releases")
ours=false
case "$release" in
  "")
    gh release create "$tag" --draft --verify-tag \
      --title "Sidepull ${tag#v}" --notes-file "$notes"
    ours=true
    ;;
  *$'\n'*)
    echo "::error::${tag} has more than one release; delete the extra ones and rerun"
    exit 1
    ;;
  "true $bot") ours=true ;;
  true\ *) echo "::warning::${tag} has a draft made by ${release#true }; it gets the files but stays a draft" ;;
esac

(cd "$dist" && sha256sum SHA256SUMS) > "$work/sums"
LC_ALL=C sort "$dist/SHA256SUMS" "$work/sums" > "$work/wanted"

for try in 1 2 3 4; do
  list_uploaded
  LC_ALL=C comm -23 "$work/wanted" "$work/uploaded" > "$work/missing"
  if [ ! -s "$work/missing" ]; then
    break
  fi
  mapfile -t missing < "$work/missing"
  missing=("${missing[@]#*  }")
  if [ "$try" -eq 4 ]; then
    printf '::error::not on the release after three tries: %s\n' "${missing[@]}"
    exit 1
  fi
  for name in "${missing[@]}"; do
    upload "$dist/$name" || echo "${name}: upload try ${try} failed" >&2 &
  done
  wait
done

if [ "$ours" = true ]; then
  list_releases
  # An earlier try can have uploaded a file that this one did not build.
  jq -r --arg tag "$tag" --arg bot "$bot" \
    '.[] | select(.tag_name == $tag) | .assets[] | select(.uploader.login == $bot) | .name' \
    "$work/releases" | LC_ALL=C sort > "$work/held"
  cut -c67- "$work/wanted" | LC_ALL=C sort > "$work/names"
  LC_ALL=C comm -13 "$work/names" "$work/held" > "$work/extra"
  while IFS= read -r name; do
    gh release delete-asset "$tag" "$name" --yes
  done < "$work/extra"

  jq -r '.[] | select((.draft or .prerelease) | not) | .tag_name | select(contains("-") | not)' \
    "$work/releases" > "$work/public"
  newest=$({ cat "$work/public"; echo "$tag"; } | sort -V | tail -n 1)
  latest=false
  if [ "$newest" = "$tag" ] && [[ "$tag" != *-* ]]; then
    latest=true
  fi
  require_tag
  gh release edit "$tag" --draft=false --latest="$latest"
fi
