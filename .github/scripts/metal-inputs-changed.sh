#!/usr/bin/env bash
# Print true when a change can affect the macos-metal CI job, false when it
# can't. The lists below name what the job doesn't read, so a path nobody
# thought of runs the job. Any git failure exits non-zero and prints neither.
#
# usage: metal-inputs-changed.sh <base-commit> <head-commit>
set -euo pipefail

base=$1
head=$2

if ! git cat-file -e "$base^{commit}" 2>/dev/null; then
  echo "no commit $base to compare with" >&2
  echo true
  exit
fi

# The bundle takes its version from the workflow, so release-plz's bump of
# Sidepull's own version changes nothing in it. A lock entry with a source is
# some other package of the same name.
without_own_version() {
  git show "$1:$2" | awk -v file="$2" '
    held != "" { if (/^source = /) print held; held = "" }
    /^\[/ { section = $0; own = file == "Cargo.toml" && section == "[package]" }
    file == "Cargo.lock" && section == "[[package]]" && /^name = / {
      own = $0 == "name = \"sidepull\""
    }
    own && /^version = "[^"]*"$/ { held = $0; next }
    { print }
  '
}

mapfile -d '' -t changes < <(git diff --raw --no-renames -z "$base" "$head" --)
wait "$!"

for ((i = 0; i < ${#changes[@]}; i += 2)); do
  modes=${changes[i]:0:14}
  path=${changes[i + 1]}
  case "$path" in
    rust/tests/bundle_fetch* | rust/tests/cli_builder* | rust/tests/support/*) ;;
    .github/actions/* | .github/scripts/metal-inputs-changed.sh | .github/scripts/retry.sh) ;;
    rust/tests/* | rust/examples/* | unridden/examples/* | unridden/tests/*) continue ;;
    docs/* | docker/* | .dockerignore | scripts/* | .github/scripts/*) continue ;;
    README.md | CHANGELOG.md | AGENTS.md | LICENSE | NOTICE | release-plz.toml) continue ;;
    .github/*.md | .github/CODEOWNERS | .github/dco.yml | .github/ISSUE_TEMPLATE/*) continue ;;
    .github/workflows/ai-review-*.yml | .github/workflows/dco.yml | .github/workflows/release-plz.yml) continue ;;
    Cargo.toml | Cargo.lock)
      if [ "$modes" = ":100644 100644" ]; then
        before=$(without_own_version "$base" "$path")
        after=$(without_own_version "$head" "$path")
        if [ "$before" = "$after" ]; then
          continue
        fi
      fi
      ;;
  esac
  echo "$path changed" >&2
  echo true
  exit
done
echo false
