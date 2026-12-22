#!/usr/bin/env bash
# Unpack a sidepull-server archive and check its files, modes and binaries, on
# the platform the binaries are for.
#
# usage: verify-server-archive.sh <archive.tar.gz> <version>
set -euo pipefail

archive=$1
version=$2

verify_dir=$(mktemp -d)
trap 'rm -rf "$verify_dir"' EXIT
tar -C "$verify_dir" -xzpf "$archive"
extracted="$verify_dir/$(basename "$archive" .tar.gz)"
mode_of() {
  if stat -c '%a' "$1" >/dev/null 2>&1; then
    stat -c '%a' "$1"
  else
    stat -f '%Lp' "$1"
  fi
}
test -L "$extracted/unridden-server"
test "$(readlink "$extracted/unridden-server")" = "sidepull-server"
for path in \
  "$extracted" \
  "$extracted/unridden" \
  "$extracted/unridden/examples" \
  "$extracted/unridden/examples/usecases" \
  "$extracted/sidepull" \
  "$extracted/sidepull-server"; do
  got=$(mode_of "$path")
  test "$got" = "755" || { echo "expected 755 on $path, got $got"; exit 1; }
done
for path in \
  "$extracted/README.md" \
  "$extracted/LICENSE" \
  "$extracted/NOTICE" \
  "$extracted/CHANGELOG.md" \
  "$extracted/unridden/examples/hello.json" \
  "$extracted/unridden/examples/api-v1-cases.json" \
  "$extracted/unridden/examples/usecases/guardrail-policy-gates.json" \
  "$extracted/unridden/examples/usecases/candidate-span-and-date-extraction.json" \
  "$extracted/unridden/examples/usecases/passage-rerank-and-line-search.json"; do
  got=$(mode_of "$path")
  test "$got" = "644" || { echo "expected 644 on $path, got $got"; exit 1; }
done
test "$("$extracted/sidepull-server" --version)" = "sidepull-server $version"
test "$("$extracted/unridden-server" --version)" = "sidepull-server $version"
test "$("$extracted/sidepull" --version)" = "sidepull $version"
"$extracted/sidepull" gateway --help >/dev/null
"$extracted/sidepull" serve --help >/dev/null
"$extracted/sidepull" bundle info --version "$version" >/dev/null
(
  cd "$extracted"
  for f in \
    unridden/examples/hello.json \
    unridden/examples/api-v1-cases.json \
    unridden/examples/usecases/guardrail-policy-gates.json \
    unridden/examples/usecases/candidate-span-and-date-extraction.json \
    unridden/examples/usecases/passage-rerank-and-line-search.json; do
    test -f "$f"
  done
  if out=$(./sidepull validate harness --front http://127.0.0.1:1 --backend http://127.0.0.1:1 --pairs 1 2>&1); then
    echo "expected connection failure from validate harness"; exit 1
  fi
  printf "%s\n" "$out" | grep -q "Connection refused"
  if out=$(./sidepull validate harness-automatic --front http://127.0.0.1:1 --backend http://127.0.0.1:1 2>&1); then
    echo "expected connection failure from validate harness-automatic"; exit 1
  fi
  printf "%s\n" "$out" | grep -q "Connection refused"
  if out=$(./sidepull bench harness --front http://127.0.0.1:1 --backend http://127.0.0.1:1 --pairs 10 --output "$verify_dir/bench.json" 2>&1); then
    echo "expected connection failure from bench harness"; exit 1
  fi
  printf "%s\n" "$out" | grep -q "Connection refused"
  if out=$(./sidepull validate harness --hello "$verify_dir/nonexistent.json" --front http://127.0.0.1:1 --backend http://127.0.0.1:1 2>&1); then
    echo "expected missing --hello error"; exit 1
  fi
  printf "%s\n" "$out" | grep -q "cannot read .*nonexistent.json"
)
