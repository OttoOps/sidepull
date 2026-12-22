# Contributing to Sidepull

Bug reports, fixes, tests, documentation, and new use-case suites are welcome.
Sidepull is in early development. The HTTP contract, CLI flags and native
worker protocol can still change.

Participation follows the [Code of Conduct](CODE_OF_CONDUCT.md). Report
suspected vulnerabilities through the private route in the
[security policy](SECURITY.md).

## Contributor signoff

Human authors, including the maintainer, must certify their contributions
under the [Developer Certificate of Origin 1.1](https://developercertificate.org/).
Read it before adding a `Signed-off-by` trailer to each authored commit:

```sh
git commit -s -m "fix: describe the change" --trailer "Github-Issue:#123"
```

Omit the issue trailer when no issue applies. `-s` records your name and email
from Git configuration. Check that they identify you before committing. The
signoff is a public, lasting record; a GitHub noreply email is acceptable when
it matches your commit identity. A DCO signoff is a rights attestation,
separate from a cryptographic commit signature or GitHub's Verified badge.

By signing off, you certify that you may submit the work under the applicable
license. Code and documentation use [Apache-2.0](../LICENSE) unless a file
states another license; the Code of Conduct retains its CC BY-SA 4.0 license.
Confirm any required employer permission. Preserve third-party licenses and
attribution, and raise unclear rights with the maintainer before submitting
the material.

For AI-assisted contributions, a human must review the result, its sources and
licenses, and their authority to submit it, then authorize their own signoff.
A tool must not add someone else's certification without that authorization.

Each human co-author must supply a signoff as well as any `Co-authored-by`
credit. The DCO app checks commit metadata; it does not establish ownership or
verify every co-author's certification. Maintainers review those cases before
merge.

If your latest commit is missing your signoff, and you can make the
certification:

```sh
git commit --amend --no-edit --signoff
git push --force-with-lease
```

For several unsigned commits, use interactive rebase to edit and sign only the
commits you can certify, then push with `--force-with-lease`. Coordinate
before rewriting a shared contribution branch. Keep the original authors and
their signoffs; never sign for someone else. Published `main` history is not
rewritten.

The DCO check must pass alongside CI before merge. Web commits require signoff
through GitHub's editor. Automated bot and merge commits are exempt from
the app's metadata check; human-authored material still needs a human
certification.

## How changes land

Pull requests merge with **Rebase and merge**: your commits are replayed onto
`main` one by one, with no merge commit, and history stays linear. So each
commit in your branch should stand on its own:

- a Conventional Commit subject (50-char limit, imperative mood),
- a signoff (`-s`),
- a passing build and test suite.

Squash fixup commits yourself before review ends, and preserve every author's
signoff when you do.

Changes to the CodeRabbit configuration, `.inspan.json`, `AGENTS.md`, and
`.github/`, which holds the CI workflows and `CODEOWNERS`, also need approval
from a code owner listed in [`.github/CODEOWNERS`](CODEOWNERS).

## What this project will and will not take

This is a non-generative decision API. A request prefills a compiled prompt
and reads final-position logits over single-token labels; it emits zero
generated tokens. Changes that add sampling, append an answer token, or feed a
generated token back into the model are out of scope.

Two limits are legal, not stylistic, and a pull request that crosses either
will be closed:

- No benchmark, measurement, comparison, or verdict about TypeSafe's Jev API
  or any other TypeSafe service. That includes accuracy, latency, token, cost,
  calibration, and determinism numbers, and anything derived from calling it.
  Our own numbers on our own workloads are fine. The request and response
  shape follows TypeSafe's publicly documented Jev interface; this project is
  independent and is not affiliated with or endorsed by TypeSafe. Do not add
  their logos or claim parity.
- No model weights, no llama.cpp or ggml sources, and no other vendored
  third-party code in this repository. Users build llama.cpp and download
  Gemma themselves under the respective terms. See [NOTICE](../NOTICE).

Also keep secrets, API keys, machine-specific absolute paths, email addresses,
and personal data out of code, fixtures, docs, and issue text.

## Find or propose work

Search [existing issues](https://github.com/OttoOps/sidepull/issues)
before opening one. Describe the problem you want to solve and how someone can
reproduce it. For a substantial feature or a change to the HTTP contract or
the worker protocol, discuss the approach in an issue before implementing it.
Small fixes and documentation changes can go straight to a pull request.

Issues labeled [good first issue](https://github.com/OttoOps/sidepull/labels/good%20first%20issue)
or [help wanted](https://github.com/OttoOps/sidepull/labels/help%20wanted)
are places to look for work. Comment on an issue you plan to take so others
can coordinate with you. New bug reports and feature requests start with
`needs-triage`; maintainers handle the triage labels.

## Development setup

Use Linux or macOS, Git, and Rust 1.95 or newer (`rustup toolchain install
1.95.0 --profile minimal --component rustfmt --component clippy`). The native
worker additionally needs a C++17 compiler and CMake 3.16 or newer; the GPU
path needs your own llama.cpp build (or prebuilt bundle) and a GGUF model,
which this repository does not ship. Python 3.12+ (standard library only, no
`uv` or packages) is only needed when editing the standalone ADR 0020 AI-review
gate under `.github/scripts/ai_review.py`.

Fork the repository, clone your fork, and create a branch for your change:

```sh
git clone https://github.com/YOUR_USERNAME/sidepull.git
cd sidepull
git remote add upstream https://github.com/OttoOps/sidepull.git
git switch -c fix/describe-the-change
```

You do not need a GPU, a model, or a llama.cpp build to work on most of the
project. The Rust test suite runs entirely against pure-Rust deterministic
fixture workers, and the C++ helper test links nothing but the standard
library. Only end-to-end validation against a real model needs hardware;
loading the default Gemma GGUF takes roughly 18 GiB of VRAM, so check your
free VRAM before opting in with `--gpu`.

## Make and check your change

Keep a pull request focused on one change. Match the surrounding style. For a
behavior change, add a regression that exercises what a caller can observe
through the HTTP API, the CLI, or the worker protocol; the tests in
`rust/tests` show the pattern.

Run the checks CI runs, from the repository root:

```sh
cargo +1.95.0 fmt --check
cargo +1.95.0 clippy --locked --all-targets --all-features -- -D warnings
cargo +1.95.0 test --locked
cargo +1.95.0 test --locked --all-features
cargo +1.95.0 build --locked --features server --bins --examples
cargo +1.95.0 build --locked --features server,cli --bin sidepull --bin sidepull-fixture-worker
./target/debug/sidepull validate parity --fixture
SIDEPULL_FIXTURE_WORKER=./target/debug/sidepull-fixture-worker \
  ./target/debug/sidepull validate parity --fixture --binary ./target/debug/examples/parity
```

`cargo +1.95.0 fmt` applies the formatting rather than just reporting it.

The C++ helper test for `unridden/api/native/worker-utils.h` is
self-contained and needs no llama.cpp:

```sh
mkdir -p build
c++ -std=c++17 -Wall -Wextra -Werror -O2 \
  -o build/unridden-worker-utils-test \
  unridden/api/native/worker-utils-test.cpp
./build/unridden-worker-utils-test
```

CI builds and runs it exactly that way. Running it through CMake and `ctest`
instead also configures the full worker target, so `cmake` fails its configure
step unless you pass `LLAMA_SOURCE` and `LLAMA_BUILD` pointing at a llama.cpp
checkout and a matching build. Use the direct compile above when you only want
the helper test.

When a change makes or reverses an architecture decision, add an ADR under
`docs/adr`. Supersede accepted ADRs rather than editing them.

For documentation-only changes, check examples and links and say that no code
tests were needed.

## Submit a pull request

1. Use a short, imperative Conventional Commit subject, such as
   `fix: reject an empty choice label set`, within 50 characters. When a
   commit addresses an issue, add its trailer with
   `git commit -s --trailer "Github-Issue:#123"`.
2. Push your branch to your fork and open a PR against `OttoOps/sidepull`'s
   `main` branch. Draft PRs are useful for work that needs early feedback.
3. Explain the change, link the issue, and list the checks you ran. Use
   `Closes #123` only when the PR fully addresses that issue.
4. Respond to review comments, and rebase on `main` to resolve conflicts
   instead of merging it into your branch. The DCO check and all CI checks
   must pass, and review conversations must be resolved before merge.

Discuss the code and its behavior respectfully. Be specific when reporting a
problem or suggesting a change, and allow time for maintainer review.

## AI review status

The `ai-review` commit status reports reviews of the current PR head. It
doesn't enable automatic reviews or change branch protection. A push needs
a fresh verdict. A request for changes from any supported reviewer or a
failed provider check takes precedence over a pass. Dismissed reviews and
reviews of earlier commits don't count.

| Reviewer | What counts as a pass | How to request review |
| --- | --- | --- |
| CodeRabbit | Approval. A green check alone is insufficient. | `@coderabbitai review` |
| HeyDeer | Approval or a successful `HeyDeer Review` check | `@heydeer review` |
| Codex | Approval or a completed Codex review marker for this commit | `@codex review` |
| Copilot | Approval or a completed comment review | Request Copilot as a reviewer |

A Copilot review can discuss rate limits or HTTP 429 errors and still pass.
A notice that Copilot could not review the PR supplies no verdict. A retry
that hits a quota or service error leaves an earlier pass or rejection on
the same head in place. Dismissing the review clears that verdict.
An explicit quota or rate limit counts toward the review-loop fallback.
Temporary errors and file-count limits leave the status pending when
there is no other verdict, even if the notice links to quota guidance.

One pass suffices when there is no rejection. The repository variable
`AI_REVIEWER` only sets the order of suggestions while waiting and which
reviewers must report credit or rate limits before the fallback applies.
It accepts a comma-separated list such as `heydeer,coderabbit,codex,copilot`
and defaults to `coderabbit`. A reviewer outside the list can still pass or
reject the head.

If all listed reviewers are throttled, the status stays pending unless the
PR records a completed review loop. Only same-repository PRs opened by
`ottoops-agents[bot]` or a human with write access qualify. Record the actual
positive round count and reviewer on a line outside code fences, for example
`Reviewed with review-loop: 2 rounds with Codex`. Forks need a supported
review or a maintainer skip.

A human with write access can apply the `ai-review-skip` label for as long
as it remains in place, or comment `/ai-review skip` for one evaluation.
The workflow verifies the actor and ignores skips made through apps or bots.
PRs opened by `ottoops-release-bot[bot]` or `dependabot[bot]` are exempt.

When changing the [evaluator](scripts/ai_review.py), update `SCRIPT_BLOB`
in the [gate workflow](workflows/ai-review-gate.yml) with the output of
`git hash-object .github/scripts/ai_review.py`. Run
`PYTHONPATH=.github/scripts python3 -BPS -m unittest discover -s unridden/tests -p test_ai_review.py`
to check the verdicts and pin. See [ADR 0020](../docs/adr/0020-ai-review-status.md).
