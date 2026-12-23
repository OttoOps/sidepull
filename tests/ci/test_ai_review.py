from __future__ import annotations

import json
import os
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

import ai_review as gate

GITHUB = Path(__file__).resolve().parents[2] / ".github"
HEAD = "a" * 40
OLD = "b" * 40
REPO = "owner/project"
SINCE = "2026-12-21T18:00:00Z"
LINE = "Reviewed with review-loop: 2 rounds with a reviewer"
USER = {"type": "User", "login": "writer"}
RABBIT = "coderabbitai[bot]"
CODEX = "chatgpt-codex-connector[bot]"
COPILOT = "copilot-pull-request-reviewer[bot]"


def review(bot: str = RABBIT, state: str = "APPROVED", head: str = HEAD) -> gate.Record:
    return {"user": {"login": bot}, "state": state, "commit_id": head}


def check(result: str, title: str = "") -> gate.Record:
    return {
        "id": 1,
        "status": "completed",
        "head_sha": HEAD,
        "name": "HeyDeer Review",
        "app": {"slug": "heydeer"},
        "conclusion": result,
        "output": {"title": title},
    }


def codex(status: str, head: str = HEAD) -> gate.Record:
    data = {"code_review": {"commit_sha": head, "status": status}}
    return {
        "user": {"login": CODEX},
        "created_at": SINCE,
        "updated_at": SINCE,
        "body": f"<!-- codex-review-state:v1 {json.dumps(data)} -->",
    }


class GateTest(unittest.TestCase):
    def setUp(self) -> None:
        env = patch.dict(os.environ, GITHUB_REPOSITORY=REPO)
        env.start()
        self.addCleanup(env.stop)
        self.pr: gate.Record = {
            "number": 7,
            "state": "open",
            "html_url": "https://example.org/pull/7",
            "head": {"sha": HEAD, "repo": {"full_name": REPO}},
            "user": {"login": "ottoops-agents[bot]", "type": "Bot"},
            "body": "",
            "labels": [],
        }
        self.reviews: list[gate.Record] = []
        self.runs: list[gate.Record] = [
            check("skipped", "Review skipped: not enough credits")
        ]
        self.comments: list[gate.Record] = []

    def result(self, configured: str = "heydeer") -> gate.Result:
        return gate.verdict(
            self.pr, configured, self.reviews, self.runs, self.comments, SINCE
        )

    def test_unlisted_approval_when_heydeer_skips(self) -> None:
        self.reviews = [review()]
        for configured in ("heydeer", "codex,copilot", "unknown", ""):
            self.assertEqual(
                self.result(configured), ("success", "CodeRabbit reviewed aaaaaaa")
            )

    def test_any_supported_approval_counts_outside_the_chain(self) -> None:
        for bot, name in gate.BOTS.items():
            with self.subTest(bot=bot):
                self.reviews = [review(bot)]
                configured = "codex" if bot == RABBIT else "coderabbit"
                self.assertEqual(
                    self.result(configured), ("success", f"{name} reviewed aaaaaaa")
                )

    def test_dismissed_rejection_does_not_block_another_reviewer(self) -> None:
        self.reviews = [
            review(CODEX, "CHANGES_REQUESTED"),
            review(),
            review(CODEX, "DISMISSED"),
        ]
        self.assertEqual(self.result()[0], "success")

    def test_requests_for_changes_override_every_pass_and_provenance(self) -> None:
        self.pr["body"] = LINE
        self.comments = [codex("completed")]
        for bot in (RABBIT, CODEX, "heydeer[bot]", COPILOT):
            with self.subTest(bot=bot):
                self.reviews = [
                    review(),
                    review(bot, "CHANGES_REQUESTED"),
                    review(bot, "COMMENTED"),
                ]
                self.assertEqual(self.result()[0], "failure")

    def test_review_replaced_or_dismissed(self) -> None:
        self.reviews = [review(state="CHANGES_REQUESTED"), review()]
        self.assertEqual(self.result()[0], "success")
        self.reviews.append(review(state="DISMISSED"))
        self.assertEqual(self.result()[0], "pending")
        self.reviews.append(review(COPILOT, "DISMISSED"))
        self.assertEqual(self.result()[0], "pending")

    def test_copilot_review_can_discuss_service_limits(self) -> None:
        for body in (
            "This PR improves handling of HTTP 429 Too Many Requests",
            "## Pull request overview\n\nUsage limits are now configurable.",
            "Rate limit exceeded errors now trigger retries.",
            (
                "The quota limit message now reads "
                "'Copilot was unable to review this pull request'."
            ),
        ):
            with self.subTest(body=body):
                self.reviews = [dict(review(COPILOT, "COMMENTED"), body=body)]
                self.assertEqual(self.result()[0], "success")

    def test_copilot_service_notice_is_not_a_review(self) -> None:
        prefix = "Copilot was unable to review this pull request"
        for body in (
            "Usage limit reached",
            "Rate limit exceeded.",
            "429 Too Many Requests",
            (
                f"{prefix} because the requester has insufficient remaining quota."
                "\n\nSee billing help."
            ),
            "Copilot couldn't review this pull request due to insufficient quota.",
            (
                f"{prefix} because the user who requested the review "
                "has reached their quota limit."
            ),
            "GitHub Copilot couldn’t review any files because you exceeded your quota.",
        ):
            with self.subTest(body=body):
                self.reviews = [dict(review(COPILOT, "COMMENTED"), body=body)]
                state, description = self.result("copilot")
                self.assertEqual(state, "pending")
                self.assertIn("credit/rate-limited", description)
                with patch.dict(self.pr, body=LINE):
                    self.assertEqual(self.result("copilot")[0], "success")

    def test_copilot_errors_never_grant_a_pass_or_fallback(self) -> None:
        self.pr["body"] = LINE
        for body in (
            "Copilot was unable to review this pull request due to a temporary error.",
            (
                "Copilot encountered an error and was unable to review this pull request. "
                "You can try again."
            ),
            (
                "Copilot wasn't able to review this pull request because it exceeds "
                "the maximum number of files (300)."
            ),
            "Copilot wasn’t able to review any files.",
            "Copilot could not review any files. See the usage limit documentation.",
            "Copilot could not review this pull request. See the usage limit guide.",
        ):
            with self.subTest(body=body):
                self.reviews = [dict(review(COPILOT, "COMMENTED"), body=body)]
                self.assertEqual(self.result("copilot")[0], "pending")

    def test_copilot_retry_preserves_active_verdict_until_dismissal(self) -> None:
        notice = dict(review(COPILOT, "COMMENTED"), body="Usage limit reached")
        for state, expected in (
            ("APPROVED", "success"),
            ("CHANGES_REQUESTED", "failure"),
            ("COMMENTED", "success"),
        ):
            with self.subTest(state=state):
                self.reviews = [review(COPILOT, state), notice]
                self.assertEqual(self.result()[0], expected)
                self.reviews.extend([review(COPILOT, "DISMISSED"), notice])
                self.assertEqual(self.result()[0], "pending")
                self.reviews.append(review(COPILOT, "COMMENTED"))
                self.assertEqual(self.result()[0], "success")

    def test_push_invalidates_every_old_signal(self) -> None:
        self.reviews = [review(head=OLD), review(COPILOT, "CHANGES_REQUESTED", OLD)]
        self.runs = [dict(check("success"), head_sha=OLD)]
        self.comments = [codex("completed", OLD), codex("failed", OLD)]
        self.assertEqual(self.result()[0], "pending")

    def test_all_limited_needs_provenance(self) -> None:
        self.assertEqual(self.result()[0], "pending")
        self.pr["body"] = LINE
        self.assertIn("review-loop", self.result()[1])
        self.assertEqual(self.result()[0], "success")
        state, description = self.result(" HeyDeer, CODEX ")
        self.assertEqual(state, "pending")
        self.assertIn("@codex review", description)

    def test_fork_bots_and_fenced_provenance_do_not_bypass(self) -> None:
        for body in (f"~~~~\n~~~\n{LINE}\n~~~~", LINE.replace("2", "0")):
            self.pr["body"] = body
            self.assertEqual(self.result()[0], "pending")
        self.pr["body"] = LINE
        self.pr["head"]["repo"] = {"full_name": "fork/project"}
        self.assertEqual(self.result()[0], "pending")
        self.pr["head"]["repo"] = {"full_name": REPO}
        self.pr["user"] = {"login": "other[bot]", "type": "Bot"}
        self.assertEqual(self.result()[0], "pending")
        self.pr["user"] = USER
        with patch.object(gate, "api", return_value={"permission": "read"}):
            self.assertEqual(self.result()[0], "pending")
        with patch.object(gate, "api", return_value={"permission": "maintain"}):
            self.assertEqual(self.result()[0], "success")

    def test_only_official_checks_and_latest_attempt_count(self) -> None:
        self.runs = [dict(check("success"), app={"slug": "not-heydeer"})]
        self.assertEqual(self.result()[0], "pending")
        self.runs = [dict(check("success"), id=2), check("failure")]
        self.assertEqual(self.result("coderabbit")[0], "success")
        self.runs = [
            dict(check("success"), app={"slug": "coderabbitai"}, name="CodeRabbit")
        ]
        self.assertEqual(self.result()[0], "pending")
        self.reviews = [review(COPILOT, "COMMENTED")]
        self.assertEqual(self.result()[0], "success")
        self.runs[0]["conclusion"] = "failure"
        self.assertEqual(self.result()[0], "failure")
        self.runs = [check("failure")]
        self.assertEqual(self.result("copilot")[0], "failure")

    def test_codex_edited_marker_and_failure(self) -> None:
        self.comments = [
            dict(codex("completed"), updated_at="2026-12-21T19:00:00Z"),
            codex("failed"),
        ]
        self.assertEqual(self.result()[0], "success")
        self.reviews = [review()]
        self.comments = [codex("failed")]
        self.assertEqual(self.result()[0], "failure")
        self.comments = [
            dict(codex("failed"), body="<!-- codex-review-state:v1 {bad} -->")
        ]
        self.assertEqual(self.result()[0], "success")

    def test_skip_requires_human_writer_and_direct_action(self) -> None:
        comment = {
            "user": USER,
            "body": "/ai-review skip",
            "author_association": "MEMBER",
        }
        event = {"action": "created", "comment": comment, "sender": USER}
        with patch.object(gate, "api", return_value={"permission": "read"}):
            self.assertFalse(gate.skip_reason(self.pr, event))
        with patch.object(gate, "api", return_value={"permission": "write"}):
            self.assertTrue(gate.skip_reason(self.pr, event))
            change: gate.Record
            for change in (
                {"performed_via_github_app": {}},
                {"body": "/ai-review skipper"},
                {"user": dict(USER, type="Bot")},
            ):
                self.assertFalse(
                    gate.skip_reason(self.pr, dict(event, comment=comment | change))
                )
            self.assertFalse(
                gate.skip_reason(self.pr, dict(event, sender={"login": "editor"}))
            )
            self.pr["labels"] = [{"name": "ai-review-skip"}]
            label = {
                "id": 1,
                "actor": USER,
                "event": "labeled",
                "label": self.pr["labels"][0],
            }
            with patch.object(gate, "pages", return_value=[label]) as events:
                self.assertTrue(gate.skip_reason(self.pr, {}))
                events.return_value = [dict(label, id=2, event="unlabeled"), label]
                self.assertFalse(gate.skip_reason(self.pr, {}))
                events.return_value = [dict(label, performed_via_github_app={})]
                self.assertFalse(gate.skip_reason(self.pr, {}))

    def test_release_is_exempt(self) -> None:
        self.pr["user"] = {"login": "ottoops-release-bot[bot]"}
        self.assertEqual(gate.evaluate(self.pr, {}, "heydeer")[0], "success")

    def test_dependabot_is_exempt(self) -> None:
        self.pr["user"] = {"login": "dependabot[bot]"}
        self.assertEqual(
            gate.evaluate(self.pr, {}, "heydeer"),
            ("success", "Dependabot PR: no AI review needed"),
        )
        self.pr["user"] = {"login": "dependabot"}
        self.assertFalse(gate.skip_reason(self.pr, {}))

    def test_queued_event_reads_all_pages_and_posts_to_live_head(self) -> None:
        with (
            patch.dict(
                os.environ,
                PR="7",
                GITHUB_EVENT_PATH="event.json",
                AI_REVIEWER="heydeer",
            ),
            patch.object(
                Path,
                "read_text",
                return_value=json.dumps({"pull_request": {"head": {"sha": OLD}}}),
            ),
            patch.object(subprocess, "check_output") as gh,
        ):
            responses: tuple[object, ...] = (
                self.pr,
                [[review(head=OLD)], [review()]],
                [{"check_runs": []}, {"check_runs": self.runs}],
                [[]],
                {"commit": {"committer": {"date": SINCE}}},
                {},
            )
            gh.side_effect = [json.dumps(x) for x in responses]
            gate.main()
            self.assertIn("--paginate", gh.call_args_list[1].args[0])
            self.assertIn(f"repos/{REPO}/statuses/{HEAD}", gh.call_args.args[0])
            self.assertIn("state=success", gh.call_args.args[0])

    def test_all_four_throttled_without_provenance(self) -> None:
        self.reviews = [dict(review(COPILOT, "COMMENTED"), body="Usage limit reached")]
        self.runs.append(
            dict(
                check("skipped", "Rate limit exceeded"),
                name="CodeRabbit",
                app={"slug": "coderabbitai"},
            )
        )
        self.comments = [codex("skipped")]
        self.comments[0]["body"] += " Not enough credits"
        chain = "heydeer,coderabbit,codex,copilot"
        state, description = self.result(chain)
        self.assertEqual(state, "pending")
        self.assertIn(chain, description)
        self.pr["body"] = LINE
        self.assertEqual(self.result(chain)[0], "success")

    def test_missing_review_page_cannot_hide_a_rejection(self) -> None:
        with (
            patch.dict(os.environ, PR="7", GITHUB_EVENT_PATH="event.json"),
            patch.object(Path, "read_text", return_value="{}"),
            patch.object(
                gate,
                "api",
                side_effect=[self.pr, subprocess.CalledProcessError(1, "gh"), {}],
            ) as gh,
            self.assertRaises(subprocess.CalledProcessError),
        ):
            gate.main()
        self.assertIn("state=error", gh.call_args.args)


class WorkflowTest(unittest.TestCase):
    def test_privileged_job_pins_the_tested_blob(self) -> None:
        workflow = (GITHUB / "workflows" / "ai-review-gate.yml").read_text()
        script = GITHUB / "scripts" / "ai_review.py"
        self.assertEqual(Path(gate.__file__).resolve(), script)
        blob = subprocess.check_output(
            ["git", "hash-object", script], text=True
        ).strip()
        self.assertIn(f"SCRIPT_BLOB: {blob}", workflow)
        self.assertIn('test "$(git hash-object "$script")" = "$SCRIPT_BLOB"', workflow)
        self.assertIn('python3 -I "$script"', workflow)
        self.assertNotIn("actions/checkout", workflow)

    def test_fork_relay_reuses_the_pinned_workflow(self) -> None:
        relay = (GITHUB / "workflows" / "ai-review-relay.yml").read_text()
        self.assertIn("workflows: [ai-review gate]", relay)
        self.assertIn("head_repository.full_name != github.repository", relay)
        self.assertIn("uses: ./.github/workflows/ai-review-gate.yml", relay)
        self.assertNotIn("actions/checkout", relay)
