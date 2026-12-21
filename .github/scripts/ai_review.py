from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

Record = dict[str, Any]
Result = tuple[str, str]
BOTS = {
    "coderabbitai[bot]": "CodeRabbit",
    "heydeer[bot]": "HeyDeer",
    "chatgpt-codex-connector[bot]": "Codex",
    "copilot-pull-request-reviewer[bot]": "Copilot",
}
CHECKS = {
    ("heydeer", "HeyDeer Review"): "HeyDeer",
    ("coderabbitai", "CodeRabbit"): "CodeRabbit",
}
HINTS = {
    "coderabbit": "@coderabbitai review",
    "heydeer": "@heydeer review",
    "codex": "@codex review",
    "copilot": "request Copilot review",
}
LIMIT = re.compile(
    r"not enough credits|out of credits|insufficient credits|credit limit|usage limit|"
    r"quota (?:exceeded|exhausted)|rate[- ]?limit(?:ed| exceeded| reached| hit)|too many requests|throttled",
    re.IGNORECASE,
)
COPILOT_LIMIT = re.compile(
    r"(?:(?:usage limit|credit limit|rate[- ]?limit|quota) (?:exceeded|reached|exhausted|hit)|"
    r"(?:not enough|out of|insufficient) credits|insufficient (?:remaining )?quota|"
    r"(?:429 )?too many requests|rate[- ]?limited|throttled)[.!]?",
    re.IGNORECASE,
)
COPILOT_UNAVAILABLE = re.compile(
    r"(?:GitHub )?Copilot (?:encountered an error and )?"
    r"(?:was unable to|wasn['’]t able to|could not|couldn['’]t) review (?:this pull request|any files)\b",
    re.IGNORECASE,
)


def api(path: str, *args: str) -> Any:
    endpoint = f"repos/{os.environ['GITHUB_REPOSITORY']}/{path}"
    command = ["gh", "api", endpoint, *args]
    try:
        return json.loads(subprocess.check_output(command))
    except subprocess.CalledProcessError:
        if "POST" in args or path.startswith("collaborators/"):
            raise
        time.sleep(2)
        return json.loads(subprocess.check_output(command))


def pages(path: str, key: str = "") -> list[Record]:
    sep = "&" if "?" in path else "?"
    data = api(f"{path}{sep}per_page=100", "--paginate", "--slurp")
    return [row for page in data for row in (page[key] if key else page)]


def writer(user: Record) -> bool:
    login = user.get("login")
    if not login or user.get("type") != "User" or login.endswith("[bot]"):
        return False
    try:
        permission = api(f"collaborators/{login}/permission")["permission"]
    except subprocess.CalledProcessError:
        print(f"Could not verify write access for @{login}")
        return False
    return permission in {"write", "maintain", "admin"}


def skip_reason(pr: Record, event: Record) -> str:
    if pr["user"]["login"] == "ottoops-release-bot[bot]":
        return "Release PR: no AI review needed"
    if pr["user"]["login"] == "dependabot[bot]":
        return "Dependabot PR: no AI review needed"
    if any(label["name"] == "ai-review-skip" for label in pr["labels"]):
        events = pages(f"issues/{pr['number']}/events")
        last = max(
            (
                e
                for e in events
                if e["event"] in {"labeled", "unlabeled"} and e["label"]["name"] == "ai-review-skip"
            ),
            key=lambda e: e["id"],
            default={},
        )
        actor = last.get("actor") or {}
        if last.get("event") == "labeled" and last.get("performed_via_github_app") is None and writer(actor):
            return f"Skipped by the ai-review-skip label from @{actor['login']}"
        print("Ignored ai-review-skip: no current label from a verified human writer")
    comment = event.get("comment") or {}
    if (
        event.get("action") in {"created", "edited"}
        and re.match(r"^/ai-review skip(?:\s|$)", comment.get("body") or "")
        and comment.get("performed_via_github_app") is None
        and comment["user"]["login"] == event["sender"]["login"]
        and writer(comment["user"])
    ):
        return f"Skipped by @{comment['user']['login']} with /ai-review skip"
    return ""


def provenance(pr: Record) -> str:
    if (pr["head"]["repo"] or {}).get("full_name") != os.environ["GITHUB_REPOSITORY"]:
        return ""
    fence = ""
    for line in (pr.get("body") or "").splitlines():
        if fence:
            if re.fullmatch(r" {0,3}" + fence + fence[0] + r"*\s*", line):
                fence = ""
        elif match := re.match(r" {0,3}(`{3,}|~{3,})", line):
            fence = match[1]
        elif match := re.match(r"Reviewed with review-loop: ([1-9][0-9]*) rounds? with \S", line):
            first_party = pr["user"]["login"] == "ottoops-agents[bot]" or writer(pr["user"])
            return match[1] if first_party else ""
    return ""


def copilot_comment(body: str) -> str:
    text = body.strip()
    if COPILOT_LIMIT.fullmatch(text):
        return "THROTTLED"
    if COPILOT_UNAVAILABLE.match(text):
        reason = re.split(r"[.!?\r\n]", text, maxsplit=1)[0]
        if LIMIT.search(reason) or re.search(
            r"\b(?:insufficient (?:remaining )?quota|(?:reached|exceeded) (?:their |the |your )?quota)\b",
            reason,
            re.IGNORECASE,
        ):
            return "THROTTLED"
        return "PENDING"
    return "COMMENTED"


def review_states(head: str, reviews: list[Record]) -> dict[str, str]:
    states = {}
    for review in reviews:
        bot = BOTS.get((review.get("user") or {}).get("login", ""))
        if not bot or review["commit_id"] != head:
            continue
        state = review["state"]
        if state in {"APPROVED", "CHANGES_REQUESTED", "DISMISSED"}:
            states[bot] = state
        elif (
            bot == "Copilot"
            and state == "COMMENTED"
            and states.get(bot) not in {"APPROVED", "CHANGES_REQUESTED", "COMMENTED"}
        ):
            states[bot] = copilot_comment(review.get("body") or "")
    return states


def check_states(head: str, runs: list[Record]) -> dict[str, str]:
    states = {}
    for run in sorted(runs, key=lambda r: r["id"]):
        bot = CHECKS.get(((run.get("app") or {}).get("slug", "").lower(), run["name"]))
        if not bot or run["head_sha"] != head:
            continue
        result = run.get("conclusion") if run["status"] == "completed" else None
        output = run.get("output") or {}
        if result in {"skipped", "neutral", "cancelled"} and LIMIT.search(
            f"{output.get('title')} {output.get('summary')}"
        ):
            result = "throttled"
        states[bot] = result or "pending"
    return states


def comment_states(head: str, comments: list[Record], since: str) -> dict[str, str]:
    states = {}
    for comment in sorted(comments, key=lambda c: c["updated_at"]):
        bot = BOTS.get((comment.get("user") or {}).get("login", ""))
        if bot not in {"Codex", "CodeRabbit"}:
            continue
        body = comment.get("body") or ""
        marker = re.search(r"<!-- codex-review-state:v1 (\{.*\}) -->", body)
        if bot == "Codex" and marker:
            try:
                data = json.loads(marker[1])
            except json.JSONDecodeError:
                continue
            review = data.get("code_review") if isinstance(data, dict) else None
            if not isinstance(review, dict) or review.get("commit_sha") != head:
                continue
            status = review.get("status")
            if status == "completed":
                states[bot] = "success"
            elif status in ("failed", "error", "errored", "cancelled", "canceled", "skipped"):
                states[bot] = "throttled" if LIMIT.search(body) else "failure"
            else:
                states[bot] = "pending"
        elif comment["created_at"] >= since and states.get(bot) not in {"success", "failure"}:
            states[bot] = "throttled" if LIMIT.search(body) else "pending"
    return states


def verdict(
    pr: Record, configured: str, reviews: list[Record], runs: list[Record], comments: list[Record], since: str
) -> Result:
    head = pr["head"]["sha"]
    short = head[:7]
    states = review_states(head, reviews)
    checks = check_states(head, runs)
    notices = comment_states(head, comments, since)
    for bot, state in states.items():
        if state == "CHANGES_REQUESTED":
            return "failure", f"{bot} requested changes on {short}"
    for bot, outcome in [*checks.items(), *notices.items()]:
        if outcome in {"failure", "timed_out", "action_required", "startup_failure", "stale"}:
            return "failure", f"{bot} review {outcome} on {short}"
    for bot, state in states.items():
        if state == "APPROVED" or state == "COMMENTED":
            return "success", f"{bot} reviewed {short}"
    if checks.get("HeyDeer") == "success":
        return "success", f"HeyDeer reviewed {short}"
    if notices.get("Codex") == "success":
        return "success", f"Codex reviewed {short}"

    chain = list(dict.fromkeys(name.strip().lower() for name in configured.split(",") if name.strip()))
    if not chain or any(name not in HINTS for name in chain):
        return "failure", "Invalid AI_REVIEWER, use coderabbit, heydeer, codex or copilot"
    limited = {
        bot.lower()
        for bot, state in [*checks.items(), *notices.items(), *states.items()]
        if state.lower() == "throttled"
    }
    waiting = next((name for name in chain if name not in limited), None)
    names = ",".join(name for name in chain if name in limited)
    if waiting:
        prefix = f"{names} credit/rate-limited, try" if names else "Waiting for"
        return "pending", f"{prefix} {waiting} on {short} ({HINTS[waiting]})"
    reason = f"{names} credit/rate-limited on {short}"
    if rounds := provenance(pr):
        return "success", f"{reason}, passed via review-loop ({rounds} rounds)"
    return "pending", f"{reason}, needs review-loop provenance or maintainer skip"


def evaluate(pr: Record, event: Record, configured: str) -> Result:
    if reason := skip_reason(pr, event):
        return "success", reason
    number = pr["number"]
    head = pr["head"]["sha"]
    return verdict(
        pr,
        configured,
        pages(f"pulls/{number}/reviews"),
        pages(f"commits/{head}/check-runs?filter=latest", "check_runs"),
        pages(f"issues/{number}/comments"),
        api(f"commits/{head}")["commit"]["committer"]["date"],
    )


def post(pr: Record, state: str, description: str) -> None:
    api(
        f"statuses/{pr['head']['sha']}",
        "-X",
        "POST",
        "-f",
        "context=ai-review",
        "-f",
        f"state={state}",
        "-f",
        f"description={description[:140]}",
        "-f",
        f"target_url={pr['html_url']}",
    )
    print(f"ai-review: {state} - {description}")


def main() -> None:
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    number = int(os.environ["PR"])
    pr = api(f"pulls/{number}")
    if pr["state"] != "open":
        return
    try:
        result = evaluate(pr, event, os.environ.get("AI_REVIEWER") or "coderabbit")
    except subprocess.CalledProcessError:
        post(pr, "error", "Could not fetch review data, rerun the ai-review gate")
        raise
    post(pr, *result)


if __name__ == "__main__":
    main()
