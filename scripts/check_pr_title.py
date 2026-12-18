#!/usr/bin/env python3
"""CI gate: a PR title must carry this project's Jira key (e.g. `CHAR-123`).

Run by .github/workflows/jira-key.yml. The key comes from
.project-template.json (`jira.key`), so the workflow is the same in every
project. Exempt:

- promotion PRs: head branch `staging` into base `main`, from this same
  repo (they bundle many items; a fork's `staging` branch doesn't count)
- bot PRs (Dependabot and other GitHub Apps)
- the decision-graph cleanup PR (head `cleanup/decision-graphs-pr-<n>`,
  same repo), which cleanup-decision-graphs.yml pushes after each merge

This is a guardrail against forgetting the key, not a security boundary:
anyone who can push a branch named like the cleanup branch, or edit this
script in their PR, gets past it. Protect main's review rule is the
boundary.

Inputs come from the environment, never from the command line, so a title
can't be read as shell: PR_TITLE, HEAD_REF, BASE_REF, HEAD_REPO,
BASE_REPO, PR_AUTHOR, PR_AUTHOR_TYPE.

Template-managed (project-template, template-jira/). Its property tests live
in project-template's template-tests/.
"""

from __future__ import annotations

import json
import os
import re
import sys

KEY_RE = re.compile(r"[A-Z][A-Z0-9]{1,9}")
CLEANUP_RE = re.compile(r"cleanup/decision-graphs-pr-[0-9]+")


def has_key(title: str, key: str) -> bool:
    """True iff `KEY-<digits>` appears with no letter or digit touching it."""
    pattern = rf"(?<![A-Za-z0-9]){re.escape(key)}-[0-9]+(?![A-Za-z0-9])"
    return re.search(pattern, title) is not None


def exempt(
    head: str, base: str, author: str, author_type: str, head_repo: str, base_repo: str
) -> str | None:
    """Why this PR needs no key, or None if it does."""
    if head == "staging" and base == "main" and head_repo and head_repo == base_repo:
        return "promotion PR (staging → main)"
    if CLEANUP_RE.fullmatch(head) and head_repo and head_repo == base_repo:
        return "decision-graph cleanup PR"
    if author_type == "Bot" or author.endswith("[bot]"):
        return f"bot PR ({author})"
    return None


def load_key(path: str = ".project-template.json") -> str:
    with open(path, encoding="utf-8") as f:
        key = (json.load(f).get("jira") or {}).get("key", "")
    if not KEY_RE.fullmatch(key):
        raise SystemExit(f"{path}: jira.key {key!r} is not a Jira project key (2-10 capitals/digits)")
    return key


def main() -> int:
    env = os.environ.get
    why = exempt(
        env("HEAD_REF", ""),
        env("BASE_REF", ""),
        env("PR_AUTHOR", ""),
        env("PR_AUTHOR_TYPE", ""),
        env("HEAD_REPO", ""),
        env("BASE_REPO", ""),
    )
    if why:
        print(f"Exempt: {why}.")
        return 0
    key = load_key()
    title = env("PR_TITLE", "")
    if has_key(title, key):
        print(f"OK: the title names a {key} item.")
        return 0
    print(f"::error title=No Jira key in PR title::Put the Jira item key in the PR title, "
          f"e.g. '{key}-123: {title}'. Every shipped change needs a {key} item.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
