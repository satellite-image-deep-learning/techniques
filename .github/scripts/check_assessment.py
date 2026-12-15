"""Check contributor-supplied reports without following links or running PR code."""

import json
import os
import re
import sys
from pathlib import Path

CONFIRMATION = "- [x] I ran an LLM assessment for every new link and checked the evidence myself."
FIELDS = ("URL", "Model", "Scope", "Rating", "Reason", "Licences", "Evidence")
URL = re.compile(r"""https?://[^\s<>"'()]+(?:\([^()\s]*\)[^\s<>"'()]*)*""", re.I)


def destinations(text):
    return {match.rstrip(".,;:!") for match in URL.findall(text)}


def reports(body):
    current = {}
    for line in body.splitlines():
        key, _, value = line.strip().partition(":")
        if key == "URL":
            if current:
                yield current
            current = {}
        if key in FIELDS:
            current[key] = value.strip()
    if current:
        yield current


def check(before, after, body):
    added = destinations(after) - destinations(before)
    if not added:
        return []
    errors = []
    body = re.sub(r"<!--.*?-->", "", body, flags=re.S)
    if not any(line.strip().lower() == CONFIRMATION.lower() for line in body.splitlines()):
        errors.append("Complete the contributor confirmation in the PR template.")
    submitted = list(reports(body))
    for url in sorted(added):
        matches = [report for report in submitted if report["URL"] == url]
        if len(matches) != 1:
            errors.append(f"{url} needs exactly one report.")
            continue
        report = matches[0]
        missing = [key for key in FIELDS if not report.get(key)]
        if missing:
            errors.append(f"{url} needs {', '.join(missing)}.")
        if report.get("Rating", "").lower() not in {"green", "yellow", "red", "unrated"}:
            errors.append(f"{url} needs a valid rating.")
        if not destinations(report.get("Evidence", "")):
            errors.append(f"{url} needs a source URL in Evidence.")
    return errors


if __name__ == "__main__":
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    errors = check(Path(sys.argv[1]).read_text(), Path(sys.argv[2]).read_text(),
                   event["pull_request"]["body"] or "")
    if errors:
        print("Review deferred. See CONTRIBUTING.md and .github/pull_request_template.md.")
        for error in errors:
            print("Missing or invalid submission -", error)
        sys.exit(1)
    print("No missing contributor reports. Review evidence and ratings manually.")
