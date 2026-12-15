"""Check reports and catalogue entries without following links or running PR code."""

import csv
import json
import os
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

CONFIRMATION = "- [x] I ran an LLM assessment for every new link and checked the evidence myself."
FIELDS = ("URL", "Model", "Scope", "Rating", "Reason", "Licences", "Evidence")
URL = re.compile(r"""https?://[^\s<>"'()]+(?:\([^()\s]*\)[^\s<>"'()]*)*""", re.I)

HEADING = re.compile(r"^ {0,3}#{1,6}(?:\s|$)")
BULLET = re.compile(r"^ {0,3}-\s+")

# README entries can share a trailing note or place a note beside a secondary link.
RATED_LINK = re.compile(r"([🟢🟡🔴])\s*\[[^\]]+\]\((https?://[^)]+)\)")
INLINE_NOTE = re.compile(r"\s*\*\(([^*]*)\)\*")
FINAL_NOTE = re.compile(r"·\s*\*([^*]*)\*\s*$")
LIGHT = {"green": "🟢", "yellow": "🟡", "red": "🔴"}
ORDER = ("🟢", "🟡", "🔴", "unlabelled")
FIRST_LIGHT = re.compile(r"([🟢🟡🔴])\s*\[")


def destinations(text):
    return {match.rstrip(".,;:!") for match in URL.findall(text)}


def repository(url):
    """Return the catalogue key for a GitHub or GitLab repository URL."""
    try:
        parsed = urlsplit(url)
    except ValueError:
        return None
    host = (parsed.hostname or "").removeprefix("www.")
    path = parsed.path.strip("/").lower()
    parts = path.split("/")
    if len(parts) < 2 or not all(parts[:2]):
        return None
    if host == "github.com":
        if parts[0] in {"topics", "orgs", "users", "sponsors", "search", "collections",
                        "marketplace", "features", "settings", "actions", "apps"}:
            return None
        name = "/".join(parts[:2]).removesuffix(".git")
        return None if name == "satellite-image-deep-learning/techniques" else name
    if host.startswith("gitlab.") or host == "git.tu-berlin.de":
        if parts[0] not in {"-", "explore", "groups", "users", "help"}:
            return host + "/" + path.split("/-/")[0].removesuffix(".git")
    return None


def repositories(text):
    return {key for url in destinations(text) if (key := repository(url))}


def entry_keys(line):
    """A repository can have several links in one bullet, but only one listing."""
    keys = repositories(line)
    # Also check the primary external link. Supporting articles may be cited again.
    first = URL.search(line)
    if first and not repository(first[0]):
        url = first[0].rstrip(".,;:!")
        try:
            parsed = urlsplit(url)
        except ValueError:
            return keys
        keys.add(parsed._replace(netloc=parsed.netloc.lower(),
                                 path=parsed.path.rstrip("/")).geturl())
    return keys


def check_entries(text):
    errors = []
    seen = {}
    previous = None
    for number, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if not stripped:
            continue
        if HEADING.match(line) or re.fullmatch(r"(?:-{3,}|\*{3,}|_{3,})", stripped):
            previous = None
        elif BULLET.match(line):
            previous = number
            for key in sorted(entry_keys(line)):
                if key in seen:
                    errors.append(f"README.md line {number}: duplicate entry for {key} "
                                  f"(first listed on line {seen[key]}). Merge the listings.")
                else:
                    seen[key] = number
        elif stripped.startswith(("<", ">", "```", "~~~", "|")):
            previous = None
        elif previous is not None:
            # Markdown also treats indented text after a blank as part of a list item.
            if (number == previous + 1 or line[:1].isspace()
                    or not stripped.endswith((".", "!", "?", ":"))):
                errors.append(f"README.md line {number}: possible split description or orphaned "
                              f"text after line {previous}. Keep each entry on one line "
                              "with the assessment note last.")
            previous = None
    return errors


def check_notes(after):
    errors = []
    marked = {}
    for number, line in enumerate(after.splitlines(), 1):
        links = list(RATED_LINK.finditer(line))
        if not links:
            continue
        final = FINAL_NOTE.search(line)
        inline = [INLINE_NOTE.match(line, link.end()) for link in links]
        # A shared trailing note explains yellow/red links without an inline note.
        shared = any(link[1] != LIGHT["green"] and not note
                     for link, note in zip(links, inline))
        for link, note in zip(links, inline):
            light, url = link.groups()
            key = repository(url)
            if key:
                if key in marked:
                    errors.append(f"README.md line {number}: duplicate rating for {key}.")
                else:
                    marked[key] = light
            if light == LIGHT["green"]:
                if note or (final and not shared):
                    errors.append(f"README.md line {number}: remove the assessment note "
                                  f"from 🟢 {url}. Keep the explanation in REPRODUCIBILITY.csv.")
                continue
            if not note and final and final.start() >= link.end():
                note = final
            words = note[1].split() if note else []
            count = sum(any(char.isalnum() for char in word) for word in words)
            if not 3 <= count <= 10:
                errors.append(f"README.md line {number}: {light} {url} needs a 3–10 word "
                              f"italic note (found {count}). Use · *Specific gap here.*")

    return marked, errors


def check_order(text):
    """Rank each list item by its first rated link, restarting at each heading."""
    errors = []
    section = "README"
    first_seen = {}
    for number, line in enumerate(text.splitlines(), 1):
        if HEADING.match(line):
            section = line.strip().lstrip("#").strip() or "README"
            first_seen.clear()
        elif BULLET.match(line):
            match = FIRST_LIGHT.search(line)
            label = match[1] if match else "unlabelled"
            rank = ORDER.index(label)
            first_seen.setdefault(rank, number)
            for earlier_rank, earlier_line in first_seen.items():
                if earlier_rank > rank:
                    errors.append(
                        f"README.md line {number} ({section}): move this {label} entry "
                        f"before the {ORDER[earlier_rank]} entry on line {earlier_line}. "
                        "Expected 🟢, 🟡, 🔴, then unlabelled."
                    )
                    break
    return errors


def check_catalogue(before, after, csv_file):
    # Check the whole catalogue even when a PR changes no URLs.
    marked, errors = check_notes(after)
    errors.extend(check_entries(after))
    errors.extend(check_order(after))
    linked = repositories(after)
    ratings = {}
    try:
        reader = csv.DictReader(csv_file, strict=True)
        if not {"Repository", "Rating"}.issubset(reader.fieldnames or []):
            return errors + ["REPRODUCIBILITY.csv needs Repository and Rating columns."]
        for row in reader:
            key = (row["Repository"] or "").strip().lower()
            if key in ratings:
                errors.append(f"Duplicate REPRODUCIBILITY.csv row for {key}.")
            ratings[key] = (row["Rating"] or "").strip().lower()
    except csv.Error as exc:
        return errors + [f"Cannot parse REPRODUCIBILITY.csv: {exc}"]

    # Check both directions, including CSV-only changes and removed lights.
    for key in sorted(linked | ratings.keys()):
        rating = ratings.get(key)
        actual = marked.get(key)
        if rating is None:
            errors.append(f"Add a REPRODUCIBILITY.csv row for {key}.")
        elif rating not in LIGHT and rating != "unrated":
            errors.append(f"{key} needs a valid Rating in REPRODUCIBILITY.csv.")
        elif actual != LIGHT.get(rating):
            expected = LIGHT.get(rating, "no light")
            found = actual or "no light"
            errors.append(f"{key}: REPRODUCIBILITY.csv says {rating}. "
                          f"README.md needs {expected}, found {found}.")
    return errors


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
        if report.get("Rating", "").lower() not in {*LIGHT, "unrated"}:
            errors.append(f"{url} needs a valid rating.")
        if not destinations(report.get("Evidence", "")):
            errors.append(f"{url} needs a source URL in Evidence.")
    return errors


if __name__ == "__main__":
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    before = Path(sys.argv[1]).read_text()
    after = Path(sys.argv[2]).read_text()
    errors = check(before, after, event["pull_request"]["body"] or "")
    with Path(sys.argv[3]).open(encoding="utf-8-sig", newline="") as csv_file:
        errors.extend(check_catalogue(before, after, csv_file))
    if errors:
        print("Review deferred. See CONTRIBUTING.md and .github/pull_request_template.md.")
        for error in errors:
            print("Missing or invalid submission -", error)
        sys.exit(1)
    print("Report and catalogue checks passed. Review evidence and ratings manually.")
