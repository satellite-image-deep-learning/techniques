import unittest
from pathlib import Path

from check_assessment import CONFIRMATION, check

LINK = "https://github.com/example/project"
OTHER = "https://example.org/paper"
ENTRY = f"- [Project]({LINK})"
REPORT = f"""URL: {LINK}
Model: Example model
Scope: Classification on AID, v1, 2026-12-15
Rating: yellow
Reason: Missing split lists
Licences: MIT, data and weights unknown
Evidence: {LINK}/tree/v1 contains training code"""
BODY = CONFIRMATION + "\n" + REPORT


class AssessmentTest(unittest.TestCase):
    def test_no_new_destination(self):
        self.assertEqual(check(ENTRY, "Updated " + ENTRY, ""), [])
        self.assertEqual(check(ENTRY, "[Local](README.md)", ""), [])

    def test_replacement(self):
        self.assertTrue(check(ENTRY, ENTRY.replace(LINK, OTHER), BODY))
        self.assertEqual(check(OTHER, ENTRY, BODY), [])

    def test_secondary_link(self):
        after = ENTRY + f" [paper]({OTHER})"
        self.assertTrue(check("", after, BODY))
        self.assertEqual(check("", after, BODY + "\n" + REPORT.replace(LINK, OTHER)), [])

    def test_incomplete(self):
        for body in ("", REPORT, BODY.replace("yellow", "unknown"),
                     BODY.replace("Example model", ""), BODY.split("Evidence:")[0],
                     "<!--" + BODY + "-->", BODY + "\n" + REPORT):
            with self.subTest(body=body):
                self.assertTrue(check("", ENTRY, body))

    def test_template(self):
        template = Path(".github/pull_request_template.md").read_text()
        self.assertTrue(check("", ENTRY, template))
        filled = template.replace("[ ]", "[x]").split("URL:")[0] + REPORT + "\n```"
        self.assertEqual(check("", ENTRY, filled), [])
