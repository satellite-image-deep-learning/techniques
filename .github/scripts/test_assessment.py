import unittest
from io import StringIO
from pathlib import Path

from check_assessment import CONFIRMATION, check, check_catalogue, check_order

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


class CatalogueTest(unittest.TestCase):
    yellow = f"- 🟡 [Project]({LINK}) · *Test split unclear.*"
    header = "Repository,Rating,Reason\n"

    def errors(self, after, rows="", before=""):
        return check_catalogue(before, after, StringIO(self.header + rows))

    def test_missing_secondary_repository(self):
        after = ENTRY + " [also](https://github.com/Org/Other/tree/main)"
        errors = self.errors(after, before=ENTRY)
        self.assertEqual(len(errors), 1)
        self.assertIn("org/other", errors[0])

    def test_normalized_keys_and_quoted_csv(self):
        after = self.yellow.replace(LINK, LINK.upper().replace("HTTPS", "https") + ".git/")
        rows = 'Example/Project,Yellow,"Training works, split uncertain."\n'
        self.assertEqual(self.errors(after, rows), [])
        self.assertEqual(self.errors(ENTRY + f" [file]({LINK}/blob/main/file)", before=ENTRY), [])

    def test_duplicate_and_invalid_rows(self):
        row = "example/project,Green,Complete\n"
        self.assertTrue(self.errors(ENTRY, row * 2))
        self.assertTrue(self.errors(ENTRY, "example/project,,Missing rating"))
        self.assertTrue(check_catalogue("", ENTRY, StringIO("Wrong,Header\n")))
        self.assertTrue(self.errors(ENTRY, 'example/project,Green,"unclosed'))

    def test_gitlab_subgroups(self):
        url = "https://gitlab.com/group/team/Model/-/tree/main"
        self.assertTrue(self.errors(url))
        self.assertEqual(self.errors(url, "gitlab.com/group/team/model,Unrated,Toolkit"), [])

    def test_non_repository_links(self):
        links = [OTHER, "https://github.com/org", "https://github.com/topics/earth",
                 "https://github.com/satellite-image-deep-learning/techniques/blob/main/README.md"]
        self.assertEqual(self.errors(" ".join(links)), [])

    def test_note_disagrees_with_csv(self):
        self.assertTrue(self.errors(self.yellow, "example/project,Green,Complete"))

    def test_missing_light_or_note(self):
        for after in (ENTRY, self.yellow.split(" ·")[0], self.yellow.replace("🟡", "🔴")):
            with self.subTest(after=after):
                self.assertTrue(self.errors(after, "example/project,Yellow,Gap", before=self.yellow))

    def test_word_boundaries_even_without_new_links(self):
        for light in ("🟡", "🔴"):
            before = self.yellow.replace("🟡", light)
            for size in (0, 2, 3, 10, 11):
                with self.subTest(light=light, size=size):
                    after = before.replace("Test split unclear", " ".join(["test-set"] * size))
                    self.assertEqual(bool(self.errors(after, before=before)), not 3 <= size <= 10)
        self.assertTrue(self.errors(self.yellow.replace("split", "—"), before=self.yellow))

    def test_inline_and_shared_notes(self):
        other = f"🔴 [Dataset]({OTHER})"
        line = self.yellow.replace(" ·", f" and {other} *(Data requires approval.)* ·")
        self.assertEqual(self.errors(line, before=line), [])
        for invalid in (line.replace("Data requires approval", "Restricted"),
                        line.replace("Test split unclear", "Unclear")):
            self.assertTrue(self.errors(invalid, before=line))
        shared = self.yellow.replace(" ·", f" and 🟡 [Another]({OTHER}) ·")
        self.assertEqual(self.errors(shared, before=shared), [])

    def test_green_and_unrated_without_notes(self):
        self.assertEqual(self.errors(ENTRY, "example/project,Unrated,Toolkit"), [])
        green = ENTRY.replace("- ", "- 🟢 ")
        self.assertEqual(self.errors(green, "example/project,Green,Complete"), [])


class OrderTest(unittest.TestCase):
    green = f"- 🟢 [Green]({OTHER}/green)"
    yellow = f"- 🟡 [Yellow]({OTHER}/yellow) · *Test split unclear.*"
    red = f"- 🔴 [Red]({OTHER}/red) · *Training code missing.*"
    unlabelled = f"- [Tool]({OTHER}/tool)"

    def test_groups_and_heading_resets(self):
        section = "\n\n".join((self.green, self.yellow, self.yellow, self.red, self.unlabelled))
        self.assertEqual(check_order(f"## Models\n{section}\n### Water\n{section}"), [])

    def test_every_inversion(self):
        groups = [self.green, self.yellow, self.red, self.unlabelled]
        for i, entry in enumerate(groups):
            for later in groups[i + 1:]:
                with self.subTest(entry=entry, later=later):
                    errors = check_order(f"## Roads\n{later}\n\n {entry}")
                    self.assertEqual(len(errors), 1)
                    self.assertIn("line 4 (Roads)", errors[0])
                    self.assertIn("line 2", errors[0])

    def test_first_rated_link_controls_entire_bullet(self):
        mixed = f"{self.unlabelled} and {self.red[2:]} and {self.yellow[2:]}"
        self.assertEqual(check_order(f"{self.red}\n{mixed}\n{self.unlabelled}"), [])
        self.assertTrue(check_order(f"{mixed}\n{self.yellow}"))

    def test_reorder_only_pr(self):
        before = f"{self.green}\n{self.red}"
        after = f"{self.red}\n{self.green}"
        csv_file = StringIO("Repository,Rating\n")
        self.assertEqual(check(before, after, ""), [])
        errors = check_catalogue(before, after, csv_file)
        self.assertEqual(len(errors), 1)
        self.assertIn("Expected 🟢, 🟡, 🔴, then unlabelled", errors[0])
