import unittest
from io import StringIO
from pathlib import Path

from check_assessment import CONFIRMATION, check, check_catalogue, check_entries, check_order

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
        errors = self.errors(after, "example/project,Unrated,Toolkit", before=ENTRY)
        self.assertEqual(len(errors), 1)
        self.assertIn("org/other", errors[0])

    def test_normalized_keys_and_quoted_csv(self):
        after = self.yellow.replace(LINK, LINK.upper().replace("HTTPS", "https") + ".git/")
        rows = 'Example/Project,Yellow,"Training works, split uncertain."\n'
        self.assertEqual(self.errors(after, rows), [])
        self.assertEqual(self.errors(ENTRY + f" [file]({LINK}/blob/main/file)",
                                     "example/project,Unrated,Toolkit", before=ENTRY), [])

    def test_duplicate_and_invalid_rows(self):
        row = "example/project,Unrated,Toolkit\n"
        self.assertTrue(self.errors(ENTRY, row * 2, before=ENTRY))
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

    def test_full_rating_matrix_without_url_changes(self):
        entries = {"Green": ENTRY.replace("- ", "- 🟢 "), "Yellow": self.yellow,
                   "Red": self.yellow.replace("🟡", "🔴"), "Unrated": ENTRY}
        for label, line in entries.items():
            for rating in entries:
                with self.subTest(label=label, rating=rating):
                    rows = f"Example/Project,{rating},Assessment"
                    errors = self.errors(line, rows, before=line)
                    self.assertEqual(bool(errors), label != rating)
                    if errors:
                        self.assertIn("example/project", errors[0])

    def test_existing_repository_loses_row_or_light(self):
        self.assertTrue(self.errors(self.yellow, before=self.yellow))
        self.assertTrue(self.errors("", "example/project,Yellow,Gap", before=self.yellow))

    def test_duplicate_ratings_cannot_hide_a_mismatch(self):
        line = f"- 🔴 [Other]({LINK}.git) *(Data requires approval.)* and {self.yellow[2:]}"
        errors = self.errors(line, "example/project,Yellow,Gap", before=line)
        self.assertTrue(any("duplicate rating" in error for error in errors))

    def test_green_descriptions_and_notes(self):
        green = ENTRY.replace("- ", "- 🟢 ")
        row = "example/project,Green,Complete"
        description = green + " -> code for paper: *Mapping urban trees*"
        self.assertEqual(self.errors(description, row), [])
        for line in (green + " *(Complete training instructions.)*",
                     description + " · *Open data and weights.*"):
            with self.subTest(line=line):
                errors = self.errors(line, row, before=green)
                self.assertEqual(len(errors), 1)
                self.assertIn("remove the assessment note", errors[0])

    def test_green_beside_other_rated_links(self):
        green = f"🟢 [Model](https://gitlab.com/team/model)"
        rows = "team/project,Yellow,Gap\ngitlab.com/team/model,Green,Complete"
        yellow = "🟡 [Project](https://github.com/team/project)"
        for line in (f"- {green} and {yellow} *(Split lists missing.)*",
                     f"- {yellow} and {green} · *Split lists missing.*",
                     f"- {green} and {yellow} · *Split lists missing.*"):
            with self.subTest(line=line):
                self.assertEqual(self.errors(line, rows), [])
                bad = line.replace(green, green + " *(Complete training instructions.)*")
                self.assertTrue(self.errors(bad, rows))
        extra = f"- {green} and {yellow} *(Split lists missing.)* · *All inputs available.*"
        self.assertTrue(self.errors(extra, rows))

    def test_missing_light_or_note(self):
        for after in (ENTRY, self.yellow.split(" ·")[0], self.yellow.replace("🟡", "🔴")):
            with self.subTest(after=after):
                self.assertTrue(self.errors(after, "example/project,Yellow,Gap", before=self.yellow))

    def test_word_boundaries_even_without_new_links(self):
        for light, rating in (("🟡", "Yellow"), ("🔴", "Red")):
            before = self.yellow.replace("🟡", light)
            for size in (0, 2, 3, 10, 11):
                with self.subTest(light=light, size=size):
                    after = before.replace("Test split unclear", " ".join(["test-set"] * size))
                    errors = self.errors(after, f"example/project,{rating},Gap", before=before)
                    self.assertEqual(bool(errors), not 3 <= size <= 10)
        self.assertTrue(self.errors(self.yellow.replace("split", "—"), "example/project,Yellow,Gap"))

    def test_inline_and_shared_notes(self):
        rows = "example/project,Yellow,Gap"
        other = f"🔴 [Dataset]({OTHER})"
        line = self.yellow.replace(" ·", f" and {other} *(Data requires approval.)* ·")
        self.assertEqual(self.errors(line, rows, before=line), [])
        for invalid in (line.replace("Data requires approval", "Restricted"),
                        line.replace("Test split unclear", "Unclear")):
            self.assertTrue(self.errors(invalid, rows, before=line))
        shared = self.yellow.replace(" ·", f" and 🟡 [Another]({OTHER}) ·")
        self.assertEqual(self.errors(shared, rows, before=shared), [])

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


class EntryTest(unittest.TestCase):
    def test_duplicate_across_sections_without_new_destination(self):
        after = f"## Models\n{ENTRY}\n\n### Other\n{ENTRY} -> Another description"
        rows = StringIO("Repository,Rating\nexample/project,Unrated\n")
        errors = check_catalogue(ENTRY, after, rows)
        self.assertEqual(len(errors), 1)
        self.assertIn("line 5: duplicate entry for example/project", errors[0])
        self.assertIn("line 2", errors[0])

    def test_duplicate_repository_variants(self):
        for url in ("https://github.com/Example/PROJECT.git/",
                    LINK + "/tree/main", LINK + "#training"):
            with self.subTest(url=url):
                self.assertTrue(check_entries(f"{ENTRY}\n- [Another name]({url})"))
        gitlab = "https://gitlab.com/team/sub/project"
        self.assertTrue(check_entries(f"- [A]({gitlab})\n- [B]({gitlab}/-/blob/main/demo.py)"))

    def test_multiple_links_and_distinct_implementations(self):
        first = f"{ENTRY} -> [training]({LINK}/blob/main/train.py) and [paper]({OTHER})"
        second = f"- [Project](https://github.com/other/project) -> [paper]({OTHER})"
        self.assertEqual(check_entries(f"{first}\n\n{second}"), [])
        self.assertTrue(check_entries(f"{first}\n{second} and [original]({LINK})"))

    def test_duplicate_external_listing(self):
        self.assertTrue(check_entries(f"- [Paper]({OTHER}/)\n- [Study]({OTHER})"))
        self.assertEqual(check_entries(f"- [A]({OTHER}#a)\n- [B]({OTHER}#b)"), [])

    def test_split_descriptions_and_orphans(self):
        for fragment in ("\n  Classification", "\n\n  Classification",
                         "\n\nClassification", "\nCross-Sensor Masked Autoencoder",
                         "\n(Prithvi-v2, TerraMind, DINOv3) using LoRA."):
            with self.subTest(fragment=fragment):
                after = CatalogueTest.yellow + fragment
                rows = StringIO("Repository,Rating\nexample/project,Yellow\n")
                errors = check_catalogue(CatalogueTest.yellow, after, rows)
                self.assertEqual(len(errors), 1)
                self.assertIn("split description", errors[0])
                self.assertIn("after line 1", errors[0])

    def test_section_text_and_formatting(self):
        text = (f"## Classification\nA section introduction\n\n{ENTRY}\n"
                f"\nA separate paragraph.\n\n### Segmentation\n"
                f"<img src='example.png'>\n\n- [Paper]({OTHER})\n\n----\nFooter")
        self.assertEqual(check_entries(text), [])
