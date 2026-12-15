# Repository guidance

## Adding a new README entry

- Check the entire README for existing listings. Keep links to the same repository in one bullet, including file and notebook links. Merge repeated listings without dropping distinct implementations.
- Keep the complete title, description and any assessment note on one source line. When removing an entry, remove any leftover continuation lines.
- Add it to the most specific relevant section in `README.md`, at the end of its rating group. Within each section and subsection, list 🟢 green, 🟡 yellow, 🔴 red, then unlabelled entries. For a bullet with several links, use the first rated link to place the whole bullet.
- Use the existing list format, with a blank line between entries:

  ```markdown
  - [Project name](https://canonical-project-url) -> Short factual description
  ```

- Always include a concise description explaining what the project, code, or dataset does.
- If the repository implements or accompanies a paper, include the paper title. Prefer this wording:

  ```markdown
  - [Project name](https://canonical-project-url) -> code for paper: Paper Title
  ```

- Preserve the project's official name and capitalization, and link directly to its canonical repository or project page.
- Do not reformat or alter unrelated entries.
- Before finishing, run `git diff --check` and review the README diff for correct placement and formatting.

## Checking new links and reviewing pull requests

- Apply these checks when adding or replacing a README link and when reviewing a PR that does so. For a PR, compare the head with the merge base of its target branch. Inspect every new or changed destination, including links in existing descriptions.
- Open each destination and confirm that it resolves to the intended project, paper or dataset. Check for duplicates and follow linked implementations. Report access failures separately from reproducibility findings.
- For each research implementation, apply [the reproducibility rubric](REPRODUCIBILITY.md). Identify the experiment, check data access and splits, environment, training settings, required weights and evaluation. Check code, data and weight licences separately. Record the revision, date and evidence in the change summary or review.
- Put one light before each rated project link. Keep green entries free of assessment notes. Leave links without an assessable result or sufficient evidence unmarked and explain why in the report.
- For yellow and red, append an **italic note of 3–10 words** naming the specific gap or blocker. State the finding directly. Avoid instructions such as “Confirm”, “Match” or “Recover”. Distinguish unclear details from missing materials, and external scoring from restricted access.
- Add or update one row per assessed repository in [REPRODUCIBILITY.csv](REPRODUCIBILITY.csv). Keep the named experiment, full explanation in `Reason`, date, revision, evidence and licence findings there. Preserve the detailed reason when shortening a README note. Include the experiment and rationale in the PR report too.

  ```markdown
  - 🟢 [Project name](https://canonical-project-url) -> code for paper: Paper Title
  - 🟡 [Project name](https://canonical-project-url) -> code for paper: Paper Title · *External test scoring required.*
  - 🔴 [Project name](https://canonical-project-url) -> code for paper: Paper Title · *Training data access requires individual approval.*
  ```

- When reviewing a PR, check the proposed rating and README wording against the evidence and the full CSV explanation. Keep listings of the same experiment consistent. Flag missing or unsupported ratings and suggest the exact README wording, with a note only for yellow or red. Report the findings even if the automated link check passes. Only claim independent reproduction with a linked run report.

## Before reviewing a PR with new links

- Require the contributor to run the [LLM assessment](CONTRIBUTING.md) and personally check the evidence before requesting review. When helping an author, provide reports for each added or replacement external README URL. Leave personal confirmation to the contributor.
- Check for the confirmation and a complete report per destination first. Defer substantive review until both are present and the Contributor assessment check passes. If anything is missing, identify it for the contributor. Do not run the assessment on the contributor's behalf during review.
- Once complete, follow the review steps above. The Action checks duplicate listings, split descriptions, report format and confirmation, agreement between all README and CSV ratings, absence of green assessment notes, yellow and red note lengths, and section order. Review the evidence and ratings manually. PRs without new external destinations do not need reports.
