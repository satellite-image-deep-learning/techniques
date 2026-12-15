# Repository guidance

## Adding a new README entry

- Check that the project is not already listed.
- Add it to the most specific relevant section in `README.md`, normally at the end of that section.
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
- Put one light before each rated project link. For green, keep the usual project description and omit the assessment note. For yellow or red, append a brief italic explanation of the gap or blocker. Record the experiment and reason for every rating in the assessment report. Keep existing listings of the same experiment consistent. Leave links without an assessable result or sufficient evidence unmarked and explain why in the summary. Keep the original 25-project pilot as a historical sample.

  ```markdown
  - 🟢 [Project name](https://canonical-project-url) -> code for paper: Paper Title
  - 🟡 [Project name](https://canonical-project-url) -> code for paper: Paper Title · *The test score requires external evaluation.*
  ```

- When reviewing a PR, verify any proposed rating against the evidence. Flag missing or unsupported ratings and suggest the exact README wording, with a note only for yellow or red. Report the findings even if the automated link check passes. Only claim independent reproduction with a linked run report.

## Before reviewing a PR with new links

- Require the contributor to run the [LLM assessment](CONTRIBUTING.md) and personally check the evidence before requesting review. When helping an author, provide reports for each added or replacement external README URL. Leave personal confirmation to the contributor.
- Check for the confirmation and a complete report per destination first. Defer substantive review until both are present and the Contributor assessment check passes. If anything is missing, identify it for the contributor. Do not run the assessment on the contributor's behalf during review.
- Once complete, follow the review steps above. A passing format check does not verify LLM use, evidence or ratings. PRs without new external destinations do not need reports.
