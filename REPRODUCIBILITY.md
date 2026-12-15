# Can I reproduce this result?

A traffic light estimates whether a reader can reproduce a **named experiment** using the released materials. It describes what the authors provide. A successful independent run needs separate evidence.

[See the 25-repository pilot](REPRODUCIBILITY_PILOT.md)

| Rating | Decision |
| --- | --- |
| 🟢 Green | The public materials cover every step from inputs to the reported metric. Only routine setup, such as setting local paths, remains. |
| 🟡 Yellow | A substantial implementation exists, but a reader must resolve a gap, reconstruct a choice or rely on external scoring. Say which. |
| 🔴 Red | A required input needs individual permission or is unavailable, or a core stage would need to be implemented from scratch. Identify the blocker. |
| Unrated | No review yet, insufficient evidence to judge, or no research result to assess. Leave the entry unmarked. |

## How to review a project

1. **Name the target.** Record the paper or project, dataset, model variant and result being assessed. For a whole paper, list all main results first. A green example cannot establish that the paper is green. Rate partial coverage yellow and use red if the central claim is blocked.
2. **Trace the experiment.** Check the items below against the release. Follow linked code, including any separate training repository. Record the revision, review date and links to decisive evidence.
3. **Apply the rules in order.** Check for a red blocker first. Award green only when all applicable checks pass. Use yellow for an identifiable gap in an otherwise usable implementation. A failed website request alone is insufficient evidence for red.
4. **Record reuse terms separately.** Check code, data and weights for licences and restrictions. Flag unclear or conflicting statements. A missing licence does not change the technical rating. An actual access barrier does.
5. **Record the scope and reason in the assessment report.** In the README, add only the light for green. Include a brief italic explanation for yellow or red. Revisit the rating when code, data access or scoring changes. Corrections should link to the missing evidence or describe the failing step.

## Green checklist

- [ ] Openly available data and annotations, with a source and version or identifiable release. Free self-service registration is acceptable. Record any research-only terms separately.
- [ ] Preprocessing, sampling and train/validation/test splits are supplied or reproducible from instructions. Include seeds or a repeated-run protocol where randomness affects the comparison.
- [ ] Installation instructions identify a usable environment, including material dependency versions and any special hardware requirements.
- [ ] Training code and all necessary settings are supplied for the target. Script defaults count if the connection to the experiment is clear. Required initial weights are public or can be regenerated.
- [ ] Evaluation code, checkpoint selection and metric definitions let the reader calculate the result. A public leaderboard with hidden labels earns yellow for that test score, even if local validation is complete.

For a fine-tuning result, start with the specified public checkpoint. For a pretraining claim, check the pretraining corpus and training procedure too. Record compute cost when known. Expensive hardware alone does not lower a rating.

## When to say “verified”

Reserve **✅ Independently reproduced** for a linked run report with the code revision, data and splits, environment, commands, hardware, expected and observed metrics, and a justified tolerance chosen before running. State how many runs were made. Running a demo or evaluating supplied weights only verifies that narrower task.
