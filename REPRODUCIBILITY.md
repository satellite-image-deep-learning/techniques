# Can I reproduce this result?

A traffic light estimates whether a reader can reproduce a **named experiment** using the released materials. It describes what the authors provide. A successful independent run needs separate evidence.

| Rating | Decision |
| --- | --- |
| 🟢 Green | The public materials cover every step from inputs to the reported metric. Only routine setup, such as setting local paths, remains. |
| 🟡 Yellow | A substantial implementation exists, but a reader must resolve a gap, reconstruct a choice or rely on external scoring. Say which. |
| 🔴 Red | A required input needs individual permission or is unavailable, or a core stage would need to be implemented from scratch. Identify the blocker. |
| Unrated | No review yet, insufficient evidence to judge, or no research result to assess. Leave the entry unmarked. |

To assess a project, [copy the LLM prompt](CONTRIBUTING.md#prompt-to-copy) and provide this rubric and the proposed README entry. Check the cited evidence yourself before submitting the report.

## Green checklist

- [ ] Openly available data and annotations, with a source and version or identifiable release. Free self-service registration is acceptable. Record any research-only terms separately.
- [ ] Preprocessing, sampling and train/validation/test splits are supplied or reproducible from instructions. Include seeds or a repeated-run protocol where randomness affects the comparison.
- [ ] Installation instructions identify a usable environment, including material dependency versions and any special hardware requirements.
- [ ] Training code and all necessary settings are supplied for the target. Script defaults count if the connection to the experiment is clear. Required initial weights are public or can be regenerated.
- [ ] Evaluation code, checkpoint selection and metric definitions let the reader calculate the result. A public leaderboard with hidden labels earns yellow for that test score, even if local validation is complete.

For a fine-tuning result, start with the specified public checkpoint. For a pretraining claim, check the pretraining corpus and training procedure too. Record compute cost when known. Expensive hardware alone does not lower a rating.
