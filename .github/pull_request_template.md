## Change

What changed, and why? Link the relevant issue if one exists.

## Checks

List the commands you ran, their outcomes and any remaining limitations. For a UI change, include screenshots using a bundled sample and indicate whether you used actual checkpoints or test fixtures.

- [ ] Updated the relevant documentation and tests in `src/tests/`.
- [ ] Ran `python -m unittest discover -s src/tests -v` for code changes and included the outcome.
- [ ] Checked the label counts, alert, mask and CSV at multiple cutoffs if the results panel changed.
- [ ] Verified README playback, sound, direct chapter links, captions and offline seeking if demo assets changed.
- [ ] Kept private images, secrets, SAM downloads and raw training runs out of the diff.
- [ ] Identified the split, image count and checkpoint for any reported metrics.
- [ ] For a detector replacement, checked that the weights, generated results and README describe the same run.
