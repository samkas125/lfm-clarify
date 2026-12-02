# Limitations

- **Synthetic, templated data.** Training used templated requests only. Paraphrasing was used only for the dev set.
- **Partial hold-out.** Restaurants, destinations, files and message texts are shared between train and test_id. The two test sets share one small pool of held-out names.
- **Rule-based user.** It matches cues, so some vague questions can pass as on-target.
- **Full names required.** A bare first name is scored wrong even if only one contact matches. This is part of the hard-negative gain (see [results](results.md)).
- **Some text is unchecked,** such as event titles and parts of emails. The email bodies in the training data are short stubs.
- **English only, one model, one seed.**
- **We caught our own errors.** An audit of the first dataset version found unchecked arguments and wrong labels. It was rebuilt before any training.
- **When2Call is inconclusive** and IFEval used a simplified scorer. See [results](results.md).
- **No safety evaluation.** Ask for user confirmation before irreversible actions.
