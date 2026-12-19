# Where a honua-fire bundle answers the REFORMS checklist

REFORMS (Kapoor et al., "REFORMS: Consensus-based Recommendations for Machine-learning-based Science", Science Advances 10(18),
2024, doi:10.1126/sciadv.adk3452) is a checklist of 32 items in 8 modules for studies that use machine learning to make a
scientific claim. Its authors ask that each item be either located in the paper or marked as not filled out, with a reason.
This page does that for the evidence a honua-fire study produces. Items are named by their identifiers only; read the wording
in the paper. "Tool" means the package refuses to go on without it. "Author" means the tool does not hold it and the study's
own write-up must.

| Item | Where it is | Held by |
|---|---|---|
| 1a | `contract.json`: the question and the enrolled population the claim is about | Tool |
| 1b | Study write-up | Author |
| 1c | Study write-up. The tool compares arms; it does not ask why one of them is a learned model | Author |
| 2a | `contract.json` names the sources by card; `manifest.json` holds the hash of predictions and truth | Tool |
| 2b | `run_record.json`: code version and code digest; the tool's entity in `ro-crate-metadata.json` names the package version | Tool |
| 2c | `run_record.json`: device, start and finish time, cost when known. Hardware detail and the package list are not recorded | Partly; rest Author |
| 2d | The six steps in the README; `replay` recomputes every reported number from the bundle | Tool, from predictions on |
| 2e | `replay` for the numbers. Regenerating the predictions is the study's own script, named in `run_record.json` | Partly; rest Author |
| 3a | Source cards named in `contract.json`; truth described in the contract and hashed in the manifest | Tool |
| 3b | `contract.json`: the enrolment rule | Tool |
| 3c | Study write-up | Author |
| 3d | `contract.json`: the target and its unit; descriptive statistics are in the study write-up | Partly; rest Author |
| 3e | `results.json`: counts of units and clusters scored | Tool |
| 3f | `checks.json`: units enrolled but not scored. Missing values inside the raw sources are not counted | Partly; rest Author |
| 3g | `claims.json`: the limits of the claim. The argument for representativeness is the author's | Partly; rest Author |
| 4a | `contract.json`: enrolment and exclusion rules fixed before the look; `checks.json` | Tool |
| 4b | `checks.json`: predictions and truth that fail validation stop the run | Tool |
| 4c | Study write-up and the study's own script | Author |
| 5a | `contract.json`: the arms. Features and loss of a learned arm are in the study write-up or a model card | Partly; rest Author |
| 5b | Study write-up | Author |
| 5c | `contract.json`: the design; `run_record.json`: the folds, what each was fitted on and what it scored | Tool |
| 5d | `ledger_excerpt.jsonl`: every declaration and every look, so the reported comparison is the declared one | Tool |
| 5e | Not recorded | Author |
| 5f | `contract.json`: the comparison arm is declared before the look. Whether it is the right baseline is argued by the author; the prior-work block names what was searched | Partly; rest Author |
| 6a | `run_record.json` folds with `checks.json`: nothing fitted on what it scores | Tool |
| 6b | `contract.json`: the cluster and the blocking; `checks.json` | Tool |
| 6c | `checks.json`: the leak checks on availability times. Legitimacy of a feature beyond timing is the author's | Partly; rest Author |
| 7a | `contract.json`: the metric, fixed before the look; `results.json` | Tool |
| 7b | `results.json`: the interval and how it was computed (clusters, resamples, seed) | Tool |
| 7c | `contract.json`: the decision rule and margin. No test is chosen after the look | Tool |
| 8a | `claims.json`: what the claim covers. A confirmation on untouched data is a second contract | Partly; rest Author |
| 8b | `claims.json`: the list of what the result does not show | Tool |

This table is a location guide, not a statement that a study is good. A bundle can answer every item marked "Tool" and still be
about the wrong question.
