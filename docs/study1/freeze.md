# Study 1 freeze: development stage

Frozen on 2026-12-29 at commit `0c66bd7`. The joint comparison was added on 2026-12-30; its code is not committed yet. Settings, seeds, world ranges and file fingerprints are in [manifest.json](manifest.json). Package versions are in [requirements-lock.txt](../../requirements-lock.txt).

## Results so far

| Run | Question | Result |
|---|---|---|
| G1b | Is there room to improve on simple rules? | Yes, so training went ahead |
| Pilot | Joint against sequential, small budget | +3.3 [-0.7, 6.5], lead shrinking during training |
| Longer run | The same, with 4.5 times the budget | -0.5 [-4.7, 3.3], **not settled** |
| Attempt | Joint controllers, one per storage limit, against the best simple rules | +6.4 [5.4, 7.4], **pass** |
| Joint comparison | Joint against sequential and isolated, one controller per storage limit, no picking of best runs | -0.7 [-1.3, -0.1] over sequential, +3.2 [0.5, 6.1] over isolated, **ruled out** |

| Claim | Status |
|---|---|
| P1 Joint beats isolated and sequential | **Ruled out on development worlds** under the rule fixed in advance. "Jointly" is out of the thesis. Sequential training is carried forward |
| P2 Beats simple rules and both learned-eviction methods | Simple rules: pass on development worlds, twice (+6.4 in the attempt; +6.7 for sequential in the joint comparison, without picking runs). Learned eviction: not built |
| P3 Consolidation helps transfer | Not tested with learned controllers |
| P4 Updating helps current and past facts | Not tested with learned controllers |
| P5 Holds on real data | Not started |

The sealed test worlds have never been opened.

## What was checked

| Check | Result |
|---|---|
| Tests in a fresh clone with the locked packages | 166 passed, 1 skipped. The skipped test needs `results/`, which git ignores; it passes in the working folder |
| G1, G1b, pilot and longer run recomputed from raw outputs | Exact match |
| Attempt: validation scores of all ten controllers simulated again | Exact match |
| Attempt: first training round replayed from its seeds | Matches the log |
| Joint comparison rebuilt from its raw per-world scores | Exact match |
| Training, validation and comparison worlds | No overlap within any run. Worlds 400 to 499 were used for the pilot comparison and again for the attempt's validation, which is allowed because they did not decide the attempt |

Rerun with `python scripts/verify_study1.py`.

## Known gaps

1. **The attempt's per-world scores were not saved.** `attempt.json` holds averages and the interval, so the interval cannot be recomputed from saved data. The controllers and worlds are fixed, so grading them again would settle it, but worlds 600 to 699 were promised to be opened once. That needs the owner's decision. The joint comparison saved its per-world scores.
2. **Reading limit.** The design says 2,048 tokens. The synthetic runs use 256, changed in the G1 and G1b plans because a synthetic history is much smaller. All methods shared the same limit. Real data should use 2,048.
3. **Raw outputs are only on one laptop.** `results/` is ignored by git.
4. **Only the first training round was replayed**, not all 300.
5. **No independent review.** The code and these checks have the same author.
6. **First run on a new computer:** the tokenizer file is downloaded once. Several processes starting together before that can collide on Windows, so run one test file first.
