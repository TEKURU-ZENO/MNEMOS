# G1b: World Revision Plan

**Goal:** A synthetic world in which all five memory stages matter, so that Study 1 can test its question. No training. **Do not commit** (user instruction).

**Why:** see the result section of `2026-12-24-g1-headroom.md`. Updating and retrieval made almost no difference, bad sources were labelled by a fixed low confidence, and one feature crossed the leak limit.

## Pass marks, fixed before any change was made

Averaged over 5%, 15% and 30% storage, on development worlds 300 to 399, measured **once**:

1. **Room:** hindsight beats the best simple rules by at least 10 points.
2. **Every stage counts:** starting from the best simple rules, putting any one stage back to its plainest rule costs at least 3 points. Plainest means: store everything, append only, never consolidate, evict the oldest, keyword search.
3. **No giveaway:** no single feature separates useful records from useless ones with an AUC above 0.75.

**Not a mark:** whether joint choice beats separate or sequential choice. It is reported, but the world must not be adjusted because of it.

**Limits on adjusting:** only training worlds are used while adjusting. Every version tried is listed below. If the marks fail on the development worlds, that is the reported result.

## Changes

- **Sources.** Named colleagues join the user and the assistant. Two of five are unreliable, and which two differs per world. Stated confidence overlaps between good and bad sources, so it is only a weak hint. What gives a bad source away is its track record of disagreeing with others, which memory can observe.
- **The reader** no longer filters by a confidence cut-off. It looks for the latest value that is well supported by independent sources, and says "not known" when support is weak.
- **Retrieval.** Reading limit 256 tokens, which relative to storage is closer to LongMemEval at 2,048 than 512 was. Notes also mention other people in passing, so matching a name is not enough.
- **"When did you first hear"** now means the first time anyone said it, which is what the words mean.
- **Simple rules** are strengthened to match: source track records, and search that takes dates into account.

## Versions tried (training worlds only)

"Worth" is the points lost when that stage goes back to its plainest rule. Versions 1 to 5 used 48 worlds each.

| Version | Change | Encode | Update | Consolidate | Forget | Retrieve | Largest AUC |
|---|---|---|---|---|---|---|---|
| 1 | Named sources with overlapping confidence, reader that weighs support, 256-token reads | 2.8 | 7.8 | 15.1 | 14.5 | 0.8 | 0.65 |
| 2 | Rephrasing that shares no words, search by meaning, unreliable notes 15% to 20% | 4.5 | 6.5 | 14.6 | 20.0 | 0.5 | 0.75 |
| 3 | 3 people with 8 topics each, instead of 10 people with 2 | 4.0 | 2.8 | 13.3 | 20.0 | 2.0 | 0.72 |
| 4 | Better date-aware search rule, facts change more often (0.5 to 0.7) | 8.7 | 5.3 | 13.1 | 10.6 | 3.1 | 0.69 |
| 5 | Fixed a bug that hid abstractions from search by meaning, 60% of notes mention someone in passing | 0.0 | 4.1 | 12.7 | 20.9 | 3.1 | 0.69 |

Also tried with fixed rules and rejected: 2 people, less junk, 90 and 120 sessions. Longer histories raised every stage's worth but were not needed.

In version 2, joint choice beat sequential by 5.1 points, and in versions 1, 3, 4 and 5 it did not (0.0, -0.9, 0.0, 0.0). No change was made because of this.

## Why encoding dropped to zero

Encoding and forgetting can do the same job. The storage limit applies at the end of a session, so storing junk costs nothing if forgetting removes it at once. Training worlds 3000 to 3059, consolidate = release, retrieve = time aware:

| Update rule | Forget rule | Worth of storing only trusted notes |
|---|---|---|
| Latest wins | Ignores trust | +12.6 ± 3.2 |
| Latest wins | Uses trust | +7.7 ± 3.0 |
| Uses trust | Ignores trust | +4.6 ± 2.9 |
| Uses trust | Uses trust | -1.0 ± 2.8 |

So the encode score depends on which of several equally good rule sets happens to be picked. This comes from the memory design, not from the wording of the world.

## Final result: FAIL on two of seven checks

Measured once, version 5, development worlds 300 to 399. Raw output: `results/g1b/` (not tracked by git).

| Check | Mark | Result |
|---|---|---|
| Room | at least 10 points | Pass: +23.3 [21.9, 24.7] |
| Encode | at least 3 | **Fail:** -0.5 [-1.0, 0.1] |
| Update | at least 3 | **Fail:** 1.2 [0.3, 2.0] |
| Consolidate | at least 3 | Pass: 11.0 [10.0, 11.9] |
| Forget | at least 3 | Pass: 15.7 [14.6, 16.9] |
| Retrieve | at least 3 | Pass, narrowly: 3.2 [2.7, 3.7] |
| Largest single-feature AUC | at most 0.75 | Pass: 0.71 |

- Encoding had already failed the rehearsal on training worlds, so its failure was expected. Updating passed the rehearsal at 4.1 and failed here.
- Encoding was shown above to be replaceable by updating and forgetting. The same probably holds for updating, since encoding and retrieval also use source trust in these rule sets, but that was not tested separately.
- Reported, not a mark: choosing rules jointly equalled choosing them in sequence (same rules), and was 0.5 points below isolated choice [-1.0, 0.0].
- The learned probe was 1.1 points below the best simple rules [-1.9, -0.4]. By storage limit: -8.6, +5.9, -0.7.
