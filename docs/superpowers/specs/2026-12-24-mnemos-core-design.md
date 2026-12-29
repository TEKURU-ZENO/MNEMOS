# MNEMOS Core: design for Study 1

Date: 2026-12-24. Status: **approved 2026-12-24.**

## 1. The thesis

The base is the blueprint's primary contribution, unchanged:

> A utility-driven, biologically inspired memory lifecycle architecture that jointly optimizes encoding, consolidation, temporal updating, retrieval and selective forgetting using downstream experience utility.

Study 1 tests that sentence at small scale, with all five stages present. "Jointly" is the word most open to challenge and the one the literature leaves least settled, so it gets the primary experiment.

> **Update, 2026-12-30: "jointly" is out of the thesis.** Joint training did not beat sequential training (-0.7 points [-1.3, -0.1]) in [the comparison](../plans/2026-12-29-g2-joint-comparison.md) whose rule was fixed in advance. As section 7 says for this case, the design continues with stages that are trained one after another. The thesis now reads: *a utility-driven, biologically inspired memory lifecycle architecture that **learns** encoding, consolidation, temporal updating, retrieval and selective forgetting from downstream experience utility.* The rest of this document is unchanged and keeps the original wording. Where P2 to P5 say "joint", read the sequentially trained controller.

**Question.** Under a hard storage limit, does training all five memory stages together on later task success beat training the same stages separately, and does the result carry over to situations not seen in training?

**Why it matters.** The answer decides whether MNEMOS is one learned system or a set of good parts. Either answer can be published. Only one of them supports building the full blueprint.

## 2. What the papers say, and what that changes

I collected 24 papers. I read most of the main text of seven (marked †) and the abstract plus selected passages of the rest. Before a submission, every cited paper needs a complete read. Failing to find something in 24 papers does not prove it is absent.

### Already done by others, so not claimed as new

| Work | What it covers |
|---|---|
| [Memory-R1](https://arxiv.org/abs/2508.19828), [Mem-α](https://arxiv.org/abs/2509.25911), [CMI-Mem†](https://arxiv.org/abs/2607.20553) | Memory managers trained on answer correctness |
| [AgeMem](https://arxiv.org/abs/2601.01885) | One policy trained to store, retrieve, update, summarize and discard |
| [CoMAM](https://arxiv.org/abs/2603.12631), [CoEvo-Mem](https://arxiv.org/abs/2608.01739), [Memory-R2](https://arxiv.org/abs/2605.21768), [AiO-Mem](https://arxiv.org/abs/2610.21147) | Joint training of some stages, such as construction with retrieval |
| [LRE†](https://arxiv.org/abs/2606.20954), [Learning What to Remember†](https://arxiv.org/abs/2606.12945) | Small learned scorers that decide what to keep before the question is known |
| [Retain or Consolidate?†](https://arxiv.org/abs/2607.17545) | Learned choice between raw and condensed memory, once the question is known |
| [The Epistemics of Agent Memory†](https://arxiv.org/abs/2609.33013) | Learned consolidation level under a hard token budget, on a synthetic benchmark |
| [Human-Inspired Memory Architecture†](https://arxiv.org/abs/2605.08538) | Brain-inspired consolidation, forgetting and reconsolidation, using fixed rules |

### The gap Study 1 targets

I found no paper that combines all of these:

1. All five stages, including updating facts over time.
2. A **hard** limit on stored tokens with permanent eviction. Memory-R2 comes closest among the joint-training papers, with a penalty for exceeding a budget ratio.
3. A controlled comparison of joint against separate training of the *same* stages.
4. A full account of which stages matter and which depend on each other.

### Findings that directly shape the design

| Finding | Design consequence |
|---|---|
| Repeated rewriting damages memory. On ARC-AGI Stream, in-place rewriting scored 43.2%, append-only with earlier summaries hidden 70.0%, raw episodes 76.6% ([Useful Memories Become Faulty†](https://arxiv.org/abs/2605.12978)) | Abstractions are never edited in place and are always written from raw evidence. A raw-only control is mandatory. |
| Aggressive consolidation cut LongMemEval accuracy from 78.4% to 48.4% (Human-Inspired) | Consolidation is optional per group. Doing nothing is always an allowed choice. |
| Condensing helps when evidence does not fit (52.0% vs 4.0% at 32 tokens) and tends to hurt when it does (Retain or Consolidate?) | Always test several storage limits, never one. |
| Scoring retention against the future question inflates similarity-based retention by 69 to 77 points on LongMemEval (Learning What to Remember) | Policies never see questions. An automated test enforces this. |
| Weights learned on LongMemEval did not transfer to LoCoMo (same paper) | Refit per dataset, and report the unrefitted result separately. |
| A memory's usefulness for one question barely predicts its usefulness for others: no pooled estimate correlated above 0.10 ([Causal Memory Policy](https://arxiv.org/abs/2610.02070)) | Train on whole-history outcomes, not per-memory credit. Use histories where structure really recurs. **This is the most serious threat to the thesis.** |
| A synthetic consolidation score failed to predict real accuracy (Epistemics) | No claim rests on synthetic results alone. |
| A forgetting rule tuned at one level of junk failed at another (Epistemics) | One test set uses a shifted junk level. |
| Mem-α reports three days on 32 H100 GPUs; Memory-R1 used four H100s | We do not train a language model. We train a small controller around frozen ones. |

## 3. Goals, non-goals, and what would count as failure

**Goals**
- A working five-stage memory lifecycle with a hard storage limit.
- A trustworthy answer to the question in section 1, including a negative one.
- Everything reproducible on this laptop with no paid services.

**Non-goals for Study 1**
- Web interface, API server, PostgreSQL, Qdrant, Neo4j, Redis, cloud deployment, SELENE integration.
- Prospective and autobiographical memory, images, fine-tuning a language model.
- Beating published leaderboard scores. Our reader model is small, so only paired comparisons are meaningful.

**It has failed even if the code works when:**
- a policy can see the future, directly or through a leaked feature;
- methods are compared at different storage or reading limits;
- the result exists only in the synthetic world but is described as general;
- the brain analogy is used as evidence rather than as a source of testable mechanisms.

## 4. Approaches considered

| Approach | Gains | Costs |
|---|---|---|
| **A. Small controller over all five stages, frozen language models (chosen)** | Tests the original thesis whole. Trains on CPU. Weights can be inspected. | Decisions are limited to the features we supply. |
| B. Fine-tune a language model as memory manager with reinforcement learning | Most expressive, closest to AgeMem and CMI-Mem | Published runs use far larger GPUs. Crowded area. Hard to say which stage helped. |
| C. Study only when it is safe to discard evidence | Smallest and fastest | Narrower than your thesis, and two June 2026 papers already sit close to it. |

I recommended C first. You asked for the original thesis as the base, and the full reading supports that choice. C survives as one decision inside A.

## 5. How the memory works

### 5.1 Records

| Field | Meaning |
|---|---|
| `id`, `kind` | `raw` (what happened) or `abstract` (learned generalization) |
| `text`, `entities`, `claims` | Content, plus structured subject–attribute–value claims with an optional context |
| `valid_from`, `valid_until` | When the fact was true. Stored on each claim, because one record can hold several facts. |
| `recorded_at`, `closed_at` | When the system learned it, and when it learned the fact had ended (`closed_at` is per claim) |
| `source`, `stated_or_inferred`, `confidence` | Inferred facts are always labelled as inferred |
| `evidence_ids` | The raw records behind an abstraction |
| `released_evidence` | Count and date range of evidence evicted after abstraction |
| `cost` | Tokens in the text, plus 8 for metadata, plus 1 per evidence link. Superseded records still count until evicted. |

Retention priority, confidence and expected usefulness stay separate, as the blueprint requires. Repetition can raise priority but never confidence by itself.

### 5.2 The five stages

| Stage | When | Choices | Blueprint models |
|---|---|---|---|
| **Encode** | Each new item | Store, or skip | A, B |
| **Update** | New claim conflicts with a stored one | Keep both, supersede the old, narrow by context, or distrust the new | F |
| **Consolidate** | End of session, on a few replayed groups | Leave raw; add an abstraction and keep evidence; add an abstraction and release evidence | C, D |
| **Forget** | End of session, if over the limit | Evict the lowest value per token until under the limit | G |
| **Retrieve** | When a question arrives | Rank by similarity, keywords, entities, validity, recency, kind and confidence, then fill the reading limit. If the best evidence scores below a learned threshold, answer "not known". | E |

- "Supersede" closes the old fact's validity date and leaves the record in place. Python in January and Rust in June both remain answerable. Contexts are respected: "Python for data science" and "Rust for systems work" do not conflict.
- Eviction is permanent for the policy and the reader. The research log keeps a copy for analysis only, in a separate object that neither can reach.
- The storage limit is a fixed token count per history, set from its full raw length before the run. Policies see the limit but not the length still to come.
- Grouping for consolidation uses shared entities and claim types, then embedding similarity. It is a fixed rule in Study 1.
- The abstraction writer is also fixed: a deterministic rule finder in the synthetic world and a local language model on real text. Study 1 learns *when* to consolidate, not how to write.

**Turning real text into records.** The synthetic world supplies structured claims directly. For real text, `gemma4:e4b` extracts entities and claims from each session once, before any policy runs, and every method uses the same extracted output. Conflicts are looked for only among claims about the same subject and attribute, or close by embedding. A hand-check of 50 sessions reports extraction accuracy, because errors here limit everything after it.

### 5.3 The controller

Each stage has a linear scoring head over a shared feature set of roughly ten features, about 60 numbers in total. Features include novelty, recurrence, source reliability, conflict count, age, token cost, storage pressure, evidence consistency and whether an abstraction already covers the record.

Starting linear is deliberate. Two of the papers above found that small neural networks did not reliably beat linear models on comparable features. A small shared neural network is a planned comparison, used only if the linear version falls well short of the hindsight reference.

### 5.4 Training

The score is the share of later questions answered correctly, averaged over whole histories and three storage limits. Many decisions are discrete, so training uses CMA-ES, a standard search method that needs no gradients. All candidates in a round face the same histories, which reduces noise.

Three training arms use the same architecture and the **same total number of simulated histories**:

| Arm | Method |
|---|---|
| Isolated | Train each stage alone, with the others at hand-set defaults, then combine |
| Sequential | Train stages in turn, each building on the previous ones, for two rounds |
| **Joint** | Train all stages at once |

Each arm runs with five random seeds.

### 5.5 What "biologically inspired" means here

| Principle | Mechanism | Test that could show it adds nothing |
|---|---|---|
| Complementary learning systems | Separate raw and abstract stores | Raw-only control |
| Hippocampal replay | Each session end revisits a mix of new and old groups | Replay newest groups only |
| Reconsolidation | Conflicting evidence reopens a stored fact | Append-only, no updating |
| Active forgetting | Learned eviction under a limit | Recency eviction |

If a mechanism fails its test, we say so and drop the claim.

## 6. How it is tested

### 6.1 MNEMOS-World, the synthetic test world

A generator creates months of simulated work experience: people, tools, projects, tasks and outcomes. It contains recurring patterns worth abstracting, false patterns that later break, rare facts that matter once, preferences that change or depend on context, unreliable sources, and chatter.

| Question type | Example |
|---|---|
| Current fact | What does Asha use for systems work now? |
| Past fact | What did Asha prefer in March? |
| System knowledge | When did the system learn about the change? |
| Rare detail | What was the recovery code for the March migration? |
| Transfer | Which tool should work for this new task and condition? |
| Unanswerable | A question whose correct answer is "not known" |

A deterministic reader answers from retrieved records only, so training needs no language model. Training, development and test worlds use different names, rule families and random seeds. A second test set changes the junk level and the rate of change. Test seeds stay sealed, and each use is logged.

### 6.2 Real data

| Dataset | Use | Licence |
|---|---|---|
| LongMemEval-S (cleaned) | Fit on half, test on the other half, with shared evidence kept on one side | MIT |
| LoCoMo | Fit and test on different conversations, plus one run without refitting | CC BY-NC 4.0, so research only and never in a product |

The reader is `gemma4:e4b`, already installed. `llama3:8b` repeats the main comparison. `gemma4:12b` judges answers without seeing which method produced them. A person must hand-check 100 judged answers; below 90% agreement, judge-based results are not reported as evidence.

**Known limit.** LongMemEval has little recurring structure, which works against consolidation. With about 230 test questions, a similar published comparison had an uncertainty of roughly ±6 to 7 points. Real-data accuracy can therefore reveal only large differences.

**Cost of real data.** Measured at G0: about 5.75 seconds per session, so roughly 37 hours for about 23,000 LongMemEval sessions before duplicates are removed. The test half alone would take about 18 hours, which breaks the 12-hour limit below unless many sessions repeat. The number of unique sessions is unknown until the data is downloaded, so this is settled at the start of G4. It is cached and can resume. If it exceeds 12 hours, the fitting half is reduced by random sampling and the test half stays complete. `gemma4:12b` only just fits this GPU, so judging runs separately from answering.

We also report how much of the needed evidence survives, which is measured without a judge.

### 6.3 Comparisons

All methods get the same storage limit (5%, 15% and 30% of raw history) and the same reading limit (2,048 tokens).

- **Floor and ceiling:** no memory; unlimited raw storage; a hindsight reference that sees the questions.
- **Simple rules:** random; recency; tuned role plus recency; summarize everything; consolidate on recurrence.
- **Learned eviction:** reimplementations of LRE and the multi-factor value model from their papers. I saw no licence on the LRE repository, so its code is not copied.
- **Ours:** hand-set, isolated, sequential, joint, and joint with consolidation disabled (the raw-only control).

Mem0 and MemOS are deferred to Study 2, because a fair storage cap would require modifying them.

**Stage attribution.** Each stage is switched between its simple rule and its learned version. All 32 combinations run if measured speed allows. Otherwise a balanced set of 16 still separates every single-stage effect and every pairwise interaction. This covers the blueprint's ablations A1, A2, A4 and A5. A3 becomes a test with validity dates removed, since Study 1 has dated facts but no graph. A6 waits for Study 2, A7 is the replay test, and A8 disables the "not known" answer.

### 6.4 Claims and pass marks, fixed in advance

| Claim | Pass mark | Blueprint link |
|---|---|---|
| **P1 (primary)** Joint training beats both isolated and sequential | At least 3 points over each, with both 95% intervals above zero | Core thesis |
| P2 Joint beats the best simple rule and both learned-eviction methods | At least 5 points, interval above zero | H1, H5 |
| P3 Consolidation helps on transfer questions | Joint beats its raw-only control, interval above zero | H2, part of H6 |
| P4 Updating helps on current and past facts | Joint beats append-only, interval above zero | H3, H4 |
| P5 The advantage appears in real data | Better evidence survival on LongMemEval than the best simple rule, interval above zero. Answer accuracy is reported with its interval but not claimed unless that interval also excludes zero. | External validity |

P1 to P4 are judged on sealed synthetic worlds, averaged over the three storage limits, using paired resampling over worlds and all five training seeds. P1 is the only primary claim. P2 to P5 use Holm correction. There are at least 200 test worlds, and a pilot on development worlds may raise that number before the test set is opened.

## 7. Order of work, with stop points

| Gate | Work | Continue only if |
|---|---|---|
| G0 | Records, storage, five stages with simple rules, leak tests, speed measurement | All tests pass |
| G1 | World generator, baselines, hindsight reference | Hindsight beats the best simple rule by 10 points. Otherwise the world is too easy or too hard and is redesigned before any training. |
| G2 | Train the three arms; run P1 to P4 and stage attribution | Always report. See below. |
| G3 | Same histories as text, with the local reader and abstraction writer | Method ranking broadly matches G2 |
| G4 | LongMemEval and LoCoMo; run P5 | Report |

**If the results are negative**
- *P1 fails, P2 passes:* learning helps but joint training does not. "Jointly" comes out of the thesis, and the later design uses separately trained stages, which are simpler.
- *P3 fails:* consolidation does not earn its place here. We stop and revisit the central hypothesis, as the blueprint says to do at M4.
- *P1 and P2 both fail:* we do not build the platform on this thesis.

This moves the blueprint's make-or-break test from months 9–10 to the start.

## 8. How it is built

Python 3.11, which is already installed. Main packages: numpy, scikit-learn, cma, tiktoken, matplotlib, pytest. Ollama runs the local models and `embeddinggemma` embeddings, with every response cached on disk. No GPU training.

```
mnemos/
  memory/      records, store, lineage, event log
  lifecycle/   encode, update, consolidate, forget, retrieve, controller
  policy/      features, scoring heads, training arms
  world/       generator, deterministic reader, splits
  datasets/    LongMemEval, LoCoMo loaders
  baselines/   simple rules, LRE, multi-factor value
  models/      Ollama client, cache, abstraction writer, judge
  evaluation/  metrics, statistics, tables, charts
  cli.py
tests/
configs/       one file per experiment
results/       one folder per run
```

- **Interfaces.** Each stage is one function from a restricted view and weights to a decision. The view contains only what is knowable at that moment. Simple, learned and ablated versions are interchangeable.
- **Event log.** Every change is appended to SQLite. Rebuilding the log up to a date shows what the system knew, had forgotten and had consolidated. This provides the blueprint's Memory Replay without a separate system.
- **Use.** `mnemos run configs/<experiment>.yaml` writes the settings, seeds, raw results, a summary table and an accuracy-versus-storage chart.
- **Failures.** A model timeout is retried, then recorded as an error. It is never silently counted as a wrong answer. A run with more than 1% errors is marked invalid. Interrupted runs resume from the cache.

**Tests that protect the science**
1. *No future sight:* two histories that match up to a date and then diverge must produce identical decisions up to that date.
2. *Storage limit:* never exceeded after any session, checked on random histories.
3. *Lineage:* every abstraction traces to live evidence or to a recorded release.
4. *Time:* past-fact questions return the fact valid then, not now.
5. *Leak probe:* no single feature may identify the generator's hidden labels with an AUC above 0.75. Features should help, but none should give away the answer.
6. *Replay:* a rebuilt log equals the live state.
7. *Repeatability:* the same settings and seed give the same synthetic results.

## 9. What comes after

| Project | Content | Depends on |
|---|---|---|
| Study 2 | Experience to procedure on ALFWorld or ScienceWorld, plus Mem0 and MemOS comparisons | P3 |
| MNEMOS-Bench | Public release of the world, with prospective memory and human-written histories | G1 and G3 |
| Platform | API, PostgreSQL, Cognitive Observatory, verified deletion, SELENE integration | P1 or P2 |

Each gets its own design. ALFWorld depends on TextWorld, which publishes no Windows package, so Study 2 would run in the Ubuntu installation already on this machine.

## 10. Risks

| Risk | Response |
|---|---|
| Usefulness cannot be predicted before the question is known | G1 measures the available headroom. If the hindsight gap is large but no policy closes it, that is the finding. |
| The world is built, even unintentionally, to favour our method | Baselines are tuned with the same effort. The generator is frozen before training. Real data is required. |
| Joint training wins only by searching more | All arms get equal simulation budgets, and learning curves are reported. |
| Someone publishes this first | Repeat the literature search at G2 and before writing. |
| The local judge is unreliable | Human check, plus evidence survival that needs no judge. |

## 11. Calls I made for you to check

1. "Jointly" is the primary claim, and must beat both alternatives, not just the weaker one.
2. The controller is small and linear at first. The blueprint's seven neural networks are not built unless this shows a need.
3. SQLite and in-memory state replace PostgreSQL, Qdrant and Redis for the research stage.
4. The pass marks (3, 5 and 10 points) and the 0.75 leak limit are judgement calls. Change them now, not after seeing results.
5. Prospective and autobiographical memory wait for later projects.
6. Someone, most likely you, hand-checks 100 answers and 50 extracted sessions at G4.

## 12. What approval allows

- Create a git repository in this folder and commit this design.
- Write a step-by-step implementation plan, then build G0 onward, reporting at each gate.
- Install the packages in section 8 into a project-only environment.
- At G4, download LongMemEval-S (277 MB, Hugging Face) and LoCoMo (2.8 MB, GitHub).
