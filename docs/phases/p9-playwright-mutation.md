# P9 pilot: agent-written Playwright E2E tests, mutation kill rate and flake rate (C3 / C12)

Status: PRE-REGISTERED 2026-10-31 (sections 1-7 written before any agent-written suite existed or was run). Results appended below the line "RESULTS" only after the analysis script ran. Source ideas: docs/research/gap-search/cv-gap-ranking-wave2-2026-10-31.md (W3/C3, W12/C12), docs/research/gap-search/idea-backlog.md.

## 1. Question
Does a spec-driven prompt yield E2E suites with a higher mutation kill rate than an exploratory prompt, and are agent-written Playwright tests flaky, on small self-authored apps?

## 2. Setup (fixed before runs)
- Apps (self-authored, plain HTML+JS, localhost 127.0.0.1 only, no network, no credentials): `scripts/e2e_mutation/apps/todo` (89-line app.js) and `.../checkout` (85-line app.js), each with a SPEC.md.
- Runner: playwright-core 1.64.1 installed project-locally (scripts/e2e_mutation/node_modules, gitignored) driving the already-cached Chromium 156 (chromium-1248) headless; no browser download. No @playwright/test, so tests use playwright-core Page API + node `assert` (no auto-retrying `expect`).
- Mutants: `scripts/e2e_mutation/mutate.js` (deterministic, token-based, seed 20261031). Operators: ROR (flip comparison), AOR (swap + - * /), LOR (&& <-> ||), CONST (n -> n+1 or n-1/halved), RET (return true/false flip), NEG (delete a `!`), HANDLER (remove an event handler by renaming its event type), STR (append a character to a user-visible message). Cap 60 per app (stratified by operator); 100 generated in total (40 todo, 60 checkout), within the 120 limit.
- Validity filter: mutant discarded if it fails `node --check` or throws a page error on load (probe.js). Equivalent-mutant heuristic: a fixed battery of 16 seeded in-page random action sequences x 60 steps per app, DOM+input-state snapshot after each step; a mutant whose snapshots are identical to the original on all sequences is labelled probably-equivalent. A mutant is counted NON-EQUIVALENT if probe_diff is true OR it is killed by at least one suite in the pool (a kill is sound evidence of non-equivalence). Validity and probe ran BEFORE any agent-written suite existed (results/e2e_mutation/probe.json).
- Test writers: coding agents run inside this environment (no external paid API; the agent model is whatever the environment assigns and is not independently verified here). Two conditions: `spec` (SPEC.md + index.html, prompts/spec.md) vs `explore` (index.html + hands-on exploration of the live app, no spec, prompts/explore.md); common rules in prompts/common.md. N = 3 independent generations per condition per app = 12 suites; each generation is a fresh sub-agent with no shared context. Writers are told not to read app.js or mutants (instruction only, not enforced; counted as a threat).
- Smoke baseline: 2 trivial tests per app, written by the experimenter before any mutant run (tests/smoke_baseline.js).
- Kill rule for a mutant by a suite: at least one test that passes on the original in all reruns fails on the mutant in both of 2 independent runs (guards against flake-induced kills). Tests that fail on the original in any rerun are "invalid" and excluded from kills, and counted.
- Flake: every suite is run 5 times serially on the original app, then 5 more times with 4 suites running concurrently (CPU contention). Test-level flaky = mixed pass/fail across the 10 original runs. Flake rate = flaky tests / tests; reported per condition with Wilson 95% CI (and a generation-level bootstrap).
- Cost: tool-use count and duration reported by the sub-agent harness per generation (descriptive only), plus suite runtime.
- Statistics: kill rate per suite = killed non-equivalent mutants / non-equivalent mutants of its app. Primary estimand: Delta = mean(spec) - mean(explore) of per-suite kill rate, apps weighted equally. 95% percentile bootstrap, 10,000 resamples, resampling mutants within app and generations within app x condition (seed fixed in analyze.js).

## 3. Hypotheses
- H1: Delta > 0 (spec-driven kills more mutants than exploratory).
- H2: flake rate < 2% in both conditions (apps are synchronous and deterministic, so flake is expected to be near 0 and thus uninformative here).
- H3: mean kill rate of both conditions exceeds the smoke baseline's kill rate (descriptive, with bootstrap CI over mutants).
- H4 (exploratory, not confirmatory): differences in cost between conditions; per-operator kill rates.

## 4. Kill rule (pre-registered)
- STOP with no claim if fewer than 30 valid non-equivalent mutants exist.
- If the 95% CI of Delta includes 0 and all flake rates are < 2%: report a null plainly; do NOT enlarge N or retune mutants/prompts in this phase.
- Only if the Delta CI excludes 0 is a directional result reported, and still labelled a pilot.

## 5. Threats to validity
- Apps are author-written (by the same agent family that writes tests), tiny (about 90 lines each) and synchronous; results may not transfer to real SPAs with async data, auth and network.
- Mutants are syntactic operators applied to the app JS by the experimenter; they are not real faults, over-represent boundary/constant changes, and STR mutants only test exact message text (spec condition names messages explicitly, which favours H1 by construction).
- The spec was written by the experimenter together with the app; spec-driven tests inherit its exact wording.
- Equivalent-mutant detection is a heuristic (random sequences), so the non-equivalent denominator may include a few unkillable mutants and exclude none that a suite kills.
- N = 3 per cell, 2 apps; the writers are one model family; the non-reading rule for app.js is instruction-only.
- No @playwright/test `expect` (no auto-retry), which makes flake lower than in typical suites; flake measured on localhost only.
- Sub-agent cost accounting is whatever the harness reports.

## 6. Prior-art check (2026-10-31)
Searched arXiv API (id lookups and 3 keyword queries), OpenAlex (3 queries), Crossref (1 query), Google Scholar via scripts/gscholar.sh (1 query). Not a systematic review.
- 2610.25601 (TESSARA): LLM generation of Playwright scripts with verification and recovery; abstract read; no mutation-kill comparison seen in the abstract.
- 2606.28430: coding agents under a hidden 222-test Playwright oracle (builds apps to tests; tests are the oracle, not the product); abstract read.
- 2606.30689 and 2602.02584: spec-driven development studies about code generation (determinism/hallucination detection; security by construction); abstracts read; not test-suite mutation scoring.
- Older general: "Mutation Analysis for Assessing End-to-End Web Tests" (ICSME 2021, 10.1109/icsme52107.2021.00023) and LLM mutation-guided test generation (e.g. 2501.12862, Meta) exist, so mutation scoring of E2E web tests and LLM test generation are each not new.
- Found, not read beyond title: "Comparing LLMs for Web-Based Software Testing" (OpenAlex, 2026), "Does Live Browser Context Improve LLM-Assisted E2E Test Script Repair? ... Playwright" (2026), "LLMutantKiller".
- What is new here (narrow, unverified beyond the searches above): a matched comparison of spec-driven vs exploratory prompting of agent-written Playwright suites, scored by mutation kill rate with bootstrap CIs and rerun-based flake rates on controlled apps. Not claimed: novelty of the metrics, the operators, or LLM E2E generation.

## 7. Reproduce
`cd scripts/e2e_mutation && node mutate.js && node probe.js && node run_all.js && node analyze.js` (needs playwright-core 1.64.1 in node_modules and Chromium 156 in the Playwright user cache).

RESULTS

Source for every number: results/e2e_mutation/analysis.json (from suites.json, probe.json, mutants.json via scripts/e2e_mutation/analyze.js). Cost figures were copied by hand from the sub-agent harness usage lines into analyze.js (COST table).

### Setup as run
- 12 agent suites (3 gens x 2 conditions x 2 apps) by sub-agents of this environment; one explore suite (checkout g1) had 16 tests, 1 above the 8-15 rule (kept). One explore agent reported reading lib.js/run_tests.js (permitted harness files). Writers reported 1-4 checker invocations.
- Mutants: 100 generated, 97 valid (3 failed load), 96 non-equivalent (96 probe-different; the 1 probe-equivalent, checkout-m007, was killed by no suite), 37 todo + 59 checkout. Kill-rule floor of 30 is met.

### Results
| Quantity | Value | 95% bootstrap CI |
|---|---|---|
| Kill rate, spec | 0.921 | 0.858 to 0.973 |
| Kill rate, explore | 0.913 | 0.851 to 0.966 |
| Delta (spec - explore) | +0.0086 | -0.038 to +0.051 |
| Kill rate, smoke baseline (2 tests/app) | 0.113 | 0.052 to 0.181 |
| Per app (todo) spec / explore | 0.865 / 0.910 | n/a |
| Per app (checkout) spec / explore | 0.977 / 0.915 | n/a |
| Flake rate spec (0/84 tests) | 0.000 | Wilson 0 to 0.044 |
| Flake rate explore (0/88 tests) | 0.000 | Wilson 0 to 0.042 |
| Cost spec / explore (mean per generation) | 7.2 / 9.7 tool uses; 40 s / 145 s | descriptive, no CI |

No test failed on the original in any of 10 runs (5 serial + 5 with 4-way concurrency); no flaky test was observed in 172 tests.

### Verdict against the pre-registered rule
- H1 NOT supported: Delta CI includes 0. H2 supported in the weak sense that 0 flaky tests were seen (Wilson upper bound about 4%, above the 2% line, so "below 2%" is not statistically established; the point rate is 0). H3 supported: both conditions far exceed the smoke baseline (CIs do not overlap).
- Kill rule: Delta CI includes 0 and all observed flake rates are 0 (< 2%) -> STOP, null reported. No enlargement of N or retuning done.
- Observations (exploratory, not confirmatory): app-level direction differs (spec better on checkout, explore better on todo; N=3 each, no CI computed). RET (return-flip) mutants were killed at 0.20 by both conditions and 3 todo RET mutants (todo-m007, m010, m015) were killed by no suite although probe-different; LOR killed 0.50. Explore cost more tool uses and about 3.6x wall time in this sample (one explore agent took 384 s).
- Ceiling effect: both conditions are at about 0.91-0.92 on tiny synchronous apps, which limits power to see differences; the null is not evidence of equivalence.
