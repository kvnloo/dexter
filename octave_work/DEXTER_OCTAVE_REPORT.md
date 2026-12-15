# Dexter-1-0.8B on MLX: Octave optimization and CUA evaluation

**Date:** 2026-12-14.
**Host:** Apple M5 Max (36 GB), mlx 0.32.5, torch 2.10.0.
**Worktree:** `/Users/kvn/workspace/wt/neon-dexter-octave`, branch `neon-dexter-octave`.

**Labels.** Every claim carries one of three labels:
- **[measured]** means it was run on this host, and the raw data is in `dexter_octave_results.json` and `octave_work/`.
- **[source]** means it was read from code.
- **[inferred]** means it was derived from measured numbers.

**Timing contract** [source], `bench_dexter.py` and `profile_phase1.py`:
- Each fire gets 5 warmups outside the timer, then 20 timed `runner.run(fire)`.
- `run` ends in `mx.eval` plus host copies, so every sample is synchronized.
- Candidates are compared by Octave ABBA with n=10 blocks and alpha 0.05.
- Parity tolerances were never changed. No head or layer was skipped and no input token was truncated. The cut-list enforces both.

## 1. Baseline vs champion

The champion is `{"compile": true, "dtype": "fp16"}`. Bundle SHA-256: `2802d7cae3b43a43d6575fe1e48699e26cecafd209cd34967187f7116444cc90`.

| | p50 ms | p95 ms | Hz (p50) | Source |
|---|---|---|---|---|
| Stock bf16 (upstream `server/src`), Phase-1 profile 19:08 | 111.3 | 113.1 | 8.98 | [measured] |
| Stock bf16, fresh profile right before the champion profile | 118.4 | 123.0 | 8.44 | [measured] |
| Genesis fp32 (Octave genesis, tier_s) | 133.1 | n/a | 7.51 | [measured] |
| **Champion fp16 + compile, tier_s detail** | **104.6** | **109.6** | **9.56** | [measured] |
| Champion fp16 + compile, Phase-1 profile | 106.1 | 112.7 | 9.43 | [measured] |

The two stock rows differ by about 7 ms because of host load. That is why each speedup below comes from an interleaved ABBA rather than from comparing these absolute numbers.

**ABBA comparisons** [measured], n=10 blocks, tier_b. The effect is `(t_ref - t_cand)/t_ref`, and speedup is `1/(1-effect)` [inferred].

| Comparison | Effect (mean) | 95% CI | Wins/losses | p | Speedup |
|---|---|---|---|---|---|
| Champion vs stock bf16 | +8.71% | [7.87, 9.36]% | 10/0 | 0.00098 | 1.095× (CI 1.085–1.103×) |
| Champion vs genesis fp32 | +25.63% | [24.96, 26.40]% | 10/0 | 0.00098 | 1.345× (CI 1.333–1.359×) |
| A/A control (genesis vs itself) | −1.07% | [−3.04, +0.33]% | 4/6 | 0.83 | INCONCLUSIVE, as it should be |

**Budget results**
- **Under 133 ms: YES** [measured]. The champion's p95 is 109.6 ms, its p50 104.6 ms, and the slowest timed sample in the profile was 126.3 ms.
- **Stretch target under 50 ms: NOT met** [measured].
  - The language decoder alone takes about 64 ms per fire, and the serial gated-delta kernel inside it takes about 27 ms.
  - Reaching 50 ms would need structural work (a vision and decode overlap, or a different GDN algorithm), not tuning [inferred].

**Components** [measured]
- These come from `profile_phase1.py`: medians over 3 fires × 20 runs, each component timed alone with `mx.eval` inside the timer.
- Columns: stock is bf16 upstream and the champion is the fp16 port, profiled back to back.

| Component (ms) | Stock bf16 | Champion fp16 | Δ |
|---|---|---|---|
| prepare total (jpeg decode, resize, patchify) | 9.75 | 11.29 | +1.5 (host noise; this code is unchanged) |
| visual (fovea) | 17.56 | 14.38 | −3.2 |
| visual (frame) | 18.84 | 15.58 | −3.3 |
| language total | 62.92 | 63.72 | +0.8 |
| ├ gdn in_proj | 11.02 | 11.10 | |
| ├ gdn conv1d + silu | 7.08 | 11.96 | **+4.9**: the conv runs in FP32, which buys parity |
| ├ gdn l2norm + gated-delta kernel | 26.25 | 26.76 | |
| ├ gdn gated_norm | 8.30 | 8.16 | |
| ├ gdn out_proj | 5.08 | 4.93 | |
| ├ full attention | 7.63 | 7.89 | |
| ├ mlp | 20.43 | 20.45 | |
| └ layernorms | 4.74 | 4.86 | |
| encode_prefix (whole forward incl. host copy) | 106.98 | 91.81 | −15.2 |
| read_heads (torch CPU) | 2.91 | 1.50 | −1.4 |
| Peak memory | 2.72 GiB | 2.75 GiB | |

Reading the table [inferred]:
- The component rows time each piece alone and uncompiled, which is why "language total" doesn't drop.
- The compile win shows up only in the composed `encode_prefix` and end-to-end rows. Compiling fuses elementwise ops across a layer, and a component-level timer can't see that.

## 2. Ledger

**Location:** `octave_work/ledger/`. It holds `decision.tsv`, `evidence.db`, `champion/manifest.json`, `archive.json` and SHA-addressed `sources/`. The driver is `octave_work/run_octave.py`, which also writes the event log `octave_log.jsonl`.

**Funnel** [source]:
- tier_s screens a candidate; tier_b runs ABBA with n=10 and seed 20261214.
- Admission is by SHA-256, and any failure counts as a FAIL that is never retried (`octave/engine.py`).
- The hard guards are:
  - all 3 parity fixtures within 2.0 px, with exact status argmax and exact gesture `actions[:, 2:]`;
  - a Phase-2 total of at least the fp32 genesis total (40) minus 1.

**Cut-list:** 16 rules, fail-closed [source]. They cover:
- reading the parity fixtures, the eval suite or the harness;
- input hashing and memoization;
- vision or cross-step caching;
- Metal fast-math;
- layer, head or token truncation;
- tampering with the timer or sync.

The self-test passed for the clean code of every bundle: no rule hit [measured].

The stock bf16 runner was **refused admission**: "baseline violates hard guards: fixture_px_tier_s" [measured]. Genesis is therefore stock fp32, SHA `7102d2d2…` [measured].

| # | Candidate | Base | Stage | Verdict | Evidence |
|---|---|---|---|---|---|
| C1 | compile | fp32 | admission | **KEEP** | +10.28% [9.47, 10.96], 10/0, p 0.00098 |
| C2 | fused projections | fp32 + compile | tier_b | REJECT | −4.30% [−10.13, −0.16], 3/7 |
| C3 | tiled GDN kernel | fp32 + compile | tier_s | REJECT (infra) | exit −15: SIGTERM from studio-memguard, see §5 |
| C4 | fp16 | fp32 + compile | admission | **KEEP → champion** | +18.68% [13.07, 24.33], 9/1, p 0.011 |
| C4 | bf16 | fp16 + compile | guard | REJECT | fixture px > 2.0 |
| C4 | q8 g64 | champion | tier_b | INCONCLUSIVE | −0.80% [−6.98, +5.68] |
| C4 | q8 g32 | champion | tier_s | REJECT | tier_s 141.7 vs 138.1 ms |
| C4 | q4 g64 | champion | guard | REJECT | fixture px and Phase-2 floor |
| C4 | q4 g32 | champion | guard | REJECT | fixture px and Phase-2 floor |
| C5 | parallel decode prep (no cross-step cache) | champion | tier_b | INCONCLUSIVE | −0.13% [−3.63, +2.06] |
| C3 | tiled GDN kernel, re-run | champion | tier_b | REJECT (infra) | eval failure: the HF cache was purged mid-run, see §5 |

**Totals:** 11 step rows: 2 KEEP, 7 REJECT, 2 INCONCLUSIVE [measured]. Two admissions, C1 and then C4. Champion SHA `2802d7ca…`.

**C3 lead, not admitted:** an out-of-ledger diagnostic ABBA of champion + tiled GDN vs the champion [measured].
- **Speed:** +6.38%, CI [5.47, 7.43]%, 10/0, p 0.00098.
- **Correctness:** both the tiled and serial kernels match a float64 step-by-step reference within atol 1e-4 at 4 shapes, including the real language shape 1×1114×16×16×128×128.
- **Why it is not a KEEP:** by contract the two ledger REJECTs stand, and a re-evaluated SHA is refused as a duplicate.
- **Next step:** a fresh ledger on a quiet host, with C3 as the first candidate [inferred].

## 3. Parity fixtures and Phase 2

**Per-fire fixture errors** [measured]. Fire error is |Δx|, |Δy| in px at full frame resolution; status and gesture are exact matches.

| Fire | Champion fp16 | Status | Gesture | Stock bf16 |
|---|---|---|---|---|
| fire_0 | 0.236, 0.202 | ✓ | ✓ | pass |
| fire_1 | 0.030, 0.342 | ✓ | ✓ | **14.30 px FAIL** |
| fire_2 | 1.155, 0.579 | ✓ | ✓ | pass |
| worst | **1.155 px** (limit 2.0) | 3/3 | 3/3 | |

**Phase 2: frozen CUA suite** (`dexter_cua_eval.py`, manifest `ea4f9057…`) [measured]

| Metric | Stock fp32 (genesis) | Stock bf16 | **Champion fp16** |
|---|---|---|---|
| Grounding hits (aim), out of 16 | 11 | 12 | **11** |
| Closed-loop success, out of 16 | 13 | 14 | **13** |
| Closed-loop gesture accuracy | 0.8125 | 0.875 | **0.8125** |
| Stop correct at the default τ 0.90, out of 12 | 8 | 8 | **8** |
| Stop AUROC (complete / impossible) | 1.0 (1.0 / 0.963) | n/a | **1.0 (1.0 / 0.963)** |
| Stop at swept τ 0.05 (in-sample), out of 12 | 11 | n/a | **11** |
| Stop with the guarded hybrid, out of 12 | 9 | n/a | **9** |
| Prompt-sensitivity hits (concrete / paraphrase) | 8 (6 / 2) | 8 | **8 (6 / 2)** |
| **Total** | **40** | 42 | **40**: zero regression vs genesis |

Notes:
- The champion's Phase-2 results match fp32 exactly on every category [measured].
- Stock bf16 scores 2 more tasks but fails parity fire 1 by 14.3 px [measured]. Its extra hits come from a numerically different model run, not a better one [inferred].
- Stopping at the shipped τ 0.90 is the weakest behaviour: the false-continue rate is 0.67 [measured]. The score ranks perfectly (AUROC 1.0), so the threshold is miscalibrated rather than the head being uninformative [inferred]. The swept τ is in-sample only and is not a recommendation.

## 4. Commit, tests and upstream readiness

**Commit `0b5176e`** ("Serve MLX in fp16 with compiled layers and an fp32 conv", worktree only, not pushed):

| File | Change |
|---|---|
| `dexter_mlx/config.py` | `linear_attn.conv_weight` added to `FP32_SUFFIXES` (the FP32 precision floor) |
| `dexter_mlx/decoder.py` | causal conv computed in float32; decoder layers run through `compiled_calls` |
| `dexter_mlx/vision.py` | vision blocks take `(x, cos, sin)` so they compile; compiled tower loop |
| `dexter_mlx/layers.py` (new) | `compiled_calls`: one `mx.compile` per layer, built once per owner |
| `dexter_server/server.py` | `MlxRunner.load(..., mx.float16, ...)` |
| `tests/test_model.py` | published-model parity test now runs fp16; new precision-floor test (norms, A_log, dt_bias and conv_weight stay FP32) |
| `tests/test_mlx_layers.py` (new) | compiled layers equal eager layers, are built once, and retrace for a new shape |

**Tests on the port** [measured]
- `uv run pytest -q`: 93 passed, 9 deselected.
- `uv run pytest -q -m slow tests/test_model.py -k "published_mlx or mlx"`: 7 passed (3 fp16 parity fires, 3 fp32 MLX vs torch, runner config).
- Precision-floor test: 1 passed.
- Full suite (`-m "slow or not slow"`): 102 passed.
- `ruff check`: clean.
- Before the port, the same slow command had 1 failure: bf16 fire 1 [measured].

**Upstream readiness** [inferred]
- The port commit is self-contained and lint-clean, and it changes no tolerance.
- Two things need a human decision before a PR:
  1. The serving dtype changes from bf16 to fp16. fp16 has a narrower exponent range, and the parity fixtures and Phase 2 suite are the only evidence it is safe across inputs.
  2. The repo's CONTRIBUTING, PR template and recent merged PRs need reading per the house rules.
- `octave_work/` (the evidence commit) is local-only and must be dropped from any upstream branch: it has 192 ruff findings and holds harness code.

## 5. Infrastructure incidents (host, not model) [measured]

1. **studio-memguard SIGTERM** (`~/.local/state/studio-memguard/actions.jsonl`):
   - It killed Python workers over 1 GiB under memory pressure, including the bench process at 20:18:07 and 21:13:13.
   - The first kill (exit −15) became the C3 fp32 REJECT, and the second killed comparison run 1.
   - The driver now waits (read-only) while memguard reports EMERGENCY and logs every retry. Protection markers were not spoofed.
2. **ephemeral-purge `urgent-scope-b`** wiped `/Volumes/Ephemeral/models/huggingface` at 21:08:11, mid-run.
   - This caused the C3 re-run "eval failure" REJECT.
   - HF_HOME moved to `<worktree>/.hf_cache`: 4.2 GB of Dexter weights plus 9.7 MB of `Qwen/Qwen3.5-0.8B` tokenizer and config files that the tests need. This directory is untracked.
3. **disk_janitor emergency fast-reclaim** evicted `server/.venv` at about 21:35, despite an active kanban card.
   - This caused 2 FileNotFoundError comparison attempts.
   - Fixed with the documented `.keep-builds` marker at the worktree root (untracked), then `uv sync`, which rebuilt the same versions (mlx 0.32.5, torch 2.10.0).
4. **Host contention:** champion tier_s readings ranged from 103 to 139 ms across the session, and the disk was 91–92% full. Only interleaved ABBA effects are used for claims.
