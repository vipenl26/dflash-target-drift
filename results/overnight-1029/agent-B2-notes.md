# Agent B2 notes: queue steps 50-99 (refit, F1-oldfull, PA-delta4, speed), overnight 2026-10-29

Written by agent B2, 2026-10-28 22:50 UTC / 2026-10-29 04:20 IST. Updated at the end of this file.

## 1. State at the start

- The runner started at 22:10 UTC / 03:40 IST.
- G-P is NO-GO (decisions/G-P.json, 22:19 UTC): the most draftable correct sample gives x1.013 [0.989, 1.038]
  tokens per round against the greedy output. The rule needs >= 1.05.
- Thus agent B's steps 15-39 stopped with SKIP. No target arm (T1, T2, T3) exists. Agent C's steps 40-45 run.
- Consequence for this line: the refit (steps 50-54) stops with SKIP at step 50 (G-P is not GO).
  F1-oldfull (60-63) and PA-delta4 (70-72) run regardless of G-P. The speed step (90) runs only for an arm
  that passed all its gates.

## 2. Files

| File | Purpose |
|---|---|
| `scripts/ov_b2_lib.sh` | Shared bash of steps 50-99. `OV_B2_SMOKE=1`: short versions, outputs in `$O/smoke-B2`. |
| `scripts/ov_b2_build_f1_data.py` | F1 training file from the simple-drift p100 data (the sd-v1-p100 selection). Ran locally. |
| `scripts/admission.py` | New optional items only (see section 4). Defaults do not change. |
| `scripts/ov_b2_pa_fullset.py` | Full-set harness with the post-answer hook (vd_v1_fullset with three in-process changes). |
| `scripts/ov_b2_pa_tail_nll.py` | GPU: target NLL of the text after the graded block, PA-delta4 and pinned delta-4. |
| `scripts/ov_b2_pa_summary.py` | CPU: gate G-PA -> decisions/G-PA.json. |
| `scripts/ov_b2_refit.py` | Refit: pick (step 50), rollouts and merge (51), full-layers (52), summary G-F (54). |
| `scripts/ov_b2_speed.py` | vd_v1_speed with extra arms (other target or drafter, post-answer hook). |
| `scripts/ov_b2_speed_plan.py` | Speed: plan (eligible arms), gpu (nvidia-smi sample), summary (decisions/speed.json). |
| `tests/test_ov_b2_post_answer.py` | CPU tests of the free walk, the answer end, the hook in the official decoder, the wrapper. |
| `results/overnight-1029/queue-B2/` | Staging copies of the queue files (local and praj). |

## 3. F1-oldfull data

`results/overnight-1029/data/simple-drift/train-F1.jsonl` (praj: `$O/data/simple-drift/`). The selection is the
same as the sd-v1-p100 run (train_sld.py `--selected p100.jsonl --general-ce 196`): 1,528 sequences
(1,332 checked trajectories + 196 general rollouts), 408,074 response tokens. The counts per category are equal
to the run-config of sd-v1-p100 (code:improved 206, code:greedy-incorrect 47, code:greedy-kept 82, math:improved 862,
math:greedy-incorrect 75, math:greedy-kept 60, general 196). The source files are in `$O/data/simple-drift/source/`.

## 4. PA-delta4: the online rule

- `walk_block(..., free=None)`: with `free`, a mismatch at a position with `free[t]` true is admitted
  without the gap, omega or judge test. It is not counted in per_block or in the ledger. Other mismatches go
  through the rule as before. Without `free`, the function is the same as before.
- `graded_answer_end(name, text, row)`: the end of the graded block, as `vd_v1_admission_position.graded_block`
  selects it (the definition of `scripts/ov_cpu_post_answer.py`, "variant"), found online:
  - HumanEval: the first closed Python block that defines the entry point.
  - MBPP: the first closed Python block that defines a name the tests call; else the first closed Python
    block with a top-level def. The grader binds that block to the tested name (alias). The MBPP prompts do
    not give the function name: on the pinned delta-4 outputs, the first branch finds only 23 of 257 outputs.
    With the second branch the trigger finds 257 of 257 (256 at the same end as the CPU definition).
    HumanEval: 164 of 164.
  - The closing fence line must end with a line break.
  - Residual risk (MBPP second branch): a later block that defines a tested name becomes the graded block.
    Gate item C2 checks the graded program against delta-4 for this reason.
- `PostAnswerHook`: at the start of each round, the hook knows every committed output token and the first
  token of the block. It decodes them as the grader does (cut at the first stop id, skip special tokens).
  When the graded block is complete, free mode starts in this round and stays on. Math sets get no row:
  the hook is the delta-4 hook.
- EOS: a mismatch is not free when the draft token OR the target's own token at that position is a stop
  id (151643, 151645). Thus EOS is never admitted for free, and a free admission never replaces the target's
  decision to end the output. This is the "EOS rejection" of `scripts/ov_cpu_post_answer.py` (not
  admissible). Such a mismatch goes through the delta-4 rule as before.
- Correction made during the smoke (2026-10-28 23:28 UTC / 2026-10-29 04:58 IST), before any full run of the
  arm: the first version excluded only a draft EOS. In the smoke, HumanEval/1 then ran to the 2048-token cap
  (free admissions replaced the target's EOS): code rounds x1.39 against delta-4, tail length x4.3 on 4
  prompts. The first version also had no MBPP second branch (no free mode on MBPP 0 and 1). Both changes
  follow the CPU definition that the addendum names. No gate changed.
- Consequence: every output token before `free_from` is a token of the plain delta-4 rule, and the graded
  block is inside these tokens.

## 5. Queue steps (praj `$O/queue`, staging copies in `queue-B2/`)

Each step sources `scripts/ov_b2_lib.sh`. Every GPU process goes through `$R/run703-locked.sh` or one
`flock $O/gpu.lock` group. Exit 0 = OK, 3 = SKIP, other = FAIL.

| Step | Timeout | Expected | What it does |
|---|---:|---|---|
| 50-b2-refit-pick | 10 min | under 1 min CPU | G-F part 1. SKIP when G-P is not GO or no G-T file exists. Else the T arm with the lowest rounds ratio, only if <= 0.98. Tonight: SKIP (G-P NO-GO). |
| 51-b2-refit-rollouts | 150 min | 40-70 min GPU | Greedy outputs of the picked target on the 8,491 co-align-v1 stage-0 prompts (strict DFlash, cap 512), 4 shards. |
| 52-b2-refit-train | 100 min | about 30 min GPU | drafter-auf recipe on the new target (auf, lr 1e-4, seed 17, 6,280 steps, from the pinned drafter). A full checkpoint goes in as full_layers. |
| 53-b2-refit-fullset | 180 min | 40-80 min GPU | Full set strict, new pair -> fullset/refit-<arm>; auf-strict if missing; to-grade files. |
| 54-b2-refit-gate | 75 min | 2-60 min CPU | decisions/G-F-<arm>.json. |
| 60-b2-F1-train | 150 min | 10-20 min GPU | F1-oldfull: ov_t_train.py --mode full, lr 1e-5, 2 epochs, accum 8, 382 steps. |
| 61-b2-F1-fullset | 150 min | 35-45 min GPU | Full set strict, F1 target, pinned drafter, 3 shards -> fullset/F1-oldfull. |
| 62-b2-F1-submit | 20 min | 3-8 min CPU | Math grades on praj; to-grade/fullset-F1-oldfull.jsonl (agent B's summary script). |
| 63-b2-F1-gate | 75 min | 2-60 min CPU | decisions/G-T-F1-oldfull.json (S1-S3 vs the strict original). |
| 70-b2-PA-fullset | 120 min | 35-45 min GPU | Unit tests, then full set PA-delta4, 3 shards; to-grade/PA-delta4.jsonl. |
| 71-b2-PA-tail-nll | 40 min | about 5 min GPU | Target NLL of the code tails, PA-delta4 and pinned delta-4. |
| 72-b2-PA-gate | 75 min | 3-60 min CPU | decisions/G-PA.json. |
| 90-b2-speed | 420 min | 70-160 min GPU | Exclusive speed run for arms that passed all gates; else SKIP. decisions/speed.json. |

## 6. Tests and smoke results

Local suite (conda env viplol, `python -m pytest tests -q`): 375 passed (358 before; 17 new in
`tests/test_ov_b2_post_answer.py` and `tests/test_ov_b2_tools.py`). The new tests also pass on the praj login node
(no GPU) as part of step 70.

Smoke runs by hand (`OV_B2_SMOKE=1`, outputs in `$O/smoke-B2`), praj, GPU lock held:

- Identity with the changed `admission.py` (22:50 UTC): `vd_v1_fullset.py --arms strict delta-4-k1-m2-ledger --limit 1`
  against `results/vd-v1-fullset`: 8 of 8 outputs equal.
- F1 (22:50-23:21 UTC): 60 trained 2 optimizer steps (peak 61.8 GiB, record checks pass); 61 decoded 4 prompts
  with the smoke checkpoint; 62 and 63 ran on a stand-in arm (the complete pinned delta-4 folder): G-T gives
  rounds x0.8658 [0.8538, 0.8777], length x0.977, accuracy -0.33 points (math only, no code wait). These are the
  published delta-4 numbers, so the wiring is correct.
- Speed (23:23-23:25 UTC): fake decisions (G-PA, G-R-R1-relaxcut, G-T-F1-oldfull PASS), stand-in models, 1 prompt
  per set, 1 pass, cap 512, 7 DFlash arms + ar. The exclusive gate opened (0 compute processes), the extra models
  loaded, 48 of 48 calls, 0 contaminated, hook-strict = strict on 6 of 6, nvidia-smi before and after: no other
  compute process. decisions/speed.json was written (status FINAL). The PA hook got its row by the input hash.
- Refit (from 22:52 UTC): 50 gives SKIP (G-P NO-GO). 51 with a stand-in plan (the F1 smoke checkpoint as the
  target): 56 prompts rolled out in 4 shards and merged. 52-54: see the end of this file.
- In real mode, steps 50-54 give SKIP now (checked by hand at 23:32 UTC).

PA-delta4 smoke results (the rule works as written, but the result is bad):

| Run | Prompts | Math identical | Graded prefix identical | Code rounds PA / delta-4 | Outputs at the 2048 cap |
|---|---|---:|---:|---|---:|
| praj, first hook version | 2 + 2 code, 2 + 2 math | 4/4 | 4/4 | x1.39 [0.93, 1.79] | 1 of 4 |
| local 3090 (forward only, GPU idle), corrected hook, vs the 3090 delta-4 full set | 4 + 4 code, 4 + 4 math | 8/8 | 8/8 | x1.72 [1.20, 2.21] | 4 of 8 |
| praj, corrected hook, vs the pinned praj delta-4 full set | 3 + 3 code, 3 + 3 math | 6/6 | 6/6 (tokens and graded program) | x1.56 [0.87, 2.50] | 2 of 6 |

praj, corrected hook, per set: HumanEval 244 against 166 rounds (x1.47), MBPP 218 against 130 (x1.68);
GSM8K and MATH-500 x1.000 (identical outputs). Free mode started on 6 of 6 code outputs. Code grades came back
through the bridge (6 of 6 in under 3 min): 6 of 6 pass in both arms.

The free text after the answer degenerates: without target correction, the drafter writes repeated tokens
("the the the", "** ** **") until the cap. The tail is then 7 times longer than the delta-4 tail, and 4 of 7
tails that parse under delta-4 do not parse. Tail NLL (praj, first version): 0.479 against 0.165 nats per token.
Expected full-set result: G-PA FAIL on C1 (more rounds, not fewer). The CPU estimate (21.5 % and 29.0 % fewer
rounds) assumed the same output length; that assumption does not hold.

## 7. Status at hand-off (2026-10-29 01:06 UTC / 06:36 IST)

- Queued on praj (copied 23:20-23:33 UTC; 90 updated 01:00 UTC with `--gate-hours 3`, because another
  user's CPU jobs can keep the load average above 16): 50-54, 60-63, 70-72, 90. Local mirror:
  `results/overnight-1029/queue/`.
- The runner was at agent C's step 44 (started 00:52 UTC). Expected start of step 50: about 02:40 UTC / 08:10 IST.
- Still waiting for the GPU lock (they run after step 44, outputs only in `$O/smoke-B2`): the refit smoke steps
  53-54 (GO path; tonight the real steps 50-54 give SKIP) and the PA smoke step 71 (tail NLL; the same code ran
  in the first PA smoke). Logs: `$O/smoke-B2/refit-smoke.out`, `$O/smoke-B2/PA-smoke3.out`.
- Smoke files to delete after the night: `$R/models/target-drift/overnight-1029/{F1-oldfull-smoke-B2,
  refit-smoke-target-layers,refit-smoke-smoke}` (about 16 GB), `$R/data/target-drift/overnight-1029-refit-smoke-B2`.

## 8. Arm STACK in step 90 (plan section 8), 2026-10-29 02:40-02:55 UTC / 08:10-08:25 IST

Written by a helper of the main session. Post-hoc change. No gate changed. No pre-registered arm changed.

What changed:

- `scripts/ov_b2_speed_plan.py` `plan`: it reads `decisions/STACK.json`. With verdict REPORT, it adds
  auf-strict and auf-delta4. These are the same spec entries as the references of G-F and G-R (`add_ref`).
  Each arm is in `--arms` one time only. The entries get `post_hoc: true`, `stack` (the plan section) and
  `compare_with`: strict and delta-4. auf-strict also gets hook-strict (see below).
- The STACK step comes after the pre-registered arms. Thus the pre-registered entries and their order do not change.
  A shared reference entry (for example auf-delta4 of a G-R pass) only gets the three STACK fields.
- With STACK REPORT and no pre-registered pass, `plan` exits 0. The arms are
  `strict hook-strict delta-4 auf-strict auf-delta4`. Without STACK.json (or with another verdict) and no pass,
  `plan` exits 3 (SKIP), as before.
- `summary`: new key `post_hoc` in `decisions/speed.json` (arm STACK, `post_hoc: true`, gate null). One row per
  (candidate, reference): throughput, wall-time and length ratios with the same paired bootstrap as the candidates
  (`vd_v1_speed_report.ratio_with_ci`, prompts stratified by set). With contaminated calls, a row also has the
  clean-prompt throughput. The pre-registered `candidates` block does not change.
- Extra row auf-strict / hook-strict: auf-strict runs through `admission.generate_with_admission` with the strict
  config (as hook-strict). strict runs through the official `dflash_generate`. Thus auf-strict / strict includes the
  hook overhead (D4 on praj: hook-strict / strict throughput x0.995 [0.994, 0.995]). auf-strict / hook-strict has
  the same decoder path.
  auf-delta4 / delta-4 also has the same decoder path.
- `queue/90-b2-speed.sh` (and `queue-B2/`): header comment only. The commands did not change.
- `tests/test_ov_b2_tools.py`: 6 new tests (plan with and without STACK, exit 3, order and no duplicate with
  pre-registered passes, summary rows against strict, delta-4 and hook-strict on a fake run).

drafter-auf at run time: the checkpoint is a full BF16 DFlash drafter, not a LoRA adapter.
`model.safetensors` has 58 tensors, no LoRA key, and the same size as Qwen3-4B-DFlash-b16 (1,074,860,568 bytes).
`config.json` is the same except `transformers_version`. `ov_b2_speed.models_for` loads it with
`DFlashDraftModel.from_pretrained`. There is no PEFT at run time and no LoRA overhead. No merge was necessary.
No GPU was used for this change.

Expected extra time of step 90: about 25-30 min of GPU (vd-v1 D4 on praj: strict 4.8, hook-strict 4.9,
delta-4 4.3 min per pass; auf-strict about 4.6-4.9 and auf-delta4 about 4.0 min per pass, 3 passes each, plus
warm-up). Both arms use the same drafter, so it loads one time. STACK only: about 90 min of GPU, plus the wait for
the exclusive gate (at most 3 h). The step timeout (420 min) does not change.

Checks (2026-10-29 02:48 UTC / 08:18 IST):

- Local suite (viplol): 381 passed (375 before, 6 new). praj login node, `-m unittest tests.test_ov_b2_tools
  tests.test_ov_b2_post_answer` (the command of step 70): 23 tests OK.
- Dry run on praj against the real `$O/decisions` (G-R-R1 FAIL, G-R-R2 FAIL, G-T and G-PA not yet written,
  STACK REPORT). Outputs in `$O/b2/stack-dryrun/` (not the files of step 90). It printed
  `arms: strict hook-strict delta-4 auf-strict auf-delta4` (exit 0).
- `scripts/ov_b2_speed.py --dry-run` with that spec (CPU, nothing written): the harness accepts the spec.
  Plan: 160 prompts, 3,072 timed calls (576 per DFlash arm, 192 ar). Main decode estimate 87 min (point) to 111 min
  (rates x 0.8). The estimate plans auf-strict and auf-delta4 as delta-4 x 0.98 (14 min each).
- With 5 DFlash arms and 3 passes, the position balance per prompt is partial (counts differ by at most 1). This is
  the same for any run with more than 3 arms.
- The STACK result is post-hoc. Report it with `post_hoc: true` and without a pass or fail word.
