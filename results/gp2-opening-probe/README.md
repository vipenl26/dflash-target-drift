# gp2-opening-probe: does a different opening make the greedy answer easier to draft?

Status: DONE, decision NO-GO (full run 2026-11-20 13:28 to 15:44 IST on praj flowday, failed 0; summary.md;
report docs/e8-praj-and-opening-probe-2026-11-20.md). Earlier status: The prompts are built (friday, CPU). On
2026-11-20 the code and the prompts moved to praj `flowday` (`/data/group_ravi/users/pratyush.jena/misc/flowday`;
the old `flowdrift` copy gets no new files). The smoke (`ONLY=smoke`) passed on flowday on 2026-11-20 02:03 to 02:05
IST (2 min 16 s; 8 prompts, 72 arms, 0 short, 4.34 tokens per round, mean continuation 407.6 tokens; decode 26.3 ms
per round, openings 1.66 s per prompt). The design is unchanged.

Launch: together with E8 through `results/e8-g8k0/run-both-praj.sh` (E8 first, then this chain; see
`results/e8-g8k0/README.md`). The launch command of this chain alone is in section 6.

## 1. Purpose

Pilot G-P (2026-10-28) found no headroom: the most draftable correct sample of 8 was x1.013 [0.989, 1.038] against
the greedy answer. The pilot had two gaps:

1. It had no chat prompts and no STEM prompts. Acceptance is lowest there (3.5 and 5.3 tokens per round; math has 8.8).
2. It scored sampled text. Sampled text contains random tokens that are not the top-1 token of the target. The
   drafter cannot predict these tokens. Thus the score was biased against the samples.

This probe closes the two gaps. It answers one question: if the answer starts in a different way, is the remaining
greedy answer easier to draft?

## 2. Design

- Prompts: 600 (section 4). Chat 200, STEM 120, math 90, code 90, GSM8K 100.
- Arms: 9 for each prompt.
  - Arm 0 (control): the opening is the first 32 tokens of the greedy answer of the target.
  - Arms 1 to 8: the original target samples an opening of 32 tokens. Temperature 0.8, top-p 0.95, top-k off.
    Seed for each prompt: 17 x 1000003 + the first 8 hex digits of sha256(prompt id).
- Continuation: the decoder gets prompt + opening. The original target continues GREEDY. The decoder is the pinned
  official DFlash decoder with the STRICT rule (`configs/vd-v1/strict.json`), the drafter-auf checkpoint
  (`co-align-v1/drafter-auf/checkpoint-006280`), block 16, stop ids 151645 and 151643, at most 512 - 32 = 480 new
  tokens.
- Score of an arm: continuation tokens / rounds. Each scored token is the top-1 token of the original target. Thus
  the scored text has no sampling noise.
- An opening that contains a stop id is `short` (the answer has fewer than 32 tokens). The decoder does not run for
  that arm.
- The opening is not scored. Only the continuation is scored.

Record of each arm (`decode.shard<K>of<N>.jsonl`): `prompt_id`, `domain`, `arm`, `short`, `opening_ids`, `output_ids`
(the continuation only), `completed`, `trace` (tokens that each round commits), `rounds`, `seconds`.

Trace rule: `trace[i]` = accepted draft tokens of round i + 1. The last round can go past the stop id or the cap.
The score counts only the tokens inside the continuation.

## 3. Summary and decision

`--summarize` writes `summary.json` and `summary.md`. All ratios are pooled over prompts: sum of tokens / sum of
rounds of the selected arms, divided by the same value of arm 0 on the same prompts. Intervals: bootstrap over
prompts, 2,000 resamples, seed 0, 95 %. Sets: chat, stem, math, code, gsm8k, chat+stem (the primary set), all.

1. Mean sampled arm against arm 0.
2. Oracle: the best sampled arm of each prompt against arm 0. This is an upper bound. Selection noise inflates it.
3. Held-out (cross-fit). Half A of an arm = the rounds that start in the first half of its continuation tokens. Half
   B = the other rounds. Select the sampled arm with the best half-A score and measure its half B. Then select with
   half B and measure half A. Pool the two directions and divide by arm 0. A second value has arm 0 as a candidate.
4. Rounds ratio and continuation-length ratio of the selected arm against arm 0. Fewer rounds from a shorter text
   are not a gain.
5. Persistence: the correlation of the half-A and half-B scores across the arms of a prompt (each prompt centered).
6. Counts: prompts used, short arms, duplicate openings, share of prompts where arm 0 is at least as good as the
   best sampled arm.

Guards (the summary gives guarded and unguarded values). A sampled arm is a candidate only if:

- (a) its `completed` flag equals that of arm 0;
- (b) its continuation length is 0.8 to 1.25 times that of arm 0;
- (c) GSM8K only: the full answer (opening + continuation) is correct with `answer_grading.grade_gsm8k`. The prompt
  is used only if arm 0 is correct too.

A prompt is not used if the arm 0 continuation has fewer than 64 tokens.

Decision (fixed before the run; set chat+stem, guarded):

- GO: held-out ratio >= 1.05 with the interval lower end > 1.00 AND oracle >= 1.10.
- NO-GO: oracle < 1.05 OR the held-out interval upper end < 1.03.
- UNCLEAR: all other results.

## 4. Prompts

Built with (friday, CPU, about 10 s):

```
/home/vipen/.conda/envs/viplol/bin/python scripts/gp2_opening_probe.py --build
```

Output: `<data root>/gp2-opening-probe/prompts.jsonl` and `manifest.json`.

- 500 prompts from the `dflash10-v1` TRAIN rows with train index >= 40,000. Train index = the position among the
  rows with partition `train`. Rows 0 to 39,999 are the dflash5 rows; they stay out. The build checks that no
  selected prompt is in `dflash5-v1/prompts.jsonl`. Code = Nemotron code only. CodeAlpaca is ignored.
- 100 prompts from the pinned GSM8K training split, in the official gsm8k format. Each has a numeric gold answer.
  No prompt equals a GSM8K test prompt of the benchmark harness (`dflash-cache/gsm8k.jsonl`).
- Chat template: thinking OFF, for all prompts.
- Selection: `random.Random("17:<domain>").sample` of the candidates in file order. Each domain is spread over the
  file. Thus each shard and the smoke run get a mix.

| domain | prompts | candidates | mean / p50 / p95 / max prompt tokens |
|---|---|---|---|
| chat | 200 | 17,821 | 241.8 / 74 / 764 / 992 |
| stem | 120 | 10,055 | 205.7 / 201 / 336 / 475 |
| math | 90 | 6,674 | 97.0 / 93 / 159 / 231 |
| code | 90 | 4,887 | 472.1 / 457 / 912 / 1,010 |
| gsm8k | 100 | 7,473 | 87.5 / 84 / 131 / 200 |
| all | 600 | | 221.7 / 120 / 749 / 1,010 |

sha256 of `prompts.jsonl`: `e5674c27a2e37090f4a61caf03fb60f05297fa6d1c76161769c9b85471cab0f9`.

## 5. Limits

- The probe measures acceptance (tokens per round). It does not measure speed.
- The probe does not check the quality of the continuation, except for GSM8K (the grader). For chat, STEM, math and
  code the guards are only the `completed` flag and the length.
- The opening is sampled text. A real method must also make the model write that opening. The probe does not test
  such a method. A GO only shows that there is headroom.
- The oracle is an upper bound. The held-out ratio uses half of the rounds for the selection, so it has more noise
  than a selection with all rounds.
- A CPU simulation with random traces and NO effect of the opening (6,000 prompts, 9 arms) gave: oracle x1.08 to
  x1.14, held-out x0.997 to x1.003, mean x0.998 to x1.002. Thus an oracle near x1.1 can be selection noise only. The
  real traces can give other values.
- Each arm has one continuation of at most 480 tokens. Many chat answers stop at the cap.
- The halves A and B of one arm follow the same opening. The probe cannot separate an effect of the opening from an
  effect of the full sampled prefix.
- `seconds` is wall time on a shared GPU. Do not use it as a speed value.

## 6. Commands

Local checks (friday, CPU):

```
CUDA_VISIBLE_DEVICES= /home/vipen/.conda/envs/viplol/bin/python -m unittest tests.test_gp2_opening_probe tests.test_dr_v1_collect
CUDA_VISIBLE_DEVICES= /home/vipen/.conda/envs/viplol/bin/python scripts/gp2_opening_probe.py --dry-run --num-shards 4
```

Push (file copy only) and launch (only after approval):

```
DRY=1 bash results/gp2-opening-probe/push-to-praj.sh   # shows what changes; copies nothing
bash results/gp2-opening-probe/push-to-praj.sh         # code + prompts; checks sha256 on praj
ssh praj squeue -u pratyush.jena                       # job 1526 must be RUNNING
ssh praj 'cd /data/group_ravi/users/pratyush.jena/misc/flowday/target-drift && mkdir -p ../logs/gp2-opening-probe && \
  setsid nohup bash results/gp2-opening-probe/chain-praj.sh > ../logs/gp2-opening-probe/chain.out 2>&1 < /dev/null &'
```

Options (write them before `setsid`): `DF_JOB=<Slurm job id>` (default 1526), `SHARDS=<processes>` (default 4),
`ONLY=smoke` (preflight and smoke only), `ONLY=none` (preflight only), `OPENINGS_MIN` (default 90), `DECODE_HOURS`
(default 6).

Chain steps: preflight (CPU: file hashes, unit tests, dry run, GPU memory) -> smoke (`--limit 2`: 2 prompts for each
shard, all steps, layout check) -> openings (1 GPU process) -> decode (4 GPU processes under one lock, inside Slurm
job 1526, through `run-gpu-locked.sh`) -> summarize (CPU). Exit codes: 0 done, 1 input or setting, 2 Slurm job not
running, 3 a GPU step is not complete (launch again to resume), 5 smoke failed, 6 disk, 7 GPU memory.

Watch:

```
ssh praj tail -f /data/group_ravi/users/pratyush.jena/misc/flowday/logs/gp2-opening-probe/chain.log
ssh praj 'tail -2 /data/group_ravi/users/pratyush.jena/misc/flowday/logs/gp2-opening-probe/decode.shard*.log'
```

Stop (safe; a new launch resumes; keep `SHARDS` the same):

```
ssh praj pkill -f gp2-opening-probe/chain-praj.sh
ssh praj pkill -f gp2_opening_probe.py
```

Pull back (friday holds the master copy):

```
bash results/gp2-opening-probe/pull-from-praj.sh
```

The pull copies the logs to `results/gp2-opening-probe/praj-logs/`, the openings and the shard files to the local data
root, and the praj summary to `results/gp2-opening-probe/praj-summary/`. Then it makes the summary again on friday (CPU)
and compares the two summaries.

## 7. Expected time and disk

Basis: the drafter-rollouts-v1 delta-4 pilot on praj (8,443 prompts, 4 shards, 2.71 s for each prompt in each shard,
mean 310 output tokens, 386,191 rounds). This is 45.7 rounds for each prompt and 59 ms for each round with 4
processes on the GPU.

- Decode: 600 x 9 = 5,400 decoder calls, 1,350 in each shard.
  - Upper estimate: each continuation has 480 tokens. Tokens per round: chat 3.5, stem 5.3, math 8.8 (measured,
    strict); code 5.0 and gsm8k 8.8 (assumed). This gives about 96 rounds for each call, 517,000 rounds in all,
    129,000 in each shard x 59 ms = about 2.1 h.
  - Lower estimate: the continuations have the pilot mean length (310 - 32 = 278 tokens): about 1.2 h.
- Openings: 600 prompts, 2 HF generate calls of 32 steps for each prompt. The step time is not measured on praj.
  Estimate 10 to 25 min.
- Preflight 2 to 4 min. Smoke about 5 min (5 model loads). Summarize under 1 min.
- Total: about 1.7 to 2.9 h. Timeouts: openings 90 min, decode 6 h.
- Smoke on flowday (2026-11-20, RTX PRO 6000 Blackwell): decode 26.3 ms per round (4 processes, partly at the same
  time), openings 1.66 s per prompt. With these values: openings about 17 min, decode about 135,000 rounds per shard
  x 26 to 40 ms = about 1.0 to 1.5 h. Total about 1.3 to 2 h.
- GPU memory: about 9 GiB for each decode process (pilot: 8.7 GiB peak). 4 processes = about 36 GiB.
- Disk on praj: under 0.2 GB.

## 8. Files

- `scripts/gp2_opening_probe.py`: `--build`, `--openings`, `--decode`, `--summarize`, `--dry-run`, `--limit`.
- `tests/test_gp2_opening_probe.py`: CPU tests.
- `results/gp2-opening-probe/chain-praj.sh`, `run-gpu-locked.sh`, `push-to-praj.sh`, `pull-from-praj.sh`,
  `SHA256SUMS` (written by the push), this README.
- `run-gpu-locked.sh` is a copy of the friday version of `results/dflash10-rollouts/run-gpu-locked.sh`. The copy of
  that file on praj is older. This chain does not change it.
- Data root: `gp2-opening-probe/` (`prompts.jsonl`, `manifest.json`, `openings.jsonl`, `openings.meta.json`,
  `shards/`), `gp2-opening-probe-smoke/`.
