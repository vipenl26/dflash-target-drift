# dflash10-rollouts: drafter-led rollouts on 10% of the DFlash data mix

Status: NOT RUN. The prompt source run is built (on this machine, CPU). No GPU process has run. The user approves the launch.

## 1. What

This step makes training data for the drafter. It does not train.

- Prompts: 80,000 new prompts. This is 10% of the DFlash paper mix (about 800K rows of Nemotron Post-Training V2
  and CodeAlpaca). The source run is `dflash10-v1` (`scripts/dflash10_prompts.py`).
- Rollouts: mode `delta4` of `scripts/dr_v1_collect.py`. The drafter (co-align-v1 drafter-auf, checkpoint-006280,
  sha256 `ff7ca834...1495`) writes the draft blocks. The target (Qwen3-4B) checks them with the relaxed rule
  `configs/vd-v1/delta-4-k1-m2-ledger.json`. Greedy. Block 16. Cap 512 new tokens. Stop ids 151645 and 151643.
  Chat template with thinking OFF (the co-align-v1 rule).
- Output run: `dflash10-delta4` in the data root (`prompts.jsonl`, `rollouts.jsonl`, `manifest.json`). The dev rows
  are the 48 co-align-v1 dev rows, byte for byte. Thus `train_drafter.py --source-run dflash10-delta4` evaluates on
  the same dev rows as for drafter-auf.

## 2. Why

The drafter-rollouts-v1 pilot used only the 8,443 co-align-v1 prompts. Its result was null (best R3 rounds x0.996).
A possible cause is the small and narrow prompt set. DFlash trains on about 800K prompts with target-written answers.
This step tests a 10x larger and wider prompt set with the same drafter-led recipe.

## 3. Mix decision and its basis

- DFlash (arXiv 2602.06036) gives no ratio per subset. Its ablations use data "randomly drawn from the full data
  mixture". Thus we draw uniformly from the pooled sources.
- The counts are proportional to the RAW source sizes (not the sizes after the filters):
  chat 627,720, code 175,000, math 239,467, stem 355,000, CodeAlpaca 20,022 (sum 1,417,209).
- Largest-remainder rounding to exactly 80,000: **chat 35,434, stem 20,039, math 13,518, code 9,879,
  CodeAlpaca 1,130.** (The first plan said stem 20,040; that list summed to 80,001.)
- Seed 17. `--total` and `--mix` change this (see the script doc).
- The raw code subset has many repeated prompts (175,000 rows, about 34,000 different prompts). Proportional to the raw
  size thus gives code more weight than its unique prompts. This follows the decision "raw sizes".

## 4. The source run dflash10-v1

Built with:

```
conda run -n viplol python scripts/dflash10_prompts.py \
    --dev-rollouts <local copy of praj:$R/data/target-drift/co-align-v1/rollouts.jsonl>
```

Log: `results/dflash10-rollouts/build-dflash10-v1.log`. Manifest: `<data root>/dflash10-v1/manifest.json`.

Prompt rules:

- Nemotron: the first user message (strip at the two ends). System messages and later turns are dropped.
- CodeAlpaca: `instruction.strip()`, plus `"\n\n" + input.strip()` when the input is not empty.
- `input_ids`: `apply_chat_template(add_generation_prompt=True, enable_thinking=False)`. The script re-tokenizes all
  8,491 co-align-v1 prompts and stops when one differs. All are equal.
- `answer` is null. The target writes new answers.
- Ids: `nemotron-<subset>:<uuid>`, `codealpaca:<row index>`. Domains: chat, stem, math, code (CodeAlpaca -> code).
  Only the dev rows (domains math, code, general) go to the in-training evaluator, so the new domain names are safe.
- Train row order: shuffled with the seed. The collector gives train row j to shard j % N, so each shard gets the mix.

Filters, in this order (a row counts at the first filter that drops it): empty, duplicate prompt text, identical to
a co-align-v1 prompt, more than 1,024 prompt tokens, decontamination. Decontamination uses the benchmark files of our
harnesses (`<data root>/dflash-cache/{gsm8k,math500,humaneval,mbpp,mt-bench}.jsonl`; MT-Bench: all 80 questions, both
turns). The harness wrappers are removed first. Rules: exact normalized match; a shared 13-word sequence (lower case,
words = `\w+`); a benchmark turn of 8 to 12 words that occurs complete in the prompt.

Result of the build (2026-11-15 08:50 UTC / 14:20 IST, 624 s on this machine):

| source | raw rows | requested = chosen | available after filters | duplicate | co-align-v1 | > 1,024 tokens | decontaminated | mean / p50 / p95 prompt tokens | prompts > 256 tokens |
|---|---|---|---|---|---|---|---|---|---|
| chat | 627,720 | 35,434 | 408,832 | 185,173 | 1 | 33,697 | 17 | 232.5 / 68 / 769 | 10,015 |
| stem | 355,000 | 20,039 | 354,848 | 0 | 0 | 152 | 0 | 203.6 / 190 / 361 | 4,243 |
| math | 239,467 | 13,518 | 102,333 | 136,851 | 0 | 3 | 280 | 100.4 / 93 / 167 | 53 |
| code | 175,000 | 9,879 | 32,334 | 141,116 | 0 | 1,540 | 10 | 477.0 / 459 / 868 | 8,290 |
| CodeAlpaca | 20,022 | 1,130 | 19,019 | 1 | 1,001 | 0 | 1 | 37.2 / 33 / 63 | 0 |
| all | 1,417,209 | 80,000 | 917,366 | 463,141 | 1,002 | 35,392 | 308 | 230.4 / 135 / 756 | 22,601 |

No row was empty. Decontamination hits (rows): GSM8K 12 (3 exact), MATH-500 281, HumanEval 9, MBPP 3, MT-Bench 3.
Some hits are boilerplate, not a benchmark copy (for example "m and n are relatively prime positive integers find m",
digit lists "1 2 3 ... a b c d"). These rows are dropped too; that is safe (308 of 917,674 rows).

Files: `prompts.jsonl` 212 MB (80,048 rows: 48 dev rows first, then 80,000 train rows), `rollouts.jsonl` 0.5 MB
(48 dev lines), `manifest.json`. sha256 of prompts.jsonl: `311781f1...526ab6`.
Each of the 4 shards gets 8,796-8,904 chat, 4,946-5,077 stem, 3,345-3,396 math, 2,432-2,510 code and 264-301
CodeAlpaca rows.

## 5. How to launch (only after approval)

From this machine:

```
DRY=1 bash results/dflash10-rollouts/push-to-praj.sh   # shows what changes; copies nothing
bash results/dflash10-rollouts/push-to-praj.sh         # code + dflash10-v1 (about 0.3 GB)
ssh praj squeue -u pratyush.jena                       # job 1526 must be RUNNING
ssh praj 'cd /data/group_ravi/users/pratyush.jena/misc/flowdrift/target-drift && mkdir -p ../logs/dflash10 && \
  setsid nohup bash results/dflash10-rollouts/chain-praj.sh > ../logs/dflash10/chain.out 2>&1 < /dev/null &'
```

Options (write them before `setsid`): `DF_JOB=<Slurm job id>` (default 1526), `SHARDS=<processes>` (default 4),
`COLLECT_HOURS=<timeout>` (default 30), `ONLY=smoke` (preflight and smoke only), `ONLY=none` (preflight only).

Important: job 703 of the earlier chains does not exist any more. The GPU wrapper
`results/dflash10-rollouts/run-gpu-locked.sh` is `run703-locked.sh` + `run703.sh` with the job id from `DF_JOB`.
It takes the same GPU lock file, so it never overlaps with a `run703-locked.sh` process.

Chain steps: preflight (CPU; checks, unit tests, dry run, GPU memory) -> smoke (2 prompts per shard, merge, layout
check) -> collect (SHARDS processes under one lock) -> merge -> one stats line. Exit codes: 0 done, 1 input or
setting, 2 Slurm job not running, 3 collect not complete (launch again to resume), 5 smoke failed, 6 disk, 7 GPU memory.

## 6. How to watch

```
ssh praj tail -f /data/group_ravi/users/pratyush.jena/misc/flowdrift/logs/dflash10/chain.log
ssh praj 'tail -2 /data/group_ravi/users/pratyush.jena/misc/flowdrift/logs/dflash10/collect.shard*.log'
ssh praj 'wc -l /data/group_ravi/users/pratyush.jena/misc/flowdrift/data/target-drift/dflash10-delta4/shards/*.jsonl'
```

Each shard log prints a line every 50 prompts: seconds per prompt, mean output tokens and the time left (eta).
Each shard has 20,000 prompts (4 shards).

## 7. How to stop

```
ssh praj pkill -f dflash10-rollouts/chain-praj.sh
ssh praj pkill -f dr_v1_collect.py
```

A stop is safe. Launch the chain again to resume: each shard skips the prompts it wrote and drops a cut last line.
Keep `SHARDS` the same on a resume.

## 8. How to pull back

```
R=/data/group_ravi/users/pratyush.jena/misc/flowdrift
mkdir -p results/dflash10-rollouts/praj-logs /home/vipen/Documents/viplol/data/target-drift/dflash10-delta4
rsync -a praj:$R/logs/dflash10/ results/dflash10-rollouts/praj-logs/
rsync -a praj:$R/data/target-drift/dflash10-delta4/{manifest.json,prompts.jsonl,rollouts.jsonl} \
    /home/vipen/Documents/viplol/data/target-drift/dflash10-delta4/
```

Training runs on praj (the user rule: train on praj, benchmark on the 3090), so a pull of the rollouts is optional.

## 9. Time and disk

- Time: the pilot (8,443 prompts, 4 shards) took 96 min, 2.71 s per prompt per shard, mean 310 output tokens.
  80,000 / 4 x 2.71 s = about 15 h. If the new prompts give longer answers (more rows at the 512 cap), up to about
  22 h. The collect timeout is 30 h. Preflight 2-4 min, smoke about 5 min.
- GPU: about 8.7 GiB peak per process (pilot), 4 processes = about 35 GiB of 96 GB.
- Disk on praj: dflash10-v1 about 0.3 GB, rollouts about 0.25 GB, shard files about 0.25 GB. Total under 1 GB.
- Note for training: `configs/co-align-v1.json` has `max_context_tokens` 768. `train_drafter.py` drops rows with
  prompt + output > 768 tokens. See the "prompt_over_256" counts above: those rows can be dropped when the output is
  near the cap. Change the training limit before the training if needed.

## 10. Files

- `scripts/dflash10_prompts.py` (new): builds dflash10-v1.
- `scripts/dr_v1_collect.py` (changed, backward compatible): new `--experiment-id` (label in the record `source`
  field and in the shard settings; the merge takes it from there). Default unchanged (`drafter-rollouts-v1`).
- `tests/test_dflash10_prompts.py` (new).
- `results/dflash10-rollouts/chain-praj.sh`, `run-gpu-locked.sh`, `push-to-praj.sh` (new), this README.
