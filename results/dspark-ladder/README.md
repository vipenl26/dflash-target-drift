# dspark-ladder: drafter-only ladder with the DSpark pair

Status: CODE WRITTEN, CPU TESTS PASS (24 Nov 2026 IST). NOT RUN. Launch only after the user says yes.
Plan: `docs/dspark-ladder-plan-2026-11-24.md`.

## 1. What

Arms L0 (strict), L10, L20 (greedy drafter, ledger cap 10 % / 20 %), L20s (sampled drafter T = 1, cap 20 %),
L30, L50, L60, L80 (sampled drafter, cap = level, T from the temperature check). 176 prompts per arm: the first 128
train rows of `dflash5-free-pilot-v1` + its 48 dev rows (8 GSM8K, 8 MATH, 16 MBPP with references; 16 Alpaca).
Cap 2,048. The target is always greedy. Rules: `configs/vd-v1/ladder-p<level>.json` (no gap limit, k_min 0, loop
guard 8, budget_rate = level, budget_base 2).

## 2. Files

| File | Use |
|---|---|
| `scripts/dspark_ladder.py` | calibrate / calib-merge / plan / run / merge (one model load per process, resume, `--dry-run`) |
| `scripts/ladder_score.py` | GPU: target NLL, NLL of drafter-only tokens, rare-token rate (p < 0.001) -> `scores.jsonl` |
| `scripts/ladder_quality.py` | friday CPU: `quality.md`, `quality.json`, `samples.html`, `grading/packet.jsonl` + `key.json`; reads `grading/grades.json` |
| `run-praj.sh` | praj: preflight, calibrate (6 processes, one GPU lock), plan, run (6 processes), merge, score |
| `push-to-praj.sh` | copy the code to praj flowday and check sha256 (`DRY=1` copies nothing) |
| `pull-from-praj.sh` | copy the runs and logs to friday, compare sha256, then run `ladder_quality.py` |

## 3. Commands (from friday, folder target-drift)

```
DRY=1 bash results/dspark-ladder/push-to-praj.sh
bash results/dspark-ladder/push-to-praj.sh
ssh praj squeue -u pratyush.jena
```

Smoke (about 10 min; 2 work items per process, 2 processes, separate run folder):

```
ssh praj 'cd /data/group_ravi/users/pratyush.jena/misc/flowday/target-drift && mkdir -p ../logs/dspark-ladder && RUN=dspark-ladder-smoke LIMIT=2 SHARDS=2 setsid nohup bash results/dspark-ladder/run-praj.sh > ../logs/dspark-ladder/smoke.out 2>&1 < /dev/null &'
```

Full ladder (about 1.5 h with a free GPU, 2.5 to 3 h when shared):

```
ssh praj 'cd /data/group_ravi/users/pratyush.jena/misc/flowday/target-drift && mkdir -p ../logs/dspark-ladder && setsid nohup bash results/dspark-ladder/run-praj.sh > ../logs/dspark-ladder/run.out 2>&1 < /dev/null &'
```

Pull and checks (friday):

```
bash results/dspark-ladder/pull-from-praj.sh
```

Blind grading: give only `grading/packet.jsonl` to the grader; it writes `grading/grades.json` ({"g001": 1..5, ...}).
Then run `CUDA_VISIBLE_DEVICES= /home/vipen/.conda/envs/viplol/bin/python scripts/ladder_quality.py` again.

## 4. Watch and stop

```
ssh praj tail -5 /data/group_ravi/users/pratyush.jena/misc/flowday/logs/dspark-ladder/run.log
ssh praj 'tail -2 /data/group_ravi/users/pratyush.jena/misc/flowday/logs/dspark-ladder/run.shard*.log'
ssh praj pkill -f dspark-ladder/run-praj.sh
ssh praj pkill -f dspark_ladder.py
```

A stop is safe. A new launch resumes (each process skips the rows in its shard file). Keep `SHARDS` the same.
`ONLY="plan run merge score"` skips the steps that are done.

## 5. Outputs

- praj: `$R/data/target-drift/dspark-ladder/` (calib/, calib.json, arms.json, shards/, arms/, summary.json,
  scores.jsonl); logs `$R/logs/dspark-ladder/`.
- friday (master copy after the pull): `/home/vipen/Documents/viplol/data/target-drift/dspark-ladder/`,
  logs `/home/vipen/Documents/viplol/logs/dspark-ladder-praj/`, tables here.
- Memory: 6 processes x about 10 GiB (target 8 GiB + DSpark 1.3 GiB + cache).
