# dspark-rollouts: DSpark-led rollouts on praj

Status: NOT RUN. Prepared 2026-11-23 (IST). Launch only after the user says yes.
Plan: `docs/dspark-rollouts-plan-2026-11-23.md`.

## 1. What

The official DSpark drafter (`deepseek-ai/dspark_qwen3_4b_block7`, revision 3457dff1) writes the drafts.
It proposes 7 tokens per round. The target (Qwen3-4B) checks the block with one admission rule.
The target adds 1 token per round. Greedy. Cap 2,048 new tokens. Stop ids 151645 and 151643.

The collector is `scripts/dr_v1_collect.py --drafter-kind dspark` (mode delta4, rule from `--rule`).
The chain is `results/dflash10-rollouts/chain-praj.sh` with `DRAFTER_KIND=dspark`.
With `DRAFTER_KIND` not set, the chain runs the old dflash commands byte for byte.

Step A (this folder): the rule sweep on the 256 pilot prompts (`dflash5-free-pilot-v1`).
These are the same prompts as the 18 Nov DFlash sweep and the 21 Nov DSpark free run (catalog 26c).

| Rule (configs/vd-v1/<rule>.json) | What it does |
|---|---|
| relax-g8-k0-open | gap 8, no next-token check (the rule of the line-13 DFlash data) |
| relax-g12-k0-open | gap 12, no next-token check |
| relax-g16-k0-open | gap 16, no next-token check |
| relax-g16-k0-lg8 | gap 16 + loop guard (refuses an admission that makes a repeat of period 8 or less) |
| relax-ginf-k0-lg8 | no gap limit (max_gap 1000) + loop guard: a free run with the loop guard |

Selection rule (fixed before the run): loops 10 % or less and completed 85 % or more; then the highest drafter-only
share. If no rule gives 20 % or more, stop and ask the user. Do not launch the full run.

## 2. Files

| File | Use |
|---|---|
| `push-to-praj.sh` | Copies scripts/, configs/, tests/, results/dflash10-rollouts/, results/dspark-rollouts/, third_party/dflash/ and third_party/deepspec/ to praj `flowday/target-drift`. Checks sha256 of all files on praj (SHA256SUMS), the DSpark weights sha256 and the pilot prompts sha256. Copies no data and no model. `DRY=1` copies nothing. |
| `smoke-praj.sh` | First the GPU parity check (`scripts/dspark_rollout_parity.py`, 8 pilot prompts, cap 512: the new decoder, with no hook and with a strict hook, must give the same tokens as `speculative_dspark`; a failure stops the smoke; output `logs/dspark-rollouts/parity.json`; `PARITY=0` skips it). Then one smoke per rule: 1 shard, 2 pilot prompts, cap 2,048, then the merge and the chain layout check (rule, DSpark sha256, drafter_kind dspark, block_size 8, dev rows). Runs `dspark-smoke-<rule>`. |
| `sweep-praj.sh` | Step A: the 5 rules one after the other, 256 prompts each, 6 shards. Runs `dspark-sweep-<rule>`. Smoke step skipped (run `smoke-praj.sh` first). |
| `pull-from-praj.sh` | Copies the smoke and sweep runs and the logs to friday, compares sha256 of every data file, then writes `rule-sweep.md` (+ `.json`) here. |
| `SHA256SUMS` | Written by `push-to-praj.sh`. |

`RULES="<rule> ..."` limits the smoke or the sweep to some rules. `SHARDS=<n>` sets the sweep processes.
`DF_JOB=<id>` sets the Slurm job (default 1526).

## 3. Commands (run from friday, folder target-drift)

Root on praj: `R=/data/group_ravi/users/pratyush.jena/misc/flowday`. Do not use the old flowdrift folder.
The chain stops before it writes when `DRAFTER_KIND=dspark` and `DR_R` is not set. The wrappers set `DR_R`.

1. Write and test the Python side first (`tests/test_dspark_rollouts.py`). The push script stops if
   `scripts/dspark_speculation.py`, `tests/test_dspark_rollouts.py` or `configs/vd-v1/relax-ginf-k0-lg8.json` is missing.
2. Push:

   ```
   DRY=1 bash results/dspark-rollouts/push-to-praj.sh
   bash results/dspark-rollouts/push-to-praj.sh
   ssh praj squeue -u pratyush.jena
   ```

   Job 1526 must be RUNNING.
3. Smoke (after the user says yes; about 30 min: parity check, then 5 rules):

   ```
   ssh praj 'cd /data/group_ravi/users/pratyush.jena/misc/flowday/target-drift && mkdir -p ../logs/dspark-rollouts && setsid nohup bash results/dspark-rollouts/smoke-praj.sh > ../logs/dspark-rollouts/smoke.out 2>&1 < /dev/null &'
   ```

4. Sweep (after the user says yes; about 15 to 25 min per rule on a shared GPU, 1.5 to 2 h for 5 rules):

   ```
   ssh praj 'cd /data/group_ravi/users/pratyush.jena/misc/flowday/target-drift && mkdir -p ../logs/dspark-rollouts && setsid nohup bash results/dspark-rollouts/sweep-praj.sh > ../logs/dspark-rollouts/sweep.out 2>&1 < /dev/null &'
   ```

5. Pull and make the table (friday, CPU):

   ```
   bash results/dspark-rollouts/pull-from-praj.sh
   ```

   The table step is:

   ```
   CUDA_VISIBLE_DEVICES= /home/vipen/.conda/envs/viplol/bin/python scripts/rule_sweep_summary.py --runs dspark-sweep-relax-g8-k0-open dspark-sweep-relax-g12-k0-open dspark-sweep-relax-g16-k0-open dspark-sweep-relax-g16-k0-lg8 dspark-sweep-relax-ginf-k0-lg8 --out results/dspark-rollouts/rule-sweep.md
   ```

   Always give `--out`. The default `--out` is the DFlash table `results/dflash5-free/rule-sweep.md`.

## 4. Watch and stop

```
ssh praj tail -f /data/group_ravi/users/pratyush.jena/misc/flowday/logs/dspark-rollouts/sweep.log
ssh praj tail -5 /data/group_ravi/users/pratyush.jena/misc/flowday/logs/dflash10/chain.log
ssh praj 'tail -2 /data/group_ravi/users/pratyush.jena/misc/flowday/logs/dflash10/collect.shard*.log'
ssh praj 'wc -l /data/group_ravi/users/pratyush.jena/misc/flowday/data/target-drift/dspark-sweep-*/shards/*.jsonl'
```

Stop: first the wrapper, then the chain, then the GPU processes. Use one ssh call per pkill (in one remote shell, the
first pkill -f also matches that shell's own command line and stops it):

```
ssh praj pkill -f dspark-rollouts/sweep-praj.sh
ssh praj pkill -f dspark-rollouts/smoke-praj.sh
ssh praj pkill -f dflash10-rollouts/chain-praj.sh
ssh praj pkill -f dr_v1_collect.py
```

A stop is safe. A new launch resumes: each shard skips the prompts that it wrote. Keep `SHARDS` the same on a resume.

## 5. Logs and outputs

- Chain logs (one chain at a time; lock `logs/dflash10/chain.lock`): praj `$R/logs/dflash10/` (`chain.log`,
  `collect.shard<K>.log`, `smoke.shard0.log`, `merge.log`, `smoke-layout.log`, `preflight.log`, `unittest.log`,
  `dry-run.log`). The DFlash chains of 15 to 19 Nov wrote to the same folder; the lines have UTC and IST times.
- Wrapper logs: praj `$R/logs/dspark-rollouts/` (`smoke.log`, `sweep.log`, `smoke.out`, `sweep.out`).
- Runs: praj `$R/data/target-drift/dspark-smoke-<rule>` and `dspark-sweep-<rule>`.
- friday (master copy, after the pull): `/home/vipen/Documents/viplol/data/target-drift/dspark-*` and
  `/home/vipen/Documents/viplol/logs/dspark-rollouts-praj/`.
- praj is temporary access. Delete the praj copies only after the sha256 check and the user's yes.

## 6. Memory and time

- One shard: target about 8 GiB + DSpark about 1.3 GiB (embeddings shared with the target) + cache. The chain
  asks for `GIB_PER_SHARD` 10 per shard (60 GiB for 6 shards). On 2026-11-23 22:48 IST the praj GPU had about
  79 GiB free (another process: 16.7 GiB, 99 % use).
- The 18 Nov DFlash sweep took about 10 min per rule with 6 shards. A shared GPU makes it slower.
