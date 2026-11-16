# drafter-rollouts-v1, step B: files and order of use

Status (2026-11-12): NOT RUN. Code and chain are ready. Launch only after the user approves.
Plan: `docs/drafter-rollouts-v1-plan-2026-11-11.md` (sections 3 and 5).

## Files

| File | What it does | Where it runs |
|---|---|---|
| `scripts/dr_v1_collect.py` | New rollout source runs (modes `sample`, `delta4`, `free`) on the 8,443 co-align-v1 train prompts; the 48 dev rows are copied byte for byte. `--dry-run`, `--limit`, `--shard/--num-shards`, `--merge`. | praj GPU (collect), praj login node (merge) |
| `scripts/dr_v1_summary.py` | `summary`: limits G1-G3 per new drafter against drafter-auf under delta-4 (md + json). `control`: can the overnight auf-delta4 full set serve as the control. `identity`: equal outputs of two arm folders. | local CPU (summary); praj login node (control, identity) |
| `scripts/train_drafter.py --labels target-argmax` | Labels = target top-1 after the real prefix (written by another agent). | praj GPU |
| `tests/test_dr_v1_collect.py`, `tests/test_dr_v1_summary.py` | CPU tests (fake decode functions, tiny CPU models with the real decoder). | local and praj login node |
| `results/drafter-rollouts-v1/push-to-praj.sh` | Copies code and configs to praj (`DRY=1` lists the changes only). | local |
| `results/drafter-rollouts-v1/chain-praj.sh` | The praj chain: preflight, smoke, collect, train, full sets, MT-Bench. Header: approval note, launch command, cost per step. | praj login node (nohup) |
| `results/drafter-rollouts-v1/pull-from-praj.sh` | Copies results, logs, data manifests and the control back; prints the grading and summary commands. | local |

## Order of use

1. Local tests: `CUDA_VISIBLE_DEVICES="" /home/vipen/.conda/envs/viplol/bin/python -m pytest -q tests`.
2. `DRY=1 bash results/drafter-rollouts-v1/push-to-praj.sh`, read the list, then `bash results/drafter-rollouts-v1/push-to-praj.sh`.
3. `ssh praj squeue -u pratyush.jena`: job 703 must be RUNNING. Ask the user for approval.
4. Launch (detached) on praj, as the chain header says:
   `ssh praj 'cd /data/group_ravi/users/pratyush.jena/misc/flowdrift/target-drift && mkdir -p ../logs/dr-v1 && setsid nohup bash results/drafter-rollouts-v1/chain-praj.sh > ../logs/dr-v1/chain.out 2>&1 < /dev/null &'`
   Option: `ONLY="smoke"` first (about 15 min), then the full chain (each step skips the work that exists).
5. Watch: `ssh praj tail -f /data/group_ravi/users/pratyush.jena/misc/flowdrift/logs/dr-v1/chain.log`.
6. `bash results/drafter-rollouts-v1/pull-from-praj.sh`, then the two commands that it prints:
   `scripts/vd_v1_fullset_grade.py` (grades all arms; code in the bwrap sandbox) and `scripts/dr_v1_summary.py summary`
   (writes `results/drafter-rollouts-v1/summary.md` and `summary.json`).
7. MT-Bench tokens per round against drafter-auf are in the summary (`--mtbench-dir`). The same pairs also work with
   `scripts/compare_acceptance.py --baseline-dir results/drafter-rollouts-v1-mtbench/auf-delta4 --adapted-dir results/drafter-rollouts-v1-mtbench/<arm>`.
8. G4 (lossless) is not in step B: for the winner only, run its strict full set later and compare with `results/vd-v1-fullset/strict`.

## Names

| Drafter (train run) | Data run (praj data root) | Full-set and MT-Bench folder |
|---|---|---|
| drafter-auf (control) | co-align-v1 | `auf-delta4` (reused from `results/overnight-1029/fullset/auf-delta4` when the checks pass) |
| D2-sampled | dr-v1-sample | `D2-sampled-delta4` |
| D3-drafterled | dr-v1-delta4 | `D3-drafterled-delta4` |
| D4-free | dr-v1-free | `D4-free-delta4` |
| R3-relaxcut (D3 data, `--auf-cut relaxed`) | dr-v1-delta4 | `R3-relaxcut-delta4` |

Models: `$R/models/target-drift/drafter-rollouts-v1/<train run>/checkpoint-006280`.
Full sets: `results/drafter-rollouts-v1-fullset/<folder>`. MT-Bench: `results/drafter-rollouts-v1-mtbench/<folder>`.
Decisions and training logs: `results/drafter-rollouts-v1/` (`decisions/control-choice.txt` names the control).

## Design notes

- `free` mode: the pinned decoder with an admission hook that accepts every draft position. The target still runs one
  forward per round (features for the drafter). Each round commits 15 drafter tokens and 1 target token (the token
  that the decoder adds after a full block). The output stops at a stop id (also one that the drafter proposes) or
  at the 512 cap.
- `sample` mode: the sampler has one generator per batch, so the seed is per batch (from the first prompt id). The
  batch plan is fixed for given shards, limit and batch size, so a resume keeps each batch and its seed.
- Dev rows: the 48 validation lines of `co-align-v1/rollouts.jsonl` are copied byte for byte in source order, so the
  in-training evaluation of `train_drafter.py` sees the same rows as for drafter-auf.
