# guarded-rl-v1 (line 16): correctness-gated RL of the target

Prepared 2026-11-30 (IST). Status: code, tests, data and runner are ready. NOT RUN. Launch only after the user
approves.

## Why

Line 13 trained a LoRA on the target (adapter `models/target-drift/d5-target-sft/g8k0`) toward the drafter tokens.
Under strict DFlash it gave +3.5 % tokens per round. It also cost 1.3 accuracy points (HumanEval -5.5, MATH -3 to -4),
and it changed 2.5-4 % of the target's own tokens on other text.

This line measures the reward on the model's own samples. A wrong answer always scores 0. Thus a change that breaks
an answer gets no reward, and the group baseline pushes the policy away from it.

## Method

Script: `scripts/guarded_rl.py` (the docstring has the full recipe). Config: `configs/guarded-rl-v1.json`. You can
change each key with `--set key=value`.

1. Policy: base Qwen3-4B (BF16) + the g8k0 LoRA (r 64, alpha 128, layers 34-35, all linear modules), trainable.
   `--init-adapter none` starts from a fresh LoRA of the same shape (preset `sld_narrow64_lora`).
   Drafter: the pinned DFlash drafter `Qwen3-4B-DFlash-b16`, frozen.
2. Prompts per step: P = 8. Domain mix: math 0.40, gsm8k 0.35, mbpp 0.25 (the deficit rule keeps the counts within
   one prompt of the mix). Each domain reads its rows in a seeded shuffle per epoch. Seed 17.
3. Samples: G = 8 per prompt, temperature 1.0 (no top-k, no top-p), at most 2,048 new tokens (the eval cap),
   stop at `<|im_end|>` or `<|endoftext|>`. Sampler: `scripts/ov_t_sampler.py` on the policy (LoRA active).
4. Correct (0/1): `answer_grading` for math and gsm8k, `code_grading.grade_mbpp` (bwrap sandbox) for mbpp. A sample
   without a stop token is 0. A grader error or timeout is 0 and the log counts it.
5. Draftability: tokens per round (tpr) of prompt + sample under the drafter, with the policy's features
   (`ov_t_draftability.score_texts`).
6. Reward r = correct x (1 + lam x ln(tpr)), lam 1.0. Advantage A_i = r_i - mean of the group. No division by the
   standard deviation: a correctness difference stays 1, and a 10 % tpr difference stays about 0.1 x lam.
7. Loss, one AdamW step per rollout batch:
   `loss = ( -sum_i A_i sum_t logp_t + beta sum_i sum_t KL_t ) / C`, with `C = P x G x max_new` (no length bias).
   `logp_t = log_softmax(logits / T)` at the sampled token, in chunks of 256 positions.
   The reference is the same model with the adapter disabled (the original target).
   `KL_t = exp(ref - logp) - (ref - logp) - 1` (k3), beta 0.02.
   AdamW lr 2e-5 (5 warmup steps, then constant), betas (0.9, 0.99), weight decay 0, gradient clip 1.0.
   No gradient checkpointing: layers 0-33 have no trainable parameters, so autograd does not record them.
8. 300 steps. Dev eval at step 0 and every 25 steps. Checkpoint every 25 steps.

Dev eval: greedy (T = 0) on 96 held-out prompts (32 per domain), cap 2,048, stop at `<|im_end|>` (as the eval).
It gives the accuracy per domain (the full-set rule: a cut text is graded too; also the rule "cut = 0"), the tpr of
the greedy text (this equals strict DFlash tokens per round), the length and the cut rate. At step 0 it also runs
once with the adapter disabled (the original target). The adapter of each dev eval stays in `<out>/dev-<step>/`.

Known differences between the dev eval and the final 3090 evaluation: the dev eval uses the batched sampler with
the LoRA not merged; the final evaluation merges the LoRA into the BF16 weights (`vd_v1_fullset.load_target`) and
decodes with the DFlash decoder one prompt at a time. Greedy outputs can thus differ at near-ties.

## Data

`scripts/grl_data.py prepare` (CPU, run 2026-11-30 15:26 IST) wrote `<data>/guarded-rl-v1/`:

| domain | source | train | dev | removed |
|---|---|---|---|---|
| math | `fresh-pools/math-train.jsonl` (4,825 MATH train rows, numeric answers) | 4,773 | 32 | 16 dev-official, 3 duplicate, 1 MATH-500 text |
| gsm8k | GSM8K train (7,473 rows, HF cache, pinned revision) | 7,441 | 32 | none |
| mbpp | `fresh-pools/mbpp-full-train-official.jsonl` (254 rows, ids 601-974) | 218 | 32 | 3 MBPP-test text, 1 duplicate |

Total: 12,432 train, 96 dev. No prompt has more than 400 tokens. The manifest has the removed ids, the reasons and
the sha256 of each output file.

Prompt format: the same as the eval of the same domain. The ids come from `vd_v1_fullset.build_prompts` (official
chat template, one user turn, thinking off). Math and gsm8k: question + the official `\boxed{}` suffix. MBPP: the
bare task text (the eval uses the sanitized `prompt` text; the train pool uses the full-config `text`; both are
bare text). The eval overlap check covers GSM8K test, MATH-500, MBPP test (sanitized and full), HumanEval and
MT-Bench (normalized text), and MBPP task ids.

## Memory (estimate, `guarded_rl.py estimate`)

Static: target 7.49 GiB + drafter 1.00 + LoRA with AdamW 0.11 + CUDA context about 0.5 = 8.6 GiB.
KV buffer: 144 KiB per token, sequence 2,448 tokens.

| sampler batch | KV buffer | sampling phase | peak |
|---|---|---|---|
| 8 | 2.69 | 12.47 | 14.97 |
| 16 (default) | 5.38 | 15.83 | 15.83 |
| 24 | 8.07 | 19.19 | 19.19 |
| 32 | 10.76 | 22.56 | 22.56 |

Scoring phase (16,000 padded tokens per replay batch): 13.6 GiB. Training phase (micro-batch 8,192 tokens):
15.0 GiB. The activation terms are rough (+-25 %). The smoke run logs the real peak per step (`peak_gib`).
The runner needs 18,000 MiB free for the full run (12,000 MiB for the smoke).

## Files

- `configs/guarded-rl-v1.json`: all hyperparameters.
- `scripts/grl_data.py`: command `prepare` (data, CPU).
- `scripts/grl_reward.py`: grading, reward and advantage (pure functions).
- `scripts/guarded_rl.py`: commands `train`, `dev-eval`, `estimate`, `dry-run`.
- `tests/test_guarded_rl.py`: CPU tests (tiny Qwen3 + tiny LoRA + tiny DFlash drafter).
- `results/guarded-rl-v1/run-friday.sh`: the runner (smoke and full).
- `scripts/grl_bridge.py`, `results/guarded-rl-v1/bridge-friday.sh`, `tests/test_grl_bridge.py`: the MBPP grading
  bridge for praj (section "MBPP grading bridge").

## How to launch, watch, stop and resume

```bash
cd /home/vipen/Documents/viplol/target-drift
SMOKE=1 DRY=1 bash results/guarded-rl-v1/run-friday.sh    # CPU: the plan of the smoke run
SMOKE=1 bash results/guarded-rl-v1/run-friday.sh          # smoke: 2 steps, P 2, G 4, max_new 256, 8 dev prompts
bash results/guarded-rl-v1/run-friday.sh                  # full run, RUN=main
```

The runner detaches itself (setsid nohup). It waits until GPU 0 has the free memory (polls every 60 s, at most
WAIT_HOURS = 24 h). Outputs:

- adapter and checkpoints: `/home/vipen/Documents/viplol/models/target-drift/guarded-rl-v1/<run>/`
  (`ckpt-latest/`, `dev-<step>/`, at the end the adapter and `training-record.json`)
- logs: `/home/vipen/Documents/viplol/logs/guarded-rl-v1/<run>/` (`run.out`, `training-log.jsonl`,
  `dev/dev-<step>-<tag>.jsonl`, `training-record.json`)

Watch: `tail -f <logs>/run.out` and `tail -n 1 <logs>/training-log.jsonl`.

Stop cleanly: `touch results/guarded-rl-v1/STOP`. The trainer ends after the current step, writes `ckpt-latest`
and removes the STOP file. `kill -TERM $(cat <logs>/train.pid)` does the same.

Resume: run the same command again. The trainer continues from `ckpt-latest` (adapter, optimizer, step, data
cursor, RNG states, wandb id). It refuses (exit 2) if a method key of the config changed.

Shared GPU: on a CUDA out-of-memory error the trainer writes `ckpt-latest` with the last finished step and exits
with code 75. The runner then waits for free memory and starts it again (at most OOM_RETRIES = 3 times). Nothing
acts on other users' processes.

To run the smoke again: remove `<models>/target-drift/guarded-rl-v1/smoke` and `<logs>/guarded-rl-v1/smoke`.

## What to check after the smoke

1. `training-log.jsonl` has 2 train lines and dev lines for step 0 (`base`, `policy`) and step 2.
2. `peak_gib` and `peak_reserved_gib` per step: compare with the estimate above; select `sampler_batch` for the
   full run.
3. `seconds_sample`, `seconds_grade`, `seconds_score`, `seconds_train`: multiply by 300 (+ 13 dev evals) to get the
   time of the full run.
4. `dev_base/acc_*` against `dev/acc_*` at step 0: the g8k0 start adapter should be a little worse than the base.
5. `grader_errors` = 0. `kl_mean` > 0 at step 1 (g8k0 is not the base).
6. The adapter in `<out>/` loads with `vd_v1_fullset.py --target-adapter <out>` (the eval loader).

## Results

None yet.

## praj (added 2026-11-30 IST, user: "run it on praj")

- `push-to-praj.sh` (on friday): copies scripts/, configs/, tests/, this folder and data/target-drift/guarded-rl-v1 to
  flowday; checks sha256 of the code, the data, the g8k0 adapter and the DFlash drafter on praj.
- `run-praj.sh` (on praj): one GPU process, srun --overlap into Slurm job 1526 (RTX PRO 6000 Blackwell, 96 GB), under
  the shared praj GPU lock. `SMOKE=1` for the smoke. Same trainer and settings as friday.
- `pull-from-praj.sh` (on friday): `RUN=smoke` or `RUN=main`; copies logs and adapters to `<run>-praj` folders on
  friday. friday keeps the master copy.
- MBPP limit: praj has no bwrap, and unprivileged user namespaces are blocked (`unshare -Ur` fails), so the MBPP
  sandbox cannot run there. Model code never runs outside the sandbox. The first praj smoke (RUN smoke, 2026-11-30
  15:57 IST) used NO_MBPP=1 (math 0.55, gsm8k 0.45, mbpp 0; dev MBPP rows were grader errors, score 0).
  Now `run-praj.sh` has `MBPP=bridge` as the default: friday grades the MBPP answers (next section). `MBPP=none` gives
  the old NO_MBPP behavior. The smoke with the bridge has RUN `smoke-bridge` (the old `smoke` on praj is complete).

## MBPP grading bridge (added 2026-11-30 IST)

Why. The reward needs a grade for each MBPP sample. praj cannot grade MBPP (no bwrap sandbox, and model code never
runs outside the sandbox). friday has bwrap and can reach praj with ssh, but praj cannot reach friday. Thus friday
pulls the MBPP answers from praj, grades them, and pushes the grades back. Without the bridge, the praj run must drop
MBPP from the training mix (`MBPP=none`).

How it works (trainer: `scripts/guarded_rl.py` with `--set mbpp_grader=bridge`; protocol: `grl_reward.Bridge`;
friday loop: `scripts/grl_bridge.py`).

1. Folder on praj: `$R/logs/guarded-rl-v1/<run>/bridge/` (config `bridge_dir` = null gives `<log-dir>/bridge`), with
   `to-grade/`, `graded/` and, at the end, `DONE`.
2. Each step, right after sampling, the trainer writes the MBPP answers of the step to `to-grade/train-<step>.jsonl`
   (dev eval: `dev-<step>-<tag>.jsonl`), as a temporary file and then a rename. One line per answer: idx, id, row (the
   grader row), text, complete. A cut answer (no stop token) is not sent: it scores 0, as before. The dev eval sends
   the cut answers too (the full-set rule).
3. Then the trainer grades math and gsm8k and scores the draftability on the GPU. In this time friday grades MBPP.
   Then the trainer waits for `graded/<same name>` (it polls every `bridge_poll_s` = 2 s). The trainer accepts the
   file only when it has one line per answer and each `input_sha256` equals the sha256 of the file it sent. A graded
   file of an earlier attempt with other content is ignored.
4. friday (`grl_bridge.py`, every 3 s): rsync pulls `to-grade/` and `DONE` (one ssh connection, ControlMaster),
   grades each new or changed file in bwrap (8 sandboxes at the same time, the newest file first), writes
   `graded/<name>.jsonl` (temporary file, then rename) and rsync pushes `graded/` to praj. A network error is logged
   and the loop tries again (wait 2x longer each time, at most 60 s). It never stops on a network error.
5. Handshake: at the start of `train` (also after a resume) and of `dev-eval`, before the models load, the trainer
   sends `handshake-<unix time>.jsonl`: the reference code of the first MBPP train row (must pass) and code with a
   syntax error (must fail). It waits at most `bridge_handshake_timeout_s` = 1,800 s. No answer or a wrong answer:
   exit 4. The log has the handshake time (`kind: bridge` line in `training-log.jsonl`, `handshake_s`).
6. Step log keys (bridge mode only): `bridge_items` (answers sent), `bridge_wait_s` (time spent waiting after the
   local work), `bridge_timeouts` (1 when the file of the step got no grades), `bridge_timeouts_in_row`. The dev
   lines have the same keys with the `dev/` or `dev_base/` prefix.
7. At a clean end (run complete, STOP file or signal) the trainer writes `bridge/DONE`; the bridge then stops.
   A DONE that was there at the first pull of the bridge is from an earlier session and does not count.

Start order (the bridge first):

```bash
# 1. on friday
cd /home/vipen/Documents/viplol/target-drift
bash results/guarded-rl-v1/push-to-praj.sh                 # code, configs, runners, data to praj
SMOKE=1 bash results/guarded-rl-v1/bridge-friday.sh        # bridge for RUN smoke-bridge (full run: no SMOKE)
# 2. on praj
SMOKE=1 bash /data/group_ravi/users/pratyush.jena/misc/flowday/target-drift/results/guarded-rl-v1/run-praj.sh
```

Bridge files on friday: `/home/vipen/Documents/viplol/logs/guarded-rl-v1/<run>-praj-bridge/` (`bridge.log` with IST
times: each file graded with its item count, pass count and seconds, each sync error; `bridge.pid`; `to-grade/`;
`graded/`). Watch: `tail -f <that folder>/bridge.log`.

Stop the bridge: `touch <that folder>/STOP` or `kill $(cat <that folder>/bridge.pid)`. It also stops by itself on the
trainer's DONE and after 12 h without a new file (`MAX_IDLE_HOURS`). Note: the praj runner can wait up to 24 h for
the GPU; if the bridge stopped in that time, start it again before the trainer starts (the handshake waits 30 min).
After a STOP of the trainer (DONE is written), start the bridge again before you resume the run.

Timeouts. When a file gets no grades in `bridge_timeout_s` = 900 s, each MBPP answer of that file scores 0 with
status `bridge-timeout`, and the log has a warning. All answers of an MBPP prompt are then 0, so the group has equal
rewards and A = 0: a timeout teaches nothing wrong, it only loses the MBPP signal of that step. After 3 timeouts in
a row the trainer writes `ckpt-latest` (as for the STOP file) and exits with code 4; `run-praj.sh` then stops (no
retry). Check the bridge on friday, then run `run-praj.sh` again: the run continues from `ckpt-latest` after a new
handshake. A late answer for a file that timed out is not used.

Resume. The bridge keys (`mbpp_grader`, `bridge_*`) are operational keys: a resume can change them. `domain_mix` is a
method key: a checkpoint made with `MBPP=none` cannot continue with `MBPP=bridge` (exit 2); use a new RUN name.

Tests: `tests/test_grl_bridge.py` (CPU, no network; the remote folder is a local folder): a bridge run gives the same
samples, rewards, advantages, dev records and final weights as a local run with the same grader; timeouts give 0 and
A = 0, and 3 in a row stop with exit 4 and a saved state (a run again with a working bridge completes); a stale graded
file is ignored; the handshake fails (exit 4) with no answer or a wrong answer; the friday loop grades each file once,
again after a change, writes atomically, stops on a new DONE only, and survives sync errors; a real bwrap test grades
an MBPP reference (pass) and broken code (fail) through the loop.
