# DSpark rollouts on praj: plan (23 Nov 2026)

Status: CODE WRITTEN, CPU TESTS PASS (23 Nov IST, section 9). Nothing is pushed to praj. Nothing is launched.
Update 24 Nov 18:30 IST: the user asked for a drafter-only ladder (10 to 80 %) before the full run. Plan: docs/dspark-ladder-plan-2026-11-24.md. It replaces step A (section 4).
Request (user, 23 Nov 22:4x IST): "let's plan new rollout for dspark pair on praj".
Source of the goal: deck slide "final plan", items 1 and 2: (1) 20 % or 30 % drafter-only data, (2) try the DSpark pair.

## 1. Goal

Make drafter-led rollouts with the official DSpark drafter (deepseek-ai/dspark_qwen3_4b_block7).
The target (Qwen3-4B) checks each block with a relaxed rule.
The data must have 20 % to 30 % drafter-only tokens and must not loop.
Later step (not in this plan): LoRA finetune of the target on this data, then evaluate the DSpark pair on the 3090.

Term: a drafter-only token is a draft token that the target admits although it is not the target argmax.

## 2. What we know (catalog sections 22, 25, 26c)

| Data | Drafter-only | Loops | Notes |
|---|---:|---:|---|
| DFlash-b16, delta-4 (k_min 1) | 2.3 % | 4.7 % | 256 pilot prompts |
| DFlash-b16, relax-g8-k0-open (line 13, full run) | 10.3 % | 7.8 % | target LoRA: x1.035 tokens/round, -1.34 pt |
| DFlash-b16, relax-g16-k0-open | 7.4 % | 67.2 % | garbage |
| DFlash-b16 free (k15) | 7.2 % | 92.6 % | garbage |
| DSpark free (k7), all 256 rows | 10.4 % | 41.0 % | 26c |
| DSpark free (k7), 139 clean rows only | **20.5 %** | 0 % | computed today from results/dspark-free-compare/dspark-free-256.json |

Result: DSpark text without loops already has about 20 % drafter-only tokens.
The problem is the 41 % of rows that loop.
Thus the task is: keep the DSpark tokens, but stop the loops.

## 3. Method

The DSpark decoder (scripts/dspark_speculation.py) gets the same admission hook as the DFlash collector
(admission.AdmissionHook: gap rule, k_min, optional loop guard).
Each round: DSpark proposes 7 tokens; the target scores the block; the hook selects the accepted length;
the target adds 1 token. Greedy. Cap 2,048 new tokens. Stop ids 151645, 151643.

## 4. Step A: rule sweep (praj, 256 pilot prompts)

Prompts: dflash5-free-pilot-v1 (the same 256 prompts as all earlier sweeps and as 26c).

| Arm | Rule file | Why |
|---|---|---|
| S1 | relax-g8-k0-open (exists) | same rule as the line-13 DFlash data |
| S2 | relax-g12-k0-open (exists) | more admissions |
| S3 | relax-g16-k0-open (exists) | more admissions |
| S4 | relax-g16-k0-lg8 (exists) | S3 + loop guard (refuses an admission that makes a repeat of period 8 or less) |
| S5 | relax-ginf-k0-lg8 (NEW: max_gap 1000) | free run + loop guard |
| ref | DSpark free (26c, no new run) | upper value |

Selection rule (fixed before the run):
1. Loops 10 % or less, and completed (stop token within the cap) 85 % or more.
2. Then the highest drafter-only share. The goal is 20 % or more.
3. If no arm has 20 % or more, we stop and ask the user. We do not launch the full run.

Output: results/dspark-rollouts/rule-sweep.md (scripts/rule_sweep_summary.py, no change needed) and 3 sample texts per arm.
Cost: about 15 to 25 min per arm (the GPU is shared), so about 1.5 to 2 h for 5 arms.

## 5. Step B: full run (praj)

- Prompts: dflash5-v1, 40,000 train rows (the same prompts as line 13). Thus we can compare DSpark data and DFlash data row by row.
- Rule: the arm from step A. Cap 2,048. 6 shards (one GPU lock, Slurm job 1526).
- Size: line 13 gave 44.8M tokens (35.6M output + 9.2M prompt) on these prompts.
- Cost: line 13 ran at about 424 output tokens/s with 6 shards (23.3 h). Step A gives the DSpark rate.
  Estimate now: 20 to 35 h. Before the launch we give the number from step A.
- Copy back: a pull loop on friday every 15 min (as logs/dflash10/pull-praj-g8k0.sh). friday keeps the master copy.
  After the run: merge on friday, check sha256 on both machines, then delete the praj copy on the user's yes.

## 6. Code to write (friday, CPU tests first)

1. scripts/dspark_speculation.py: new function dspark_generate_with_hook(target, draft, ids, max_new_tokens, eos, hook).
   The same loop as speculative_dspark; the hook gives the accepted length.
2. scripts/admission.py: no change. AdmissionHook does not read the block size, so it works for 7-token blocks.
3. scripts/dr_v1_collect.py: new option --drafter-kind dflash|dspark (default dflash: old commands do not change).
   dspark uses load_dspark_shared (embeddings shared with the target, checked bit for bit) and the hook decoder.
   The shard meta keeps the drafter kind and the DSpark revision 3457dff1.
4. configs/vd-v1/relax-ginf-k0-lg8.json (new).
5. results/dflash10-rollouts/chain-praj.sh: new env DRAFTER_KIND (default dflash), sha256 of the DSpark weights.
6. results/dspark-rollouts/sweep-praj.sh, push-to-praj.sh, pull-from-praj.sh, README.md.
7. tests/test_dspark_rollouts.py:
   - strict hook output = speculative_dspark output, token for token (tiny CPU models and the real config check);
   - free hook output = free_rollout_compare.free_decode output;
   - gap rule and loop guard: hand-made blocks give the expected accepted length;
   - old dflash commands give the same collector plan as before (dry run).

Before the GPU: one smoke on praj (2 prompts per shard, all 5 rules, 1 shard), and a parity check on praj:
the strict hook on 8 prompts gives the same tokens as speculative_dspark.

## 7. After this plan (not approved here)

1. Finetune the target on the selected data: the line-13 recipe (LoRA r64, layers 34-35, LR 1e-4, 2 epochs, rows cut at the cap left out).
2. Evaluate on the 3090: DSpark strict with the finetuned target against DSpark strict with the original target, 2,240 prompts, plus speed.
   This needs a DSpark full-set and speed harness (not built yet; only the 12-prompt smoke exists).
   The same harness gives the DSpark baseline for deck item 3.

## 8. Risks

- Accuracy: 10 % drafter-only data cost -1.34 pt (line 13). 20 % can cost more. The eval must show it.
- Loops: the loop guard stops only short repeats (period 8 or less). Long paragraph loops can stay. Step A measures this.
- GPU: on 23 Nov 22:48 IST another process used 16.7 GB and 99 % of the praj GPU. Our rate goes down when the GPU is shared.
- praj is temporary access. The pull loop must keep friday up to date.

## 9. Code written (23 Nov 2026, IST)

User: "Yes, write the code". Nothing is pushed to praj. Nothing is launched.

| File | Change |
|---|---|
| scripts/dspark_speculation.py | New `dspark_generate`: the official DFlash loop (third_party/dflash/dflash/model.py) with DSpark proposals and the `admission=` hook. Verify block 8 (current token + 7 drafts). Greedy only. |
| scripts/dspark_model.py | `load_dspark_shared` moved here from free_rollout_compare.py (same code): DSpark uses the target embedding and lm_head, checked bit for bit. |
| scripts/free_rollout_compare.py | Imports `load_dspark_shared` from dspark_model.py. No other change. |
| scripts/dr_v1_collect.py | New `--drafter-kind dflash\|dspark` (default dflash). dspark: settings get `drafter_kind` and `block_size` 8; the drafter record gets the official source (repo, revision). dflash settings do not change (test). |
| scripts/dspark_rollout_parity.py | GPU check on 8 pilot prompts: new decoder (no hook, strict hook) = speculative_dspark, token for token. |
| configs/vd-v1/relax-ginf-k0-lg8.json | New rule S5: max_gap 1000, k_min 0, open budget, loop guard 8. |
| results/dflash10-rollouts/chain-praj.sh | New env `DRAFTER_KIND` (default dflash: commands byte for byte the same, checked on 4 settings). dspark: `--drafter-kind dspark`, DSpark sha256, smoke check for block 8, the DSpark tests in the preflight, `DR_R` required. |
| results/dspark-rollouts/ | smoke-praj.sh (parity, then 1 smoke per rule), sweep-praj.sh (step A), push-to-praj.sh, pull-from-praj.sh, README.md (launch commands). |
| tests/test_dspark_rollouts.py | 21 CPU tests (section 6 item 7). |

Tests (friday CPU): tests/test_dspark_rollouts.py 21 pass. Full suite: 585 passed, 1 skipped (the optional 2.8 GB load test).
What the tests show:
- `dspark_generate` with no hook equals plain greedy decoding of the target (oracle drafter and a real tiny DSpark).
- It makes the same rounds as `speculative_dspark` (the 20 Nov decoder).
- A strict hook equals no hook. FreeHook equals the 26c free-run decoder token for token.
- An open rule without a loop guard equals FreeHook. The loop guard stops a 7-draft block at the repeat.

Next steps (each needs the user's yes):
1. Push: `bash results/dspark-rollouts/push-to-praj.sh` (DRY=1 first).
2. Smoke on praj, about 30 min: parity check, then 2 prompts per rule (README section 3).
3. Sweep (step A), about 1.5 to 2 h.
