# Target Drift

Make speculative decoding faster by training the **target** model, with the
drafter kept frozen. Target Qwen/Qwen3-4B, drafter z-lab/Qwen3-4B-DFlash-b16
(DFlash block drafter, 15 guesses per block). Course project (M26CS3.406),
10 October to 3 December 2026.

**Blog (project page): https://vipenl26.github.io/dflash-target-drift/** (source `site/index.html`;
published from the `gh-pages` branch, which holds only that page).
**Final report: [docs/final-report-2026-12-03.md](docs/final-report-2026-12-03.md)**
(results, method, lessons learned, release, and the 10-slide outline for the
final evaluation).
**All experiments, one entry per run: [docs/experiment-catalog-2026-11-10.md](docs/experiment-catalog-2026-11-10.md)**
(sections 1 to 32, 10 October to 3 December 2026).

## Result

Guarded-RL LoRA on the target (line 16), pinned DFlash drafter, RTX 3090,
2,240 graded problems (GSM8K, MATH-500, HumanEval, MBPP) and 160 timed prompts
(3 passes, exclusive GPU). Reference: strict DFlash with the original target.

| System | Throughput | Wall time per answer | Tokens per round | Accuracy change |
|---|---:|---:|---:|---:|
| Guarded-RL target, strict rule (lossless) | x1.039 [1.005, 1.075] | -6.3 % | x1.030 [1.021, 1.039] | +0.18 pt [-0.89, +1.21] |
| Guarded-RL target + delta-4 rule (lossy) | x1.159 [1.111, 1.209] | -14.7 % | x1.148 | -0.40 pt [-1.52, +0.71] |
| Original target + delta-4 rule | x1.097 | - | x1.132 | -0.85 pt [-1.96, +0.31] |

Both guarded-RL rows passed rules that were written before the runs. The lam = 0
control shows that the draftability term of the reward adds x1.010 [1.0002, 1.020];
the rest of the gain comes from the SFT start adapter (line 13), which the RL keeps
while it wins back +1.52 accuracy points. Weak set: HumanEval (-3 to -5 points, not
significant). See the final report, section 3.

## Weights

Hugging Face: `vipenl26/dflash-target-drift` (private). Target LoRA adapters
(rank 64, layers 34 and 35, all linear modules), base `Qwen/Qwen3-4B` revision
1cfa9a7. No drafter weights.

| Folder | What |
|---|---|
| `guarded-rl-main` | final result: guarded RL, step 300 |
| `guarded-rl-lam0` | control: same RL, reward = correct only |
| `g8k0-sft` | line 13 SFT on drafter-led rollouts (start of the RL) |
| `dspark-g4-w1`, `dspark-g4-w3` | line 15 SFT on DSpark rollouts (failed) |

```python
from transformers import AutoModelForCausalLM
from peft import PeftModel
base = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-4B", revision="1cfa9a7208912126459214e8b04321603b3df60c", torch_dtype="bfloat16")
model = PeftModel.from_pretrained(base, "vipenl26/dflash-target-drift", subfolder="guarded-rl-main")
model = model.merge_and_unload()
```

## Repository layout

| Path | Content |
|---|---|
| `slides/` | the three course presentations as .pptx: proposal (28 Sep), mid evaluation (23 Nov), final evaluation (4 Dec). See `slides/README.md`. |
| `docs/` | final report, experiment catalog, plans and reports of each line. `docs/readme-history-2026-11-23.md` is the old README (setup notes of lines 1 to 6). |
| `scripts/` | all code: training (`guarded_rl.py`, `d5_target_stream_sft.py`, `train_lora.py`, ...), decoding and rules (`vd_v1_*.py`, `dspark_*.py`), evaluation (`vd_v1_fullset.py`, `vd_v1_fullset_grade.py`, `ov_b2_speed.py`), reports. |
| `tests/` | CPU tests (`pytest tests`: 769 passed, 1 skipped on 3 Dec 2026). |
| `configs/` | run configurations; `configs/model-sources.json` pins the model revisions; `configs/vd-v1/` holds the verification rules (for example `delta-4-k1-m2-ledger.json`). |
| `results/<run>/` | runner scripts, reports (`report.md`), summaries (`summary.json`) and small result tables of each run. Raw outputs (JSONL) are not in git; they stay on friday. |
| `third_party/dflash` | official DFlash code at commit 94e4abc (evaluator and decoder). |
| `third_party/deepspec` | official DeepSpec code at commit 005e03b (MIT), for the DSpark drafter. |
| `research/` | literature survey and bibliography (12 Oct). |
| `AGENTS.md` | working rules of the project (paths, machines, hard rule: drafter frozen). |

## Setup

```bash
conda activate viplol            # Python 3.12, torch 2.6.0+cu124
pip install -r requirements.txt  # transformers 4.57.6, peft 0.18.1
HF_HUB_DISABLE_XET=1 python scripts/download_models.py   # pinned target and drafter
python scripts/prepare_data.py
pytest -q tests
```

Paths (from `AGENTS.md`): models in `/home/vipen/Documents/viplol/models`, data in
`/home/vipen/Documents/viplol/data/target-drift`. Many runner scripts use these
absolute paths; change them for another machine.

## Repeat the main runs

- Guarded-RL training: `results/guarded-rl-v1/README.md`
  (`SMOKE=1 bash results/guarded-rl-v1/run-friday.sh` for a 2-step smoke run,
  `bash results/guarded-rl-v1/run-friday.sh` for the full 300 steps).
- 3090 evaluation, strict rule: `results/grl-3090/chain-grl-3090.sh` (smoke, full
  set of 2,240 problems, GPU gate, 3-pass speed, report).
- 3090 evaluation, delta-4 rule: `results/grl-relax-3090/chain-grl-relax-3090.sh`.
- lam = 0 control: `results/grl-lam0-3090/` and `scripts/grl_compare_arms.py`.

Speed results are valid only from an exclusive GPU window (no other GPU process).
The chain scripts wait for one and record contaminated calls.

## History

The project tried 16 lines of work. The catalog (section 14) has the summary table
and section 15 lists what is established. Earlier handoff reports:
[25 Oct](docs/target-drift-report-2026-10-25.md),
[22 Oct](docs/levers-v1-report-2026-10-22.md),
[29 Oct overnight batch](docs/overnight-2026-10-29-report.md),
[mid-evaluation material, 20 Nov](docs/mid-eval-material-2026-11-20.md),
[failure analysis, 17 Nov](docs/failure-analysis-2026-11-17.md).
