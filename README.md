# Target Drift

Can we change the big model so that a frozen drafter guesses it better?

Big model (target): Qwen/Qwen3-4B, revision 1cfa9a7. Drafter: z-lab/Qwen3-4B-DFlash-b16,
revision b74e3a3 (DFlash block drafter, block 16: 15 guesses per block). The drafter is
frozen in all runs. Course project, Programming AI Accelerators (M26CS3.406),
IIIT Hyderabad, 2026.

- **Blog (project page): https://vipenl26.github.io/dflash-target-drift/** (source
  `site/index.html`; published from the `gh-pages` branch).
- **Slides:** [final evaluation, 4 December 2026](slides/3-final-evaluation.pptx). All three
  decks are in [`slides/`](slides/).
- **Final report:** [docs/final-report-2026-12-03.md](docs/final-report-2026-12-03.md).
- **All experiments, one entry per run:** [docs/experiment-catalog-2026-11-10.md](docs/experiment-catalog-2026-11-10.md).

## Key take-aways (final evaluation)

1. Changing the big model costs accuracy.
2. The accept rule is the cheapest speed, but it can change answers.
3. Check time per answer, not only accepted guesses.

## Two levers, drafter frozen

A small drafter guesses 15 tokens. The big model checks them in one pass. One wrong
guess ends the block. DFlash is x3.97 faster than the big model alone.

- **Lever A, change the big model.** The drafter leads the answers; the big model
  learns from them (about 10 % drafter-only tokens). LoRA in layers 34-35 (the
  "Eval 2 LoRA"), or a full finetune of all 36 layers. Strict check: the output is
  exactly what the trained model writes alone.
- **Lever B, change the check (delta-4).** At the first wrong guess, accept it if the
  big model nearly agrees (gap at most 4 nats). Only if 1 later guess agrees; at most
  2 per block; a budget per answer. Lossy: the output can change, so we measure
  accuracy on every run. Rule file: `configs/vd-v1/delta-4-k1-m2-ledger.json`.

Training data of the Eval 2 LoRA: 40,000 prompts (Nemotron Post-Training V2 +
CodeAlpaca: chat 44 %, STEM 25 %, math 17 %, code 14 %). The frozen DFlash drafter
writes each block; a wrong guess is kept if the big model's gap is at most 8 nats.
Answers cut at 2,048 tokens are dropped (34,106 kept). LoRA SFT on layers 34-35,
2 epochs. 44.8 M tokens, 10.3 % drafter-only tokens, 13-gram overlap check against
all 5 test sets.

## Results

RTX 3090, greedy. Accuracy: 2,240 problems (GSM8K, MATH-500, HumanEval, MBPP).
Speed: tokens per second, 160 prompts x 3 runs, GPU not shared. Reference: the
original big model with the strict DFlash check. Accuracy intervals are 95 % paired
bootstrap intervals; n.s. = not significant.

| System | Check | Tokens per check | Speed | Time per answer | Accuracy (points) |
|---|---|---:|---:|---:|---:|
| Original (DFlash reference) | strict | 6.77 | x1.000 | x1.000 | 85.18 % correct |
| Original | delta-4 (lossy) | x1.132 | **x1.097** | x0.934 | **-0.85** [-1.96, +0.31] |
| Eval 2 LoRA (drafter-led answers) | strict | x1.035 | x1.110 | x0.966 (n.s.) | -1.34 [-2.41, -0.31] |
| Eval 2 LoRA | delta-4 (lossy) | x1.161 | x1.185 | x0.861 | -2.90 [-4.15, -1.65] |
| Full finetune (all 36 layers) | strict | x1.034 | x1.054 | x0.902 | -3.35 [-4.78, -1.92] |
| Full finetune | delta-4 (lossy) | x1.155 | x1.194 | x0.807 | -5.36 [-6.88, -3.84] |

- **The accept rule is the cheapest speed:** x1.097 with the original big model, and
  the accuracy change is not significant.
- **Speed partly from length:** the Eval 2 LoRA's answers are 7.3 % longer, so time
  per answer falls only 3.4 % (not significant).
- **The accuracy loss is real:** for both trained models the interval is below 0.
  Training toward the drafter also changes the model's own choices, and some changes
  break answers.

### DSpark: a second official drafter (DeepSeek, block 7)

- Free runs, the drafter writes alone (256 prompts): loops in 41 % of answers, against
  93 % for DFlash (67 % at block 7). Better text, but 4 in 10 still loop.
- Training data with more drafter tokens (10-80 %): correct fell from 20 to 13 of 32
  already at 10 %; a 4-nat gap limit keeps 21 of 32 but only about 10 % share.
- LoRA on 40,000 gap-4 rollouts, extra weight on drafter tokens: -1.43 and -2.05
  points; tokens per check x1.015 and x1.000.
- Accept rule at decode time (gap at most 4 nats, no training): x1.236 speed against
  strict DFlash, accuracy +0.09 points [-1.03, +1.25]. But much of the gain is chat
  (MT-Bench x1.60, not graded), MATH-500 is slower (x0.93), and it missed the bar set
  before the run.
- Official DeepSeek checkpoint, not trained by us. Alone with the strict check: x0.97
  the speed of DFlash (n.s.).

### Why the gains are small

Original DFlash drafter, full test sets.

- 11 % of wrong guesses are close calls. Most are clearly wrong.
- 21 % of guesses at the start of a word miss: the hardest spot.
- 53 fragile prompts flip with any small change. Many of the rule's losses are here.
- 87 % of answers broken by the full finetune have wrong logic, not wrong format.

### Future scope

- Draft trees: speed with no accuracy risk (plan, not run:
  `docs/draft-tree-probe-plan-2026-12-02.md`).
- Code-aware rule for HumanEval.
- Grade chat and test sampling.

## Weights

Hugging Face: [`vipenl26/dflash-target-drift`](https://huggingface.co/vipenl26/dflash-target-drift)
(public). LoRA adapters for Qwen3-4B (rank 64, alpha 128, all linear modules of
layers 34 and 35, 7.34 M parameters). The DFlash drafter is unchanged; the repository
has no drafter weights. The full finetune (all 36 layers) is not uploaded.

| Folder | What |
|---|---|
| `g8k0-sft` | the Eval 2 LoRA: SFT, 2 epochs, on 34,106 drafter-led answers (gap at most 8 nats) |
| `dspark-g4-w1`, `dspark-g4-w3` | DSpark LoRAs: SFT on 40,000 gap-4 DSpark rollouts, weight 1 and 3 on drafter-only tokens |
| `guarded-rl-main`, `guarded-rl-lam0`, `eval/` | a later run (30 November to 2 December 2026) that is not in the final slides; see the final report |

```python
from transformers import AutoModelForCausalLM
from peft import PeftModel
base = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-4B", revision="1cfa9a7208912126459214e8b04321603b3df60c", torch_dtype="bfloat16")
model = PeftModel.from_pretrained(base, "vipenl26/dflash-target-drift", subfolder="g8k0-sft")
model = model.merge_and_unload()  # use as the big model (target) of DFlash
```

## Repository layout

| Path | Content |
|---|---|
| `slides/` | the three course presentations as .pptx: proposal (28 Sep), mid evaluation (23 Nov), final evaluation (4 Dec). See `slides/README.md`. |
| `site/` | the blog page (`site/index.html`). |
| `docs/` | final report, experiment catalog, plans and reports of each line. `docs/readme-history-2026-11-23.md` is the old README (setup notes of lines 1 to 6). |
| `scripts/` | all code: training (`d5_target_stream_sft.py`, `train_lora.py`, ...), decoding and rules (`vd_v1_*.py`, `dspark_*.py`), evaluation (`vd_v1_fullset.py`, `vd_v1_fullset_grade.py`, `ov_b2_speed.py`), reports. |
| `tests/` | CPU tests (`pytest tests`: 769 passed, 1 skipped on 3 Dec 2026). |
| `configs/` | run configurations; `configs/model-sources.json` pins the model revisions; `configs/vd-v1/` holds the check rules (for example `delta-4-k1-m2-ledger.json`). |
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

## Repeat the runs of the final slides

- Data rule sweep (256 prompts): `results/dflash5-free/rule-sweep.md`.
- Eval 2 LoRA training: `results/d5-target-sft/` (`queue-g8k0.sh`, script
  `scripts/d5_target_stream_sft.py`).
- Eval 2 LoRA on the 3090, strict check: `results/d5g8k0-3090/chain-d5g8k0-3090.sh`.
- Eval 2 LoRA and the original big model with delta-4:
  `results/d5g8k0-relax-3090/chain-d5g8k0-relax-3090.sh`.
- Full finetune on the 3090, strict and delta-4: `results/f1-3090/chain-f1-3090.sh`.
- DSpark: free runs `results/dspark-free-compare/`, data ladder `results/dspark-ladder/`,
  LoRA training `results/dspark-g4-sft/`, LoRA evaluation `results/dspark-g4-3090/`,
  accept rule `results/dspark-relax-3090/`.
- Analysis: `docs/failure-analysis-2026-11-17.md`, `results/failure-analysis/`,
  `results/miss-types/`.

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
