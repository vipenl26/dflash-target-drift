#!/bin/bash
# e8-g8k0: copy the code, the inputs and the two adapters to praj (flowday). Friday holds the master copy.
# The pattern of results/gp2-opening-probe/push-to-praj.sh.
#   DRY=1 bash results/e8-g8k0/push-to-praj.sh   -> lists the files that would change (checksums); copies nothing
#   bash results/e8-g8k0/push-to-praj.sh         -> copies, then checks the sha256 of each copied file on praj
# Destinations (R=/data/group_ravi/users/pratyush.jena/misc/flowday):
#   code, configs, vendored decoder, block caches, reference hashes -> $R/target-drift/...   (list: SHA256SUMS)
#   g8k0 adapter (final files only, no ckpt-* folders)             -> $R/models/target-drift/d5-target-sft/g8k0/
#   zero adapter (LoRA B = 0, layers 34/35; the control of the block replay)
#     from models/target-drift/mdpd-v1-full-s17-r01/base-zero-adapter -> $R/models/target-drift/e8-g8k0/zero-l3435/
#   eval prompt caches dflash-cache/<set>.{jsonl,revision}, dataset-manifest.json -> $R/data/target-drift/
# The script writes results/e8-g8k0/SHA256SUMS (paths relative to $R/target-drift) and results/e8-g8k0/INPUTS.SHA256
# (paths relative to $R; it also lists the praj target weights, which must equal the friday ones). The chain
# preflight checks both files.
set -e
R=/data/group_ravi/users/pratyush.jena/misc/flowday
T=$R/target-drift
V=/home/vipen/Documents/viplol
L=$V/target-drift
LOCAL_DATA=$V/data/target-drift
G8=$V/models/target-drift/d5-target-sft/g8k0
ZERO_SRC=$V/models/target-drift/mdpd-v1-full-s17-r01/base-zero-adapter
O=results/e8-g8k0
cd $L
OPT="-a -i --checksum"
[ "${DRY:-0}" = 1 ] && OPT="$OPT -n" && echo "DRY RUN: nothing is copied"
# The two GPU scripts and their local imports (block_replay -> common, levers, levers_train -> mdpd_checks; vd_v1_fullset
# -> admission -> code_grading, vd_v1_admission_position -> vd_v1_fullset_grade, vd_v1_correctness, answer_grading),
# and the tests that the preflight runs (test_block_replay, test_vd_v1_fullset -> test_levers, speculation).
SCRIPTS="scripts/block_replay.py scripts/vd_v1_fullset.py scripts/common.py scripts/workspace_paths.py scripts/levers.py
  scripts/levers_train.py scripts/mdpd_checks.py scripts/speculation.py scripts/admission.py scripts/code_grading.py
  scripts/vd_v1_admission_position.py scripts/vd_v1_fullset_grade.py scripts/vd_v1_correctness.py scripts/answer_grading.py"
TESTS="tests/test_block_replay.py tests/test_vd_v1_fullset.py tests/test_levers.py"
RULES="configs/vd-v1/strict.json"
CONFIGS="configs/dflash-source.json configs/model-sources.json"
VENDOR="third_party/dflash/.gitignore third_party/dflash/LICENSE third_party/dflash/README.md third_party/dflash/pyproject.toml
  third_party/dflash/dflash/__init__.py third_party/dflash/dflash/benchmark.py third_party/dflash/dflash/model.py
  third_party/dflash/dflash/model_mlx.py"
CACHES="results/levers-v1/block-replay/cache-dflash-32.json results/levers-v1/block-replay/cache-dev-x.json"
REFS="results/dflash-baseline-praj/gsm8k.json results/dflash-baseline-praj/math500.json
  results/dflash-baseline-praj/humaneval.json results/dflash-baseline-praj/mbpp.json"
CHAIN="$O/chain-praj.sh $O/run-gpu-locked.sh $O/run-both-praj.sh"
G8_FILES="adapter_config.json adapter_model.safetensors training-record.json README.md"
ZERO_FILES="adapter_config.json adapter_model.safetensors README.md"
SETS="gsm8k math500 humaneval mbpp"

sha256sum $SCRIPTS $TESTS $RULES $CONFIGS $VENDOR $CACHES $REFS $CHAIN > $O/SHA256SUMS
{
  for F in $G8_FILES; do echo "$(sha256sum $G8/$F | cut -d' ' -f1)  models/target-drift/d5-target-sft/g8k0/$F"; done
  for F in $ZERO_FILES; do echo "$(sha256sum $ZERO_SRC/$F | cut -d' ' -f1)  models/target-drift/e8-g8k0/zero-l3435/$F"; done
  for S in $SETS; do
    for X in jsonl revision; do echo "$(sha256sum $LOCAL_DATA/dflash-cache/$S.$X | cut -d' ' -f1)  data/target-drift/dflash-cache/$S.$X"; done
  done
  echo "$(sha256sum $LOCAL_DATA/dataset-manifest.json | cut -d' ' -f1)  data/target-drift/dataset-manifest.json"
  for F in $(cd $V/models/Qwen3-4B && ls *.safetensors config.json tokenizer.json); do
    echo "$(sha256sum $V/models/Qwen3-4B/$F | cut -d' ' -f1)  models/Qwen3-4B/$F"
  done
  echo "$(sha256sum $V/models/Qwen3-4B-DFlash-b16/model.safetensors | cut -d' ' -f1)  models/Qwen3-4B-DFlash-b16/model.safetensors"
} > $O/INPUTS.SHA256

[ "${DRY:-0}" = 1 ] || ssh praj "mkdir -p $T/scripts $T/tests $T/configs/vd-v1 $T/third_party/dflash/dflash \
  $T/results/levers-v1/block-replay $T/results/dflash-baseline-praj $T/$O $R/models/target-drift/d5-target-sft/g8k0 \
  $R/models/target-drift/e8-g8k0/zero-l3435 $R/data/target-drift/dflash-cache $R/logs/e8-g8k0"
rsync $OPT $SCRIPTS praj:$T/scripts/
rsync $OPT $TESTS praj:$T/tests/
rsync $OPT $RULES praj:$T/configs/vd-v1/
rsync $OPT $CONFIGS praj:$T/configs/
rsync $OPT -R $VENDOR praj:$T/
rsync $OPT $CACHES praj:$T/results/levers-v1/block-replay/
rsync $OPT $REFS praj:$T/results/dflash-baseline-praj/
rsync $OPT $CHAIN $O/README.md $O/SHA256SUMS $O/INPUTS.SHA256 praj:$T/$O/
rsync $OPT $(for F in $G8_FILES; do echo $G8/$F; done) praj:$R/models/target-drift/d5-target-sft/g8k0/
rsync $OPT $(for F in $ZERO_FILES; do echo $ZERO_SRC/$F; done) praj:$R/models/target-drift/e8-g8k0/zero-l3435/
rsync $OPT $(for S in $SETS; do echo $LOCAL_DATA/dflash-cache/$S.jsonl $LOCAL_DATA/dflash-cache/$S.revision; done) \
  praj:$R/data/target-drift/dflash-cache/
rsync $OPT $LOCAL_DATA/dataset-manifest.json praj:$R/data/target-drift/
if [ "${DRY:-0}" != 1 ]; then
  # Check the copies (read only on praj).
  ssh praj "cd $T && sha256sum --quiet -c $O/SHA256SUMS" && echo "code: $(wc -l < $O/SHA256SUMS) files match SHA256SUMS on praj"
  ssh praj "cd $R && sha256sum --quiet -c target-drift/$O/INPUTS.SHA256" && \
    echo "models and data: $(wc -l < $O/INPUTS.SHA256) files match INPUTS.SHA256 on praj"
fi
echo "pushed $(TZ=Asia/Kolkata date '+%F %T IST')"
