#!/bin/bash
# vd-v1, first GPU step on praj: the admission hook inside the official DFlash evaluator.
# Strict baseline for the same prompts: results/dflash-baseline-praj (already on praj).
# Usage on praj:  bash $R/target-drift/results/vd-v1/chain-d0-online-praj.sh
R=/data/group_ravi/users/pratyush.jena/misc/flowdrift
cd $R/target-drift
LOG=$R/logs/vd-v1-chain.log
echo "chain start $(date -u)" >> $LOG
# 1. Smoke: 2 GSM8K prompts with the hook active (about 2 minutes). Stops the chain if the hook fails.
$R/run703.sh $R/logs/vd-v1-smoke.log scripts/run_dflash_baseline.py --datasets gsm8k --samples 2 \
    --admission configs/vd-v1/delta-2-k1-m2-ledger.json --output-dir results/dflash-vd-v1-smoke
S=$?; echo "smoke exit $S $(date -u)" >> $LOG; [ $S -ne 0 ] && exit $S
# 2. Three fixed rules on the 5 x 32 official prompts (about 15 to 20 minutes each).
for RULE in delta-2-k1-m2-ledger delta-4-k1-m2-ledger delta-1-k0; do
  $R/run703.sh $R/logs/vd-v1-$RULE.log scripts/run_dflash_baseline.py --reference-dir results/dflash-baseline-praj \
      --admission configs/vd-v1/$RULE.json --output-dir results/dflash-vd-v1-$RULE
  echo "$RULE exit $? $(date -u)" >> $LOG
  $R/run703.sh $R/logs/vd-v1-compare-$RULE.log scripts/compare_acceptance.py --baseline-dir results/dflash-baseline-praj \
      --adapted-dir results/dflash-vd-v1-$RULE --output results/vd-v1/compare-$RULE-vs-strict.json
  echo "compare $RULE exit $? $(date -u)" >> $LOG
done
echo "chain end $(date -u)" >> $LOG
