#!/usr/bin/env bash
# draft-start-v1 stages 0-2 on friday (RTX 3090). Approved by the user on 2026-12-02.
# A crash stops the chain. A parity rule miss (exit 4) is recorded and the chain goes on.
set -u
cd /home/vipen/Documents/viplol/target-drift
PY=/home/vipen/.conda/envs/viplol/bin/python
L=logs/draft-start-v1
mkdir -p "$L" results/draft-start-v1
stamp() { TZ=Asia/Kolkata date '+%Y-%m-%d %H:%M:%S IST'; }
for S in smoke main; do
  echo "[$(stamp)] $S: generate" >> "$L/chain.log"
  $PY scripts/draft_start_collect.py generate --set $S >> "$L/generate-$S.log" 2>&1 || { echo "[$(stamp)] $S generate FAILED ($?)" >> "$L/chain.log"; exit 1; }
  echo "[$(stamp)] $S: table" >> "$L/chain.log"
  $PY scripts/draft_start_collect.py table --set $S >> "$L/table-$S.log" 2>&1 || { echo "[$(stamp)] $S table FAILED ($?)" >> "$L/chain.log"; exit 1; }
  $PY scripts/draft_start_collect.py parity --set $S >> "$L/parity-$S.log" 2>&1
  echo "[$(stamp)] $S: parity exit $?" >> "$L/chain.log"
  $PY scripts/draft_start_oracle.py --set $S >> "$L/oracle-$S.log" 2>&1
  echo "[$(stamp)] $S: oracle exit $?" >> "$L/chain.log"
done
echo "[$(stamp)] chain done" >> "$L/chain.log"
