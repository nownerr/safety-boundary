#!/bin/bash
# Item-2 orchestration: wait for local COCO-C synthesis, package, upload,
# server-side verify, D10 idle check, launch r7 evaluation. Unattended-safe:
# idempotent (skips upload if remote already complete), network-failure aware
# (sb-server-access class-A/C semantics), never touches files outside our dir.
set -u
SBL="C:/Users/[local-user]/AppData/Local/Temp/sb-server-access-src/scripts/sb_login.sh"
SRC=/d/LabData/COCO/cocop_val500
LOG="/d/Nutstore/8. 研究内容/人工智能安全性分析/安全边界确定/04_结果分析/cocop_orchestrate.log"
RBASE=/media/public/safety_boundary_sb

say(){ echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

say "ORCH START: waiting for synth completion (max ~45min)"
for i in $(seq 1 180); do
  if grep -q "COCOP-SYNTHESIS-V2-DONE" "/d/Nutstore/8. 研究内容/人工智能安全性分析/安全边界确定/04_结果分析/cocop_synth_v2.log" 2>/dev/null; then break; fi
  sleep 15
done
if ! grep -q "COCOP-SYNTHESIS-V2-DONE" "/d/Nutstore/8. 研究内容/人工智能安全性分析/安全边界确定/04_结果分析/cocop_synth_v2.log" 2>/dev/null; then
  say "SYNTH-INCOMPLETE: r2c-style failure; ABORT"; exit 2
fi
NF=$(find "$SRC" -type f | wc -l)
say "SYNTH DONE: $NF local files (expect 500*16+500+2 = 8502ish)"

# remote completion check (idempotent)
RC=$(bash "$SBL" "ls /media/public/safety_boundary_sb/cocop_val500/images.gaussian_noise.s1 2>/dev/null | wc -l")
say "REMOTE s1 gn files already: $RC"
if [ "${RC:-0}" -ge 500 ]; then say "REMOTE COMPLETE, SKIP UPLOAD"; else
  cd /d/LabData/COCO
  tar czf cocop.tar.gz -C cocop_val500 . 2>>"$LOG"
  SZ=$(stat -c %s cocop.tar.gz)
  say "PACKED: $SZ bytes"
  bash "$SBL" "mkdir -p $RBASE/cocop_val500" >>"$LOG" 2>&1
  bash "$SBL" --put "D:/LabData/COCO/cocop.tar.gz" "$RBASE/cocop.tar.gz" >>"$LOG" 2>&1 && say "UPLOADED"
  bash "$SBL" "cd $RBASE && tar xzf cocop.tar.gz -C cocop_val500 && rm cocop.tar.gz && find cocop_val500 -type f | wc -l" >>"$LOG" 2>&1 && say "REMOTE EXTRACTED"
  rm -f cocop.tar.gz
fi
bash "$SBL" "cd $RBASE && for d in images.clean images.gaussian_noise.s5 images.brightness.s1; do printf '%s: ' \$d; ls cocop_val500/\$d 2>/dev/null | wc -l; done; ls cocop_val500/labels.val | wc -l; head -3 cocop_val500/data.yaml" >>"$LOG" 2>&1

# D10 idle check + launch r7 eval
bash "$SBL" "cd $RBASE
echo '== D10 pre-launch =='
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
B0=\$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)
B1=\$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1)
if [ \"\$B0\" -lt 500 ]; then K=0; elif [ \"\$B1\" -lt 500 ]; then K=1; else echo 'BOTH_BUSY_WAIT'; exit 3; fi
CUDA_VISIBLE_DEVICES=\$K nohup venv/bin/python pipes/r7_cocop_envelope.py > r7_run.log 2>&1 &
echo R7_PID \$!" >>"$LOG" 2>&1
say "R7 LAUNCH DISPATCHED (check r7_run.log on server)"

# wait for r7 (max 35min)
for i in $(seq 1 140); do
  done_flag=$(bash "$SBL" "grep -c 'WROTE r7_summary' $RBASE/r7_run.log 2>/dev/null || echo 0" 2>/dev/null | tr -d '[:space:]')
  if [ "${done_flag:-0}" -ge 1 ]; then say "R7 COMPLETE"; break; fi
  alive=$(bash "$SBL" "ps aux | grep -F r7_cocop | grep -v grep | wc -l" 2>/dev/null | tr -d '[:space:]')
  if [ "${alive:-1}" -eq 0 ] && [ "$i" -gt 10 ]; then say "R7 PROC GONE check log"; break; fi
  sleep 15
done
bash "$SBL" --get "$RBASE/r7_summary.json" "D:/LabData/r7_summary.json" >>"$LOG" 2>&1 && say "R7 SUMMARY FETCHED"
say "ORCH END"
