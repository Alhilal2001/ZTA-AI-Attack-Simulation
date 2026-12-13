#!/bin/bash
cd /tmp/zta/code
while pgrep -f queue.sh > /dev/null; do sleep 20; done
python3 x8_shap.py > /tmp/zta/x8.log 2>&1
python3 x1_indist.py > /tmp/zta/x1b.log 2>&1
python3 x3b_evasion_block.py > /tmp/zta/x3b.log 2>&1
