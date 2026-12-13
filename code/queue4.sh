#!/bin/bash
cd /tmp/zta/code
python3 x6_transfer.py > /tmp/zta/x6.log 2>&1
python3 x2_loafo.py > /tmp/zta/x2.log 2>&1
python3 x7_closedloop.py > /tmp/zta/x7.log 2>&1
python3 x8_shap.py > /tmp/zta/x8.log 2>&1
python3 x3b_evasion_block.py > /tmp/zta/x3b.log 2>&1
python3 x1_indist.py > /tmp/zta/x1b.log 2>&1
