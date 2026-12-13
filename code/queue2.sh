#!/bin/bash
cd /tmp/zta/code
while [ ! -f /tmp/zta/results/preds/2017_random_5_xgb.npz ]; do sleep 20; done
sleep 5
python3 x4_policy.py > /tmp/zta/x4.log 2>&1
python3 x3_evasion.py > /tmp/zta/x3.log 2>&1
python3 x5_extra.py > /tmp/zta/x5.log 2>&1
