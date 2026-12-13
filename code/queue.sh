#!/bin/bash
cd /tmp/zta/code
while pgrep -f x1_indist.py > /dev/null; do sleep 10; done
python3 x6_transfer.py > /tmp/zta/x6.log 2>&1
python3 x2_loafo.py > /tmp/zta/x2.log 2>&1
python3 x7_closedloop.py > /tmp/zta/x7.log 2>&1
