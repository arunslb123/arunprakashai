#!/bin/bash
# Runs the other tests one after the other, once the first one is done.
G=/content/gpu
until grep -q "FIRST DONE" $G/notes/run.log; do sleep 10; done
cd $G/forecast; bash setup.sh > setup.log 2>&1; python -u run.py > log.txt 2>&1
cd $G/cache; bash setup.sh > setup.log 2>&1; python run.py --tiny > tiny.log 2>&1; python run.py > run.log 2>&1
cd $G/notes; python run.py --minutes 105 > run4.log 2>&1
echo "QUEUE DONE" >> $G/notes/run4.log
