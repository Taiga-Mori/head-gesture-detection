#!/bin/bash
# Usage: launch.sh HOST GPU RUN_NAME [train args...]  -> detached training, log in work/logs/train_RUN_NAME.log
HOST=$1; GPU=$2; NAME=$3; shift 3
ssh -f "$HOST" "cd /n/work6/mori/head-gesture-detection && CUDA_VISIBLE_DEVICES=$GPU setsid nohup .venv/bin/python -m noddet.train --out work/runs/$NAME $* > work/logs/train_$NAME.log 2>&1 < /dev/null &"
