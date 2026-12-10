#!/usr/bin/env bash
# 데이터 준비 -> 실험 -> 그래프까지 한 번에 실행
set -e
cd "$(dirname "$0")"
python scripts/download_data.py
mkdir -p results
CMD="python -m src.experiment --data-dir data/ml-1m --out results --seeds 5"
echo "\$ $CMD" > results/run_log.txt
$CMD 2>&1 | tee -a results/run_log.txt
python -m src.analysis --data-dir data/ml-1m --results results
python -m src.plots --results results --out report/figures
