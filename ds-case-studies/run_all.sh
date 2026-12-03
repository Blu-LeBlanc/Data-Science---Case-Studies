#!/usr/bin/env bash
# Regenerates all data and runs all four solutions. Usage: bash run_all.sh
set -e
for d in 01_launch_evaluation 02_root_cause_analysis 03_opportunity_sizing 04_target_and_uplift; do
  echo; echo "##################  $d  ##################"
  (cd "$d" && python3 generate_data.py && python3 solution.py > output.txt && echo "-> wrote $d/output.txt and figures/")
done
