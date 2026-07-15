#!/usr/bin/env bash
set -e
pip install -r requirements.txt
python src/xahe_colab_final.py --demo --image_size 512 --runs 10 --output_dir XAHE_outputs_v22_demo512 --run_ablation --run_wireless
