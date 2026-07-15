# XAHE: Explainable AI-Governed Adaptive Hyperchaotic Encryption

This repository contains the reproducibility package for the manuscript:

**Explainable AI-Governed Adaptive Hyperchaotic Encryption for Secure Wireless Multimedia Communications with Reproducible Cryptanalytic Screening**

## What this package provides

- `src/xahe_colab_final.py`: full experimental script.
- `notebooks/XAHE_Colab_Final.ipynb`: Colab notebook for running the experiments.
- `benchmark_outputs/`: CSV outputs from the 512 x 512, 10-run benchmark used in the manuscript.
- `figures/`: manuscript figures and generated result plots.
- `requirements.txt`: Python dependencies.

## Important integrity note

Only values generated in `benchmark_outputs/tables/*.csv` should be reported as completed results. The current benchmark uses four standard demo images (Camera, Astronaut, Coins, Moon) resized to 512 x 512 and evaluated across 10 independent runs.

The code implements **NIST-style core randomness screening**, not the official complete NIST SP 800-22 STS. If the manuscript later claims full official NIST testing, the official NIST STS must be run separately and its p-values must replace the screening table.

## Quick local or Colab run

```bash
pip install -r requirements.txt
python src/xahe_colab_final.py --demo --image_size 128 --runs 1 --output_dir xahe_smoke_test --run_ablation --run_wireless
```

## Reproduce the manuscript benchmark

```bash
python src/xahe_colab_final.py \
  --demo \
  --image_size 512 \
  --runs 10 \
  --output_dir XAHE_outputs_v22_demo512 \
  --run_ablation \
  --run_wireless
```

## Run on your own dataset

Use a folder containing images:

```bash
python src/xahe_colab_final.py \
  --input_dir /path/to/your/images \
  --image_size 512 \
  --runs 10 \
  --output_dir XAHE_real_outputs \
  --run_ablation \
  --run_wireless
```

For AI cryptanalysis, use class folders and enable `--run_ai`:

```bash
python src/xahe_colab_final.py \
  --input_dir /path/to/class_folders \
  --image_size 256 \
  --runs 3 \
  --output_dir XAHE_ai_outputs \
  --run_ai \
  --ai_epochs 5
```

## Main output files

- `main_security_metrics.csv`
- `manuscript_summary_mean_std.csv`
- `nist_core_results.csv`
- `ablation_results.csv`
- `wireless_robustness_results.csv`
- `ai_cryptanalysis_results.csv` if `--run_ai` is enabled

## Kaggle upload

For Kaggle Dataset upload, include this repository folder and use `kaggle/dataset-metadata.json` as a starting metadata file. For Kaggle Notebook execution, open `notebooks/XAHE_Colab_Final.ipynb` or copy the commands above into a Kaggle notebook.

## Citation

Use the `CITATION.cff` file once author names, final title, and repository URL are confirmed.
