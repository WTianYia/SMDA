# SMDA Experimental Source Code

This repository contains the source code for the SMDA paper experiments. Large datasets, trained checkpoints, raw result files, plots, IDE settings, and local cache files are intentionally excluded from GitHub.

## Repository layout

| Directory | Experiment |
| --- | --- |
| `exp1_CFAIR-100_RESNET-34` | CIFAR-100 with ResNet-34 |
| `exp2_CFAIR-100_VGG-13` | CIFAR-100 with VGG-13 |
| `exp3_Tiny-ImageNet_ MobileNetV3-Large` | Tiny-ImageNet with MobileNetV3-Large |
| `exp4_PTB_LSTM` | Penn Treebank with LSTM |
| `exp5_xiaorong` | SMDA memory schedule ablation |

Each experiment keeps the same structure:

```text
analysis/      scripts for summarizing result JSON files
optimizers/    optimizer implementations
training/      training entry points
```

## Environment

Conda is recommended:

```bash
conda env create -f environment.yml
conda activate smda
```

If PyTorch needs a CUDA-specific build, install the matching PyTorch package from the official PyTorch selector before running GPU experiments.

## Running experiments

Run commands from the corresponding experiment directory. Examples:

```bash
cd exp1_CFAIR-100_RESNET-34
python training/run_selected_algorithms.py
```

```bash
cd exp4_PTB_LSTM
python training/run_selected_algorithms.py
```

For full algorithm sweeps:

```bash
python training/run_all_algorithms.py
```

The scripts write downloaded datasets to `data/` and generated outputs to `results/`. These folders are ignored by Git.

## Notes

- CIFAR experiments can download datasets automatically through `torchvision`.
- Tiny-ImageNet is not bundled in this repository and should be prepared under the experiment `data/` directory before running.
- PTB data is downloaded/prepared by the PTB experiment script when enabled by its settings.
- Checkpoints and raw result artifacts were removed from the public source repository to keep the repository lightweight and avoid GitHub file-size limits.
