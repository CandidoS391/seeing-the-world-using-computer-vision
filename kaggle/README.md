# Kaggle Experiments

This directory contains Kaggle execution notebooks for GPU-accelerated
training, evaluation, and experimentation on the CIFAR-10 dataset.

The notebooks utilize the existing implementations in the
[`src/`](../src/) directory and experimental pipelines established in
[`notebooks/`](../notebooks/).

## Objectives

- Verify compatibility with GPU-accelerated computing environments.
- Conduct full-scale training of convolutional neural networks.
- Compare classification performance across different CNN architectures.
- Investigate the effects of data augmentation.
- Examine learned visual representations through Grad-CAM.
- Maintain reproducible experimental configurations and results.

## Experiments

| Notebook | Description |
|---|---|
| `00_gpu_integration.ipynb` | Verify repository integration, CUDA availability, dependencies, and baseline training. |

Additional notebooks will be introduced as experiments are conducted.

## Development Workflow

This project utilizes two primary computational environments:

- **GitHub Codespaces** — Source code development, unit testing, debugging, and bounded CPU experiments.
- **Kaggle** — GPU-accelerated training, full-scale experimentation, and model evaluation.

GitHub serves as the central version control platform for both environments.

## Environment Setup

Enable internet access and select an available GPU accelerator in the
Kaggle notebook settings.

Clone the repository into the Kaggle working environment:

```python
!git clone https://github.com/CandidoS391/seeing-the-world-using-computer-vision.git
```

Navigate to the repository root:

```python
%cd /kaggle/working/seeing-the-world-using-computer-vision
```

Verify GPU availability:

```python
import torch

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("CUDA version:", torch.version.cuda)
```

The repository's `requirements.txt` is configured for CPU-based
development in GitHub Codespaces. Kaggle experiments should retain
compatible GPU-enabled PyTorch and Torchvision installations.

## Experimental Artifacts

Training experiments generate individual run directories containing
the following artifacts, depending on the configuration:

```text
runs/
└── cnn-run-<timestamp>-<uuid>/
    ├── config.json
    ├── history.csv
    ├── summary.json
    ├── best.pt
    └── latest.pt
```

| Artifact | Description |
|---|---|
| `config.json` | Experimental configuration, hyperparameters, and environment information. |
| `history.csv` | Per-epoch training and validation metrics. |
| `summary.json` | Final evaluation metrics and experiment summary. |
| `best.pt` | Model checkpoint selected by minimum validation loss. |
| `latest.pt` | Optional checkpoint for resumable training. |

Raw datasets, generated run directories, and model checkpoints are
excluded from version control. Relevant experimental outputs are
preserved through Kaggle notebook versions.

## Experimental Methodology

Unless otherwise specified, experiments follow the established
methodology:

- Stratified training and validation partitions.
- Training-only normalization statistics.
- Training-only stochastic augmentation.
- Independently configurable random seeds.
- Validation-based checkpoint selection.
- A held-out official CIFAR-10 test partition reserved for final evaluation.

Smoke-test results establish computational compatibility and pipeline
functionality. Performance conclusions are reserved for full-scale
experiments.
