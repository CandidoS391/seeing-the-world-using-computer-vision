# Seeing the World Using Computer Vision

## Overview

This project explores the application of deep learning to computer vision, with an emphasis on convolutional neural networks (CNNs) and their ability to learn meaningful representations of visual data.

Building upon previous work with convolutional architectures, this repository serves as an experimentation environment for investigating image classification, visual feature extraction, architectural design, and model performance.

## Objectives

- Implement and evaluate convolutional neural network architectures.
- Investigate methods for preprocessing and augmenting image data.
- Explore learned visual features and their representations.
- Experiment with different architectural configurations and training strategies.
- Investigate transfer learning and its applications in computer vision.
- Evaluate model performance across visual recognition tasks.

## Development Environment

- Python
- GitHub Codespaces
- Kaggle Notebooks
- Visual Studio Code

### Codespaces setup

The development container uses Python 3.12 on Debian Bookworm. On creation,
it installs Git LFS and the Python, Pylance, Jupyter, and OpenAI Codex VS Code
extensions, creates `.venv`, and installs the pinned direct dependencies.
PyTorch and Torchvision come from the official CPU wheel index. The Linux
setup needs access to PyPI and the PyTorch wheel index.

For an existing Linux container or local checkout with Python 3.12 and
`venv` support, run these commands from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
git lfs version
python -m pytest
```

Select `.venv` as the VS Code Python interpreter and as the notebook kernel.
If the existing `.venv` came from a different Python installation, recreate
it with Python 3.12. Kaggle experiments can use the platform's GPU-enabled
PyTorch and Torchvision. See [notebooks/README.md](notebooks/README.md).

## Repository Structure

```text
.
├── .devcontainer/
│   └── devcontainer.json
├── .gitignore
├── AGENTS.md
├── README.md
├── requirements.txt
├── notebooks/
│   ├── README.md
│   └── baseline_cnn.ipynb
├── report/
│   └── README.md
├── src/
│   ├── README.md
│   ├── __init__.py
│   ├── evaluation.py
│   ├── model.py
│   ├── preprocessing.py
│   └── training.py
└── tests/
    ├── README.md
    ├── test_evaluation.py
    ├── test_model.py
    ├── test_preprocessing.py
    └── test_training.py
```

- `src/` contains reusable computer vision code.
- `tests/` verifies the model, transforms, training, and metrics with synthetic inputs.
- `notebooks/` contains experiments that import the reusable modules.
- `.devcontainer/` defines the Codespaces environment.
- `report/` is reserved for the technical report.

## Initial Baseline

The preprocessing module creates separate training and evaluation transforms
with resizing, tensor conversion, and optional channel-wise normalization.
Training transforms can apply a user-supplied sequence of augmentations.

The baseline CNN uses two convolution, ReLU, and max-pooling blocks. Global
average pooling produces a 32-element feature vector per image, and a linear
head returns class logits. The model supports configurable input channels and
class counts with a minimum input height and width of four pixels.

The training loop tracks mean loss and accuracy per epoch and supports
gradient-free validation. Evaluation reports accuracy, macro precision,
macro recall, macro F1, and a confusion matrix for single-label
classification. The starter notebook demonstrates the pipeline with
independently generated synthetic training, validation, and test splits.

## Project Status

This project is currently in its initial development phase. Additional documentation, implementations, datasets, and experimental results will be introduced as the project progresses.

The CPU baseline, reusable pipeline, tests, and starter notebook are available.
Dataset selection, GPU training on Kaggle, and experiments on learned visual
features are future work.

## Authorship
This repository was created and kept up by Candido Seneriches IV with the help of Codex
- [LinkedIn](https://www.linkedin.com/feed/)
