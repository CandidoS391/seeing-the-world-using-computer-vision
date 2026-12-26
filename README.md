# Seeing the World Using Computer Vision

## Overview

This project explores the application of deep learning to computer vision, with an emphasis on convolutional neural networks (CNNs) and their ability to learn meaningful representations of visual data.

Building upon previous work with convolutional architectures, this repository serves as an experimentation environment for investigating image classification, visual feature extraction, architectural design, and model performance.

This project uses the [CIFAR-10 dataset](https://www.kaggle.com/datasets/pankrzysiu/cifar10-python), in which images are categorized into ten distinct classes, consisting of 60,000 RGB images with a resolution of 32 × 32 pixels. The primary objective is to investigate the effectiveness of convolutional neural networks (CNNs) in image classification, with an emphasis on architectural design, visual feature extraction, data augmentation, and model performance.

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

See [tests/README.md](tests/README.md) for commands to run one module's tests
or a single test function.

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
│   ├── 01_exploratory_data_analysis.ipynb
│   ├── 02_baseline_cnn.ipynb
│   ├── 03_improved_cnn.ipynb
│   ├── README.md
│   └── baseline_cnn.ipynb
├── report/
│   └── README.md
├── src/
│   ├── README.md
│   ├── __init__.py
│   ├── data_loader.py
│   ├── evaluation.py
│   ├── model.py
│   ├── preprocessing.py
│   └── training.py
└── tests/
    ├── README.md
    ├── test_data_loader.py
    ├── test_evaluation.py
    ├── test_model.py
    ├── test_preprocessing.py
    └── test_training.py
```

- `src/` contains the CIFAR-10 loader, image transforms, both CNNs,
  training loop, and classification metrics.
- `tests/` verifies dataset loading with a local fixture and checks transforms,
  model outputs, training, and evaluation with synthetic inputs.
- `notebooks/` contains CIFAR-10 exploration, baseline training, a comparison
  of the two CNNs, and a synthetic CPU smoke test of the classification pipeline.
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
classification. The [baseline notebook](notebooks/baseline_cnn.ipynb) runs the
pipeline for two CPU epochs using independently generated synthetic training,
validation, and test splits.

## CIFAR-10 Exploration

Open [the EDA notebook](notebooks/01_exploratory_data_analysis.ipynb) with the
`.venv` kernel and run all cells. On the first run, Torchvision downloads and
verifies the official CIFAR-10 Python archive. The Git-ignored `data/` directory
holds the archive and extracted batches, totaling roughly 350 MB. Later runs
reuse the verified cache. The dataset was created by Alex Krizhevsky, Vinod Nair,
and Geoffrey Hinton. See the [official dataset page and technical report][cifar].

To retrieve the cache independently, run this from the repository root.

```bash
.venv/bin/python -c 'from src.data_loader import load_cifar10; load_cifar10()'
```

The notebook uses only the official training partition to explore class balance,
image appearance, RGB statistics, intensity distributions, within-class
variability, exact duplicate images, and the existing image transforms. Keep
the official test partition held out for final evaluation. See
[notebooks/README.md](notebooks/README.md) for Kaggle paths and offline use.

[cifar]: https://www.cs.toronto.edu/~kriz/cifar.html

## CIFAR-10 Baseline Experiment

The baseline experiment notebook defaults to a short run on stratified
subsets of CIFAR-10. It also provides a ten-image overfit check and a full-split
preset for later experiments. The default 90/10 split comes entirely from the
official training partition. The notebook computes normalization on the
selected training images, uses deterministic validation preprocessing, and
keeps the official test partition held out for final evaluation.

The notebook plots training and validation loss and accuracy, saves the
checkpoint with the lowest validation loss, and reloads it for validation
metrics. It reports trainable parameter count, overall and per-class accuracy,
and per-class and macro precision, recall, and F1. A confusion matrix and a
gallery of labeled mistakes show how the selected model performs on validation
images. The notebook supports CPU and CUDA. [CIFAR-10 baseline notebook](notebooks/02_baseline_cnn.ipynb)

## Comparing the CNNs

The comparison notebook trains both models on the same stratified CIFAR-10
subsets with matched batches, augmentation, optimizer settings, and epoch
budgets. It compares validation metrics at each model's lowest validation loss.
The official test partition stays held out. [CNN comparison notebook](notebooks/03_improved_cnn.ipynb)

One two-epoch CPU smoke run used 1,000 training and 300 validation images with
seed 42. Fit time includes loading batches, validation, and checkpoint writes.
These measurements describe the bounded run and depend on the hardware.

| Model | Trainable parameters | Fit time | Validation accuracy | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| BaselineCNN | 5,418 | 3.13 s | 22.00% | 0.1730 |
| ImprovedCNN | 72,954 | 6.83 s | 28.67% | 0.2464 |

## Project Status

This project is currently in its initial development phase. Additional documentation, implementations, datasets, and experimental results will be introduced as the project progresses.

The CPU baseline, reusable pipeline, tests, starter notebook, and CIFAR-10
training-set EDA are available. The two-model comparison supports bounded
CPU runs. Full-scale training, GPU experiments on Kaggle, and experiments on
learned visual features are future work.

## Authorship
This repository was created and kept up by Candido Seneriches IV with the help of Codex
- [LinkedIn](https://www.linkedin.com/feed/)

## References

- **CIFAR-10** [Data set]. Created by Alex Krizhevsky, Vinod Nair, and
  Geoffrey Hinton. Recommended citation for the dataset is Alex Krizhevsky,
  *Learning Multiple Layers of Features from Tiny Images*, technical report,
  University of Toronto, 2009, Chapter 3. [Official dataset page][cifar]
