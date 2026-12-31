# Seeing the World Using Computer Vision

[![License: MIT](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSE)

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
│   ├── 04_residual_cnn.ipynb
│   ├── 05_data_augmentation.ipynb
│   ├── 06_grad_cam.ipynb
│   ├── README.md
│   └── baseline_cnn.ipynb
├── report/
│   └── README.md
├── src/
│   ├── README.md
│   ├── __init__.py
│   ├── data_loader.py
│   ├── evaluation.py
│   ├── experiment.py
│   ├── interpretability.py
│   ├── model.py
│   ├── preprocessing.py
│   ├── resume.py
│   └── training.py
└── tests/
    ├── README.md
    ├── test_data_loader.py
    ├── test_evaluation.py
    ├── test_experiment.py
    ├── test_interpretability.py
    ├── test_model.py
    ├── test_preprocessing.py
    ├── test_resume.py
    └── test_training.py
```

- `src/` contains the CIFAR-10 loader, image transforms, three CNNs,
  training loop, classification metrics, experiment logger, and Grad-CAM.
- `tests/` verifies dataset loading with a local fixture and checks transforms,
  model outputs, training, and evaluation with synthetic inputs.
- `notebooks/` contains CIFAR-10 exploration, baseline training, CNN
  comparisons, Grad-CAM visualizations, and a synthetic CPU smoke test.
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

## Training controls

The CIFAR-10 notebooks use three independent seeds, each defaulting to 42.
`split_seed` fixes subset membership and the training pixels used for
normalization. `model_seed` controls initial weights. `training_seed`
controls batch ordering, augmentation, and dropout. Change the latter two
to repeat training on the same split. Older configurations with just
`seed` supply that value to all three settings.

Training stops immediately on a non-finite training or validation loss.
The error identifies the phase, epoch, and batch. An incomplete epoch
does not replace the last completed recovery checkpoint.

The CNN notebooks keep a fixed learning rate and run the configured epoch
budget by default. To try a schedule, set `schedule` to `"plateau"` for
validation-driven reductions or `"cosine"` for cosine annealing. The plots
show the learning rates used during training. Set `patience` to a positive
integer to enable early stopping and `min_delta` to the minimum absolute
loss decrease that must be exceeded to reset patience.

By default, evaluation uses the earliest checkpoint with the lowest finite
validation loss. This selection is independent of the early stopping
threshold. Each architecture gets its own optimizer, scheduler, and
checkpoint under the same comparison settings. See the
[notebook controls](notebooks/README.md#training-controls) and the
[training API](src/README.md#trainingpy).

## Experiment records

Each CNN notebook prints the output directory for each model it trains.
The default is `runs/cnn-run-<UTC timestamp>-<UUID>/`. Repeating a run
with the same seed and settings creates a new directory.

- `config.json` captures the architecture, trainable parameter count,
  hyperparameters, seeds, data preparation, optimizer, scheduler, stopping
  settings, dependency versions, device, Git commit and working tree status
  before fitting. Compare `dataset.split_hashes` to verify that two CIFAR-10
  runs used the same ordered training and validation indices.
- `history.csv` is updated after each completed epoch with training and
  validation loss and accuracy, plus the learning rates used when recorded.
- `summary.json` records elapsed fit time, the evaluated epoch, checkpoint
  selection, and classification metrics. Publication is atomic. CIFAR-10
  scores use validation only.
- `best.pt` holds the best validation weights when disk saving is enabled.
- `latest.pt` is optional. It contains the last completed training state,
  even when an earlier epoch had better validation scores.

Git ignores these local outputs. See the [notebook instructions](notebooks/README.md#experiment-outputs)
for alternate paths and the [logging API](src/README.md#experimentpy) for reuse.

### Resume an interrupted experiment

Set `resumable = True` before starting a CNN notebook. To recover, use the
printed run ID, keep the original configuration and total epoch budget,
and follow the [notebook restart steps](notebooks/README.md#resume-training).
The next epoch starts from `latest.pt`. An interrupted partial epoch runs
again. If finalization was interrupted, resumption can finish evaluation
without repeating completed epochs. Finalized runs stay closed, and the
official test set stays held out.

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

### Residual CNN comparison

The [three-model notebook](notebooks/04_residual_cnn.ipynb) reruns both
classifiers alongside ResidualCNN. Its first residual block adds the input
directly. Two stride-2 blocks use learned 1×1 projections to match spatial
dimensions and channel counts. ResidualCNN has about 7% more trainable
parameters than ImprovedCNN.

The following CPU run used seed 42, 1,000 training images, 300 validation
images, and two epochs per model. Each model saw the same augmented batches
and used Adam with a learning rate of 0.003. All three reached their lowest
validation loss at epoch 2. Precision, recall, and F1 are macro averages.

| Model | Parameters | Fit time | Validation loss | Accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BaselineCNN | 5,418 | 2.03 s | 2.1096 | 22.00% | 0.3999 | 0.2200 | 0.1730 |
| ImprovedCNN | 72,954 | 5.08 s | 1.8816 | 28.67% | 0.3386 | 0.2867 | 0.2464 |
| ResidualCNN | 78,042 | 6.41 s | 1.9497 | 27.00% | 0.2783 | 0.2700 | 0.2340 |

These short runs verify the pipeline. They cannot establish which model
will perform best after full training.

### Training augmentation comparison

The [augmentation notebook](notebooks/05_data_augmentation.ipynb) compares
four training policies using ImprovedCNN. Each run copies the same initial
weights and batch normalization buffers, uses the same shuffled batches,
and shares normalization computed on training pixels. Validation images
receive no random transformations.

One CPU smoke run used seed 42, 1,000 training images, 300 validation
images, and two epochs of Adam at 0.003 with batch size 64. Fit times
include validation and resumable checkpoint writes. All policies selected
epoch 2.

| Policy | Fit time | Validation loss | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| No augmentation | 3.55 s | 1.9233 | 26.33% | 0.2312 |
| Random crop and flip | 3.87 s | 1.9723 | 23.33% | 0.2049 |
| CIFAR-10 AutoAugment | 4.89 s | 2.0459 | 19.33% | 0.1414 |
| RandAugment | 4.96 s | 1.9151 | 25.00% | 0.2202 |

The unaugmented run had the highest accuracy and RandAugment had the
lowest loss. A single short run cannot establish which policy generalizes
best after longer training.

## Grad-CAM on validation images

[Notebook 06](notebooks/06_grad_cam.ipynb) loads a saved BaselineCNN,
ImprovedCNN, or ResidualCNN and compares correctly classified and
misclassified CIFAR-10 validation images. It displays the original RGB
pixels, normalized Grad-CAM heatmaps, and overlays. For an error, it also
compares the predicted and true class logits on the same image.

Run notebook 04 in smoke mode first if you need local checkpoints. Set
`checkpoint_paths` in notebook 06 to choose the saved files. The notebook
uses the cached official training partition and checks that the recreated
split matches the saved class order and normalization statistics.

**Smoke-test figures verify the visualization pipeline.** The short runs
provide no reliable evidence of object localization. Maps are normalized
independently, so their brightness cannot measure confidence across images.

## Project Status

This project is currently in its initial development phase. Additional documentation, implementations, datasets, and experimental results will be introduced as the project progresses.

The CPU baseline, reusable pipeline, tests, starter notebook, and CIFAR-10
training-set EDA are available. All comparison notebooks support bounded
CPU runs. Grad-CAM has been checked on smoke checkpoints for all three CNNs.
Full-scale training, GPU experiments on Kaggle, and interpretation of
fully trained models are future work.

## Authorship
This repository was created and kept up by Candido Seneriches IV with the help of Codex
- [LinkedIn](https://www.linkedin.com/feed/)

### License

This project's source code is licensed under the MIT License.
See [LICENSE](LICENSE) for details.

Third-party datasets and dependencies remain subject to their
respective licensing terms.

## References

- **CIFAR-10** [Data set]. Created by Alex Krizhevsky, Vinod Nair, and
  Geoffrey Hinton. Recommended citation for the dataset is Alex Krizhevsky,
  *Learning Multiple Layers of Features from Tiny Images*, technical report,
  University of Toronto, 2009, Chapter 3. [Official dataset page][cifar]
