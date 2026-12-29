# Experiment notebooks

## Training controls

Use the configuration cell in notebooks 02–04. The synthetic starter uses
the same controls in its training cell and keeps snapshots in memory.
Run all cells in a fresh kernel after changing settings.

| Setting | Default | Effect |
| --- | --- | --- |
| `schedule` | `None` | Keep the initial rate, use `"plateau"` for ReduceLROnPlateau, or use `"cosine"` for CosineAnnealingLR. |
| `plateau_patience`, `factor` | `2`, `0.5` | After more than two consecutive bad epochs under PyTorch's plateau rule, halve the rate. |
| `min_lr` | `0.0` | Set the plateau floor or cosine endpoint. Cosine uses the configured epoch budget as its period to the minimum. |
| `patience`, `min_delta` | `None`, `0.0` | Set a positive patience to stop after that many epochs without a loss decrease exceeding the absolute threshold. |
| `record_lr`, `plot_lr` | Both `True` | Record rates before training each epoch. Plotting requires recorded rates and can be disabled separately. |
| `save_checkpoint` | `True` | Save best weights on disk in notebooks 02–04. Disable for in-memory selection. |
| `restore_best` | `True` | Evaluate the best validation epoch. Disable to evaluate the last completed epoch, even if saving is enabled. |

For a longer run, add `config.update(schedule="plateau", patience=5)`
after defining the configuration dictionary. This gives a reduced learning
rate time to take effect before stopping. Keep early stopping off for the
ten-image overfit check so validation loss cannot cut it short.

The comparisons create fresh schedulers for each architecture. The settings
are shared, but validation-driven schedules and completed epoch counts can
differ. Check the completed and selected epochs when comparing fit times.
Change `checkpoint_dir` between experiments to retain files for multiple
settings with the same architecture, mode, and seed.

## `01_exploratory_data_analysis.ipynb`

Explores the official CIFAR-10 training partition before model training.
It summarizes image dimensions, data types, and class balance, and uses
seeded image grids and brightness comparisons to illustrate variation within
each class. RGB channel statistics, pixel intensity histograms, and exact
duplicate checks cover all training images. It also previews resizing,
normalization, and augmentation using the project's preprocessing functions.
The official CIFAR-10 test partition stays held out.

## `02_baseline_cnn.ipynb`

Trains the existing baseline CNN on CIFAR-10 and evaluates the selected
checkpoint on validation data. It fits RGB normalization on the training
subset, plots loss and accuracy for both splits, and saves the best weights
by validation loss under the Git-ignored `checkpoints/` directory.

The notebook counts trainable parameters before fitting. After reloading
the selected checkpoint, it reports overall accuracy and macro scores,
displays a per-class validation table and confusion matrix, and shows the
first mistake for each true class with errors. The gallery reverses the
training normalization and labels each image with its true and predicted class.

The configuration cell controls the seed, validation fraction, epoch count,
batch size, Adam learning rate and weight decay, augmentation, and device.
`smoke` is the default and uses 1,000 training and 300 validation images for
two epochs. `overfit` uses ten fixed training images, checks training accuracy
with augmentation disabled, and still uses separate validation images.
`full` uses the entire stratified split for larger experiments. The official
test partition is reserved for final evaluation.

## `03_improved_cnn.ipynb`

Run [the comparison notebook](03_improved_cnn.ipynb) in a fresh kernel.
The default `smoke` preset trains both CNNs for two epochs on the same
1,000 training and 300 validation images. The `full` preset uses the entire
training and validation split. Set the device and paths as in notebook 02.
On Kaggle, choose a writable `checkpoint_dir` for both experiments.

One shared split supplies training-only normalization. Fresh, identically
seeded loaders reproduce the batch order for each model. Keep at least one
training worker so dropout and augmentation consume separate random streams.
The notebook saves separate checkpoints by architecture, mode, and seed.
Rerunning a configuration replaces its previous checkpoints.

The comparison table reports trainable parameters, elapsed fit time,
selected epoch, validation loss, accuracy, and macro scores. Timing includes
batch loading, validation, and checkpoint writes. Inspect the learning curves,
per-class metrics, confusion matrices, and labeled errors for each model.

## `04_residual_cnn.ipynb`

Run [the residual comparison](04_residual_cnn.ipynb) in a fresh kernel
to train BaselineCNN, ImprovedCNN, and ResidualCNN from scratch. The default
`smoke` preset uses the same two-epoch budget, 1,000 training images, and
300 validation images as notebook 03. All three runs share the split,
normalization, batch order, augmentation sequence, and Adam settings.
The official test set stays held out.

Each model reloads its lowest-validation-loss checkpoint. Files use the
`three_way_` prefix to keep them separate from notebook 03. Compare parameter
counts, fit times, learning curves, and validation metrics, then inspect
each model's confusion matrix and labeled mistakes. Depth and downsampling
also vary across models, so this experiment cannot isolate the effect of
shortcuts alone.

## `baseline_cnn.ipynb`

Runs an end-to-end CPU smoke test of the project's preprocessing, baseline
CNN, training, and evaluation code. It generates separate synthetic RGB
training, validation, and test splits, trains for two epochs, and reports
loss and accuracy for training and validation. The final evaluation reports
accuracy, macro precision, macro recall, macro F1, and a confusion matrix on
the synthetic test split.

# How to Run

## In the Virtual Environment via Codespaces
Open [01_exploratory_data_analysis.ipynb](01_exploratory_data_analysis.ipynb)
with the `.venv` kernel and run all cells. Its first run retrieves the official
CIFAR-10 archive into the Git-ignored `data/` directory, and later runs reuse the
verified cache.

Open [02_baseline_cnn.ipynb](02_baseline_cnn.ipynb) in a fresh `.venv` kernel
and run all cells. The default device setting, `auto`, selects CUDA when
available and CPU otherwise. Set `device_preference = "cpu"` to force a CPU
run or `device_preference = "cuda"` to require a CUDA-enabled kernel.

Open [baseline_cnn.ipynb](baseline_cnn.ipynb) in VS Code, select the `.venv`
Python kernel, and run all cells.

## In Kaggle
In Kaggle, make the repository available in the notebook and set
`project_root` in the import cell to the directory containing `src/`.
For the CIFAR-10 notebooks, set `data_root = Path("/kaggle/working/data")`
when downloading with internet enabled. For offline use, set `data_root` to
the attached directory containing the official extracted
`cifar-10-batches-py/` folder and set `allow_download = False`. Torchvision
expects all official batches and metadata in that folder. The EDA itself
reads only training images and targets.
Use Kaggle's compatible PyTorch and Torchvision when running future GPU
experiments. In the CIFAR-10 baseline notebook, set
`checkpoint_dir = Path("/kaggle/working/checkpoints")` for writable output.
Repeatability depends on the PyTorch version and hardware. The synthetic
starter notebook explicitly uses CPU.
