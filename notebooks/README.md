# Experiment notebooks

## Training controls

Use the configuration cell in notebooks 02–05. The synthetic starter uses
the same controls in its training cell and keeps snapshots in memory.
Run all cells in a fresh kernel after changing settings.

### Reproducible seeds

Notebooks 02–05 default to `split_seed=42`, `model_seed=42`, and
`training_seed=42`. To compare initializations, vary only `model_seed`.
To vary shuffling, augmentation and dropout, change `training_seed`.
Keep `split_seed`, the validation fraction and per-class limits fixed.
The validation loader uses `training_seed + 1` with deterministic transforms.
The synthetic notebook uses 7 for all three seeds. Notebook 06 reads the
checkpoint's split seed and uses `sample_seed` only for preview ordering.

Legacy `seed` supplies any missing seed settings. Fresh runs now reseed
training after initialization, so random draws can differ from historical
runs with the same numeric seed. Resumption restores the saved RNG states.

### Optimization settings

| Setting | Default | Effect |
| --- | --- | --- |
| `schedule` | `None` | Keep the initial rate, use `"plateau"` for ReduceLROnPlateau, or use `"cosine"` for CosineAnnealingLR. |
| `plateau_patience`, `factor` | `2`, `0.5` | After more than two consecutive bad epochs under PyTorch's plateau rule, halve the rate. |
| `min_lr` | `0.0` | Set the plateau floor or cosine endpoint. Cosine uses the configured epoch budget as its period to the minimum. |
| `patience`, `min_delta` | `None`, `0.0` | Set a positive patience to stop after that many epochs without a loss decrease exceeding the absolute threshold. |
| `record_lr`, `plot_lr` | Both `True` | Record rates before training each epoch. Plotting requires recorded rates and can be disabled separately. |
| `save_checkpoint` | `True` | Save best weights on disk in notebooks 02–05. Disable for in-memory selection. |
| `restore_best` | `True` | Evaluate the best validation epoch. Disable to evaluate the last completed epoch, even if saving is enabled. |

For a longer run, add `config.update(schedule="plateau", patience=5)`
after defining the configuration dictionary. This gives a reduced learning
rate time to take effect before stopping. Keep early stopping off for the
ten-image overfit check so validation loss cannot cut it short.

The comparisons create fresh schedulers for each architecture. The settings
are shared, but validation-driven schedules and completed epoch counts can
differ. Check the completed and selected epochs when comparing fit times.

## Experiment outputs

Set `output_dir` in the configuration cell (the data cell in the synthetic
starter). Each fit creates its own Git-ignored `cnn-run-*` subdirectory,
including when two architectures share the same configuration. The default
root is `project_root / "runs"`. Leave `checkpoint_dir = None` to keep
`best.pt` and optional `latest.pt` with the logs, or set a separate root
for the CIFAR-10 checkpoints.
Both locations use the same run ID.

Read `config.json` for the initial settings. After evaluation, compare
`history.csv` with `summary.json` using the one-based `selected_epoch`.
Rate columns start at `lr_group_1` and are omitted when `record_lr=False`.
The summary distinguishes the best checkpoint from the final epoch when
restoration is disabled. In-memory checkpoints have a null file path.
Fit time includes epoch saves. Resumed runs add the previously recorded
training time and exclude downtime. Final scoring is outside the timer.

Check `provenance.git` for the commit and clean, dirty or unknown status,
and `provenance.dependencies` for installed package versions. Kaggle copies
without Git metadata report a null commit. For CIFAR-10, compare both
`dataset.split_hashes` values before attributing differences to a model
or policy. The hashes cover ordered indices, not image contents.

Rerun training to create a fresh record. Exporting twice to the same run
raises `FileExistsError`, so in notebook 02 rerun the training cell before
exporting validation results again. The notebooks refresh `history.csv`
after every completed epoch, even when resumable checkpoints are disabled.

## Resume training

1. Set `resumable = True` before starting a run. The default is `False`.
   Record the printed `cnn-run-...` directory name for each model.
2. After an interruption, find the unfinished run containing `latest.pt`
   and no complete `summary.json`. A truncated legacy summary is preserved
   as `summary.incomplete-*.json` after checkpoint validation. Keep both
   output roots available. On Kaggle,
   preserve the run directories and copy them to writable storage if needed.
3. Restart the kernel and keep the original model, data, seeds, training
   settings, device, and total epoch budget. In notebook 02 or the synthetic
   starter, set `resume_id` to the directory name. In notebooks 03 and 04
   set, for example, `resume_ids = {"ImprovedCNN": "cnn-run-..."}` using
   the actual ID. In notebook 05 use policy names, for example
   `resume_ids = {"randaugment": "cnn-run-..."}`. Only named runs execute
   when the mapping is nonempty.
4. Run the cells in order. The logger validates the run, restores the
   last complete epoch, and rebuilds the CSV from the saved history.
   If the budget or early stopping limit was already reached, evaluation
   can finish without another optimizer step.

Clear the ID or mapping to start fresh. Do not run two writers against the
same ID. Runs interrupted before the first recovery point need a fresh
start. Saving `latest.pt` adds disk usage and write time. It includes the
selected weights even for in-memory selection when `save_checkpoint=False`.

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
by validation loss in the experiment directory by default.

The notebook counts trainable parameters before fitting. After reloading
the selected checkpoint, it reports overall accuracy and macro scores,
displays a per-class validation table and confusion matrix, and shows the
first mistake for each true class with errors. The gallery reverses the
training normalization and labels each image with its true and predicted class.

The configuration cell controls the seeds, validation fraction, epoch count,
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
On Kaggle, choose a writable `output_dir` for both experiments.

One shared split supplies training-only normalization. Fresh, identically
seeded loaders reproduce the batch order for each model. Keep at least one
training worker so dropout and augmentation consume separate random streams.
Each architecture has a separate run directory and checkpoint.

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

By default each model reloads its lowest-validation-loss checkpoint from
its own run directory. Compare parameter
counts, fit times, learning curves, and validation metrics, then inspect
each model's confusion matrix and labeled mistakes. Depth and downsampling
also vary across models, so this experiment cannot isolate the effect of
shortcuts alone.

## `05_data_augmentation.ipynb`

Run [the augmentation comparison](05_data_augmentation.ipynb) in a fresh
kernel. The default two-epoch smoke preset uses 1,000 training and 300
validation images. The preview shows each policy on the same six training
images. Change the `policies` dictionary to select runs and configure
RandAugment before running the split cell.

| Policy | Training operation |
| --- | --- |
| `none` | Resize, tensor conversion, and shared normalization only |
| `crop_flip` | Random 32×32 crop with four pixels of padding, then horizontal flip with probability 0.5 |
| `autoaugment` | Torchvision AutoAugment with its CIFAR-10 policy |
| `randaugment` | Two operations at magnitude 9 by default |

Each run copies one ImprovedCNN initialization and uses the same batch
order, optimizer settings, and deterministic validation images. Augmentation
runs in a separate worker. Check the fit times and validation metrics
alongside the learning curves, confusion matrices, and labeled mistakes.
The logger records the policy and options for checkpoint compatibility.

## `06_grad_cam.ipynb`

Run [the Grad-CAM notebook](06_grad_cam.ipynb) in a fresh kernel with the
extracted CIFAR-10 cache at `data_root`. It performs no training or downloads.
Set `checkpoint_paths` to a list of trusted local paths, for example one
`best.pt` from each notebook 04 run. A `latest.pt` file explains the last
completed epoch. With an empty list the notebook looks for the original
three-model smoke files, then falls back to the newest local selection file.

| Architecture | Default convolution | Spatial grid for 32×32 inputs |
| --- | --- | --- |
| BaselineCNN | `features.3` | 16×16 |
| ImprovedCNN | `features.2.3` | 8×8 |
| ResidualCNN | `features.5.residual.3` | 8×8 |

Change `target_layers` to inspect another convolution. Set `target_class`
to `"predicted"`, `"true"`, or a class index. The seeded scan considers
at most 128 validation images by default and shows up to two successes
and two errors. The last figure changes only the class target for an error.
If no errors appear, increase `scan_limit`.

Heatmaps from smoke checkpoints illustrate the mechanics. Even with a
fully trained checkpoint, interpolation adds no spatial detail to the
underlying grid. Inspect multiple examples before drawing conclusions.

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
experiments. In the CNN notebooks, set
`output_dir = Path("/kaggle/working/runs")` for writable output.
Repeatability depends on the PyTorch version and hardware. The synthetic
starter notebook explicitly uses CPU.
