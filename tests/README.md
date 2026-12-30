# Tests

Run any of these commands from the repository root.

| Test selection | Command |
| --- | --- |
| All unit tests | `.venv/bin/python -m pytest` |
| CIFAR-10 data loader | `.venv/bin/python -m pytest tests/test_data_loader.py` |
| Evaluation | `.venv/bin/python -m pytest tests/test_evaluation.py` |
| Experiment logging | `.venv/bin/python -m pytest tests/test_experiment.py` |
| Grad-CAM | `.venv/bin/python -m pytest tests/test_interpretability.py` |
| Resuming training | `.venv/bin/python -m pytest tests/test_resume.py` |
| Baseline, improved, and residual CNNs | `.venv/bin/python -m pytest tests/test_model.py` |
| Image preprocessing | `.venv/bin/python -m pytest tests/test_preprocessing.py` |
| Training | `.venv/bin/python -m pytest tests/test_training.py` |

To run a single test function, append `::test_function_name` to its file
path. For example, run
`.venv/bin/python -m pytest tests/test_data_loader.py::test_load_cifar10_applies_existing_transform`.

The tests use synthetic PIL images and tensors to check resize dimensions,
channel order, normalization, training-only augmentation, model output shapes,
parameter updates, validation without gradients, and multiclass metrics.

Grad-CAM tests use known logit gradients to check channel weighting, ReLU,
per-image normalization, and class selection. They also cover all three
architectures, frozen weights, blank maps, RGB overlays, checkpoint loading,
split metadata, and hook cleanup after forward or gradient failures.
They require no image downloads or previously trained checkpoints.

Run `.venv/bin/python -m pytest tests/test_preprocessing.py tests/test_data_loader.py`
to check augmentation policies and split isolation. The tests cover seeded
repeatability, RGB shape and normalization, clean validation transforms,
RandAugment parameter bounds, and shared indices without dataset mutation.

Evaluation tests cover imbalanced and missing classes, confusion matrix
orientation, normalized RGB and grayscale error galleries, perfect predictions,
and parameter counts with frozen layers. Run the plotting tests headlessly
with `MPLBACKEND=Agg .venv/bin/python -m pytest tests/test_evaluation.py`.

The CIFAR-10 loader tests create a tiny local cache in Torchvision's expected
format and exercise partition selection, cache reuse, corruption checks, and
the transform hook without downloading the dataset.

The split tests also check reproducibility, class balance, training-only
normalization, and validation transforms. The training tests cover epoch
callbacks and checkpoint selection when validation loss improves, ties,
worsens, or becomes non-finite.

The training loop rejects NaN and both signs of infinity before an invalid
update. Tests check that a failed epoch leaves recovery files unchanged.
Experiment and resume tests also cover independent seeds, split hashes,
Git and dependency metadata, legacy signatures, atomic summary publication,
and recovery after partial writes.

Training tests use scripted validation losses and real optimizer steps to
verify patience resets, minimum improvement, plateau reductions, cosine
annealing, and the rate plotted for each parameter group. They check that
memory and disk snapshots restore parameters and batch normalization
buffers, and that a failed run cannot load a stale checkpoint.
Run `.venv/bin/python -m pytest tests/test_training.py -W error` to
exercise these controls with warnings treated as errors.

Experiment tests use temporary directories and synthetic tensors. They
read back the JSON and CSV files, check initial optimizer settings against
the rates used during training, and verify checkpoint paths and evaluated
epochs. They also cover repeated runs, duplicate exports, multiple rate
groups, missing optional data, and invalid histories.

Resume tests interrupt a seeded CPU run, recreate its training objects,
and compare against uninterrupted training with zero numerical tolerance.
They cover shuffled batches, random inputs, dropout, batch normalization,
Adam, fixed and scheduled rates, early stopping, disk and memory selection,
CSV recovery, failed writes, incompatible checkpoints, and finalized runs.

Model tests cover RGB and grayscale inputs, spatial dimensions, and output
shapes. ImprovedCNN checks also exercise the pooling stages, dropout settings,
batch normalization updates, evaluation repeatability, and finite gradients.
Run `03_improved_cnn.ipynb` in `smoke` mode to compare both CNNs on CIFAR-10.

Run `.venv/bin/python -m pytest tests/test_model.py -k "shortcut or residual"`
to isolate the residual tests. They check the identity path with a zero
residual, projection alignment on odd image sizes, gradients through both
branches, feature dimensions, and classifier backpropagation.
Run `04_residual_cnn.ipynb` in `smoke` mode for the three-model comparison.

Run `baseline_cnn.ipynb` for a synthetic CPU smoke test or run
`02_baseline_cnn.ipynb` with the `smoke` and `overfit` presets to verify the
workflow on real CIFAR-10 images.
