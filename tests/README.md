# Tests

Run any of these commands from the repository root.

| Test selection | Command |
| --- | --- |
| All unit tests | `.venv/bin/python -m pytest` |
| CIFAR-10 data loader | `.venv/bin/python -m pytest tests/test_data_loader.py` |
| Evaluation | `.venv/bin/python -m pytest tests/test_evaluation.py` |
| Baseline CNN | `.venv/bin/python -m pytest tests/test_model.py` |
| Image preprocessing | `.venv/bin/python -m pytest tests/test_preprocessing.py` |
| Training | `.venv/bin/python -m pytest tests/test_training.py` |

To run a single test function, append `::test_function_name` to its file
path. For example, run
`.venv/bin/python -m pytest tests/test_data_loader.py::test_load_cifar10_applies_existing_transform`.

The tests use synthetic PIL images and tensors to check resize dimensions,
channel order, normalization, training-only augmentation, model output shapes,
parameter updates, validation without gradients, and multiclass metrics.

The CIFAR-10 loader tests create a tiny local cache in Torchvision's expected
format and exercise partition selection, cache reuse, corruption checks, and
the transform hook without downloading the dataset.

Run all cells in the baseline notebook for an end-to-end CPU smoke test.
