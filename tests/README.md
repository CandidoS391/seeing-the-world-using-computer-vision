# Tests

From the repository root, run `.venv/bin/python -m pytest`. The tests use
synthetic PIL images and tensors to check resize dimensions, channel order,
normalization, training-only augmentation, model output shapes, parameter
updates, validation without gradients, and multiclass metrics.

Run all cells in the baseline notebook for an end-to-end CPU smoke test.
