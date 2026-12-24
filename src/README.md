# Python Modules

This directory houses the reusable Python code needed for this project (Seeing the World Using Computer Vision).

- `data_loader.py` exposes `load_cifar10`. The default opens the official
  training split in the repository's `data/` cache. Set `train=False` for the
  official test split, pass `transform` to preprocess images on access, or
  set `download=False` to require an existing cache. Torchvision verifies
  the cached files and returns RGB PIL images and integer labels by default.
  `prepare_cifar10_splits` creates seeded, stratified subsets of the official
  training partition, with an optional per-class limit for each subset. It
  computes RGB means and population standard deviations on the selected
  training images in batches, uses unit scale for a constant channel, and
  applies augmentation only to the training view.
- `preprocessing.py` builds training and evaluation transforms. Feed PIL RGB or
  grayscale images and specify resize dimensions as (height, width). Standard
  8-bit images become float tensors in (channels, height, width) order.
  Configure augmentations for training and use the same normalization for
  each split. For real data, estimate normalization statistics on the training split.
- `model.py` defines `BaselineCNN`. It takes batched images (N, C, H, W),
  with H and W at least four, and returns raw logits (N, num_classes).
- `training.py` exposes `fit`. Move the model and any loss-module buffers to the
  chosen device before creating the optimizer. Pass re-iterable loaders yielding
  image batches and integer class indices shaped (N,). Use a scalar batch-mean
  loss, such as default cross-entropy. The history holds one loss and accuracy
  record per epoch for training and for validation when a validation loader is supplied.
  Pass `BestValidationCheckpoint` as `on_epoch_end` to save the weights from
  the first epoch with the lowest finite validation loss. The saved file also
  contains epoch metrics and optional run metadata. Optimizer state is outside
  the checkpoint format.
- `evaluation.py` exposes `evaluate` for a classifier on the selected device
  and `classification_metrics` for existing predictions. Pass an explicit label
  order to keep the confusion matrix axes consistent across runs. Undefined
  per-class precision, recall, and F1 contribute zero to the macro averages.
