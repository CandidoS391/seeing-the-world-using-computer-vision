# Python Modules

This directory contains the reusable Python code for **Seeing the World Using
Computer Vision**. The modules cover dataset loading, preprocessing, the
baseline, improved, and residual CNNs, training, evaluation, experiment
logging, and interpretation.

## Run the project workflow

From the repository root, use the `.venv` Python kernel to run
[02_baseline_cnn.ipynb](../notebooks/02_baseline_cnn.ipynb). The notebook prepares
CIFAR-10 training and validation subsets, feeds their batches to the baseline
CNN, and passes validation metrics to the checkpoint selector. It plots the
training history and reloads the selected weights to report validation scores.
The default `smoke` preset runs two epochs on small CIFAR-10 subsets. The
[synthetic baseline notebook](../notebooks/baseline_cnn.ipynb) exercises the same
core workflow without a dataset download.

## Run modules individually

Use Python imports to call these modules' functions and classes. From the
repository root, start `.venv/bin/python` and run any example below in a fresh
Python session. You can also copy an example into a notebook cell. To check
the CNN module in isolation, run `.venv/bin/python -m pytest tests/test_model.py`.
See the [test README](../tests/README.md) for the other module-specific commands.

### `data_loader.py`

`load_cifar10` opens the official CIFAR-10 training partition by default.
Torchvision checks the cache under `data/` and can download the archive if
needed. Each item is an RGB PIL image and an integer class index unless you
supply an image transform. Reserve `load_cifar10(train=False)` for final
evaluation on the official test partition.

`prepare_cifar10_splits` creates reproducible, stratified training and validation
subsets from the official training partition. It computes RGB means and
population standard deviations in batches using only the selected training
images. A constant channel uses unit scale. Both subsets share those
normalization values, while optional augmentation applies only to training.
Use per-class limits for a quick run. This example requires the existing
CIFAR-10 cache because it sets `download=False`.

```python
from src.data_loader import prepare_cifar10_splits

splits = prepare_cifar10_splits(
    download=False, train_samples_per_class=2, validation_samples_per_class=1
)
image, label = splits.train[0]
print(len(splits.train), len(splits.validation), image.shape, label)
```

### `preprocessing.py`

`build_cifar10_augmentation(policy)` returns a sequence of operations on
32×32 RGB PIL images. Choose `none`, `crop_flip`, `autoaugment` (the
Torchvision CIFAR-10 policy), or `randaugment`. RandAugment accepts a
positive integer `num_ops` and a `magnitude` bin from 0 to 30. Pass the
sequence to `prepare_cifar10_splits(augmentation=...)` for a single run.

For comparisons, `with_training_augmentation` in `data_loader.py` replaces
the training transform on a shallow copy of the dataset. It shares the
underlying pixels, subset indices, training statistics, and validation
subset. Each view samples its own augmentation on access.

```python
from src.data_loader import prepare_cifar10_splits, with_training_augmentation
from src.preprocessing import build_cifar10_augmentation

base = prepare_cifar10_splits(download=False, seed=42)
ops = build_cifar10_augmentation("randaugment", num_ops=2, magnitude=9)
augmented = with_training_augmentation(base, ops)
print(augmented.train[0][0].shape)  # torch.Size([3, 32, 32])
```

`build_transforms` returns separate training and evaluation transforms. Both
resize PIL images to the requested height and width, convert standard 8-bit
images to floating-point tensors in `(C, H, W)` order, and optionally apply
channel-wise normalization. Supply one mean and standard deviation per
channel. The training transform applies the supplied PIL augmentations before
resizing. The evaluation transform gives consistent input for validation
and final evaluation.

```python
from PIL import Image
from src.preprocessing import build_transforms

_, evaluation_transform = build_transforms((16, 24))
image = Image.new("RGB", (32, 32), color="red")
print(evaluation_transform(image).shape)  # torch.Size([3, 16, 24])
```

### `model.py`

`BaselineCNN` uses two convolution, ReLU, and max-pooling blocks. Global
average pooling reduces each feature map to one value, and a linear layer
maps those features to class logits. Configure the input channels and class
count when you instantiate the model. Inputs have shape `(N, C, H, W)` with
height and width of at least four. Outputs have shape `(N, num_classes)`.
Pass the raw logits directly to cross-entropy during training.

`ImprovedCNN(in_channels=3, num_classes=10, dropout=0.3)` accepts the same
batch layout and returns raw logits. Each of its three blocks applies two
padded 3×3 convolutions, each followed by batch normalization and ReLU,
then 2×2 max pooling. The blocks produce 16, 32, and 64 channels. Three
pooling steps reduce 32×32 inputs to 4×4 feature maps and require input
height and width of at least eight pixels.

The extra convolutions increase computation and let the model learn more
features before each downsampling step. Global average pooling produces 64
features per image. Dropout masks 30% of these features on average during
training. Evaluation uses batch normalization's running statistics and
disables dropout. Both models work with the existing training and evaluation
functions. [Comparison notebook](../notebooks/03_improved_cnn.ipynb)

`ResidualBlock(in_channels, out_channels, stride=1)` computes
`ReLU(F(x) + shortcut(x))`. The residual branch applies two normalized
3×3 convolutions with a ReLU between them. When shape is unchanged, the
identity shortcut passes the input directly to the sum, giving gradients
a direct path through active outputs. A change in stride or channel count
uses a 1×1 convolution with matching stride and batch normalization instead.

`ResidualCNN(3, 10, dropout=0.3)` starts with a 16-channel convolution,
batch normalization, and ReLU. One identity block and two stride-2 projection
blocks produce 16×32×32, 32×16×16, and 64×8×8 features on CIFAR-10.
Global average pooling, dropout, and a linear layer produce ten logits.
The model has 78,042 trainable parameters, about 7% more than ImprovedCNN.
The extra convolutions and larger final feature maps increase computation.
Use `ResidualCNN` in place of `BaselineCNN` below or run the
[three-model comparison](../notebooks/04_residual_cnn.ipynb).

```python
import torch
from src.model import BaselineCNN

model = BaselineCNN(in_channels=3, num_classes=10).eval()
with torch.inference_mode():
    logits = model(torch.zeros(2, 3, 32, 32))
print(logits.shape)  # torch.Size([2, 10])
```

### `experiment.py`

Create one `ExperimentLogger` after building the optimizer and optional
scheduler and before calling `fit`. The logger writes `config.json` immediately
so later changes to the optimizer or configuration cannot alter the record.
Supply the actual run settings, including seeds, in `config`. Use
`resolve_seeds(config)` to expand a shared legacy `seed` into `split_seed`,
`model_seed`, and `training_seed`. Explicit values take precedence.
`cifar10_metadata(splits, split_seed, training_seed=training_seed)` records
loader seeds, class order, normalization, transforms and SHA-256 hashes of
the ordered subset indices encoded as little-endian 64-bit integers.
The old two-argument form uses the split seed for training too.
`tensor_split_hash` hashes the synthetic split's tensor types, shapes and
contents including labels.

New configurations record the Git SHA, working tree status including
untracked files, and installed dependency versions. Unavailable information
is recorded as null or unknown. The original configuration remains the
checkpoint signature on resume, even when Git provenance has changed.
Older checkpoints without hashes still undergo the existing index checks.

`finish` flushes a temporary summary in the run directory and publishes
it with an exclusive hard link. Use a writable filesystem supporting hard
links. A failed publication leaves the previous checkpoint available and
can be retried. Only a completed summary closes a run.

Use `run.checkpoint_path` for optional disk weights. Pass the checkpoint and
`restored_best=True` to `finish` only when evaluating restored weights.
When evaluating the final epoch, pass the checkpoint without that flag to
retain the best epoch separately. Passing `experiment=run` to `fit` saves
the history after each epoch. Existing callers that only call `finish`
still export history once. The final summary excludes image tensors.

```python
from time import perf_counter
import torch
from torch import nn
from src.evaluation import evaluate
from src.experiment import ExperimentLogger
from src.training import BestValidationCheckpoint, fit

torch.manual_seed(7)
model = nn.Linear(2, 2)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
train = [(torch.eye(2), torch.arange(2))]
validation = [(torch.eye(2) * 0.8, torch.arange(2))]
config = {"seed": 7, "epochs": 2, "record_lr": True}
resume_id = None  # Use an unfinished run's directory name after interruption.
run = ExperimentLogger(
    "runs", model=model, optimizer=optimizer, config=config,
    resumable=True, resume_id=resume_id,
    dataset={"name": "synthetic", "train_size": 2, "validation_size": 2},
)
print(run.run_id)
checkpoint = BestValidationCheckpoint(model, run.checkpoint_path)
start = perf_counter()
history = fit(
    model, train, nn.CrossEntropyLoss(), optimizer, epochs=config["epochs"],
    validation_batches=validation, best_checkpoint=checkpoint, experiment=run,
    record_lr=config["record_lr"],
)
elapsed = run.previous_seconds + (perf_counter() - start)
checkpoint.restore()
run.finish(
    history, evaluate(model, validation), training_seconds=elapsed,
    checkpoint=checkpoint, restored_best=True,
)
print(run.directory)
```

### `resume.py`

`fit` uses `TrainingSnapshot` when the logger has `resumable=True` or
a `resume_id`. Run the example above with a fresh model, optimizer,
scheduler (if used), loaders, and checkpoint object on each launch.
Use `best_checkpoint` for selection alongside a custom `on_epoch_end`
callback, or pass the selector directly as the callback.

The snapshot records the model and buffers, optimizer, scheduler, early
stopping reference and counter, completed history, elapsed training time,
and best selection. It captures Python, NumPy global, PyTorch CPU and
active CUDA random states, plus explicit loader and sampler generators.
The scheduler steps before the snapshot. The CSV is replaced after the
snapshot commits. Recovery can repair a stale CSV or best file using the
same snapshot without appending duplicate rows.

Supply only trusted run files. The loader uses `weights_only=True` and
checks the run configuration, model state layout, optimizer groups,
scheduler, dataset subset order, and history before restoration. Use
the same data and environment. Exact replay depends on deterministic
operations. Persistent loader workers are unsupported. Custom generators,
stateful callbacks, and mid-batch progress are outside the snapshot.

### `training.py`

`fit` runs the training loop with a caller-provided optimizer and scalar
batch-mean loss. Give it a re-iterable collection of image batches and
integer class labels. Move the model and any loss-module buffers to the
chosen device before creating the optimizer. The returned history records
mean loss and accuracy per epoch. If you provide validation batches, `fit`
records the same metrics without gradients.

Each batch loss is checked before backward propagation or aggregation.
A NaN or infinity raises `FloatingPointError` with the phase and one-based
epoch and batch numbers. Earlier successful steps remain in memory.
Restart from `latest.pt` to recover the last completed epoch.

The optional `on_epoch_end` callback receives the epoch number and its
metrics. The CIFAR-10 notebook uses `BestValidationCheckpoint` to save the
weights and metrics for the lowest finite validation loss, keeping the
earlier epoch on a tie. Checkpoints also support optional metadata. They
contain model weights for evaluation and omit optimizer state.

All additional `fit` controls are optional. Without them, the existing
history keys and fixed-rate behavior are unchanged.

- Set `patience` to a positive integer for early stopping. A finite loss
  must beat the last significant loss by **more than** `min_delta` to
  reset the counter. Ties consume patience. Non-finite losses abort the run. The
  stopping epoch still appears in the history and triggers the callback.
- Pass a `ReduceLROnPlateau` in minimum mode or a `CosineAnnealingLR`
  attached to the same optimizer. The former receives validation loss,
  and the latter advances once per epoch without requiring validation.
  `build_scheduler(optimizer, "cosine", epochs=10)` creates a schedule
  for a ten-epoch budget. Use `"plateau"` or `None` for the other options.
- Set `record_lr=True` to add `history["learning_rates"]`, one tuple
  per epoch in optimizer group order, captured before training. Use
  `plot_learning_rates(history)` to plot it, optionally supplying an
  existing Matplotlib `ax` and a model `label` for comparisons.
- Set `restore_best=True` to restore model parameters and buffers after
  normal completion or early stopping. This keeps a snapshot in memory
  unless you pass a fresh disk-backed `BestValidationCheckpoint` directly
  as `on_epoch_end`. For deferred restoration, call `checkpoint.restore()`
  yourself. Restoration fails if this run never saw a finite validation loss.
  Optimizer and scheduler states stay at their final step.

Early stopping, plateau scheduling, and checkpoint selection require
validation batches. Checkpoint selection tracks even improvements too small
to reset patience. The example below runs without any validation controls.

```python
import torch
from torch import nn
from src.model import BaselineCNN
from src.training import fit

model = BaselineCNN(in_channels=3, num_classes=2)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
batches = [(torch.randn(4, 3, 8, 8), torch.tensor([0, 1, 0, 1]))]
history = fit(model, batches, nn.CrossEntropyLoss(), optimizer, epochs=1)
print(history["train"][0])
```

### `evaluation.py`

`evaluate` runs a model on the chosen device in inference mode, converts
its logits to predicted class indices, and restores the model's previous
training or evaluation mode afterward. It delegates scoring to
`classification_metrics`, which you can call directly when you already have
predictions.

The report includes overall accuracy, macro precision, recall, and F1, plus
a confusion matrix with true labels in rows and predicted labels in columns.
The `per_class` dictionary maps each class label to its support (number of
true examples), accuracy, precision, recall, and F1. Class accuracy measures
the fraction of true examples correctly classified, which equals recall.
Pass explicit labels in the desired order to keep both matrix axes consistent
across experiments. Undefined per-class scores contribute zero to the macro
averages.

`plot_confusion_matrix` accepts either report. For an error gallery, call
`evaluate(..., collect_errors=True)` to retain one CPU image per true class
with mistakes. Pass that report to `plot_misclassified_images` with the
training `mean` and `std` if the images were normalized. Both plots accept
`class_names` in report label order and return Matplotlib figures. Use
`count_trainable_parameters(model)` to count scalar parameters with gradients
enabled, excluding frozen weights and buffers.

```python
from src.evaluation import classification_metrics

metrics = classification_metrics([0, 1, 1], [0, 0, 1], labels=[0, 1])
print(metrics["accuracy"])
print(metrics["per_class"][1])
print(metrics["confusion_matrix"])
```

### `interpretability.py`

`load_grad_cam_checkpoint` returns an evaluation-mode model and its metadata.
It rebuilds the architecture with the saved class count and model options,
then loads weights strictly. Legacy baseline files lack an architecture
name. The loader treats them as BaselineCNN and checks the weight layout.
`checkpoint_validation` recreates the original validation subset offline,
checks its class order and the training RGB statistics, and applies the
checkpoint's normalization.

`grad_cam` accepts a floating-point batch of shape `(N, C, H, W)` on the
model device and returns a detached `(N, H, W)` tensor. Pass a convolution
or its dotted name as `target_layer`. The default selects the last main-path
convolution. Omit `target_classes` for predicted classes, pass a single
class index for the batch, or provide one index per image.

For each class logit, Grad-CAM averages its gradients over each activation
channel's spatial dimensions. It sums the channels using these weights,
applies ReLU, resizes with bilinear interpolation, and scales each map to
[0, 1]. Constant maps become zero. The temporary hook is removed and module
modes restored even on failure. Parameter gradients are left untouched.

This standalone example checks shapes with random weights and synthetic RGB
pixels. For trained weights, use [notebook 06](../notebooks/06_grad_cam.ipynb).

```python
import torch
from src.interpretability import grad_cam, overlay_heatmap
from src.model import ImprovedCNN

model = ImprovedCNN(3, 10).eval()
rgb = torch.rand(2, 3, 32, 32)
maps = grad_cam(model, rgb, target_layer="features.2.3", target_classes=[0, 1])
overlay = overlay_heatmap(rgb[0], maps[0], alpha=0.65)
print(maps.shape, overlay.shape)  # (2, 32, 32) and (3, 32, 32)
```

Use unnormalized RGB pixels in [0, 1] for `overlay_heatmap`. It returns a
channel-first CPU tensor and preserves the original pixels at zero intensity.

### `__init__.py`

This file marks `src` as a Python package and provides its package docstring.
`import src` loads the package. Import the function or class you need from
its module, such as `from src.model import BaselineCNN`.
