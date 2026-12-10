# Experiment notebooks

## `01_exploratory_data_analysis.ipynb`

Explores the official CIFAR-10 training partition before model training.
It summarizes image dimensions, data types, and class balance, and uses
seeded image grids and brightness comparisons to illustrate variation within
each class. RGB channel statistics, pixel intensity histograms, and exact
duplicate checks cover all training images. It also previews resizing,
normalization, and augmentation using the project's preprocessing functions.
The official CIFAR-10 test partition stays held out.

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

Open [baseline_cnn.ipynb](baseline_cnn.ipynb) in VS Code, select the `.venv`
Python kernel, and run all cells.

## In Kaggle
In Kaggle, make the repository available in the notebook and set
`project_root` in the import cell to the directory containing `src/`.
For the CIFAR-10 notebook, set `data_root = Path("/kaggle/working/data")`
when downloading with internet enabled. For offline use, set `data_root` to
the attached directory containing the official extracted
`cifar-10-batches-py/` folder and set `allow_download = False`. Torchvision
expects all official batches and metadata in that folder. The EDA itself
reads only training images and targets.
Use Kaggle's compatible PyTorch and Torchvision when running future GPU
experiments. The starter notebook explicitly uses CPU.
