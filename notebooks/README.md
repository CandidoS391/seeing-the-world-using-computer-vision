# Experiment notebooks

Open [baseline_cnn.ipynb](baseline_cnn.ipynb) in VS Code, select the `.venv`
Python kernel, and run all cells. The notebook trains on synthetic RGB images
for two CPU epochs, uses a separate validation split, and reports metrics on
an independently generated test split.

In Kaggle, make the repository available in the notebook and set
`project_root` in the import cell to the directory containing `src/`.
Use Kaggle's compatible PyTorch and Torchvision when running future GPU
experiments. The starter notebook explicitly uses CPU.
