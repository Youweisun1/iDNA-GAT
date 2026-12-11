# iDNA_GAT reproducibility workflow

This directory contains the model, data loader, 17 benchmark workbooks, the
provided train/test CSV splits, and the reported prediction and confusion
matrix files. The model is imported from `model.py`; datasets are read from
`data/`.

## Environment

Use Python 3.8 or later, PyTorch installed for the available CUDA runtime, and
a compatible PyTorch Geometric build. Install the remaining packages with:

```powershell
python -m pip install -r requirements.txt
```

The workflow was checked in Python 3.8.19 with PyTorch 2.0.0+cu118 and
PyTorch Geometric 2.6.1.

## Data and fixed test split

Each workbook contains the positive and negative 41-bp sequences. The
`Split/train/` and `Split/test/` files define the fixed 90:10 split used by
this release. `train.py` reads these files directly and checks that they
partition the workbook without omitted or overlapping records. 

`Confusion_matrices/` and `Prediction/` contain the supplied reported-result
artifacts. They are retained as reference files. New runs write outputs to
their own run directory and do not overwrite these reference artifacts.

## Final fixed-split evaluation

Set `Target` and, if needed, the training parameters at the top of `train.py`,
then run:

```powershell
python train.py
```

The model uses the target and same-modification auxiliary training splits.
Early stopping is based on target training loss. During joint training, the
auxiliary gradient is included in at most half of the optimizer updates. Its
per-update inclusion probability is `0.5 * (1 - estimated conflict rate)`;
therefore, higher conflict reduces auxiliary participation, and a conflict
rate of 1 excludes auxiliary updates. The weighted auxiliary-gradient norm is
also capped at half the target-gradient norm. 

## Five-fold cross-validation

Set the same `Target` in `train_cv.py` (and `train.py`), then run:

```powershell
python train_cv.py
```

The script performs stratified five-fold cross-validation within the target's
provided training split. Each fold starts from a fresh model initialization and
uses the same conflict-based auxiliary participation rule as `train.py`. Fold
metrics include the realized auxiliary-update fraction and the mean weighted
auxiliary-to-target gradient-norm ratio.
